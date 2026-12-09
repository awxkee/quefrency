/*
 * // Copyright (c) Radzivon Bartoshyk 4/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
mod avx;
mod basic_converter;
mod default_plan;
mod err;
mod mla;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod neon;

use crate::default_plan::DefaultCepstrumPlan;
pub use err::QuefrencyError;
use num_complex::Complex;
use num_traits::{AsPrimitive, Float, MulAdd};
use pxfm::{f_log, f_logf};
use std::ops::{Add, Mul};
use std::sync::Arc;
use zaft::{C2RFftExecutor, R2CFftExecutor, Zaft};

pub trait CepstrumExecutor<T> {
    fn execute(&self, signal: &mut [T]) -> Result<(), QuefrencyError>;
    fn execute_with_scratch(
        &self,
        signal: &mut [T],
        scratch: &mut [Complex<T>],
    ) -> Result<(), QuefrencyError>;
    fn execute_into(&self, input: &[T], output: &mut [T]) -> Result<(), QuefrencyError>;
    fn execute_into_with_scratch(
        &self,
        input: &[T],
        output: &mut [T],
        scratch: &mut [Complex<T>],
    ) -> Result<(), QuefrencyError>;
    fn scratch_size(&self) -> usize;
}

pub type Cepstrum<T> = Arc<dyn CepstrumExecutor<T> + Send + Sync>;

trait FftFactory {
    fn make_r2c(len: usize) -> Result<Arc<dyn R2CFftExecutor<Self> + Send + Sync>, QuefrencyError>;
    fn make_c2r(len: usize) -> Result<Arc<dyn C2RFftExecutor<Self> + Send + Sync>, QuefrencyError>;
}

impl FftFactory for f32 {
    fn make_r2c(len: usize) -> Result<Arc<dyn R2CFftExecutor<Self> + Send + Sync>, QuefrencyError> {
        Zaft::make_r2c_fft_f32(len).map_err(|x| QuefrencyError::FftError(x.to_string()))
    }

    fn make_c2r(len: usize) -> Result<Arc<dyn C2RFftExecutor<Self> + Send + Sync>, QuefrencyError> {
        Zaft::make_c2r_fft_f32(len).map_err(|x| QuefrencyError::FftError(x.to_string()))
    }
}

impl FftFactory for f64 {
    fn make_r2c(len: usize) -> Result<Arc<dyn R2CFftExecutor<Self> + Send + Sync>, QuefrencyError> {
        Zaft::make_r2c_fft_f64(len).map_err(|x| QuefrencyError::FftError(x.to_string()))
    }

    fn make_c2r(len: usize) -> Result<Arc<dyn C2RFftExecutor<Self> + Send + Sync>, QuefrencyError> {
        Zaft::make_c2r_fft_f64(len).map_err(|x| QuefrencyError::FftError(x.to_string()))
    }
}

trait CepstrumConverter<T> {
    fn convert(&self, in_out: &mut [Complex<T>]);
}

trait CepstrumFactory {
    fn cepstrum_converter(norm: Self) -> Arc<dyn CepstrumConverter<Self> + Send + Sync>;
}

impl CepstrumFactory for f32 {
    fn cepstrum_converter(norm: f32) -> Arc<dyn CepstrumConverter<Self> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::NeonCepstrumF32;
            Arc::new(NeonCepstrumF32 { norm })
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                use crate::avx::AvxCepstrumF32;
                return Arc::new(AvxCepstrumF32 { norm });
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            use crate::basic_converter::BasicCepstrumConverter;
            Arc::new(BasicCepstrumConverter { norm })
        }
    }
}

impl CepstrumFactory for f64 {
    fn cepstrum_converter(norm: f64) -> Arc<dyn CepstrumConverter<Self> + Send + Sync> {
        use crate::basic_converter::BasicCepstrumConverter;
        Arc::new(BasicCepstrumConverter { norm })
    }
}

trait CepstrumSample:
    Copy
    + Mul<Self, Output = Self>
    + Add<Self, Output = Self>
    + MulAdd<Self, Output = Self>
    + 'static
    + Send
    + Sync
    + FftFactory
    + Float
    + CepstrumFactory
{
    fn c_log(&self) -> Self;
}

impl CepstrumSample for f32 {
    #[inline(always)]
    fn c_log(&self) -> Self {
        f_logf(*self)
    }
}

impl CepstrumSample for f64 {
    #[inline(always)]
    fn c_log(&self) -> Self {
        f_log(*self)
    }
}

fn make_cepstrum_impl<T: CepstrumSample>(
    len: usize,
    normalize: bool,
) -> Result<Cepstrum<T>, QuefrencyError>
where
    f64: AsPrimitive<T>,
{
    let fft_forward = T::make_r2c(len)?;
    let fft_backward = T::make_c2r(len)?;
    let converter = T::cepstrum_converter(if normalize {
        (1f64 / (len as f64)).as_()
    } else {
        1f64.as_()
    });
    let inner_scratch_size = fft_backward
        .complex_scratch_length()
        .max(fft_forward.complex_scratch_length());
    let working_scratch_size = len / 2 + 1;
    Ok(Arc::new(DefaultCepstrumPlan {
        fft_forward,
        fft_backward,
        converter,
        inner_scratch_size,
        working_scratch_size,
        execution_length: len,
    }))
}

/// Creates a cepstrum plan for `f32` samples.
///
/// The output for each frame of `len` samples is `IFFT(ln(|X|² + floor))`, which is twice the usual
/// real cepstrum `IFFT(ln|X|)`. With `normalize` the inverse transform is divided by `len`.
///
/// The floor is chosen per frame as `(ε·max|X[k]|)²` with `ε = f32::EPSILON`, and is never below
/// `f32::MIN_POSITIVE`, so scaling the input by `g` only adds `2·ln(g)` to the first coefficient
/// of a normalized cepstrum, and a frame of zeros gives a finite result.
pub fn make_cepstrum_f32(len: usize, normalize: bool) -> Result<Cepstrum<f32>, QuefrencyError> {
    make_cepstrum_impl(len, normalize)
}

/// Creates a cepstrum plan for `f64` samples.
///
/// The output for each frame of `len` samples is `IFFT(ln(|X|² + floor))`, which is twice the usual
/// real cepstrum `IFFT(ln|X|)`. With `normalize` the inverse transform is divided by `len`.
///
/// The floor is chosen per frame as `(ε·max|X[k]|)²` with `ε = f64::EPSILON`, and is never below
/// `f64::MIN_POSITIVE`, so scaling the input by `g` only adds `2·ln(g)` to the first coefficient
/// of a normalized cepstrum, and a frame of zeros gives a finite result.
pub fn make_cepstrum_f64(len: usize, normalize: bool) -> Result<Cepstrum<f64>, QuefrencyError> {
    make_cepstrum_impl(len, normalize)
}

#[cfg(test)]
mod tests {
    use crate::CepstrumSample;
    use crate::mla::fmla;
    use num_complex::Complex;
    use num_traits::Zero;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use zaft::Zaft;

    const EPSILON_F32: f32 = 1e-4;

    /// Reference for the converters: `ln(|X[k]|² + floor)` with the floor `(ε·max|X[k]|)²`,
    /// and the smallest normal number as the absolute minimum of the floor.
    fn brute_force_cepstrum_f32(arr: &[f32], normalize: bool) -> Vec<f32> {
        let fft_r2c = Zaft::make_r2c_fft_f32(arr.len()).unwrap();
        let fft_c2r = Zaft::make_c2r_fft_f32(arr.len()).unwrap();
        let mut output = vec![Complex::zero(); arr.len() / 2 + 1];
        let mut cepstrum_output = vec![f32::zero(); arr.len()];
        fft_r2c.execute(arr, &mut output).unwrap();

        let max_power = output
            .iter()
            .map(|x| fmla(x.re, x.re, x.im * x.im))
            .fold(0f32, f32::max);
        let floor = (max_power * f32::EPSILON * f32::EPSILON).max(f32::MIN_POSITIVE);

        let norm = if normalize {
            (1f64 / arr.len() as f64) as f32
        } else {
            1f32
        };
        for dst in output.iter_mut() {
            let q = fmla(dst.re, dst.re, dst.im * dst.im);
            *dst = Complex::new((q + floor).c_log() * norm, f32::zero());
        }

        fft_c2r.execute(&output, &mut cepstrum_output).unwrap();
        cepstrum_output
    }

    fn random_signal(rng: &mut StdRng, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| rng.random_range(-1.0f32..1.0f32))
            .collect()
    }

    fn random_positive_signal(rng: &mut StdRng, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| rng.random_range(0.01f32..1.0f32))
            .collect()
    }

    #[test]
    fn test_random_signal_unnormalized_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(42);
        let len = 256;
        let input = random_signal(&mut rng, len);

        let expected = brute_force_cepstrum_f32(&input, false);

        let cepstrum = crate::make_cepstrum_f32(len, false).unwrap();
        let mut actual = vec![0.0f32; len];
        cepstrum.execute_into(&input, &mut actual).unwrap();

        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < EPSILON_F32,
                "mismatch at index {}: actual={}, expected={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_random_signal_normalized_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(43);
        let len = 256;
        let input = random_signal(&mut rng, len);

        let expected = brute_force_cepstrum_f32(&input, true);

        let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
        let mut actual = vec![0.0f32; len];
        cepstrum.execute_into(&input, &mut actual).unwrap();

        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < EPSILON_F32,
                "mismatch at index {}: actual={}, expected={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_positive_signal_unnormalized_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(99);
        let len = 128;
        let input = random_positive_signal(&mut rng, len);

        let expected = brute_force_cepstrum_f32(&input, false);

        let cepstrum = crate::make_cepstrum_f32(len, false).unwrap();
        let mut actual = vec![0.0f32; len];
        cepstrum.execute_into(&input, &mut actual).unwrap();

        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < EPSILON_F32,
                "mismatch at index {}: actual={}, expected={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_positive_signal_normalized_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(100);
        let len = 128;
        let input = random_positive_signal(&mut rng, len);

        let expected = brute_force_cepstrum_f32(&input, true);

        let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
        let mut actual = vec![0.0f32; len];
        cepstrum.execute_into(&input, &mut actual).unwrap();

        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < EPSILON_F32,
                "mismatch at index {}: actual={}, expected={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_positive_signal_normalized_matches_brute_force_in_place() {
        let mut rng = StdRng::seed_from_u64(100);
        let len = 128;
        let mut input = random_positive_signal(&mut rng, len);

        let expected = brute_force_cepstrum_f32(&input, true);

        let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
        cepstrum.execute(&mut input).unwrap();

        for (i, (a, b)) in input.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < EPSILON_F32,
                "mismatch at index {}: actual={}, expected={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_random_length() {
        let mut rng = StdRng::seed_from_u64(100);
        for _ in 0..5 {
            let len = rng.random_range(1..512);
            let mut input = random_positive_signal(&mut rng, len);

            let expected = brute_force_cepstrum_f32(&input, true);

            let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
            cepstrum.execute(&mut input).unwrap();

            for (i, (a, b)) in input.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - b).abs() < EPSILON_F32,
                    "mismatch at index {}: actual={}, expected={} failed for size {len}",
                    i,
                    a,
                    b
                );
            }
        }
    }

    /// Lengths whose spectra end in every kind of remainder the vector converters have:
    /// 512 -> 257 bins, 250 -> 126 bins, 248 -> 125 bins, 254 -> 128 bins.
    const GAIN_LENGTHS: [usize; 4] = [512, 250, 248, 254];

    #[test]
    fn test_gain_moves_only_first_coefficient_f32() {
        let mut rng = StdRng::seed_from_u64(7);
        for len in GAIN_LENGTHS {
            let input = random_signal(&mut rng, len);
            let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
            let mut base = vec![0.0f32; len];
            cepstrum.execute_into(&input, &mut base).unwrap();

            for gain in [1e-3f32, 1e-4f32] {
                let scaled: Vec<f32> = input.iter().map(|x| x * gain).collect();
                let mut actual = vec![0.0f32; len];
                cepstrum.execute_into(&scaled, &mut actual).unwrap();

                let shift = 2.0 * gain.ln();
                assert!(
                    (actual[0] - base[0] - shift).abs() < 1e-4,
                    "c[0] must move by 2 ln(gain): actual={}, expected={}, gain={gain}, size {len}",
                    actual[0],
                    base[0] + shift
                );
                for (i, (a, b)) in actual.iter().zip(base.iter()).enumerate().skip(1) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "gain {gain} changed index {i}: actual={a}, expected={b}, size {len}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gain_moves_only_first_coefficient_f64() {
        let mut rng = StdRng::seed_from_u64(8);
        for len in GAIN_LENGTHS {
            let input: Vec<f64> = (0..len)
                .map(|_| rng.random_range(-1.0f64..1.0f64))
                .collect();
            let cepstrum = crate::make_cepstrum_f64(len, true).unwrap();
            let mut base = vec![0.0f64; len];
            cepstrum.execute_into(&input, &mut base).unwrap();

            for gain in [1e-3f64, 1e-4f64] {
                let scaled: Vec<f64> = input.iter().map(|x| x * gain).collect();
                let mut actual = vec![0.0f64; len];
                cepstrum.execute_into(&scaled, &mut actual).unwrap();

                let shift = 2.0 * gain.ln();
                assert!(
                    (actual[0] - base[0] - shift).abs() < 1e-12,
                    "c[0] must move by 2 ln(gain): actual={}, expected={}, gain={gain}, size {len}",
                    actual[0],
                    base[0] + shift
                );
                for (i, (a, b)) in actual.iter().zip(base.iter()).enumerate().skip(1) {
                    assert!(
                        (a - b).abs() < 1e-13,
                        "gain {gain} changed index {i}: actual={a}, expected={b}, size {len}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_zero_frame_is_finite() {
        for len in [1usize, 2, 7, 250, 512] {
            // Every bin has no power, so each logarithm is the one of the absolute minimum of the floor.
            let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
            let mut actual = vec![0.0f32; len];
            cepstrum.execute(&mut actual).unwrap();
            assert!(
                (actual[0] - f32::MIN_POSITIVE.ln()).abs() < 1e-3,
                "c[0]={} for size {len}",
                actual[0]
            );
            for (i, a) in actual.iter().enumerate().skip(1) {
                assert!(a.is_finite() && a.abs() < 1e-3, "c[{i}]={a} for size {len}");
            }

            let cepstrum = crate::make_cepstrum_f64(len, true).unwrap();
            let mut actual = vec![0.0f64; len];
            cepstrum.execute(&mut actual).unwrap();
            assert!(
                (actual[0] - f64::MIN_POSITIVE.ln()).abs() < 1e-9,
                "c[0]={} for size {len}",
                actual[0]
            );
            for (i, a) in actual.iter().enumerate().skip(1) {
                assert!(a.is_finite() && a.abs() < 1e-9, "c[{i}]={a} for size {len}");
            }
        }
    }

    #[test]
    fn test_floor_follows_peak_in_any_bin() {
        // A single tone leaves every other bin at the rounding level, where the floor decides
        // the result. Moving the tone through the spectrum puts the peak in each accumulator
        // of the vector body and in each remainder loop, so a converter that misses a part of
        // the spectrum when it looks for the maximum disagrees with the reference.
        for len in [250usize, 512] {
            let bins = len / 2 + 1;
            for bin in [0, 3, bins - 10, bins - 6, bins - 3, bins - 2, bins - 1] {
                for gain in [1f32, 1e-4f32] {
                    let input: Vec<f32> = (0..len)
                        .map(|i| {
                            let phase =
                                2.0 * std::f64::consts::PI * ((bin * i) % len) as f64 / len as f64;
                            (phase.cos() as f32) * gain
                        })
                        .collect();

                    let expected = brute_force_cepstrum_f32(&input, true);

                    let cepstrum = crate::make_cepstrum_f32(len, true).unwrap();
                    let mut actual = vec![0.0f32; len];
                    cepstrum.execute_into(&input, &mut actual).unwrap();

                    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
                        assert!(
                            (a - b).abs() < EPSILON_F32,
                            "mismatch at index {i}: actual={a}, expected={b}, size {len}, tone in bin {bin}, gain {gain}"
                        );
                    }
                }
            }
        }
    }
}
