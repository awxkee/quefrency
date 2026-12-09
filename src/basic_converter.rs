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
use crate::mla::fmla;
use crate::{CepstrumConverter, CepstrumSample};
use num_complex::Complex;
use num_traits::{AsPrimitive, Float};

/// Floor that is added to the power spectrum of one frame before the logarithm.
///
/// The floor is relative to the frame, `(ε·max|X[k]|)²` where ε is the machine epsilon of `T`,
/// so scaling the input by `g` moves `c[0]` by `2·ln(g)` and leaves every other coefficient as is.
/// It sits at the rounding level of the spectrum and matters only for bins that are numerically zero.
///
/// The absolute minimum keeps an all-zero frame finite, and keeps `power + floor` a normal number,
/// which the vector logarithms rely on.
#[inline(always)]
pub(crate) fn power_floor<T: Float>(max_power: T) -> T {
    (max_power * T::epsilon() * T::epsilon()).max(T::min_positive_value())
}

pub(crate) struct BasicCepstrumConverter<T> {
    pub(crate) norm: T,
}

impl<T: CepstrumSample> CepstrumConverter<T> for BasicCepstrumConverter<T>
where
    f64: AsPrimitive<T>,
{
    fn convert(&self, in_out: &mut [Complex<T>]) {
        // First pass: the power of every bin goes to its real part, and the largest one is tracked.
        let mut max_power = T::zero();
        for dst in in_out.iter_mut() {
            let q = fmla(dst.re, dst.re, dst.im * dst.im);
            max_power = max_power.max(q);
            dst.re = q;
        }
        let floor = power_floor(max_power);
        // `norm` is either 1 or 1 / len, so one loop serves both the plain and the normalized plan.
        for dst in in_out.iter_mut() {
            *dst = Complex::new((dst.re + floor).c_log() * self.norm, T::zero());
        }
    }
}
