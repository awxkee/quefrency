# Computing cepstrum in Rust

Adding to project

```bash
cargo add quefrency
```

# Usage

```rust
use quefrency::make_cepstrum_f32;

let mut signal = vec![0f32; 512];
let cepstrum = make_cepstrum_f32(512, true).unwrap();
// In place: `signal` holds the cepstrum afterwards.
cepstrum.execute(&mut signal).unwrap();
```

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.
