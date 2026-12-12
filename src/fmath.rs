//! Math functions that give the same bits on every platform.
//!
//! `f64::sin`, `cos` and `hypot` call the platform's C library, whose last
//! bit differs between macOS, glibc and Windows, and between glibc's builds
//! for x86_64 and aarch64. A result on the 1e-6 grid then rounds to another
//! point near a grid boundary, and an honest node's vote differs from the
//! others'. These go through the `libm` crate instead, a pure Rust port that
//! computes the same bits everywhere, as wqc-sv-stark does. `sqrt` and the
//! arithmetic operators are correctly rounded by IEEE 754 and need no help.

use num_complex::Complex64;

/// `(sin x, cos x)`.
pub fn sin_cos(x: f64) -> (f64, f64) {
    (libm::sin(x), libm::cos(x))
}

/// `|c|`, as `Complex64::norm` but platform-independent.
pub fn norm(c: Complex64) -> f64 {
    libm::hypot(c.re, c.im)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Angles spread over the gates' range, as the 1e-6 grid probe used.
    fn angles() -> impl Iterator<Item = f64> {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        std::iter::from_fn(move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Some((s >> 11) as f64 / (1u64 << 53) as f64 * 14.0 - 7.0)
        })
        .take(20_000)
    }

    #[test]
    fn gate_trig_is_libm_bit_for_bit() {
        for theta in angles() {
            let (s, c) = sin_cos(theta / 2.0);
            assert_eq!(
                s.to_bits(),
                libm::sin(theta / 2.0).to_bits(),
                "sin({theta})"
            );
            assert_eq!(
                c.to_bits(),
                libm::cos(theta / 2.0).to_bits(),
                "cos({theta})"
            );
        }
        for theta in angles().take(2_000) {
            for gate in [
                crate::engine::Gate::RX(0, theta),
                crate::engine::Gate::RY(0, theta),
                crate::engine::Gate::RZ(0, theta),
            ] {
                let m = crate::tn::gates::unary_matrix(&gate);
                let (s, c) = (libm::sin(theta / 2.0), libm::cos(theta / 2.0));
                let entries = [
                    m[0][0].re, m[0][0].im, m[0][1].re, m[0][1].im, m[1][0].re, m[1][1].im,
                ];
                assert!(
                    entries
                        .iter()
                        .all(|e| [0.0, c, s, -s].iter().any(|v| v.to_bits() == e.to_bits())),
                    "{gate:?}: {m:?} is not built from libm's sin and cos"
                );
            }
        }
    }

    #[test]
    fn dense_rotations_are_libm() {
        for theta in angles().take(2_000) {
            let mut st = crate::tn::dense::DenseTnState::try_new(1).expect("state");
            st.apply_gate(&crate::engine::Gate::RY(0, theta));
            let (s, c) = (libm::sin(theta / 2.0), libm::cos(theta / 2.0));
            assert_eq!(st.state[0].re.to_bits(), c.to_bits(), "RY({theta}) |0>");
            assert_eq!(st.state[1].re.to_bits(), s.to_bits(), "RY({theta}) |1>");
        }
        let (_, c, s) = crate::engine::Gate::RX(0, 1.3).to_stark_payload(false);
        assert_eq!(
            (c.to_bits(), s.to_bits()),
            (libm::cos(0.65).to_bits(), libm::sin(0.65).to_bits())
        );
    }

    #[test]
    fn norm_is_libm_hypot() {
        for (a, b) in angles().zip(angles().skip(1)) {
            let c = Complex64::new(a / 7.0, b / 7.0);
            assert_eq!(norm(c).to_bits(), libm::hypot(c.re, c.im).to_bits());
        }
    }

    /// nalgebra's SVD takes its square roots, hypotenuses and the like from
    /// simba's `RealField`, which `libm-force` sends to the `libm` crate.
    #[test]
    fn nalgebra_real_field_is_libm() {
        use nalgebra::{ComplexField, RealField};
        for (a, b) in angles().zip(angles().skip(1)) {
            assert_eq!(
                <f64 as ComplexField>::hypot(a, b).to_bits(),
                libm::hypot(a, b).to_bits()
            );
            assert_eq!(
                <f64 as ComplexField>::sin(a).to_bits(),
                libm::sin(a).to_bits()
            );
            assert_eq!(
                <f64 as RealField>::atan2(a, b).to_bits(),
                libm::atan2(a, b).to_bits()
            );
        }
    }
}
