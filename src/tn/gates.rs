//! Gate unitary tensors for TN / MPS contraction.

use crate::engine::{EngineError, Gate};
use num_complex::Complex64;

pub type Mat2 = [[Complex64; 2]; 2];
/// `[ctrl_out][tgt_out][ctrl_in][tgt_in]`, matching `apply_two_qubit_at_positions`.
pub type Mat4 = [[[[Complex64; 2]; 2]; 2]; 2];

pub fn unary_matrix(gate: &Gate) -> Mat2 {
    match gate {
        Gate::H(_) => {
            let k = 1.0 / 2.0f64.sqrt();
            let kc = Complex64::new(k, 0.0);
            [[kc, kc], [kc, -kc]]
        }
        Gate::X(_) => [
            [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        ],
        Gate::Y(_) => {
            let i = Complex64::i();
            [
                [Complex64::new(0.0, 0.0), -i],
                [i, Complex64::new(0.0, 0.0)],
            ]
        }
        Gate::Z(_) => [
            [Complex64::ONE, Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), -Complex64::ONE],
        ],
        Gate::S(_) => {
            let i = Complex64::i();
            [
                [Complex64::ONE, Complex64::new(0.0, 0.0)],
                [Complex64::new(0.0, 0.0), i],
            ]
        }
        Gate::T(_) => {
            let factor = Complex64::new(
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            );
            [
                [Complex64::ONE, Complex64::new(0.0, 0.0)],
                [Complex64::new(0.0, 0.0), factor],
            ]
        }
        Gate::RX(_, theta) => {
            let (sin, cos) = crate::fmath::sin_cos(theta / 2.0);
            let cos_c = Complex64::new(cos, 0.0);
            let n_i_sin = Complex64::new(0.0, -sin);
            [[cos_c, n_i_sin], [n_i_sin, cos_c]]
        }
        Gate::RY(_, theta) => {
            let (sin, cos) = crate::fmath::sin_cos(theta / 2.0);
            [
                [Complex64::new(cos, 0.0), Complex64::new(-sin, 0.0)],
                [Complex64::new(sin, 0.0), Complex64::new(cos, 0.0)],
            ]
        }
        Gate::RZ(_, theta) => {
            let (sin, cos) = crate::fmath::sin_cos(theta / 2.0);
            [
                [Complex64::new(cos, -sin), Complex64::new(0.0, 0.0)],
                [Complex64::new(0.0, 0.0), Complex64::new(cos, sin)],
            ]
        }
        _ => panic!("not a unary gate: {gate:?}"),
    }
}

pub fn cnot_matrix() -> Mat4 {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    // Control |0|: target unchanged. Control |1|: target flips.
    [
        [[[o, z], [z, z]], [[z, o], [z, z]]],
        [[[z, z], [z, o]], [[z, z], [o, z]]],
    ]
}

pub fn cz_matrix() -> Mat4 {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    let m = -Complex64::ONE;
    // [ctrl_out][tgt_out][ctrl_in][tgt_in]
    // |00>, |01>, and |10> stay put. |11> picks up -1.
    // The |01> column used to be zero, so CZ(1, 0) deleted that amplitude.
    [
        [[[o, z], [z, z]], [[z, o], [z, z]]],
        [[[z, z], [o, z]], [[z, z], [z, m]]],
    ]
}

pub fn swap_matrix() -> Mat4 {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    // |01> ↔ |10|. |00> and |11> stay.
    [
        [[[o, z], [z, z]], [[z, z], [o, z]]],
        [[[z, o], [z, z]], [[z, z], [z, o]]],
    ]
}

pub fn two_qubit_matrix(gate: &Gate) -> Mat4 {
    match gate {
        Gate::CNOT(..) => cnot_matrix(),
        Gate::CZ(..) => cz_matrix(),
        _ => panic!("not a two-qubit gate: {gate:?}"),
    }
}

/// The largest χ a dispatch may ask for (mps-scalar.md §2).
pub const PROTOCOL_MAX_BOND_DIM: usize = 512;

/// χ of a task that names none.
pub const DEFAULT_BOND_DIM: usize = 128;

/// This node's χ limit: `WQC_MPS_MAX_BOND_DIM`, else the protocol maximum.
pub fn max_bond_dim_from_env() -> usize {
    std::env::var("WQC_MPS_MAX_BOND_DIM")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&chi| chi > 0)
        .unwrap_or(PROTOCOL_MAX_BOND_DIM)
}

/// The χ a task runs at. A dispatch's `mps_max_bond_dim` is the χ its
/// circuit needs, so it is never lowered: a value above the protocol maximum
/// or above this node's limit is refused before any work. A task that names
/// none runs at [`DEFAULT_BOND_DIM`], within the node's limit.
pub fn resolve_bond_dim(task_chi: Option<usize>) -> Result<usize, EngineError> {
    resolve_bond_dim_with_limit(task_chi, max_bond_dim_from_env())
}

fn resolve_bond_dim_with_limit(
    task_chi: Option<usize>,
    limit: usize,
) -> Result<usize, EngineError> {
    match task_chi.filter(|&chi| chi > 0) {
        Some(chi) if chi > PROTOCOL_MAX_BOND_DIM => Err(EngineError::ExecutionFailed(format!(
            "mps_max_bond_dim {chi} is above the protocol maximum {PROTOCOL_MAX_BOND_DIM}"
        ))),
        Some(chi) if chi > limit => Err(EngineError::ExecutionFailed(format!(
            "mps_max_bond_dim {chi} is above this node's limit {limit} (WQC_MPS_MAX_BOND_DIM)"
        ))),
        Some(chi) => Ok(chi),
        None => Ok(DEFAULT_BOND_DIM.min(limit)),
    }
}

/// Bond dimension large enough for exact simulation on `qubit_count` wires.
pub fn exact_bond_dim(qubit_count: usize) -> usize {
    1usize << (qubit_count.min(20) / 2 + 1)
}

#[cfg(test)]
mod bond_tests {
    use super::*;

    #[test]
    fn a_dispatched_chi_is_used_as_sent_or_refused() {
        // Never lowered to the node's limit: a lower χ would truncate.
        assert_eq!(resolve_bond_dim_with_limit(Some(300), 512).unwrap(), 300);
        assert_eq!(resolve_bond_dim_with_limit(Some(64), 128).unwrap(), 64);
        let err = resolve_bond_dim_with_limit(Some(256), 128).unwrap_err();
        assert!(
            err.to_string().contains("above this node's limit 128"),
            "{err}"
        );
        let err = resolve_bond_dim_with_limit(Some(1024), 4096).unwrap_err();
        assert!(
            err.to_string().contains("above the protocol maximum 512"),
            "{err}"
        );
        // A task that names no χ runs at the default, within the limit.
        assert_eq!(
            resolve_bond_dim_with_limit(None, 512).unwrap(),
            DEFAULT_BOND_DIM
        );
        assert_eq!(resolve_bond_dim_with_limit(Some(0), 64).unwrap(), 64);
    }
}
