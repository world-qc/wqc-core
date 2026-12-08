//! Phase C3: optional noise models for trajectory sampling (not STARK-bound).

use serde::{Deserialize, Serialize};
use wqc_stark_engine::SamplingRng;

use crate::engine::Gate;
use crate::tn::dense::DenseTnState;

/// Optional simulator noise, drawn per shot while sampling sample_counts: a
/// noisy circuit is sampled one shot at a time, whether it measures mid-circuit
/// or only at the end.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct NoiseModel {
    /// Single-qubit depolarizing probability after each 1-qubit gate (0..1).
    #[serde(default)]
    pub depolarizing_p: Option<f64>,
    /// Classical bit flip probability after each MEASURE (0..1).
    #[serde(default)]
    pub readout_error: Option<f64>,
}

impl NoiseModel {
    pub fn is_active(&self) -> bool {
        self.depolarizing_p.is_some() || self.readout_error.is_some()
    }

    pub fn apply_depolarizing(
        &self,
        state: &mut DenseTnState,
        qubit: usize,
        rng: &mut SamplingRng,
    ) {
        let Some(p) = self.depolarizing_p else {
            return;
        };
        if p <= 0.0 {
            return;
        }
        if rng.uniform() >= p {
            return;
        }
        let pauli = rng.below(3);
        let gate = match pauli {
            0 => Gate::X(qubit),
            1 => Gate::Y(qubit),
            _ => Gate::Z(qubit),
        };
        state.apply_gate(&gate);
    }

    pub fn apply_readout(&self, outcome: u8, rng: &mut SamplingRng) -> u8 {
        let Some(p) = self.readout_error else {
            return outcome;
        };
        if p <= 0.0 {
            return outcome;
        }
        if rng.uniform() < p {
            1 - outcome
        } else {
            outcome
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    /// Depolarizing takes one uniform draw against `p`, then, when it fires,
    /// the Pauli `[X, Y, Z][below(3)]` from the next draw (zk-STARK.md,
    /// "Sampling PRNG"): every build of the core applies the same noise.
    #[test]
    fn depolarizing_draws_as_specified() {
        let noise = NoiseModel {
            depolarizing_p: Some(0.5),
            readout_error: None,
        };
        let mut fired = [0; 3];
        for seed in 0..64 {
            let mut reference = SamplingRng::new(seed);
            let want = if reference.uniform() >= 0.5 {
                None
            } else {
                Some(reference.below(3))
            };
            let mut state = DenseTnState::try_new(1).unwrap();
            let mut rng = SamplingRng::new(seed);
            noise.apply_depolarizing(&mut state, 0, &mut rng);
            let one = state.state[1];
            let got = if one == Complex64::new(1.0, 0.0) {
                Some(0) // X|0⟩ = |1⟩
            } else if one == Complex64::new(0.0, 1.0) {
                Some(1) // Y|0⟩ = i|1⟩
            } else {
                None // no noise, or Z|0⟩ = |0⟩
            };
            let want_seen = want.filter(|&g| g != 2);
            assert_eq!(got, want_seen, "seed {seed}");
            assert_eq!(
                rng.next_u64(),
                reference.next_u64(),
                "seed {seed}: draws used"
            );
            if let Some(g) = want {
                fired[g as usize] += 1;
            }
        }
        assert!(fired.iter().all(|&n| n > 0), "{fired:?}");
    }

    /// A draw equal to `p` is not below it: neither noise fires (§7.1 says
    /// `u < p`), and depolarizing takes no Pauli draw.
    #[test]
    fn a_draw_equal_to_p_does_not_fire() {
        for seed in 0..16 {
            let u = SamplingRng::new(seed).uniform();
            let depolarizing = NoiseModel {
                depolarizing_p: Some(u),
                readout_error: None,
            };
            let mut state = DenseTnState::try_new(1).unwrap();
            let mut rng = SamplingRng::new(seed);
            depolarizing.apply_depolarizing(&mut state, 0, &mut rng);
            assert_eq!(state.state[0], Complex64::new(1.0, 0.0), "seed {seed}");
            let mut reference = SamplingRng::new(seed);
            reference.next_u64();
            assert_eq!(
                rng.next_u64(),
                reference.next_u64(),
                "seed {seed}: one draw"
            );

            let readout = NoiseModel {
                depolarizing_p: None,
                readout_error: Some(u),
            };
            assert_eq!(
                readout.apply_readout(0, &mut SamplingRng::new(seed)),
                0,
                "seed {seed}"
            );
        }
    }

    /// A readout error flips the bit when one uniform draw is below `p`.
    #[test]
    fn readout_draws_as_specified() {
        let noise = NoiseModel {
            depolarizing_p: None,
            readout_error: Some(0.5),
        };
        for seed in 0..64 {
            let mut reference = SamplingRng::new(seed);
            let want = u8::from(reference.uniform() < 0.5);
            let mut rng = SamplingRng::new(seed);
            assert_eq!(noise.apply_readout(0, &mut rng), want, "seed {seed}");
        }
    }
}
