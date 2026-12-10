//! Terminal Z-basis measurement and seed-bound deterministic sampling (Phase A).

use std::collections::BTreeMap;

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::engine::{snap_amplitude_component, EngineError, Gate, MeasureParams};
use crate::tn::MpsState;
use wqc_stark_engine::SamplingRng;

/// Client output mode for `/compute`.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputMode {
    #[default]
    StatevectorScalar,
    SampleCounts,
    Expectation,
}

/// Histogram returned for `sample_counts` mode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SampleResult {
    pub counts: BTreeMap<String, u64>,
    pub shots: u64,
}

/// Split a circuit into unitary gates and a terminal MEASURE suffix.
pub fn split_unitary_and_measures(
    gates: &[Gate],
) -> Result<(Vec<Gate>, Vec<MeasureParams>), EngineError> {
    let first_measure = gates.iter().position(|g| matches!(g, Gate::MEASURE(_)));
    let Some(idx) = first_measure else {
        return Ok((gates.to_vec(), Vec::new()));
    };

    let (prefix, suffix) = gates.split_at(idx);
    if prefix.iter().any(|g| matches!(g, Gate::MEASURE(_))) {
        return Err(EngineError::ExecutionFailed(
            "mid-circuit MEASURE is not supported in Phase A".into(),
        ));
    }

    let mut measures = Vec::with_capacity(suffix.len());
    for gate in suffix {
        match gate {
            Gate::MEASURE(spec) => measures.push(spec.clone()),
            _ => {
                return Err(EngineError::ExecutionFailed(
                    "gates after the first MEASURE must all be MEASURE".into(),
                ));
            }
        }
    }

    Ok((prefix.to_vec(), measures))
}

/// Canonical JSON for SHA3-256 hashing — must match orchestrator `SampleResult` marshaling.
pub fn format_go_sample_result_json(result: &SampleResult) -> String {
    let mut counts_pairs = String::new();
    for (key, value) in &result.counts {
        if !counts_pairs.is_empty() {
            counts_pairs.push(',');
        }
        counts_pairs.push_str(&format!(r#""{key}":{value}"#));
    }
    format!(
        r#"{{"counts":{{{counts_pairs}}},"shots":{}}}"#,
        result.shots
    )
}

/// SHA3-256 hex digest of the canonical sample-result JSON.
pub fn calculate_sample_result_hash(result: &SampleResult) -> String {
    use sha3::{Digest, Sha3_256};
    hex::encode(Sha3_256::digest(
        format_go_sample_result_json(result).as_bytes(),
    ))
}

/// Build outcome probabilities for terminal Z measurements on the full statevector.
pub fn compute_outcome_probabilities(
    statevector: &[Complex64],
    qubit_count: usize,
    measures: &[MeasureParams],
    classical_bit_count: usize,
) -> Result<BTreeMap<String, f64>, EngineError> {
    if classical_bit_count == 0 {
        return Err(EngineError::ExecutionFailed(
            "classical_bit_count must be > 0 for sample_counts".into(),
        ));
    }
    for spec in measures {
        if spec.qubit >= qubit_count {
            return Err(EngineError::QubitIndexOutOfBounds {
                index: spec.qubit,
                limit: qubit_count,
            });
        }
        if spec.cbit >= classical_bit_count {
            return Err(EngineError::ExecutionFailed(format!(
                "classical bit index {} out of bounds (limit: {})",
                spec.cbit, classical_bit_count
            )));
        }
    }

    let dim = 1usize << qubit_count;
    if statevector.len() != dim {
        return Err(EngineError::ExecutionFailed(format!(
            "statevector length {} does not match 2^{qubit_count}",
            statevector.len()
        )));
    }

    let mut probs: BTreeMap<String, f64> = BTreeMap::new();
    for (basis, amp) in statevector.iter().enumerate() {
        let re = snap_amplitude_component(amp.re);
        let im = snap_amplitude_component(amp.im);
        let p = re * re + im * im;
        if p == 0.0 {
            continue;
        }
        let key = outcome_key(basis, measures, classical_bit_count);
        *probs.entry(key).or_insert(0.0) += p;
    }
    Ok(probs)
}

fn outcome_key(
    basis_index: usize,
    measures: &[MeasureParams],
    classical_bit_count: usize,
) -> String {
    let mut bits = vec![0u8; classical_bit_count];
    for spec in measures {
        let bit = (basis_index >> spec.qubit) & 1;
        bits[spec.cbit] = bit as u8;
    }
    outcome_key_from_classical(&bits)
}

/// Build a Qiskit-order bitstring from classical register contents (`cbit 0` = rightmost).
pub fn outcome_key_from_classical(classical: &[u8]) -> String {
    let n = classical.len();
    let mut bits = vec![b'0'; n];
    for (cbit, &val) in classical.iter().enumerate() {
        let pos = n - 1 - cbit;
        bits[pos] = if val == 1 { b'1' } else { b'0' };
    }
    unsafe { String::from_utf8_unchecked(bits) }
}

/// Shots between two looks at whether the client has gone: a few milliseconds.
const SHOTS_PER_CANCEL_CHECK: u64 = 1 << 16;

/// Deterministic shot sampling from a probability table and PRNG seed.
/// `Err` only when the computation is cancelled.
pub fn sample_counts_from_probabilities(
    probabilities: &BTreeMap<String, f64>,
    shots: u64,
    seed: u64,
) -> Result<SampleResult, EngineError> {
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    if shots == 0 || probabilities.is_empty() {
        return Ok(SampleResult { counts, shots });
    }

    let outcomes: Vec<(&String, f64)> = probabilities.iter().map(|(k, v)| (k, *v)).collect();
    let total: f64 = outcomes.iter().map(|(_, p)| p).sum();
    let mut cumulative = Vec::with_capacity(outcomes.len());
    let mut acc = 0.0;
    for (label, prob) in &outcomes {
        acc += prob / total;
        cumulative.push((*label, acc));
    }

    // Count by outcome index and name the outcomes once at the end: a shot
    // then costs a draw and a scan, with no allocation.
    let mut tally = vec![0u64; cumulative.len()];
    let mut rng = SamplingRng::new(seed);
    for shot in 0..shots {
        if shot % SHOTS_PER_CANCEL_CHECK == 0 {
            crate::cancel::check()?;
        }
        let r = rng.uniform();
        let index = cumulative
            .iter()
            .position(|(_, c)| r <= *c)
            .unwrap_or(cumulative.len() - 1);
        tally[index] += 1;
    }
    for ((label, _), n) in cumulative.iter().zip(tally) {
        if n > 0 {
            counts.insert((*label).clone(), n);
        }
    }

    Ok(SampleResult { counts, shots })
}

/// Project an MPS state to a dense statevector and sample terminal measurements.
pub fn sample_terminal_measurements(
    state: &MpsState,
    measures: &[MeasureParams],
    classical_bit_count: usize,
    shots: u64,
    seed: u64,
) -> Result<SampleResult, EngineError> {
    let statevector = state.contract_to_statevector()?;
    let probabilities = compute_outcome_probabilities(
        &statevector,
        state.qubit_count,
        measures,
        classical_bit_count,
    )?;
    sample_counts_from_probabilities(&probabilities, shots, seed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Circuit, ContractionWorkspace, Gate};

    #[test]
    fn outcome_key_uses_qiskit_bit_order() {
        let measures = vec![
            MeasureParams { qubit: 0, cbit: 0 },
            MeasureParams { qubit: 1, cbit: 1 },
        ];
        // |01⟩: q0=1, q1=0 → Qiskit "01" (rightmost char = cbit 0 = q0)
        let key = outcome_key(0b01, &measures, 2);
        assert_eq!(key, "01");
        // |10⟩: q0=0, q1=1 → Qiskit "10"
        let key = outcome_key(0b10, &measures, 2);
        assert_eq!(key, "10");
    }

    #[test]
    fn bell_state_terminal_measure_produces_00_and_11() {
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::H(0)).expect("h");
        circuit.add(Gate::CNOT(0, 1)).expect("cnot");
        circuit
            .execute_with_trace(workspace.register_mut())
            .expect("unitary");

        let measures = vec![
            MeasureParams { qubit: 0, cbit: 0 },
            MeasureParams { qubit: 1, cbit: 1 },
        ];
        let sample = sample_terminal_measurements(workspace.register_mut(), &measures, 2, 1024, 42)
            .expect("sample");

        assert_eq!(sample.shots, 1024);
        assert_eq!(sample.counts.values().sum::<u64>(), 1024);
        assert!(sample.counts.contains_key("00"));
        assert!(sample.counts.contains_key("11"));
        assert!(!sample.counts.contains_key("01"));
        assert!(!sample.counts.contains_key("10"));
    }

    /// The client goes while the shots are drawn: 10^12 of them would take
    /// hours, so this returns only because the loop looks.
    #[test]
    fn a_cancelled_terminal_sampling_stops() {
        let probs = BTreeMap::from([("0".to_string(), 0.5), ("1".to_string(), 0.5)]);
        let (guard, flag) = crate::cancel::OnDrop::new();
        let client = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            drop(guard);
        });
        let err = crate::cancel::run(flag, || {
            sample_counts_from_probabilities(&probs, 1_000_000_000_000, 7)
        })
        .expect_err("cancelled");
        client.join().expect("client");
        assert!(err.to_string().contains(crate::cancel::CANCELLED), "{err}");
    }

    #[test]
    fn snapped_cpu_and_gpu_statevectors_share_counts() {
        let measures = vec![MeasureParams { qubit: 0, cbit: 0 }];
        let gpu = vec![
            Complex64::new(0.4999999701976776, -0.4999999701976776),
            Complex64::new(0.4999999701976776, 0.4999999701976776),
        ];
        let cpu = vec![
            Complex64::new(0.5000000000000001, -0.5000000000000001),
            Complex64::new(0.5000000000000001, 0.5000000000000001),
        ];
        let gpu_probs = compute_outcome_probabilities(&gpu, 1, &measures, 1).expect("gpu");
        let cpu_probs = compute_outcome_probabilities(&cpu, 1, &measures, 1).expect("cpu");
        assert_eq!(gpu_probs, cpu_probs);
        let gpu_counts = sample_counts_from_probabilities(&gpu_probs, 256, 99).expect("gpu");
        let cpu_counts = sample_counts_from_probabilities(&cpu_probs, 256, 99).expect("cpu");
        assert_eq!(gpu_counts, cpu_counts);
    }

    /// The verifier replays the counts with the same sampling PRNG
    /// (zk-STARK.md, "Sampling PRNG"), so both draw the same shots.
    #[test]
    fn counts_are_the_verifiers_replay() {
        let probs: BTreeMap<String, f64> = [("00", 0.1), ("01", 0.2), ("10", 0.3), ("11", 0.4)]
            .into_iter()
            .map(|(k, p)| (k.to_string(), p))
            .collect();
        let table: Vec<(String, f64)> = probs.iter().map(|(k, p)| (k.clone(), *p)).collect();
        let ours = sample_counts_from_probabilities(&probs, 4096, 0x5eed)
            .expect("sample")
            .counts;
        let replay = wqc_stark_engine::sample_counts_from_probabilities(&table, 4096, 0x5eed);
        assert_eq!(ours, replay);
    }

    #[test]
    fn golden_sample_counts_for_orchestrator_crosscheck() {
        let mut workspace = ContractionWorkspace::try_allocate(1, 1).expect("allocate");
        let mut circuit = Circuit::new(1);
        circuit.add(Gate::H(0)).expect("h");
        circuit
            .execute_with_trace(workspace.register_mut())
            .expect("unitary");

        let measures = vec![MeasureParams { qubit: 0, cbit: 0 }];
        let sample = sample_terminal_measurements(workspace.register_mut(), &measures, 1, 256, 99)
            .expect("sample");
        assert_eq!(sample.counts.get("0").copied(), Some(122));
        assert_eq!(sample.counts.get("1").copied(), Some(134));
    }

    #[test]
    fn sample_seed_is_reproducible() {
        let mut workspace = ContractionWorkspace::try_allocate(1, 1).expect("allocate");
        let mut circuit = Circuit::new(1);
        circuit.add(Gate::H(0)).expect("h");
        circuit
            .execute_with_trace(workspace.register_mut())
            .expect("unitary");

        let measures = vec![MeasureParams { qubit: 0, cbit: 0 }];
        let a = sample_terminal_measurements(workspace.register_mut(), &measures, 1, 256, 99)
            .expect("a");
        let b = sample_terminal_measurements(workspace.register_mut(), &measures, 1, 256, 99)
            .expect("b");
        assert_eq!(a, b);
    }

    #[test]
    fn mid_circuit_measure_is_rejected() {
        let gates = vec![
            Gate::H(0),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::H(0),
        ];
        let err = split_unitary_and_measures(&gates).unwrap_err().to_string();
        assert!(err.contains("after the first MEASURE"));
    }

    #[test]
    fn sample_result_hash_uses_sorted_count_keys() {
        let mut counts = BTreeMap::new();
        counts.insert("11".to_string(), 512);
        counts.insert("00".to_string(), 512);
        let hash = calculate_sample_result_hash(&SampleResult {
            counts,
            shots: 1024,
        });
        assert_eq!(
            hash,
            calculate_sample_result_hash(&SampleResult {
                counts: {
                    let mut c = BTreeMap::new();
                    c.insert("00".to_string(), 512);
                    c.insert("11".to_string(), 512);
                    c
                },
                shots: 1024,
            })
        );
    }
}
