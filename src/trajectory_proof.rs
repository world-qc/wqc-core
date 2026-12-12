//! Phase C2c: mid-circuit trajectory binding for noiseless `sample_counts`.

use std::collections::BTreeMap;

use wqc_stark_engine::{
    calculate_terminal_statevector_digest, calculate_trajectory_digest,
    canonicalize_terminal_statevector, z_marginal_from_statevector, TrajectoryMarginalWitness,
    TrajectoryMeasureEvent, TrajectorySegment, TrajectoryShotTrace,
};

use crate::distribution_proof::DistributionProofStatus;
use crate::engine::EngineError;
use crate::mid_circuit::TrajectoryTrace;

/// Phase C2c — mid-circuit trajectory transcript binding (algebraic verify).
pub fn distribution_stark_status_trajectory_bound() -> DistributionProofStatus {
    DistributionProofStatus {
        bound: true,
        scheme: "trajectory_bound_v1",
    }
}

/// Phase C2c zk — per-MEASURE Z marginals proved in Plonky3 `DistributionAir`.
pub fn distribution_stark_status_trajectory_air_zk() -> DistributionProofStatus {
    DistributionProofStatus {
        bound: true,
        scheme: "trajectory_air_zk_shot_v1",
    }
}

/// Phase C2c zk composed — unitary + trajectory children in v3 compose + AggregationAir tail.
pub fn distribution_stark_status_trajectory_air_zk_composed() -> DistributionProofStatus {
    DistributionProofStatus {
        bound: true,
        scheme: "trajectory_air_zk_composed_shot_v1",
    }
}

/// Phase C2c zk linked — trajectory marginal zk + unitary v2 `unitary_link_digest` bridge.
pub fn distribution_stark_status_trajectory_air_zk_linked() -> DistributionProofStatus {
    DistributionProofStatus {
        bound: true,
        scheme: "trajectory_air_zk_linked_shot_v1",
    }
}

/// One witness per statevector a MEASURE drew from: the statevector as
/// reached, whose marginals the shot drew (zk-STARK.md §7.1), with the
/// marginals of its 1e-4 grid as the reference the marginal AIR proves.
/// Statevectors that differ off the grid share a digest, so the key also
/// holds the drawn marginals.
///
/// Also returns each event's digest, in shot and measure order. A digest reads
/// all 2^qubits amplitudes and is most of the time a wide shot takes, so it is
/// computed once, and a client that has gone stops the next one.
fn collect_marginal_witnesses(
    trace: &TrajectoryTrace,
    qubit_count: u32,
) -> Result<(Vec<TrajectoryMarginalWitness>, Vec<String>), EngineError> {
    type WitnessKey = (String, u32, u64, u64);
    let mut by_key: BTreeMap<WitnessKey, TrajectoryMarginalWitness> = BTreeMap::new();
    let mut digests = Vec::new();

    for shot in &trace.traces {
        for m in &shot.measures {
            crate::cancel::check()?;
            // The digest quantizes to the 1e-4 grid itself.
            let digest = calculate_terminal_statevector_digest(&m.pre_measure_statevector);
            digests.push(digest.clone());
            let key = (
                digest.clone(),
                m.qubit as u32,
                m.p0.to_bits(),
                m.p1.to_bits(),
            );
            by_key.entry(key).or_insert_with(|| {
                let canonical = canonicalize_terminal_statevector(&m.pre_measure_statevector);
                let (reference_p0, reference_p1) =
                    z_marginal_from_statevector(&canonical, m.qubit, qubit_count as usize)
                        .unwrap_or((m.p0, m.p1));
                TrajectoryMarginalWitness {
                    qubit: m.qubit as u32,
                    reference_p0,
                    reference_p1,
                    pre_measure_statevector: m.pre_measure_statevector.to_vec(),
                    pre_measure_statevector_digest: digest,
                }
            });
        }
    }

    Ok((by_key.into_values().collect(), digests))
}

/// Builds a trajectory segment from a sampled mid-circuit trace. `Err` only
/// when the computation is cancelled.
pub fn build_trajectory_segment(
    trace: &TrajectoryTrace,
    qubit_count: u32,
    sample_seed: u64,
    shots: u64,
    measurement_spec_hash: String,
) -> Result<TrajectorySegment, EngineError> {
    let (marginal_witnesses, digests) = collect_marginal_witnesses(trace, qubit_count)?;
    // The first MEASURE of shot 0 links the trajectory to the unitary trace.
    let unitary_link_digest = trace
        .traces
        .first()
        .filter(|shot| shot.shot_index == 0 && !shot.measures.is_empty())
        .and_then(|_| digests.first().cloned())
        .unwrap_or_default();
    let mut digests = digests.into_iter();
    let traces: Vec<TrajectoryShotTrace> = trace
        .traces
        .iter()
        .map(|shot| TrajectoryShotTrace {
            shot_index: shot.shot_index,
            shot_seed: shot.shot_seed,
            final_outcome: shot.final_outcome.clone(),
            classical_bits: shot.classical_bits.clone(),
            measures: shot
                .measures
                .iter()
                .zip(digests.by_ref())
                .map(|(m, digest)| TrajectoryMeasureEvent {
                    gate_index: m.gate_index as u32,
                    qubit: m.qubit as u32,
                    cbit: m.cbit as u32,
                    p0: m.p0,
                    p1: m.p1,
                    outcome: m.outcome,
                    pre_measure_statevector_digest: digest,
                })
                .collect(),
        })
        .collect();
    let trajectory_digest = calculate_trajectory_digest(&traces);
    Ok(TrajectorySegment {
        sample_seed,
        shots,
        measurement_spec_hash,
        trajectory_digest,
        qubit_count,
        unitary_link_digest,
        traces,
        marginal_witnesses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Gate, IfParams, MeasureParams};
    use crate::mid_circuit::sample_mid_circuit_measurements_with_trace;
    use wqc_stark_engine::{
        append_trajectory_stark_tail, append_trajectory_tail, decode_and_verify_trajectory_tail,
        format_trajectory_json, generate_trajectory_stark_bundle, segment_supports_trajectory_zk,
        TRAJ_V2_MARKER,
    };

    #[test]
    fn a_cancelled_segment_stops() {
        let gates = vec![
            Gate::H(0),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
        ];
        let (_, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, 1, 1, 4, 7, None).expect("trace");
        let (guard, flag) = crate::cancel::OnDrop::new();
        drop(guard);
        let err = crate::cancel::run(flag, || {
            build_trajectory_segment(&trace, 1, 7, 4, "spec".into())
        })
        .expect_err("cancelled");
        assert!(err.to_string().contains(crate::cancel::CANCELLED), "{err}");
    }

    #[test]
    fn off_grid_rotation_marginals_match_canonical_witness() {
        use wqc_stark_engine::air::shot_sampling::evaluate_trajectory_shot_sampling_constraints;
        use wqc_stark_engine::air::trajectory::evaluate_trajectory_marginal_constraints;

        let gates = vec![
            Gate::RX(0, 0.3),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::IF(IfParams {
                cbit: 0,
                value: 1,
                gate: Box::new(Gate::X(1)),
            }),
            Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }),
        ];
        let (_, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, 2, 2, 4, 11, None).expect("trace");
        let raw = &trace.traces[0].measures[0];
        let raw_p0: f64 = raw
            .pre_measure_statevector
            .iter()
            .enumerate()
            .filter(|(basis, _)| basis & 1 == 0)
            .map(|(_, (re, im))| re * re + im * im)
            .sum();
        // The shot draws from the state reached, not from its 1e-4 grid.
        assert_eq!(raw.p0, raw_p0);
        let canonical = canonicalize_terminal_statevector(&raw.pre_measure_statevector);
        let (grid_p0, _) = z_marginal_from_statevector(&canonical, 0, 2).expect("marginal");
        assert!(
            (grid_p0 - raw_p0).abs() > 1e-5,
            "fixture must sit off the canonical grid (raw {raw_p0}, grid {grid_p0})"
        );

        let segment = build_trajectory_segment(&trace, 2, 11, 4, "spec".into()).expect("segment");
        assert!(evaluate_trajectory_marginal_constraints(&segment));
        assert!(evaluate_trajectory_shot_sampling_constraints(&segment));

        let proof = append_trajectory_tail(Vec::new(), &segment);
        let (_, tail) = wqc_stark_engine::split_trajectory_tail(&proof).expect("split");
        let (payload, marker) = tail.expect("tail");
        decode_and_verify_trajectory_tail(payload, marker).expect("verify");
    }

    /// F-058: at 12 qubits the 1e-4 grid moves p0 by 0.003. A MEASURE draws
    /// from cos²(θ/2), and the proof, zk tail included, still verifies.
    #[test]
    fn wide_measure_draws_the_exact_marginal_and_verifies() {
        use wqc_stark_engine::air::shot_sampling::evaluate_trajectory_shot_sampling_constraints;
        use wqc_stark_engine::air::trajectory::evaluate_trajectory_marginal_constraints;

        let n = 12;
        let theta = 1.68f64;
        let mut gates = vec![Gate::RY(0, theta)];
        gates.extend((1..n).map(Gate::H));
        gates.push(Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }));
        gates.push(Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }));
        let (_, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, n, 2, 3, 5, None).expect("trace");
        let exact_p0 = (theta / 2.0).cos().powi(2);
        let first = &trace.traces[0].measures[0];
        assert!(
            (first.p0 - exact_p0).abs() < 1e-12,
            "p0 {} exact {exact_p0}",
            first.p0
        );
        let canonical = canonicalize_terminal_statevector(&first.pre_measure_statevector);
        let (grid_p0, grid_p1) = z_marginal_from_statevector(&canonical, 0, n).expect("marginal");
        assert!((grid_p0 / (grid_p0 + grid_p1) - exact_p0).abs() > 1e-3);

        let segment =
            build_trajectory_segment(&trace, n as u32, 5, 3, "spec".into()).expect("segment");
        assert!(evaluate_trajectory_marginal_constraints(&segment));
        assert!(evaluate_trajectory_shot_sampling_constraints(&segment));
        assert!(segment_supports_trajectory_zk(&segment));
        let bundle = generate_trajectory_stark_bundle("sub-wide", &segment, "").expect("zk prove");
        let mut proof = append_trajectory_tail(Vec::new(), &segment);
        proof = append_trajectory_stark_tail(proof, &bundle);
        let (_, tail) = wqc_stark_engine::split_trajectory_tail(&proof).expect("split");
        let (payload, marker) = tail.expect("tail");
        decode_and_verify_trajectory_tail(payload, marker).expect("verify");
    }

    /// F-058 at the width the finding names: at 20 qubits and θ = 1.145 the
    /// 1e-4 grid moves p0 by more than 0.03; the draw is from cos²(θ/2).
    #[test]
    fn twenty_qubit_measure_draws_the_exact_marginal() {
        let n = 20;
        let theta = 1.145f64;
        let mut gates = vec![Gate::RY(0, theta)];
        gates.extend((1..n).map(Gate::H));
        gates.push(Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }));
        gates.push(Gate::X(1));
        gates.push(Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }));
        let (_, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, n, 2, 1, 9, None).expect("trace");
        let first = &trace.traces[0].measures[0];
        let exact_p0 = (theta / 2.0).cos().powi(2);
        assert!(
            (first.p0 - exact_p0).abs() < 1e-10,
            "p0 {} exact {exact_p0}",
            first.p0
        );
        let canonical = canonicalize_terminal_statevector(&first.pre_measure_statevector);
        let (grid_p0, grid_p1) = z_marginal_from_statevector(&canonical, 0, n).expect("marginal");
        assert!((grid_p0 / (grid_p0 + grid_p1) - exact_p0).abs() > 0.03);
    }

    /// Two shots reach states with one digest but marginals 3e-4 apart. Each
    /// needs its own witness: keyed by digest and qubit alone, the second
    /// shot's honest marginal would match no witness.
    #[test]
    fn states_sharing_a_digest_keep_one_witness_each() {
        use crate::mid_circuit::{TrajectoryMeasureEvent as Event, TrajectoryShotTrace as Shot};
        use wqc_stark_engine::air::trajectory::evaluate_trajectory_marginal_constraints;

        let shot = |index: u64, a: f64| {
            let b = ((1.0 - 128.0 * a * a) / 128.0).sqrt();
            let sv: Vec<(f64, f64)> = (0..256)
                .map(|basis| if basis & 1 == 0 { (a, 0.0) } else { (b, 0.0) })
                .collect();
            let (p0, p1) = z_marginal_from_statevector(&sv, 0, 8).expect("marginal");
            Shot {
                shot_index: index,
                shot_seed: 100 + index,
                final_outcome: "0".into(),
                classical_bits: vec![0],
                measures: vec![Event {
                    gate_index: 0,
                    qubit: 0,
                    cbit: 0,
                    p0,
                    p1,
                    outcome: 0,
                    pre_measure_statevector: std::sync::Arc::new(sv),
                }],
            }
        };
        let trace = TrajectoryTrace {
            shots: 2,
            traces: vec![shot(0, 0.062520), shot(1, 0.062540)],
        };
        let (m0, m1) = (&trace.traces[0].measures[0], &trace.traces[1].measures[0]);
        assert_eq!(
            calculate_terminal_statevector_digest(&m0.pre_measure_statevector),
            calculate_terminal_statevector_digest(&m1.pre_measure_statevector)
        );
        assert!((m0.p0 - m1.p0).abs() > 1e-4);

        let segment = build_trajectory_segment(&trace, 8, 100, 2, "spec".into()).expect("segment");
        assert_eq!(segment.marginal_witnesses.len(), 2);
        assert!(evaluate_trajectory_marginal_constraints(&segment));
    }

    /// A RESET before a random measurement keeps the trajectory proof valid:
    /// the verifier replays the shot's RNG once per MEASURE, so RESET must
    /// not draw from that stream.
    #[test]
    fn reset_before_a_random_measurement_keeps_the_binding() {
        use wqc_stark_engine::air::shot_sampling::evaluate_trajectory_shot_sampling_constraints;
        use wqc_stark_engine::air::trajectory::evaluate_trajectory_marginal_constraints;

        let m = |qubit, cbit| Gate::MEASURE(MeasureParams { qubit, cbit });
        let circuits: [(&str, usize, Vec<Gate>); 3] = [
            (
                "X RESET H M",
                1,
                vec![Gate::X(0), Gate::RESET(0), Gate::H(0), m(0, 0)],
            ),
            (
                "H(1) RESET(0) M(1)",
                2,
                vec![Gate::H(1), Gate::H(0), Gate::RESET(0), m(1, 0)],
            ),
            (
                "H M RESET H M",
                1,
                vec![Gate::H(0), m(0, 0), Gate::RESET(0), Gate::H(0), m(0, 1)],
            ),
        ];
        for (label, n, gates) in circuits {
            let cbits = gates
                .iter()
                .filter(|g| matches!(g, Gate::MEASURE(_)))
                .count();
            let (sample, trace) =
                sample_mid_circuit_measurements_with_trace(&gates, n, cbits, 64, 11, None)
                    .expect("trace");
            assert!(sample.counts.len() > 1, "{label}: outcomes must be random");
            let segment =
                build_trajectory_segment(&trace, n as u32, 11, 64, "spec".into()).expect("segment");
            assert!(
                evaluate_trajectory_marginal_constraints(&segment),
                "{label}"
            );
            assert!(
                evaluate_trajectory_shot_sampling_constraints(&segment),
                "{label}"
            );
            let proof = append_trajectory_tail(Vec::new(), &segment);
            let (_, tail) = wqc_stark_engine::split_trajectory_tail(&proof).expect("split");
            let (payload, marker) = tail.expect("tail");
            decode_and_verify_trajectory_tail(payload, marker)
                .unwrap_or_else(|| panic!("{label}: tail does not verify"));
        }
    }

    #[test]
    fn trajectory_digest_matches_stark_engine_json() {
        let gates = vec![
            Gate::H(0),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::IF(IfParams {
                cbit: 0,
                value: 1,
                gate: Box::new(Gate::X(1)),
            }),
            Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }),
        ];
        let (_, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, 2, 2, 2, 7, None).expect("trace");
        let segment = build_trajectory_segment(&trace, 2, 7, 2, "spec".into()).expect("segment");
        let stark_traces: Vec<TrajectoryShotTrace> = segment.traces.clone();
        assert_eq!(
            segment.trajectory_digest,
            calculate_trajectory_digest(&stark_traces)
        );
        assert!(format_trajectory_json(&stark_traces).contains(r#""trajectory""#));
        assert_eq!(segment.traces.len(), 2);
        assert!(segment_supports_trajectory_zk(&segment));
        // The link digest is the state before shot 0's first MEASURE, and
        // each event carries the digest of its own pre-measure state.
        assert_eq!(
            segment.unitary_link_digest,
            calculate_terminal_statevector_digest(
                &trace.traces[0].measures[0].pre_measure_statevector
            )
        );
        for (shot, segment_shot) in trace.traces.iter().zip(&segment.traces) {
            for (m, event) in shot.measures.iter().zip(&segment_shot.measures) {
                assert_eq!(
                    event.pre_measure_statevector_digest,
                    calculate_terminal_statevector_digest(&m.pre_measure_statevector)
                );
            }
        }
        assert!(!segment.marginal_witnesses.is_empty());
    }

    #[test]
    fn if_demo_512_shots_marginal_constraints_and_zk_roundtrip() {
        let gates = vec![
            Gate::H(0),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::IF(IfParams {
                cbit: 0,
                value: 1,
                gate: Box::new(Gate::X(1)),
            }),
            Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }),
        ];
        let (_, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, 2, 2, 512, 42, None).expect("trace");
        let segment = build_trajectory_segment(&trace, 2, 42, 512, "spec".into()).expect("segment");
        assert!(segment_supports_trajectory_zk(&segment));

        let payload = {
            let proof = append_trajectory_tail(Vec::new(), &segment);
            let (_, tail) = wqc_stark_engine::split_trajectory_tail(&proof).expect("split");
            let (payload, _) = tail.expect("tail");
            payload.to_vec()
        };
        let decoded =
            decode_and_verify_trajectory_tail(&payload, TRAJ_V2_MARKER).expect("decode segment");
        assert_eq!(decoded.trajectory_digest, segment.trajectory_digest);

        let bundle = generate_trajectory_stark_bundle("sub-traj", &segment, "").expect("zk prove");
        let mut proof = append_trajectory_tail(Vec::new(), &segment);
        proof = append_trajectory_stark_tail(proof, &bundle);
        let (_, tail) = wqc_stark_engine::split_trajectory_tail(&proof).expect("split");
        let (payload, marker) = tail.expect("tail");
        decode_and_verify_trajectory_tail(payload, marker).expect("verify after tail wrap");
    }
}
