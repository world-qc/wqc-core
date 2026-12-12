//! zk-STARK proof generation and verification (`wqc-stark-engine` Mersenne31 AIR commitment).

use base64::{engine::general_purpose, Engine as _};
use serde::{Deserialize, Serialize};
use wqc_stark_engine::{
    append_born_stark_tail, append_distribution_tail, append_overlap_tail,
    append_trajectory_stark_tail, append_trajectory_tail, compose_unitary_born_leaf,
    compose_unitary_trajectory_leaf, generate_born_stark_proof, generate_plonky3_stark_proof,
    generate_trajectory_stark_bundle, segment_supports_born_zk, segment_supports_trajectory_zk,
    verify_stark_proof_core, BornStarkContext, DistributionSegment, OverlapSegment,
    StarkContext as EngineContext, TrajectorySegment,
};

/// Vision: the proof is the anchor of trust in a decentralized computer.
/// STARK-based PoUW proof token returned to wqc-node / the orchestrator.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Proof {
    pub public_inputs: PublicInputs,
    pub stark_proof_b64: String,
    /// A v2 unitary leaf's final state (`wqc_sv_stark::outputs` bytes), base64: what the
    /// orchestrator checks against `sv_digest` and computes a `statevector_scalar` or
    /// `expectation` result from. Empty otherwise.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sv_state_b64: String,
}

/// Immutable public inputs to which the proof transcript is cryptographically bound.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct PublicInputs {
    pub circuit_id: String,
    pub sub_task_id: String,
    pub node_id: String,
    /// Binary slice path; must match the orchestrator sub-task metadata.
    pub slice_id: String,
    /// SHA3-256 of the JSON-encoded `ComplexResult` (orchestrator consensus key).
    pub output_result_hash: String,
    /// SHA3-256 hex of canonical measurement spec JSON (C2c STARK PI); empty when unbound.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub measurement_spec_hash: String,
    /// Orchestrator security tier for FRI query selection; empty → default (40).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub security_level: String,
    /// A v2 leaf's terminal-state digest (4 Goldilocks words); empty for a v1 proof.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sv_digest: Vec<u64>,
}

/// Returns `hash` when it is a 64-char ASCII hex digest; otherwise empty (legacy test fixtures).
fn stark_pi_measurement_spec_hash(hash: &str) -> &str {
    if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        hash
    } else {
        ""
    }
}

pub struct StarkProver;

impl StarkProver {
    /// PROVER ROLE: pipes the flattened `f64` execution trace into the AIR commitment prover.
    ///
    /// Binds `circuit_id`, `slice_id`, `task_id`, `node_id`, and the contracted scalar hash
    /// into the outward-facing `PublicInputs` envelope.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_proof(
        &self,
        circuit_id: &str,
        task_id: &str,
        node_id: &str,
        slice_id: &str,
        output_hash: &str,
        execution_trace: &[f64],
        distribution: Option<&DistributionSegment>,
        trajectory: Option<&TrajectorySegment>,
        overlap: Option<&OverlapSegment>,
        security_level: &str,
    ) -> Result<Proof, String> {
        if execution_trace.is_empty() {
            return Err(
                "Cannot generate STARK proof: execution trace stream is empty.".to_string(),
            );
        }

        let sv_digest = distribution
            .and_then(|seg| seg.born_binding.as_ref())
            .map(|b| b.terminal_statevector_digest.as_str())
            .unwrap_or("");
        let traj_link = trajectory
            .map(|seg| seg.unitary_link_digest.as_str())
            .filter(|digest| !digest.is_empty())
            .unwrap_or("");
        let measurement_spec_hash = stark_pi_measurement_spec_hash(
            distribution
                .map(|seg| seg.measurement_spec_hash.as_str())
                .or_else(|| trajectory.map(|seg| seg.measurement_spec_hash.as_str()))
                .unwrap_or(""),
        );

        let context = EngineContext {
            circuit_id,
            sub_task_id: task_id,
            node_id,
            slice_id,
            output_hash,
            terminal_statevector_digest: if !traj_link.is_empty() {
                traj_link
            } else {
                sv_digest
            },
            measurement_spec_hash,
            security_level,
        };

        let mut proof_bytes = generate_plonky3_stark_proof(&context, execution_trace)?;
        if proof_bytes.is_empty() {
            return Err(
                "STARK prover runtime error: generated empty proof transcript.".to_string(),
            );
        }

        if let Some(segment) = distribution {
            if segment_supports_born_zk(segment) && !sv_digest.is_empty() {
                let born_ctx = BornStarkContext {
                    sub_task_id: task_id,
                    probability_digest: &segment.probability_digest,
                    terminal_statevector_digest: sv_digest,
                    security_level,
                };
                let born_inner = generate_born_stark_proof(&born_ctx, segment)?;
                proof_bytes =
                    compose_unitary_born_leaf(&context, &proof_bytes, segment, &born_inner)?;
            } else {
                proof_bytes = append_distribution_tail(proof_bytes, segment);
                if segment_supports_born_zk(segment) {
                    let born_ctx = BornStarkContext {
                        sub_task_id: task_id,
                        probability_digest: &segment.probability_digest,
                        terminal_statevector_digest: sv_digest,
                        security_level,
                    };
                    let born_proof = generate_born_stark_proof(&born_ctx, segment)?;
                    proof_bytes = append_born_stark_tail(proof_bytes, &born_proof);
                }
            }
        }

        if let Some(segment) = trajectory {
            if segment_supports_trajectory_zk(segment) && !traj_link.is_empty() {
                let bundle = generate_trajectory_stark_bundle(task_id, segment, security_level)?;
                proof_bytes =
                    compose_unitary_trajectory_leaf(&context, &proof_bytes, segment, &bundle)?;
            } else {
                proof_bytes = append_trajectory_tail(proof_bytes, segment);
                if segment_supports_trajectory_zk(segment) {
                    let bundle =
                        generate_trajectory_stark_bundle(task_id, segment, security_level)?;
                    proof_bytes = append_trajectory_stark_tail(proof_bytes, &bundle);
                }
            }
        }

        if let Some(segment) = overlap {
            if segment.amplitude_digest != output_hash {
                return Err(
                    "overlap amplitude_digest does not match output_result_hash".to_string()
                );
            }
            if !wqc_stark_engine::verify_overlap_segment(segment) {
                return Err("overlap segment failed AIR verification before prove".to_string());
            }
            proof_bytes = append_overlap_tail(proof_bytes, segment);
        }

        let stark_proof_b64 = general_purpose::STANDARD.encode(&proof_bytes);

        Ok(Proof {
            public_inputs: PublicInputs {
                circuit_id: circuit_id.to_string(),
                sub_task_id: task_id.to_string(),
                node_id: node_id.to_string(),
                slice_id: slice_id.to_string(),
                output_result_hash: output_hash.to_string(),
                measurement_spec_hash: measurement_spec_hash.to_string(),
                security_level: security_level.to_string(),
                sv_digest: Vec::new(),
            },
            stark_proof_b64,
            sv_state_b64: String::new(),
        })
    }

    /// VALIDATOR ROLE: stateless verification via embedded trace + AIR re-evaluation.
    pub fn verify_proof(&self, proof: &Proof) -> bool {
        let fields = [
            &proof.public_inputs.circuit_id,
            &proof.public_inputs.sub_task_id,
            &proof.public_inputs.node_id,
            &proof.public_inputs.slice_id,
            &proof.public_inputs.output_result_hash,
            &proof.stark_proof_b64,
        ];
        if fields.iter().any(|s| s.is_empty()) {
            return false;
        }

        match general_purpose::STANDARD.decode(proof.stark_proof_b64.clone()) {
            Ok(proof_bytes) => {
                // Reconstruct context mapping to mirror orchestrator verification pipelines.
                let context = EngineContext {
                    circuit_id: &proof.public_inputs.circuit_id,
                    sub_task_id: &proof.public_inputs.sub_task_id,
                    node_id: &proof.public_inputs.node_id,
                    slice_id: &proof.public_inputs.slice_id,
                    output_hash: &proof.public_inputs.output_result_hash,
                    terminal_statevector_digest: "",
                    measurement_spec_hash: &proof.public_inputs.measurement_spec_hash,
                    security_level: &proof.public_inputs.security_level,
                };
                verify_stark_proof_core(&context, &proof_bytes)
            }
            Err(e) => {
                println!("Decode failed: invalid Base64: {}", e);
                false
            }
        }
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::distribution_proof::build_terminal_distribution_segment;
    use crate::engine::{
        calculate_complex_result_hash, Circuit, ComplexResult, ContractionWorkspace, Gate,
        MeasureParams,
    };
    use crate::sample::{
        calculate_sample_result_hash, sample_terminal_measurements, split_unitary_and_measures,
    };
    use base64::engine::general_purpose;
    use base64::Engine;

    #[test]
    fn h_circuit_executor_trace_proves_and_verifies() {
        let mut workspace = ContractionWorkspace::try_allocate(1, 1).expect("allocate");
        let mut circuit = Circuit::new(1);
        circuit.add(Gate::H(0)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
        let output_hash = calculate_complex_result_hash(&ComplexResult {
            real: inv_sqrt2,
            imag: 0.0,
        });

        let prover = StarkProver;
        let proof = prover
            .generate_proof(
                "circuit-h",
                "task-h",
                "node-1",
                "0",
                &output_hash,
                &trace,
                None,
                None,
                None,
                "",
            )
            .expect("proof");

        assert!(prover.verify_proof(&proof));
    }

    #[test]
    fn inactive_cnot_circuit_executor_trace_proves_and_verifies() {
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::CNOT(0, 1)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        let output_hash = calculate_complex_result_hash(&ComplexResult {
            real: 1.0,
            imag: 0.0,
        });

        let prover = StarkProver;
        let proof = prover
            .generate_proof(
                "circuit-cnot0",
                "task-cnot0",
                "node-1",
                "0",
                &output_hash,
                &trace,
                None,
                None,
                None,
                "",
            )
            .expect("proof");

        assert!(prover.verify_proof(&proof));
    }

    /// Hadamards on `n` qubits, then terminal MEASUREs on the first `measured`:
    /// the bound amplitudes are snapped onto the grid, so from 13 qubits the
    /// Born mass is more than 1e-5 from 1.0. The proof must still build and
    /// verify, with all qubits measured (distribution tail) and with one (Born zk).
    #[test]
    fn wide_uniform_state_terminal_proof_verifies() {
        for (n, measured) in [(14, 14), (16, 16), (14, 1)] {
            let mut workspace = ContractionWorkspace::try_allocate(n, 2).expect("allocate");
            let mut unitary_circuit = Circuit::new(n);
            for q in 0..n {
                unitary_circuit.add(Gate::H(q)).expect("h");
            }
            let measures: Vec<MeasureParams> = (0..measured)
                .map(|q| MeasureParams { qubit: q, cbit: q })
                .collect();
            let trace = unitary_circuit
                .execute_with_trace(workspace.register_mut())
                .expect("trace");
            let (shots, seed) = (1024u64, 5u64);
            let sample = sample_terminal_measurements(
                workspace.register_mut(),
                &measures,
                measured,
                shots,
                seed,
            )
            .expect("sample");
            let distribution = build_terminal_distribution_segment(
                workspace.register_mut(),
                &measures,
                measured,
                shots,
                seed,
            )
            .expect("distribution");
            let prover = StarkProver;
            let proof = prover
                .generate_proof(
                    "circuit-wide",
                    "task-wide",
                    "node-1",
                    "0",
                    &calculate_sample_result_hash(&sample),
                    &trace,
                    Some(&distribution),
                    None,
                    None,
                    "low",
                )
                .unwrap_or_else(|e| panic!("{n} qubits, {measured} measured: proof: {e}"));
            assert!(
                prover.verify_proof(&proof),
                "{n} qubits, {measured} measured: verify"
            );
        }
    }

    #[test]
    fn bell_sample_counts_proof_embeds_distribution_tail() {
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::H(0)).expect("h");
        circuit.add(Gate::CNOT(0, 1)).expect("cnot");
        circuit
            .add(Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }))
            .expect("m0");
        circuit
            .add(Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }))
            .expect("m1");

        let (unitary, measures) = split_unitary_and_measures(&circuit.gates).expect("split");
        let mut unitary_circuit = Circuit::new(2);
        for gate in unitary {
            unitary_circuit.add(gate).expect("gate");
        }
        let trace = unitary_circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        let shots = 1024u64;
        let seed = 42u64;
        let sample =
            sample_terminal_measurements(workspace.register_mut(), &measures, 2, shots, seed)
                .expect("sample");
        let output_hash = calculate_sample_result_hash(&sample);
        let distribution = build_terminal_distribution_segment(
            workspace.register_mut(),
            &measures,
            2,
            shots,
            seed,
        )
        .expect("distribution");

        let prover = StarkProver;
        let proof = prover
            .generate_proof(
                "circuit-bell",
                "task-bell",
                "node-1",
                "0",
                &output_hash,
                &trace,
                Some(&distribution),
                None,
                None,
                "",
            )
            .expect("proof");
        assert!(prover.verify_proof(&proof));
        assert_eq!(
            proof.public_inputs.measurement_spec_hash,
            distribution.measurement_spec_hash
        );

        let proof_bytes = general_purpose::STANDARD
            .decode(proof.stark_proof_b64.as_bytes())
            .expect("b64");
        assert!(wqc_stark_engine::is_unitary_born_leaf_compose(&proof_bytes));

        let mut tampered = proof_bytes.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xFF;
        let bad = Proof {
            public_inputs: proof.public_inputs.clone(),
            stark_proof_b64: general_purpose::STANDARD.encode(tampered),
            sv_state_b64: String::new(),
        };
        assert!(!prover.verify_proof(&bad));
    }

    #[test]
    fn mid_circuit_if_compose_proves_and_verifies() {
        use crate::engine::{Gate, IfParams};
        use crate::mid_circuit::{
            extract_unitary_gates_for_proof, sample_mid_circuit_measurements_with_trace,
        };
        use crate::trajectory_proof::build_trajectory_segment;
        use wqc_stark_engine::is_unitary_trajectory_leaf_compose;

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

        let (sample, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, 2, 2, 16, 42, None)
                .expect("trajectory sample");
        let output_hash = calculate_sample_result_hash(&sample);
        let spec_hash = crate::distribution_proof::calculate_measurement_spec_hash(
            &crate::mid_circuit::collect_measures(&gates),
        );
        let trajectory = build_trajectory_segment(&trace, 2, 42, 16, spec_hash).expect("segment");

        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let unitary_gates = extract_unitary_gates_for_proof(&gates);
        let mut unitary_circuit = Circuit::new(2);
        for gate in unitary_gates {
            unitary_circuit.add(gate).expect("unitary gate");
        }
        let execution_trace = unitary_circuit
            .execute_with_trace(workspace.register_mut())
            .expect("unitary trace");

        let prover = StarkProver;
        let proof = prover
            .generate_proof(
                "circuit-if",
                "sub-if-compose",
                "node-1",
                "0",
                &output_hash,
                &execution_trace,
                None,
                Some(&trajectory),
                None,
                "",
            )
            .expect("composed proof");

        assert!(prover.verify_proof(&proof));

        let proof_bytes = general_purpose::STANDARD
            .decode(&proof.stark_proof_b64)
            .expect("b64");
        assert!(is_unitary_trajectory_leaf_compose(&proof_bytes));
    }

    /// Proves, at `level`, an `n`-qubit circuit that measures `measures`
    /// qubits one after another, each MEASURE branching the next state, and
    /// returns the proof bytes with the number of distinct states its
    /// trajectory proves.
    fn branching_trajectory_proof(
        n: usize,
        measures: usize,
        shots: u64,
        level: &str,
    ) -> (Vec<u8>, usize) {
        use crate::engine::{Gate, IfParams};
        use crate::mid_circuit::{
            extract_unitary_gates_for_proof, sample_mid_circuit_measurements_with_trace,
        };
        use crate::trajectory_proof::build_trajectory_segment;

        assert!(n > measures, "the last MEASURE needs a target qubit");
        let mut gates: Vec<Gate> = (0..measures).map(Gate::H).collect();
        for q in 0..measures {
            gates.push(Gate::MEASURE(MeasureParams { qubit: q, cbit: q }));
            gates.push(Gate::IF(IfParams {
                cbit: q,
                value: 1,
                gate: Box::new(Gate::X(measures)),
            }));
        }
        let (sample, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, n, measures, shots, 7, None)
                .expect("trajectory sample");
        let output_hash = calculate_sample_result_hash(&sample);
        let spec_hash = crate::distribution_proof::calculate_measurement_spec_hash(
            &crate::mid_circuit::collect_measures(&gates),
        );
        let trajectory =
            build_trajectory_segment(&trace, n as u32, 7, shots, spec_hash).expect("segment");
        let states = trajectory.marginal_witnesses.len();

        let mut workspace = ContractionWorkspace::try_allocate(n, 2).expect("allocate");
        let mut unitary_circuit = Circuit::new(n);
        for gate in extract_unitary_gates_for_proof(&gates) {
            unitary_circuit.add(gate).expect("unitary gate");
        }
        let execution_trace = unitary_circuit
            .execute_with_trace(workspace.register_mut())
            .expect("unitary trace");
        let prover = StarkProver;
        let proof = prover
            .generate_proof(
                "circuit-branch",
                "sub-branch",
                "node-1",
                "0",
                &output_hash,
                &execution_trace,
                None,
                Some(&trajectory),
                None,
                level,
            )
            .unwrap_or_else(|e| panic!("{states} states: proof: {e}"));
        assert!(prover.verify_proof(&proof), "{states} states: verify");
        let bytes = general_purpose::STANDARD
            .decode(&proof.stark_proof_b64)
            .expect("b64");
        (bytes, states)
    }

    /// A trajectory with more distinct states than a leaf PCS bundle has
    /// certificates for is proved without the zk tail, and its leaf PCS
    /// bundle still reads back. Under the cap it is proved in zk as before.
    #[test]
    fn many_trajectory_states_still_give_a_readable_leaf_pcs_bundle() {
        use wqc_stark_engine::air::trajectory::trajectory_marginal_zk_max_witnesses;
        use wqc_stark_engine::{
            build_encoded_leaf_pcs_bundle_from_child, decode_leaf_pcs_bundle_bytes,
            is_unitary_trajectory_leaf_compose,
        };
        for (measures, shots, zk) in [(5, 256, true), (6, 256, false)] {
            let (bytes, states) =
                branching_trajectory_proof(measures + 1, measures, shots, "normal");
            let encoded = build_encoded_leaf_pcs_bundle_from_child(&bytes)
                .unwrap_or_else(|e| panic!("{states} states: leaf PCS: {e}"));
            assert!(
                decode_leaf_pcs_bundle_bytes(&encoded).is_some(),
                "{states} states: the leaf PCS bundle does not read back"
            );
            assert_eq!(
                states <= trajectory_marginal_zk_max_witnesses(true),
                zk,
                "{states} states"
            );
            assert_eq!(
                is_unitary_trajectory_leaf_compose(&bytes),
                zk,
                "{states} states"
            );
        }
    }

    /// At `high` and `ultra` a leaf proof opens enough FRI queries that its
    /// FriFold steps exceed one nested group STARK (256). The host-only marker
    /// that carries them must still build, read back and verify.
    #[test]
    fn high_and_ultra_trajectories_give_a_verified_leaf_pcs_bundle() {
        use wqc_stark_engine::plonky3_stark::recursion::FRI_FOLD_GROUP_MAX_STEPS;
        use wqc_stark_engine::{
            build_encoded_leaf_pcs_bundle_from_child, decode_leaf_pcs_bundle_bytes,
            verify_leaf_pcs_bundle,
        };
        // Wide states (unitary leaf) and many shots (trajectory leaf).
        for (n, shots, level) in [(9, 64, "high"), (8, 64, "ultra"), (2, 256, "ultra")] {
            let (bytes, _) = branching_trajectory_proof(n, 1, shots, level);
            let case = format!("{n} qubits, {shots} shots, {level}");
            let encoded = build_encoded_leaf_pcs_bundle_from_child(&bytes)
                .unwrap_or_else(|e| panic!("{case}: leaf PCS: {e}"));
            let bundle = decode_leaf_pcs_bundle_bytes(&encoded)
                .unwrap_or_else(|| panic!("{case}: the leaf PCS bundle does not read back"));
            let max_steps = bundle
                .certs
                .iter()
                .filter_map(|c| c.fri_fold_groups.fold_ys.as_ref())
                .map(|g| g.step_count as usize)
                .max();
            assert!(
                max_steps > Some(FRI_FOLD_GROUP_MAX_STEPS),
                "{case}: {max_steps:?} FriFold steps"
            );
            verify_leaf_pcs_bundle(&bytes, &bundle)
                .unwrap_or_else(|e| panic!("{case}: leaf PCS verify: {e}"));
        }
    }

    #[test]
    fn mid_circuit_compose_rejects_tampered_transcript() {
        use crate::engine::{Gate, IfParams};
        use crate::mid_circuit::{
            extract_unitary_gates_for_proof, sample_mid_circuit_measurements_with_trace,
        };
        use crate::trajectory_proof::build_trajectory_segment;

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

        let (sample, trace) =
            sample_mid_circuit_measurements_with_trace(&gates, 2, 2, 8, 7, None).expect("sample");
        let output_hash = calculate_sample_result_hash(&sample);
        let spec_hash = crate::distribution_proof::calculate_measurement_spec_hash(
            &crate::mid_circuit::collect_measures(&gates),
        );
        let trajectory = build_trajectory_segment(&trace, 2, 7, 8, spec_hash).expect("segment");

        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut unitary_circuit = Circuit::new(2);
        for gate in extract_unitary_gates_for_proof(&gates) {
            unitary_circuit.add(gate).expect("gate");
        }
        let execution_trace = unitary_circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        let prover = StarkProver;
        let proof = prover
            .generate_proof(
                "circuit-if",
                "sub-if-tamper",
                "node-1",
                "0",
                &output_hash,
                &execution_trace,
                None,
                Some(&trajectory),
                None,
                "",
            )
            .expect("proof");

        let mut proof_bytes = general_purpose::STANDARD
            .decode(proof.stark_proof_b64.clone())
            .expect("b64");
        let last = proof_bytes.len() - 1;
        proof_bytes[last] ^= 0xFF;
        let tampered = Proof {
            stark_proof_b64: general_purpose::STANDARD.encode(proof_bytes),
            ..proof.clone()
        };
        assert!(!prover.verify_proof(&tampered));

        let mut wrong_meta = proof;
        wrong_meta.public_inputs.sub_task_id = "wrong-subtask".into();
        assert!(!prover.verify_proof(&wrong_meta));
    }
}
