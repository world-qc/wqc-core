//! Contraction proof jobs (wqc-docs `spec/zk-STARK.md` §6.8, Appendix B.8): a dispatch with
//! `cproof` proves its slice's exact contraction `X` modulo the job's primes, on the proof
//! tree in `contraction_tree`, instead of contracting the slice.
//!
//! The job is one slice and the primes `j_first .. j_first + j_count` of `m`; the response
//! carries the B.8 bytes in `proof.stark_proof_b64` and no amplitude. The orchestrator
//! checks `m` and the bounds when it verifies, so a job it would refuse is still proved here.

use std::time::Instant;

use axum::http::StatusCode;
use base64::{engine::general_purpose, Engine as _};
use colored::Colorize;
use serde::Deserialize;

use crate::api::{ComputeResponse, ComputeTask, WorkReport};
use crate::engine::{calculate_complex_result_hash, ComplexResult};
use crate::memory_budget::{host_total_memory_bytes, max_wqc_memory_bytes_from_total};
use crate::proof::{Proof, PublicInputs};
use crate::sample::OutputMode;

type Failure = (StatusCode, String);

/// The `cproof` field of a dispatch: which primes of which slice's proof the job is.
#[derive(Debug, Clone, Deserialize)]
pub struct CproofJob {
    /// The parent task's ID, bound by the transcript and the B.8 header with the sub-task's.
    pub task_id: String,
    pub m: u16,
    pub j_first: u16,
    pub j_count: u16,
}

fn bad_request(msg: impl Into<String>) -> Failure {
    (StatusCode::BAD_REQUEST, msg.into())
}

/// Proves the job `job` of `task`'s slice.
pub fn compute(task: ComputeTask, job: &CproofJob) -> Result<ComputeResponse, Failure> {
    let Some(tree) = task.contraction_tree.as_ref() else {
        return Err(bad_request("a contraction proof job needs its proof tree"));
    };
    if task.output_mode != OutputMode::StatevectorScalar
        || task.mps_time_split.is_some_and(|s| s > 0)
        || task.sv_leaf_rows.is_some_and(|r| r > 0)
        || task.sv_segment.is_some()
    {
        return Err(bad_request(
            "a contraction proof job is a statevector_scalar network tree only",
        ));
    }
    // The checks of any /compute task: the proof's network has no leaf for a MEASURE, RESET or IF,
    // so it must not see one.
    let measures = crate::mid_circuit::collect_measures(&task.circuit);
    crate::api::validate_task(&task, &measures).map_err(bad_request)?;
    crate::api::validate_contraction_tree_task(&task).map_err(bad_request)?;
    let values = crate::tn::tree::slice_values(tree, &task.slice_assignments)
        .map_err(|e| bad_request(e.to_string()))?;
    let circuit = serde_json::to_string(&task.circuit).map_err(|e| bad_request(e.to_string()))?;
    let tree_json = serde_json::to_string(tree).map_err(|e| bad_request(e.to_string()))?;
    let setup = wqc_cproof::Setup::new(task.qubit_count, &circuit, &tree_json)
        .map_err(|e| bad_request(e.to_string()))?;

    let shape = setup.shape();
    let total = host_total_memory_bytes();
    if total > 0 {
        let budget = max_wqc_memory_bytes_from_total(total);
        if shape.peak_bytes > budget as f64 {
            return Err((
                StatusCode::INSUFFICIENT_STORAGE,
                format!(
                    "a contraction proof chain needs {:.0} bytes, over the budget of {budget}",
                    shape.peak_bytes
                ),
            ));
        }
    }

    println!(
        "{} Proving contraction job {} (slice {}): primes {}..+{} of {}",
        "⚙".bright_cyan(),
        task.task_id.bright_yellow(),
        task.slice_id.dimmed(),
        job.j_first,
        job.j_count,
        job.m,
    );
    let id = wqc_cproof::JobId {
        sub_task_id: task.task_id.as_bytes(),
        task_id: job.task_id.as_bytes(),
        slice_id: task.slice_id.as_bytes(),
        m: job.m,
        j_first: job.j_first,
        j_count: job.j_count,
    };
    let start = Instant::now();
    let bytes = setup
        .prove_job_until(&values, &id, &|| crate::cancel::check().is_err())
        .map_err(|e| match e {
            wqc_cproof::Error::Stopped => (
                StatusCode::INTERNAL_SERVER_ERROR,
                crate::cancel::CANCELLED.to_string(),
            ),
            e => bad_request(e.to_string()),
        })?;
    let prove_wall_ms = start.elapsed().as_millis() as u64;
    println!(
        "{} Contraction job {} proved in {} ms ({} bytes)",
        "✔".green(),
        task.task_id.bright_yellow(),
        prove_wall_ms,
        bytes.len(),
    );

    let complex_result = ComplexResult {
        real: 0.0,
        imag: 0.0,
    };
    let stark_proof_b64 = general_purpose::STANDARD.encode(&bytes);
    Ok(ComputeResponse {
        result_type: "statevector_scalar".to_string(),
        status: "success".to_string(),
        proof: Proof {
            public_inputs: PublicInputs {
                circuit_id: task.circuit_id.clone(),
                sub_task_id: task.task_id.clone(),
                node_id: task.node_id.clone(),
                slice_id: task.slice_id.clone(),
                output_result_hash: calculate_complex_result_hash(&complex_result),
                measurement_spec_hash: String::new(),
                security_level: task.security_level.clone(),
                sv_digest: Vec::new(),
            },
            stark_proof_b64,
            sv_state_b64: String::new(),
        },
        complex_result,
        sample_result: None,
        expectation_result: None,
        work_report: WorkReport {
            trace_rows: 0,
            gate_count: task.circuit.len() as u32,
            compute_wall_ms: 0,
            prove_wall_ms,
            proof_bytes: bytes.len() as u64,
            tn_backend: "cpu".to_string(),
            vram_peak_bytes: 0,
            proof_scope: String::new(),
        },
        distribution_proof: None,
        task_id: task.task_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: usize = 17;

    /// A left-deep tree over 17 wires: the tensor above 16 legs puts joins above the cut.
    fn task(sliced: &[u32], assignments: serde_json::Value) -> (ComputeTask, String) {
        let mut gates: Vec<serde_json::Value> = (0..Q)
            .map(|w| serde_json::json!({"type": "H", "params": w}))
            .collect();
        gates.push(serde_json::json!({"type": "CNOT", "params": [0, 16]}));
        gates.push(serde_json::json!({"type": "RZ", "params": [16, 0.4]}));
        gates.push(serde_json::json!({"type": "T", "params": 5}));
        let mut ops: Vec<serde_json::Value> =
            (0..Q).map(|w| serde_json::json!({"ket0": w})).collect();
        ops.extend((0..gates.len()).map(|g| serde_json::json!({"gate": g})));
        ops.extend((0..Q).map(|w| serde_json::json!({"bra0": w})));
        let mut nodes =
            vec![serde_json::json!({"op": "contract", "left": ops[0], "right": ops[1]})];
        for (i, op) in ops[2..].iter().enumerate() {
            nodes.push(serde_json::json!({"op": "contract", "left": {"node": i}, "right": op}));
        }
        let tree = serde_json::json!({"kind": "network", "nodes": nodes, "sliced": sliced});
        let circuit = serde_json::to_string(&gates).unwrap();
        let mut task: ComputeTask = serde_json::from_value(serde_json::json!({
            "task_id": "job-1",
            "circuit_id": "circuit-fixture",
            "node_id": "node-fixture",
            "qubit_count": Q,
            "original_qubit_count": Q,
            "slice_id": "1",
            "slice_assignments": assignments,
            "circuit": gates,
            "output_mode": "statevector_scalar",
            "contraction_tree": tree,
            "security_level": "low",
        }))
        .expect("task");
        // A dispatched tree carries its measured peak, which /compute checks.
        let peak = crate::tn::network_measured_peak(
            Q,
            &task.circuit,
            task.contraction_tree.as_ref().unwrap(),
        )
        .expect("peak");
        task.contraction_tree.as_mut().unwrap().peak_bytes = Some(peak);
        (task, circuit)
    }

    fn prove_and_verify(sliced: &[u32], assignments: serde_json::Value, values: &[u8]) {
        let (t, circuit) = task(sliced, assignments);
        let tree_json = serde_json::to_string(t.contraction_tree.as_ref().unwrap()).unwrap();
        let setup = wqc_cproof::Setup::new(Q, &circuit, &tree_json).unwrap();
        let m = setup.shape().m.unwrap() as u16;
        let job = CproofJob {
            task_id: "parent-1".into(),
            m,
            j_first: 2,
            j_count: 2,
        };
        let response = compute(t, &job).expect("proved");
        assert_eq!(response.result_type, "statevector_scalar");
        assert_eq!(response.proof.public_inputs.sub_task_id, "job-1");
        let bytes = general_purpose::STANDARD
            .decode(&response.proof.stark_proof_b64)
            .unwrap();
        assert_eq!(response.work_report.proof_bytes, bytes.len() as u64);
        let id = wqc_cproof::JobId {
            sub_task_id: b"job-1",
            task_id: b"parent-1",
            slice_id: b"1",
            m,
            j_first: 2,
            j_count: 2,
        };
        let verified = setup.verify_job(values, &id, &bytes).expect("verifies");
        assert_eq!(verified.residues.len(), 2);
    }

    #[test]
    fn a_job_proves_what_the_verifier_accepts() {
        prove_and_verify(&[], serde_json::json!([]), &[]);
    }

    #[test]
    fn a_sliced_job_proves_its_slice() {
        // Edge 17: H(0)'s output, into the CNOT.
        prove_and_verify(
            &[17],
            serde_json::json!([{"edge_id": "n_17", "value": 1}]),
            &[1],
        );
    }

    #[test]
    fn a_job_refuses_another_mode_and_a_missing_tree() {
        let job = CproofJob {
            task_id: "parent-1".into(),
            m: 10,
            j_first: 0,
            j_count: 1,
        };
        let (mut t, _) = task(&[], serde_json::json!([]));
        t.contraction_tree = None;
        assert_eq!(compute(t, &job).unwrap_err().0, StatusCode::BAD_REQUEST);
        let (mut t, _) = task(&[], serde_json::json!([]));
        t.output_mode = OutputMode::SampleCounts;
        assert_eq!(compute(t, &job).unwrap_err().0, StatusCode::BAD_REQUEST);
    }

    /// A job goes through the checks of any `/compute` task first: a MEASURE, which has no leaf
    /// in the proof's network, is refused in `statevector_scalar` as it is for the quorum.
    #[test]
    fn a_job_refuses_what_compute_refuses() {
        let job = CproofJob {
            task_id: "parent-1".into(),
            m: 10,
            j_first: 0,
            j_count: 1,
        };
        let (mut t, _) = task(&[], serde_json::json!([]));
        t.circuit.push(
            serde_json::from_value(
                serde_json::json!({"type": "MEASURE", "params": {"qubit": 0, "cbit": 0}}),
            )
            .unwrap(),
        );
        let (status, msg) = compute(t, &job).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(msg.contains("MEASURE"), "{msg}");
    }
}
