//! HTTP API surface for wqc-core: compute, verify, discovery, and health.

use crate::distribution_proof::{
    build_terminal_distribution_segment, distribution_stark_status,
    distribution_stark_status_born_air, distribution_stark_status_born_air_zk,
    distribution_stark_status_born_air_zk_composed, distribution_stark_status_bound,
};
use crate::engine::{
    calculate_complex_result_hash, ComplexResult, ContractionWorkspace, SliceAssignment,
    TensorNetwork,
};
use crate::expectation::{
    calculate_expectation_result_hash, compute_expectations, validate_expectation_task,
    ExpectationResult, ObservableSpec,
};
use crate::mid_circuit::MAX_TRAJECTORY_QUBITS;
use crate::mid_circuit::{
    extract_unitary_gates_for_proof, sample_mid_circuit_measurements_with_trace,
    uses_mid_circuit_semantics, validate_phase_c_sample_circuit,
};
use crate::noise::NoiseModel;
use crate::proof::{Proof, StarkProver};
use crate::sample::{
    calculate_sample_result_hash, sample_terminal_measurements, split_unitary_and_measures,
    OutputMode, SampleResult,
};
use crate::trajectory_proof::{
    build_trajectory_segment, distribution_stark_status_trajectory_air_zk,
    distribution_stark_status_trajectory_air_zk_composed,
    distribution_stark_status_trajectory_bound,
};
use axum::{http::StatusCode, Json};
use colored::*;
use serde::{Deserialize, Serialize};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, System};
use wqc_stark_engine::plonky3_stark::recursion::PcsMemoryPolicy;
use wqc_stark_engine::trace_spec::TRACE_WIDTH;

/// Payload received from wqc-node (matches the orchestrator's pruned sub-task shape).
#[derive(Debug, Deserialize)]
pub struct ComputeTask {
    /// Unique sub-task identifier (also used as STARK `sub_task_id`).
    pub task_id: String,
    /// Hash of the pruned tensor sub-graph; bound into zk-STARK public inputs.
    pub circuit_id: String,
    /// Executing node identity (injected by wqc-node before dispatch).
    #[serde(default)]
    pub node_id: String,
    /// Effective tensor complexity `QubitCount` (max intermediate dimension for this slice).
    pub qubit_count: usize,
    /// Global circuit size before slicing; used for engine initialization context.
    pub original_qubit_count: usize,
    /// Binary path of the slice tree (e.g. `"0"`, `"01"`); bound into public inputs.
    pub slice_id: String,
    /// Fixed classical values on cut edges (`e_0`, `e_1`, … from the orchestrator).
    pub slice_assignments: Vec<SliceAssignment>,
    /// Pruned gate list for this slice (already optimized upstream).
    pub circuit: Vec<crate::engine::Gate>,
    /// MPS bond dimension χ the circuit needs, used as sent. Above 512 or the
    /// node's `WQC_MPS_MAX_BOND_DIM` the task is refused; absent or 0 is 128.
    #[serde(default)]
    pub mps_max_bond_dim: Option<usize>,
    /// Optional MPS path: `site_order[site] = logical` compact qubit (identity if absent/empty).
    #[serde(default)]
    pub mps_site_order: Option<Vec<usize>>,
    /// Gate index that splits a scalar into two MPS sweeps. Absent means one sweep.
    #[serde(default)]
    pub mps_time_split: Option<usize>,
    /// Sweep contraction tree on the parent circuit. Absent keeps `contract_slice`.
    #[serde(default)]
    pub contraction_tree: Option<crate::tn::tree::ContractionTree>,
    /// Result mode (default: contracted scalar amplitude).
    #[serde(default)]
    pub output_mode: OutputMode,
    /// Classical register width for terminal measurements.
    #[serde(default)]
    pub classical_bit_count: Option<usize>,
    /// Shot count for `sample_counts` mode.
    #[serde(default)]
    pub shots: Option<u64>,
    /// PRNG seed for deterministic histogram reproduction.
    #[serde(default)]
    pub sample_seed: Option<u64>,
    /// Named Pauli observables for `expectation` mode.
    #[serde(default)]
    pub observables: Vec<ObservableSpec>,
    /// Optional noise model for sample_counts, drawn per shot (Phase C3; not
    /// STARK-bound). A noisy circuit is sampled one shot at a time, so it is
    /// limited to the trajectory sampler's 20 qubits.
    #[serde(default)]
    pub noise_model: Option<NoiseModel>,
    /// Orchestrator security tier (`low|normal|high|ultra`); empty → FRI default (40).
    #[serde(default)]
    pub security_level: String,
    /// Prove as a v2 (sv-stark) leaf of this many gate rows. Absent proves v1.
    #[serde(default)]
    pub sv_leaf_rows: Option<u64>,
    /// With `sv_leaf_rows`: this sub-task proves the tail of a circuit too deep for one leaf
    /// (`wqc_sv_stark::segment`). `circuit` is the whole circuit; the leaf proves its last
    /// segment `index` when cut at `cuts`, from the state the gates before it reach.
    #[serde(default)]
    pub sv_segment: Option<SvSegment>,
    /// Return the result without a leaf STARK, as a slice other than slice 0 does.
    /// The orchestrator's spot check sets it: it recomputes the result only, and
    /// no proof of it is verified or settled. A v2 leaf ignores it.
    #[serde(default)]
    pub skip_proof: bool,
    /// Prove this slice's exact contraction modulo some primes instead of contracting it
    /// (wqc-docs `spec/zk-STARK.md` §6.8): `contraction_tree` is the proof tree.
    #[serde(default)]
    pub cproof: Option<crate::cproof::CproofJob>,
}

/// Where a cut circuit is cut and which segment (the last) a sub-task proves.
#[derive(Debug, Clone, Deserialize)]
pub struct SvSegment {
    pub cuts: Vec<usize>,
    pub index: usize,
}

/// Successful compute response: scalar and/or sample histogram plus STARK proof.
#[derive(Debug, Serialize)]
pub struct ComputeResponse {
    pub task_id: String,
    pub status: String,
    #[serde(rename = "result_type")]
    pub result_type: String,
    pub complex_result: ComplexResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_result: Option<SampleResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expectation_result: Option<ExpectationResult>,
    pub proof: Proof,
    pub work_report: WorkReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distribution_proof: Option<crate::distribution_proof::DistributionProofStatus>,
}

/// Auditable execution metrics returned to wqc-node for D-PoUW settlement.
#[derive(Debug, Serialize)]
pub struct WorkReport {
    pub trace_rows: u64,
    pub gate_count: u32,
    pub compute_wall_ms: u64,
    pub prove_wall_ms: u64,
    pub proof_bytes: u64,
    #[serde(default)]
    pub tn_backend: String,
    #[serde(default)]
    pub vram_peak_bytes: u64,
    /// Empty for a full unitary sweep. Time-split scalars set
    /// `mps_time_split_halves` or `mps_time_split_first_half` here as a hint
    /// (which half sweeps are in the unitary AIR). Overlap is a separate
    /// proof tail. The orchestrator overwrites from its own `MpsTimeSplit`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub proof_scope: String,
}

#[derive(Debug, Deserialize)]
pub struct VerifyProof {
    pub proof: Proof,
}

#[derive(Debug, Serialize)]
pub struct VerifyResponse {
    pub valid: bool,
    pub reason: Option<String>,
}

/// Request body for deferred leaf PCS bundle construction.
#[derive(Debug, Deserialize)]
pub struct LeafPcsRequest {
    pub proof: Proof,
}

/// Encoded leaf PCS bundle returned to wqc-node for orch follow-up delivery.
#[derive(Debug, Serialize)]
pub struct LeafPcsResponse {
    pub leaf_pcs_b64: String,
    pub bytes: u64,
}

/// The commits this core was built from, as `build.rs` found them.
pub const CORE_BUILD: &str = env!("WQC_CORE_BUILD");

/// Host resource snapshot for orchestrator / node capacity discovery.
#[derive(Debug, Serialize)]
pub struct SystemInfo {
    /// The commits this core was built from (`build.rs`), e.g.
    /// `wqc-core@653b11a2c4d1 wqc-stark-engine@8916c29e07aa`. Two cores that
    /// should compute alike, such as the orchestrator's spot-check reference and
    /// the nodes', report the same value.
    pub core_build: &'static str,
    pub system_memory_used_kb: u64,
    pub system_memory_total_kb: u64,
    /// This core's resident memory (bytes). A node adds it back to the host's free memory
    /// when it sizes a bid, since a sub-task it takes runs in this process; omitted when the
    /// process cannot be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub process_memory_bytes: Option<u64>,
    pub cpu_usage_percent: f32,
    pub tn_backend_requested: String,
    pub tn_backend_active: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tn_backend_note: Option<String>,
    pub mps_max_bond_dim: usize,
    /// Prove-time PCS RAM gate (`WQC_PCS_MEMORY_POLICY` on this core process).
    pub pcs_memory_policy: String,
    /// Adapter `max_buffer_size` when WebGPU is active (wgpu allocation ceiling ≈ VRAM proxy).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_budget_bytes: Option<u64>,
    /// Measured at startup: seconds per byte of contraction traffic. Absent
    /// when the measurement failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tn_seconds_per_byte: Option<f64>,
    /// Measured at startup: seconds per contraction flop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tn_seconds_per_flop: Option<f64>,
    /// Measured at startup: seconds a v2 leaf takes per gate row. Absent when this core does
    /// not prove v2 leaves; the memory estimate below comes with it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_seconds_per_row: Option<f64>,
    /// A v2 leaf takes about `sv_base_bytes + sv_bytes_per_row × rows` to prove.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_bytes_per_row: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_base_bytes: Option<u64>,
    /// With the rate: whether this core also proves mid-circuit circuits (RESET, IF, a gate
    /// after a MEASURE) as v2 leaves, rewritten by `wqc_sv_stark::wire::parse_leaf`
    /// (`WQC_SV_DYNAMIC=0` reports false). The node advertises capability bit 6 when true.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_dynamic: Option<bool>,
    /// With the rate: this core also proves `statevector_scalar` and `expectation` tasks as v2
    /// unitary leaves and publishes their final state (`sv_state_b64`). The node then
    /// advertises capability bit 7.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_state_outputs: Option<bool>,
    /// With the rate: this core proves the tail of a circuit too deep for one leaf
    /// (`sv_segment`). The node then advertises capability bit 8.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_segments: Option<bool>,
    /// With the rate: the most qubits a v2 leaf of this core may have, with ancillas
    /// (`wqc_sv_stark::MAX_QUBITS`). Above 16 a leaf's basis states weigh in its memory, which
    /// the node budgets with `wqc_sv_stark::leaf::effective_rows`; the node advertises
    /// capability bit 9 when this is 20 or more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sv_max_qubits: Option<u32>,
}

pub(crate) fn validate_task(
    task: &ComputeTask,
    measures: &[crate::engine::MeasureParams],
) -> Result<(), String> {
    reject_repeated_qubits(&task.circuit)?;
    match task.output_mode {
        OutputMode::StatevectorScalar => {
            if !measures.is_empty() {
                return Err(
                    "circuit contains MEASURE gates but output_mode is not sample_counts".into(),
                );
            }
            reject_reset_and_if(&task.circuit, "statevector_scalar")
        }
        OutputMode::SampleCounts => validate_sample_task(task, measures),
        OutputMode::Expectation => {
            validate_expectation_task(task.qubit_count, measures, &task.observables)?;
            reject_reset_and_if(&task.circuit, "expectation")
        }
    }
}

/// A gate's qubits must differ: `CNOT [1, 1]` names no two-qubit gate. The
/// dense, MPS and trajectory kernels read such a gate differently (one
/// panicked, another skipped it), so it is refused before any runs.
fn reject_repeated_qubits(circuit: &[crate::engine::Gate]) -> Result<(), String> {
    use crate::engine::Gate;
    fn repeats(gate: &Gate) -> bool {
        match gate {
            Gate::CNOT(a, b) | Gate::CZ(a, b) => a == b,
            Gate::CCNOT(a, b, c) => a == b || a == c || b == c,
            Gate::IF(p) => repeats(&p.gate),
            _ => false,
        }
    }
    match circuit.iter().position(repeats) {
        Some(i) => Err(format!("gate {i} names the same qubit twice")),
        None => Ok(()),
    }
}

/// statevector_scalar and expectation are values of a unitary circuit. The
/// engine computes them from the unitary gates alone, so a RESET or IF would
/// be dropped and the result would belong to another circuit (X then RESET
/// gave amplitude 0 instead of 1). After a RESET there is no single state to
/// take an amplitude of, so these are refused.
fn reject_reset_and_if(circuit: &[crate::engine::Gate], mode: &str) -> Result<(), String> {
    for (i, gate) in circuit.iter().enumerate() {
        let name = match gate {
            crate::engine::Gate::RESET(_) => "RESET",
            crate::engine::Gate::IF(_) => "IF",
            _ => continue,
        };
        return Err(format!(
            "{mode} takes a unitary circuit; gate {i} is {name}"
        ));
    }
    Ok(())
}

fn validate_sample_task(
    task: &ComputeTask,
    measures: &[crate::engine::MeasureParams],
) -> Result<(), String> {
    if measures.is_empty() {
        return Err("sample_counts requires at least one MEASURE gate".into());
    }

    let classical_bit_count = task
        .classical_bit_count
        .ok_or_else(|| "classical_bit_count is required for sample_counts".to_string())?;
    if classical_bit_count == 0 {
        return Err("classical_bit_count must be > 0".into());
    }

    validate_phase_c_sample_circuit(&task.circuit, task.qubit_count, classical_bit_count)
        .map_err(|e| e.to_string())?;

    let shots = task
        .shots
        .ok_or_else(|| "shots is required for sample_counts".to_string())?;
    if shots == 0 {
        return Err("shots must be >= 1".into());
    }

    if task.sample_seed.is_none() {
        return Err("sample_seed is required for sample_counts".into());
    }

    if let Some(noise) = &task.noise_model {
        if let Some(p) = noise.depolarizing_p {
            if !(0.0..=1.0).contains(&p) {
                return Err("depolarizing_p must be in [0, 1]".into());
            }
        }
        if let Some(p) = noise.readout_error {
            if !(0.0..=1.0).contains(&p) {
                return Err("readout_error must be in [0, 1]".into());
            }
        }
    }
    // A noisy or mid-circuit circuit is sampled one shot at a time on the
    // dense state; refuse it here (400), not in the sampler (500).
    let noisy = task.noise_model.as_ref().is_some_and(|n| n.is_active());
    if (noisy || uses_mid_circuit_semantics(&task.circuit))
        && task.qubit_count > MAX_TRAJECTORY_QUBITS
    {
        let kind = if noisy {
            "with noise"
        } else {
            "with mid-circuit semantics"
        };
        return Err(format!(
            "sample_counts {kind} requires qubit_count <= {MAX_TRAJECTORY_QUBITS} (got {})",
            task.qubit_count
        ));
    }

    Ok(())
}

fn apply_mps_site_order(task: &mut ComputeTask) -> Result<(), crate::engine::EngineError> {
    let Some(order) = task.mps_site_order.as_ref() else {
        return Ok(());
    };
    if order.is_empty() {
        return Ok(());
    }
    crate::tn::site_order::validate_site_order(order, task.qubit_count)?;
    let logical_to_site = crate::tn::site_order::logical_to_site_map(order);
    task.circuit = crate::tn::site_order::remap_gates(&task.circuit, &logical_to_site)?;
    if !task.observables.is_empty() {
        task.observables =
            crate::tn::site_order::remap_observables(&task.observables, &logical_to_site)?;
    }
    Ok(())
}

/// Hash of MEASURE coordinates on the dispatched circuit, before MPS site remap.
///
/// Site order is only an execution layout. Born and trajectory traces stay in
/// site coordinates, but `measurement_spec_hash` is the logical commitment the
/// orchestrator stored when it built the subtask.
fn committed_measurement_spec_hash(circuit: &[crate::engine::Gate]) -> String {
    let measures = crate::mid_circuit::collect_measures(circuit);
    crate::distribution_proof::calculate_measurement_spec_hash(&measures)
}

pub(crate) fn validate_contraction_tree_task(task: &ComputeTask) -> Result<(), String> {
    let Some(tree) = task.contraction_tree.as_ref() else {
        return Ok(());
    };
    crate::tn::tree::validate_sweep_dispatch(&crate::tn::tree::SweepDispatch {
        scalar: task.output_mode == OutputMode::StatevectorScalar,
        qubit_count: task.qubit_count,
        original_qubit_count: task.original_qubit_count,
        assignments: &task.slice_assignments,
        time_split: task.mps_time_split.is_some(),
        mps_site_order: task.mps_site_order.as_deref(),
        gates: &task.circuit,
        tree,
    })
    .map_err(|e| e.to_string())
}

// --- Handlers ---

/// PROVER ROLE: Pre-allocates workspace, runs tensor contraction, and generates a zk-STARK proof.
pub async fn handle_compute(
    Json(task): Json<ComputeTask>,
) -> Result<Json<ComputeResponse>, (StatusCode, String)> {
    // Off the async workers, so hyper can drop this future when the client
    // closes the connection; the guard then cancels the computation.
    let (_cancel_on_drop, flag) = crate::cancel::OnDrop::new();
    tokio::task::spawn_blocking(move || {
        let task_id = task.task_id.clone();
        let result = crate::cancel::run(flag, || compute(task));
        if let Err((_, reason)) = &result {
            if reason.contains(crate::cancel::CANCELLED) {
                println!(
                    "{} Task {} cancelled: the client has gone",
                    "✘".red(),
                    task_id.bright_yellow()
                );
            }
        }
        result
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("compute task failed: {e}"),
        )
    })?
    .map(Json)
}

fn compute(mut task: ComputeTask) -> Result<ComputeResponse, (StatusCode, String)> {
    println!(
        "{} Processing STARK-monitored task {} (slice {}) on Node {} — effective qubits {} (original {})...",
        "⚙".bright_cyan(),
        task.task_id.bright_yellow(),
        task.slice_id.dimmed(),
        task.node_id.bright_green(),
        task.qubit_count,
        task.original_qubit_count,
    );

    if let Some(job) = task.cproof.clone() {
        return crate::cproof::compute(task, &job);
    }
    if let Some(rows) = task.sv_leaf_rows.filter(|&r| r > 0) {
        return crate::sv_leaf::compute(task, rows);
    }
    if task.sv_segment.is_some() {
        // A tail is only ever a v2 leaf; run as v1 it would answer for another circuit.
        return Err((
            StatusCode::BAD_REQUEST,
            "sv_segment without sv_leaf_rows".to_string(),
        ));
    }

    let logical_spec_hash = committed_measurement_spec_hash(&task.circuit);
    // Values of a sliced tree's edges, in `sliced` order; empty otherwise.
    let mut slice_values = Vec::new();
    if let Some(tree) = task.contraction_tree.as_ref() {
        validate_contraction_tree_task(&task).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        slice_values = crate::tn::tree::slice_values(tree, &task.slice_assignments)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    } else {
        apply_mps_site_order(&mut task).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    }

    let measures = crate::mid_circuit::collect_measures(&task.circuit);
    validate_task(&task, &measures).map_err(|e| (StatusCode::BAD_REQUEST, e))?;

    let unitary_gates = if uses_mid_circuit_semantics(&task.circuit) {
        extract_unitary_gates_for_proof(&task.circuit)
    } else {
        let (unitary, _) = split_unitary_and_measures(&task.circuit)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        unitary
    };

    // Step 1: MPS workspace pre-allocation (O(N · χ²); χ from orchestrator ∩ env).
    let mut workspace = ContractionWorkspace::try_allocate_with_bond(
        task.qubit_count,
        task.original_qubit_count,
        task.mps_max_bond_dim,
    )
    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let compute_start = std::time::Instant::now();
    let mut proof_scope = String::new();
    let mut overlap_ket_bra: Option<(crate::tn::MpsState, crate::tn::MpsState)> = None;
    let (complex_result, execution_trace) = if let Some(tree) = task.contraction_tree.as_ref() {
        crate::tn::tree::contract_tree_slice(
            task.qubit_count,
            &task.circuit,
            tree,
            task.mps_site_order.as_deref(),
            &slice_values,
            workspace.register_mut(),
        )
        .map_err(|e| {
            let status = if crate::tn::tree::is_contraction_client_error(&e) {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (status, e.to_string())
        })?
    } else if let Some(split) = task.mps_time_split {
        if task.output_mode != OutputMode::StatevectorScalar {
            return Err((
                StatusCode::BAD_REQUEST,
                "mps_time_split is only valid for a scalar".into(),
            ));
        }
        if !task.slice_assignments.is_empty() {
            return Err((
                StatusCode::BAD_REQUEST,
                "mps_time_split does not take slice assignments".into(),
            ));
        }
        if split == 0 || split > unitary_gates.len() {
            return Err((
                StatusCode::BAD_REQUEST,
                "mps_time_split is outside the gate list".into(),
            ));
        }
        let chi = crate::tn::resolve_bond_dim(task.mps_max_bond_dim)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let (amp, trace, scope, ket, bra) = crate::tn::mps::contract_time_split_with_trace(
            task.qubit_count,
            &unitary_gates,
            split,
            chi,
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        proof_scope = scope.to_string();
        overlap_ket_bra = Some((ket, bra));
        (
            crate::engine::ComplexResult {
                real: amp.re,
                imag: amp.im,
            },
            trace,
        )
    } else {
        let network = TensorNetwork::from_parts(
            task.qubit_count,
            unitary_gates.clone(),
            task.slice_assignments,
        )
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        network
            .contract(&mut workspace)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    };
    let complex_result = crate::engine::snap_slice_result(complex_result, slice_values.len());
    // The sweep proves the whole circuit whatever the slice, so only the slice
    // whose sliced values are all 0 carries a leaf STARK; the others return
    // the result alone and no PCS is built from them. A spot check asks for
    // the result alone too.
    let proves = !task.skip_proof && slice_values.iter().all(|&v| v == 0);
    let overlap_segment = if let Some((ket, bra)) = overlap_ket_bra.as_ref() {
        Some(
            crate::tn::mps::build_overlap_segment(ket, bra, &complex_result)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
        )
    } else {
        None
    };

    // A noise model with nothing set is no noise, as the orchestrator reads it.
    let noise = task.noise_model.as_ref().filter(|n| n.is_active());
    let (sample_result, mid_circuit_trace) = if task.output_mode == OutputMode::SampleCounts {
        let classical_bit_count = task.classical_bit_count.unwrap_or(0);
        let shots = task.shots.unwrap_or(0);
        let seed = task.sample_seed.unwrap_or(0);
        // Noise is drawn per shot, so a noisy circuit is sampled one shot at
        // a time even when it only measures at the end.
        if noise.is_some() {
            // Noise is not bound: its trace is not proved, so none is kept.
            let sample = crate::mid_circuit::sample_measurements_untraced(
                &task.circuit,
                task.qubit_count,
                classical_bit_count,
                shots,
                seed,
                noise,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            (Some(sample), None)
        } else if uses_mid_circuit_semantics(&task.circuit) {
            let (sample, trace) = sample_mid_circuit_measurements_with_trace(
                &task.circuit,
                task.qubit_count,
                classical_bit_count,
                shots,
                seed,
                None,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            (Some(sample), Some(trace))
        } else {
            let (_, terminal_measures) = split_unitary_and_measures(&task.circuit)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let sample = sample_terminal_measurements(
                workspace.register_mut(),
                &terminal_measures,
                classical_bit_count,
                shots,
                seed,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            (Some(sample), None)
        }
    } else {
        (None, None)
    };

    let expectation_result = if task.output_mode == OutputMode::Expectation {
        Some(
            compute_expectations(workspace.register_mut(), &task.observables)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
        )
    } else {
        None
    };

    let compute_wall_ms = compute_start.elapsed().as_millis() as u64;

    // Step 3: Bind public inputs and emit zk-STARK proof (unitary trace; hash binds to output mode).
    let (result_type, output_result_hash) = if let Some(ref sample) = sample_result {
        (
            "sample_counts".to_string(),
            calculate_sample_result_hash(sample),
        )
    } else if let Some(ref expectation) = expectation_result {
        (
            "expectation".to_string(),
            calculate_expectation_result_hash(expectation),
        )
    } else {
        (
            "statevector_scalar".to_string(),
            calculate_complex_result_hash(&complex_result),
        )
    };

    let prove_start = std::time::Instant::now();
    let mut distribution_segment = if task.output_mode == OutputMode::SampleCounts
        && !uses_mid_circuit_semantics(&task.circuit)
        && noise.is_none()
    {
        let classical_bit_count = task.classical_bit_count.unwrap_or(0);
        let shots = task.shots.unwrap_or(0);
        let seed = task.sample_seed.unwrap_or(0);
        let (_, terminal_measures) = split_unitary_and_measures(&task.circuit)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        Some(
            build_terminal_distribution_segment(
                workspace.register_mut(),
                &terminal_measures,
                classical_bit_count,
                shots,
                seed,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
        )
    } else {
        None
    };
    if let Some(segment) = distribution_segment.as_mut() {
        segment.measurement_spec_hash = logical_spec_hash.clone();
    }

    let trajectory_segment = if let Some(trace) = mid_circuit_trace.as_ref() {
        Some(
            build_trajectory_segment(
                trace,
                task.qubit_count as u32,
                task.sample_seed.unwrap_or(0),
                task.shots.unwrap_or(0),
                logical_spec_hash,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
        )
    } else {
        None
    };

    crate::cancel::check().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let proof = if proves {
        StarkProver
            .generate_proof(
                &task.circuit_id,
                &task.task_id,
                &task.node_id,
                &task.slice_id,
                &output_result_hash,
                &execution_trace,
                distribution_segment.as_ref(),
                trajectory_segment.as_ref(),
                overlap_segment.as_ref(),
                &task.security_level,
            )
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?
    } else {
        crate::proof::Proof {
            public_inputs: crate::proof::PublicInputs {
                circuit_id: task.circuit_id.clone(),
                sub_task_id: task.task_id.clone(),
                node_id: task.node_id.clone(),
                slice_id: task.slice_id.clone(),
                output_result_hash: output_result_hash.clone(),
                measurement_spec_hash: String::new(),
                security_level: task.security_level.clone(),
                sv_digest: Vec::new(),
            },
            stark_proof_b64: String::new(),
            sv_state_b64: String::new(),
        }
    };
    let prove_wall_ms = prove_start.elapsed().as_millis() as u64;

    let trace_rows = (execution_trace.len() / TRACE_WIDTH) as u64;
    let proof_bytes = proof.stark_proof_b64.len() as u64;
    let gate_count = unitary_gates.len() as u32;

    if let Some(ref sample) = sample_result {
        println!(
            "{} STARK proof generated for task {} — sample counts {:?} ({} shots)",
            "✔".green(),
            task.task_id.bright_yellow(),
            sample.counts,
            sample.shots,
        );
    } else if let Some(ref expectation) = expectation_result {
        println!(
            "{} STARK proof generated for task {} — expectation {:?}",
            "✔".green(),
            task.task_id.bright_yellow(),
            expectation.values,
        );
    } else {
        println!(
            "{} STARK proof generated for task {} — amplitude ({}, {})",
            "✔".green(),
            task.task_id.bright_yellow(),
            complex_result.real,
            complex_result.imag,
        );
    }

    Ok(ComputeResponse {
        task_id: task.task_id,
        status: "success".to_string(),
        result_type,
        complex_result,
        sample_result,
        expectation_result,
        proof,
        work_report: WorkReport {
            trace_rows,
            gate_count,
            compute_wall_ms,
            prove_wall_ms,
            proof_bytes,
            tn_backend: workspace.tn_backend_label().to_string(),
            vram_peak_bytes: workspace.peak_vram_bytes(),
            proof_scope,
        },
        distribution_proof: Some(
            if trajectory_segment.as_ref().is_some_and(|s| {
                wqc_stark_engine::segment_supports_trajectory_zk(s)
                    && !s.unitary_link_digest.is_empty()
            }) {
                distribution_stark_status_trajectory_air_zk_composed()
            } else if trajectory_segment
                .as_ref()
                .is_some_and(wqc_stark_engine::segment_supports_trajectory_zk)
            {
                distribution_stark_status_trajectory_air_zk()
            } else if trajectory_segment.is_some() {
                distribution_stark_status_trajectory_bound()
            } else if distribution_segment.as_ref().is_some_and(|s| {
                wqc_stark_engine::segment_supports_born_zk(s)
                    && s.born_binding
                        .as_ref()
                        .is_some_and(|b| !b.terminal_statevector_digest.is_empty())
            }) {
                distribution_stark_status_born_air_zk_composed()
            } else if distribution_segment
                .as_ref()
                .is_some_and(wqc_stark_engine::segment_supports_born_zk)
            {
                distribution_stark_status_born_air_zk()
            } else if distribution_segment
                .as_ref()
                .is_some_and(|s| s.born_binding.is_some())
            {
                distribution_stark_status_born_air()
            } else if distribution_segment.is_some() {
                distribution_stark_status_bound()
            } else {
                distribution_stark_status()
            },
        ),
    })
}

/// VALIDATOR ROLE: Instantly verifies a zk-STARK proof without re-running contraction.
pub async fn handle_verify(
    Json(proof): Json<VerifyProof>,
) -> Result<Json<VerifyResponse>, (StatusCode, Json<VerifyResponse>)> {
    // Stateless verification over the declared public inputs and proof transcript.
    let validator = StarkProver;
    if validator.verify_proof(&proof.proof) {
        println!(
            "{} zk-STARK proof verified instantly for remote node.",
            "★".bright_yellow()
        );
        Ok(Json(VerifyResponse {
            valid: true,
            reason: None,
        }))
    } else {
        println!(
            "{} Fraudulent zk-STARK proof or polynomial mismatch detected!",
            "✘".red()
        );
        Err((
            StatusCode::FORBIDDEN,
            Json(VerifyResponse {
                valid: false,
                reason: Some("Invalid zk-STARK transcript alignment".to_string()),
            }),
        ))
    }
}

/// Builds a standalone leaf PCS bundle from an already-proven leaf STARK.
///
/// Called by wqc-node after result delivery so `/compute` stays within the compute timeout.
pub async fn handle_leaf_pcs(
    Json(req): Json<LeafPcsRequest>,
) -> Result<Json<LeafPcsResponse>, (StatusCode, String)> {
    use base64::{engine::general_purpose, Engine as _};

    let proof_bytes = general_purpose::STANDARD
        .decode(req.proof.stark_proof_b64.as_bytes())
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                format!("invalid stark_proof_b64: {e}"),
            )
        })?;

    println!(
        "{} Building deferred leaf PCS bundle for sub_task {} ({} proof bytes)...",
        "⚙".bright_cyan(),
        req.proof.public_inputs.sub_task_id.bright_yellow(),
        proof_bytes.len(),
    );

    let started = std::time::Instant::now();
    let encoded = wqc_stark_engine::build_encoded_leaf_pcs_bundle_from_child(&proof_bytes)
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let elapsed_ms = started.elapsed().as_millis();

    println!(
        "{} Leaf PCS bundle ready ({} bytes, {} ms)",
        "★".bright_yellow(),
        encoded.len(),
        elapsed_ms,
    );

    Ok(Json(LeafPcsResponse {
        bytes: encoded.len() as u64,
        leaf_pcs_b64: general_purpose::STANDARD.encode(&encoded),
    }))
}

/// Executor capability listed with the gates: network trees may take a CNOT
/// or CZ as `control` and `target` halves.
pub const NETWORK_GATE_SPLIT: &str = "NETWORK_GATE_SPLIT";

/// Executor capability listed with the gates: a noisy `sample_counts` circuit
/// that measures only at the end is sampled with its noise, one shot at a
/// time. A core without it returns noiseless counts for such a circuit, so its
/// votes and this core's disagree.
pub const NOISY_TERMINAL_SAMPLES: &str = "NOISY_TERMINAL_SAMPLES";

/// Executor capability listed with the gates: shots, mid-circuit outcomes,
/// RESET and noise are drawn from the generator of zk-STARK.md §7.1
/// (`SamplingRng`). A core that draws from another returns other counts for
/// the same seed, so its votes and this core's, and the spot-check
/// reference's, disagree.
pub const SAMPLING_RNG_CHACHA20: &str = "SAMPLING_RNG_CHACHA20";

/// Executor capability listed with the gates: a mid-circuit MEASURE draws
/// from the marginal of the state reached (zk-STARK.md §7.1), and the
/// trajectory witness carries that state. An older core drew from the
/// marginal of the state on the 1e-4 grid, which returns other counts for the
/// same seed and a proof an older verifier refuses.
pub const MEASURE_EXACT_MARGINAL: &str = "MEASURE_EXACT_MARGINAL";

/// Executor capability listed with the gates: v1 results have the same bits
/// on every platform (`fmath`'s pure-Rust libm sin, cos and hypot, nalgebra on
/// libm, and a GEMM that sums each entry in order of k). An older core took
/// them from the platform's libm and a kernel picked by CPU, so its last bit
/// could differ from this core's and land a vote on another grid point.
pub const V1_PORTABLE_MATH: &str = "V1_PORTABLE_MATH";

/// Executor capability listed with the gates: a network tree may carry
/// `sliced` edges, each fixed to its `n_<edge>` slice assignment, and the
/// slice's amplitude is snapped to the grid of [`crate::engine::slice_grid_scale`].
/// Only the slice whose values are all 0 carries a leaf STARK. A core without
/// it drops `sliced` and contracts the whole network, or refuses the
/// assignments.
pub const NETWORK_EDGE_SLICE: &str = "NETWORK_EDGE_SLICE";

/// Executor capability listed with the gates: a dispatch with `cproof` proves its slice's
/// exact contraction modulo the job's primes (wqc-docs `spec/zk-STARK.md` §6.8, Appendix
/// B.8). A core without it ignores the field and contracts the slice instead.
pub const CONTRACTION_PROOF: &str = "CONTRACTION_PROOF";

/// Returns supported gates for orchestrator discovery, then capabilities.
pub async fn get_supported_gates() -> Json<Vec<String>> {
    Json(supported_gates(
        crate::tn::tn_engine_status().active_backend(),
    ))
}

/// The gates, then the capabilities of a core that computes on `backend` (the
/// active one: WebGPU without an adapter computes on the CPU). Only the CPU
/// backend lists `V1_PORTABLE_MATH`: the WebGPU backend merges MPS sites in
/// f32, so its v1 results can land on another grid point than the quorum's,
/// and without the bit it bids on no v1 task.
fn supported_gates(backend: crate::tn::backend::TnBackend) -> Vec<String> {
    use strum::IntoEnumIterator;
    let mut gates: Vec<String> = crate::engine::Gate::iter().map(|g| g.to_string()).collect();
    gates.push(NOISY_TERMINAL_SAMPLES.to_string());
    gates.push(SAMPLING_RNG_CHACHA20.to_string());
    gates.push(MEASURE_EXACT_MARGINAL.to_string());
    if v1_results_portable(backend) {
        gates.push(V1_PORTABLE_MATH.to_string());
    }
    gates.push(CONTRACTION_PROOF.to_string());
    gates.push(NETWORK_EDGE_SLICE.to_string());
    gates.push(NETWORK_GATE_SPLIT.to_string());
    gates
}

fn v1_results_portable(backend: crate::tn::backend::TnBackend) -> bool {
    matches!(backend, crate::tn::backend::TnBackend::Cpu)
}

/// Returns memory and CPU metrics for node scheduling and capacity checks.
pub async fn get_system_info() -> Json<SystemInfo> {
    let mut sys = System::new_all();
    // Refresh only what we need to keep the endpoint lightweight.
    sys.refresh_specifics(
        sysinfo::RefreshKind::new()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    );

    let tn = crate::tn::tn_engine_status();
    let rates = crate::tn::tn_rates();
    let vram_budget_bytes = crate::tn::vram_budget_bytes_for_sysinfo();
    let sv_seconds_per_row = crate::sv_leaf::seconds_per_row();

    Json(SystemInfo {
        core_build: CORE_BUILD,
        system_memory_used_kb: sys.used_memory() / 1024,
        system_memory_total_kb: sys.total_memory() / 1024,
        process_memory_bytes: sysinfo::get_current_pid()
            .ok()
            .and_then(|pid| sys.process(pid))
            .map(|p| p.memory())
            .filter(|&b| b > 0),
        cpu_usage_percent: sys.global_cpu_info().cpu_usage(),
        tn_backend_requested: tn.requested.clone(),
        tn_backend_active: tn.active.clone(),
        tn_backend_note: tn.note.clone(),
        mps_max_bond_dim: tn.mps_max_bond_dim,
        pcs_memory_policy: PcsMemoryPolicy::from_env().as_str().to_string(),
        vram_budget_bytes,
        tn_seconds_per_byte: rates.map(|r| r.seconds_per_byte),
        tn_seconds_per_flop: rates.map(|r| r.seconds_per_flop),
        sv_seconds_per_row,
        sv_bytes_per_row: sv_seconds_per_row.map(|_| crate::sv_leaf::SV_BYTES_PER_ROW),
        sv_base_bytes: sv_seconds_per_row.map(|_| crate::sv_leaf::SV_BASE_BYTES),
        sv_dynamic: crate::sv_leaf::sv_dynamic(sv_seconds_per_row),
        sv_state_outputs: sv_seconds_per_row.map(|_| true),
        sv_segments: sv_seconds_per_row.map(|_| true),
        sv_max_qubits: sv_seconds_per_row.map(|_| wqc_sv_stark::MAX_QUBITS as u32),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        compute, validate_sample_task, ComputeResponse, ComputeTask, NoiseModel,
        MAX_TRAJECTORY_QUBITS,
    };

    /// `/sysinfo` reports this process's resident memory, which a node adds back to the
    /// host's free memory when it sizes a bid.
    #[tokio::test]
    async fn sysinfo_reports_the_core_process_memory() {
        let info = super::get_system_info().await.0;
        let rss = info.process_memory_bytes.expect("own process readable");
        assert!(
            rss > 1 << 20 && rss < info.system_memory_total_kb * 1024,
            "{rss}"
        );
    }

    /// `/sysinfo`'s `core_build` names both commits, each 12 hex digits, so a
    /// reference core and a node's can be told apart. Built from git
    /// checkouts, as here and in CI, neither is unknown.
    #[test]
    fn core_build_names_both_commits() {
        let parts: Vec<&str> = super::CORE_BUILD.split(' ').collect();
        assert_eq!(parts.len(), 2, "{}", super::CORE_BUILD);
        for (part, repo) in parts.iter().zip(["wqc-core", "wqc-stark-engine"]) {
            let sha = part
                .strip_prefix(&format!("{repo}@"))
                .unwrap_or_else(|| panic!("{part} is not {repo}'s"));
            let sha = sha.strip_suffix("-dirty").unwrap_or(sha);
            assert!(
                sha.len() == 12 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "{part}"
            );
        }
    }

    /// Each commit is the one of its own repository: the one the build was given, or else
    /// the one of its checkout, or `unknown` without git.
    #[test]
    fn core_build_is_each_repositorys_commit() {
        let core = env!("CARGO_MANIFEST_DIR");
        let sibling = format!("{core}/../wqc-stark-engine");
        let given = [
            option_env!("WQC_CORE_GIT_SHA"),
            option_env!("WQC_STARK_ENGINE_GIT_SHA"),
        ];
        let parts: Vec<&str> = super::CORE_BUILD.split(' ').collect();
        for ((part, dir), given) in parts.iter().zip([core, &sibling]).zip(given) {
            let (_, built) = part.split_once('@').expect(part);
            let built = built.strip_suffix("-dirty").unwrap_or(built);
            let head = std::process::Command::new("git")
                .args(["-C", dir, "rev-parse", "HEAD"])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .map(|out| String::from_utf8_lossy(&out.stdout).trim()[..12].to_string());
            let want = match (given.map(str::trim).filter(|v| !v.is_empty()), head) {
                (Some(sha), _) => sha.to_string(),
                (None, Some(head)) => head,
                (None, None) => "unknown".to_string(),
            };
            assert_eq!(built, want, "{part} built from {dir}");
        }
    }

    /// `⟨00|CNOT(0,1)·H(0)|00⟩` = 1/√2 over a network tree that may slice
    /// edge 2, the output of H into the CNOT. Slice 0 is the whole amplitude,
    /// slice 1 is 0.
    fn sliced_scalar_task(sliced: &[u32], assignments: serde_json::Value) -> ComputeTask {
        use crate::engine::Gate;
        let circuit = vec![Gate::H(0), Gate::CNOT(0, 1)];
        let mut tree: crate::tn::tree::ContractionTree =
            serde_json::from_value(serde_json::json!({
                "kind": "network",
                "nodes": [
                    {"op": "contract", "left": {"ket0": 0}, "right": {"gate": 0}},
                    {"op": "contract", "left": {"node": 0}, "right": {"gate": 1}},
                    {"op": "contract", "left": {"node": 1}, "right": {"ket0": 1}},
                    {"op": "contract", "left": {"node": 2}, "right": {"bra0": 0}},
                    {"op": "contract", "left": {"node": 3}, "right": {"bra0": 1}},
                ],
                "peak_bytes": 0,
                "sliced": sliced,
            }))
            .expect("tree");
        // A tree its peak rejects still needs one, so that the slicing is
        // what the dispatch is refused for.
        let whole = crate::tn::tree::ContractionTree {
            sliced: Vec::new(),
            ..tree.clone()
        };
        tree.peak_bytes = crate::tn::network_measured_peak(2, &circuit, &tree)
            .or_else(|_| crate::tn::network_measured_peak(2, &circuit, &whole))
            .ok();
        serde_json::from_value(serde_json::json!({
            "task_id": "slice-fixture",
            "circuit_id": "circuit-fixture",
            "node_id": "node-fixture",
            "qubit_count": 2,
            "original_qubit_count": 2,
            "slice_id": "0",
            "slice_assignments": assignments,
            "circuit": circuit,
            "output_mode": "statevector_scalar",
            "contraction_tree": tree,
            "security_level": "low",
        }))
        .expect("task")
    }

    // A spot check's request returns the same result as the dispatch, with no
    // leaf STARK; a request without the field proves as before.
    #[test]
    fn skip_proof_returns_the_result_alone() {
        let proved = compute(sliced_scalar_task(&[], serde_json::json!([]))).expect("proved");
        let mut task = sliced_scalar_task(&[], serde_json::json!([]));
        task.skip_proof = true;
        let bare = compute(task).expect("bare");
        assert!(!proved.proof.stark_proof_b64.is_empty());
        assert!(bare.proof.stark_proof_b64.is_empty());
        assert_eq!(bare.work_report.proof_bytes, 0);
        assert_eq!(bare.complex_result, proved.complex_result);
        assert_eq!(
            bare.proof.public_inputs.output_result_hash,
            proved.proof.public_inputs.output_result_hash
        );
    }

    // Only the slice whose values are all 0 proves; each slice is on its own
    // grid, and the slices sum to the whole amplitude.
    #[test]
    fn sliced_tree_proves_only_its_zero_slice() {
        let whole = compute(sliced_scalar_task(&[], serde_json::json!([]))).expect("whole");
        assert!(!whole.proof.stark_proof_b64.is_empty());
        let zero = compute(sliced_scalar_task(
            &[2],
            serde_json::json!([{"edge_id": "n_2", "value": 0}]),
        ))
        .expect("slice 0");
        let one = compute(sliced_scalar_task(
            &[2],
            serde_json::json!([{"edge_id": "n_2", "value": 1}]),
        ))
        .expect("slice 1");
        assert!(!zero.proof.stark_proof_b64.is_empty());
        assert!(one.proof.stark_proof_b64.is_empty());
        assert_eq!(
            one.proof.public_inputs.output_result_hash,
            crate::engine::calculate_complex_result_hash(&one.complex_result)
        );
        assert_eq!(one.work_report.proof_bytes, 0);
        let scale = crate::engine::slice_grid_scale(1);
        assert_eq!(scale, 8e6);
        let amp = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(zero.complex_result.real, (amp * scale).round() / scale);
        assert_ne!(zero.complex_result.real, whole.complex_result.real);
        assert_eq!(one.complex_result.real, 0.0);
        assert_eq!(whole.complex_result.real, (amp * 1e6).round() / 1e6);
    }

    #[test]
    fn sliced_tree_rejects_other_assignments() {
        for (sliced, assignments, want) in [
            (vec![2], serde_json::json!([]), "do not match"),
            (
                vec![2],
                serde_json::json!([{"edge_id": "e_2", "value": 0}]),
                "do not match",
            ),
            (
                vec![2],
                serde_json::json!([{"edge_id": "n_3", "value": 0}]),
                "do not match",
            ),
            (
                vec![],
                serde_json::json!([{"edge_id": "n_2", "value": 0}]),
                "does not take",
            ),
            (
                vec![0],
                serde_json::json!([{"edge_id": "n_0", "value": 0}]),
                "ket0 or bra0",
            ),
        ] {
            let Err((status, reason)) = compute(sliced_scalar_task(&sliced, assignments)) else {
                panic!("{want}: accepted");
            };
            assert_eq!(
                status,
                axum::http::StatusCode::BAD_REQUEST,
                "{want}: {reason}"
            );
            assert!(reason.contains(want), "{want}: {reason}");
        }
    }

    fn terminal_sample_task(noise: Option<serde_json::Value>) -> ComputeTask {
        use crate::engine::{Gate, MeasureParams};
        // X on qubit 0, then measure it: without noise every shot reads 1.
        let circuit = vec![
            Gate::X(0),
            Gate::H(1),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::MEASURE(MeasureParams { qubit: 1, cbit: 1 }),
        ];
        let mut task = serde_json::json!({
            "task_id": "noise-fixture",
            "circuit_id": "circuit-fixture",
            "node_id": "node-fixture",
            "qubit_count": 2,
            "original_qubit_count": 2,
            "slice_id": "0",
            "slice_assignments": [],
            "circuit": circuit,
            "output_mode": "sample_counts",
            "classical_bit_count": 2,
            "shots": 200,
            "sample_seed": 0x5EEDu64,
            "security_level": "low",
        });
        if let Some(noise) = noise {
            task["noise_model"] = noise;
        }
        serde_json::from_value(task).expect("task")
    }

    fn qubit0_ones(response: &ComputeResponse) -> u64 {
        let counts = &response.sample_result.as_ref().expect("counts").counts;
        counts
            .iter()
            .filter(|(k, _)| k.ends_with('1'))
            .map(|(_, n)| *n)
            .sum()
    }

    // A circuit that measures only at the end is sampled with its noise: a
    // readout error of 1 flips every shot of qubit 0.
    #[test]
    fn terminal_samples_carry_their_noise() {
        let clean = compute(terminal_sample_task(None)).expect("clean");
        let flipped = compute(terminal_sample_task(Some(
            serde_json::json!({"readout_error": 1.0}),
        )))
        .expect("noisy");
        assert_eq!(qubit0_ones(&clean), 200);
        assert_eq!(qubit0_ones(&flipped), 0);
        assert_eq!(flipped.sample_result.as_ref().unwrap().shots, 200);
    }

    // Two nodes given the same seed and noise return the same counts, so
    // their votes agree.
    #[test]
    fn noisy_terminal_samples_follow_the_seed() {
        let noise = serde_json::json!({"depolarizing_p": 0.3, "readout_error": 0.1});
        let a = compute(terminal_sample_task(Some(noise.clone()))).expect("a");
        let b = compute(terminal_sample_task(Some(noise))).expect("b");
        let (ca, cb) = (a.sample_result.unwrap(), b.sample_result.unwrap());
        assert_eq!(ca.counts, cb.counts);
        // The noise is drawn: qubit 0 no longer reads 1 every shot.
        let ones: u64 = ca
            .counts
            .iter()
            .filter(|(k, _)| k.ends_with('1'))
            .map(|(_, n)| *n)
            .sum();
        assert!(ones < 200, "{ones}");
    }

    // A noise model with nothing set is no noise: the counts are the clean
    // ones and their distribution is still proved.
    #[test]
    fn an_empty_noise_model_is_no_noise() {
        let clean = compute(terminal_sample_task(None)).expect("clean");
        let empty = compute(terminal_sample_task(Some(serde_json::json!({})))).expect("empty");
        assert_eq!(
            clean.sample_result.as_ref().unwrap().counts,
            empty.sample_result.as_ref().unwrap().counts
        );
        let bound = |r: &ComputeResponse| {
            let status = r.distribution_proof.as_ref().expect("status");
            (status.bound, status.scheme)
        };
        assert!(bound(&clean).0, "the clean distribution is bound");
        assert_eq!(bound(&clean), bound(&empty));
    }

    // Noise is sampled on the dense state, so a noisy task over its qubits is
    // refused before it is computed.
    #[test]
    fn noisy_sample_tasks_are_limited_to_the_trajectory_qubits() {
        let mut task = terminal_sample_task(Some(serde_json::json!({"readout_error": 0.1})));
        task.qubit_count = MAX_TRAJECTORY_QUBITS + 1;
        let measures = crate::mid_circuit::collect_measures(&task.circuit);
        let err = validate_sample_task(&task, &measures).expect_err("refused");
        assert!(err.contains("qubit_count <= 20"), "{err}");
        task.noise_model = Some(NoiseModel::default());
        assert!(validate_sample_task(&task, &measures).is_ok());
    }

    // A mid-circuit circuit over the sampler's qubits is refused before it is
    // computed (400), as a noisy one is, not by the sampler (500).
    #[test]
    fn wide_mid_circuit_sample_tasks_are_refused_up_front() {
        use crate::engine::{Gate, MeasureParams};
        let mut task = terminal_sample_task(None);
        task.circuit = vec![
            Gate::H(0),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::RESET(0),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 1 }),
        ];
        task.qubit_count = MAX_TRAJECTORY_QUBITS + 1;
        let measures = crate::mid_circuit::collect_measures(&task.circuit);
        let err = validate_sample_task(&task, &measures).expect_err("refused");
        assert!(err.contains("mid-circuit semantics"), "{err}");
    }
    use super::committed_measurement_spec_hash;

    /// A tail without `sv_leaf_rows` is refused rather than run as v1 over the whole circuit.
    #[test]
    fn sv_segment_needs_sv_leaf_rows() {
        let task: super::ComputeTask = serde_json::from_value(serde_json::json!({
            "task_id": "s", "circuit_id": "c", "qubit_count": 2, "original_qubit_count": 2,
            "slice_id": "1", "slice_assignments": [],
            "circuit": [{"type": "H", "params": 0}, {"type": "RY", "params": [1, 0.7]}],
            "sv_segment": {"cuts": [1], "index": 1},
        }))
        .expect("task");
        let (status, msg) = super::compute(task).expect_err("refused");
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert!(msg.contains("sv_leaf_rows"), "{msg}");
    }
    /// A gate that names one qubit twice is refused with 400. Before, the
    /// dense kernel panicked (500) and the MPS sweep ran it as no gate.
    #[test]
    fn a_gate_naming_one_qubit_twice_is_refused() {
        let g = |t: &str, p: serde_json::Value| serde_json::json!({"type": t, "params": p});
        let m = |q: u32, c: u32| g("MEASURE", serde_json::json!({"qubit": q, "cbit": c}));
        let cases = [
            (
                "scalar",
                1,
                vec![
                    g("H", 0.into()),
                    g("CZ", serde_json::json!([0, 0])),
                    g("H", 0.into()),
                ],
            ),
            (
                "scalar",
                4,
                vec![
                    g("H", 1.into()),
                    g("CZ", serde_json::json!([1, 1])),
                    g("H", 1.into()),
                ],
            ),
            (
                "samples",
                2,
                vec![
                    g("H", 1.into()),
                    m(0, 0),
                    g("RESET", 0.into()),
                    g("CNOT", serde_json::json!([1, 1])),
                    m(1, 1),
                ],
            ),
            (
                "samples",
                2,
                vec![
                    g("X", 0.into()),
                    g("CCNOT", serde_json::json!([0, 0, 1])),
                    m(0, 0),
                    m(1, 1),
                ],
            ),
            (
                "samples",
                3,
                vec![
                    g("X", 0.into()),
                    m(0, 0),
                    g(
                        "IF",
                        serde_json::json!({"cbit": 0, "value": 1, "gate": g("CCNOT", serde_json::json!([1, 2, 2]))}),
                    ),
                    m(1, 1),
                ],
            ),
        ];
        for (mode, qubits, circuit) in cases {
            let mut body = serde_json::json!({
                "task_id": "t", "circuit_id": "c", "qubit_count": qubits, "original_qubit_count": qubits,
                "slice_id": "0", "slice_assignments": [], "circuit": circuit,
            });
            if mode == "samples" {
                body["output_mode"] = "sample_counts".into();
                body["classical_bit_count"] = 2.into();
                body["shots"] = 16.into();
                body["sample_seed"] = 7.into();
            }
            let task: super::ComputeTask = serde_json::from_value(body.clone()).expect("task");
            let (status, msg) = super::compute(task).expect_err("refused");
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{body}: {msg}");
            assert!(msg.contains("same qubit twice"), "{msg}");
        }
    }

    /// Only the CPU backend lists V1_PORTABLE_MATH: the WebGPU backend merges
    /// MPS sites in f32, and its v1 results are not the same bits.
    #[test]
    fn only_the_cpu_backend_lists_portable_math() {
        use crate::tn::backend::TnBackend;
        assert!(super::supported_gates(TnBackend::Cpu)
            .iter()
            .any(|g| g == super::V1_PORTABLE_MATH));
        #[cfg(feature = "webgpu")]
        assert!(!super::supported_gates(TnBackend::WebGpu)
            .iter()
            .any(|g| g == super::V1_PORTABLE_MATH));
    }

    /// The handler serves the list of the backend that computes. CI runs this
    /// with WQC_TN_BACKEND=webgpu and no adapter, where the requested backend
    /// and the active one differ.
    #[tokio::test]
    async fn served_gates_follow_the_active_backend() {
        let axum::Json(gates) = super::get_supported_gates().await;
        let status = crate::tn::tn_engine_status();
        assert_eq!(
            gates.iter().any(|g| g == super::V1_PORTABLE_MATH),
            status.active == "cpu",
            "{status:?}"
        );
    }

    use crate::engine::{Gate, MeasureParams};

    /// statevector_scalar and expectation refuse RESET and IF instead of
    /// dropping them.
    #[test]
    fn unitary_modes_refuse_reset_and_if() {
        let x = serde_json::json!({"type": "X", "params": 0});
        let non_unitary = [
            serde_json::json!({"type": "RESET", "params": 0}),
            serde_json::json!({"type": "IF", "params": {"cbit": 0, "value": 0, "gate": x}}),
        ];
        let obs = serde_json::json!([{"id": "z", "terms": [{"label": "Z", "coeff": {"real": 1.0, "imag": 0.0}}]}]);
        for mode in ["statevector_scalar", "expectation"] {
            for gate in &non_unitary {
                let task: super::ComputeTask = serde_json::from_value(serde_json::json!({
                    "task_id": "u", "circuit_id": "c", "qubit_count": 1, "original_qubit_count": 1,
                    "slice_id": "0", "slice_assignments": [], "output_mode": mode,
                    "observables": obs, "circuit": [x, gate],
                }))
                .expect("task");
                let (status, msg) = super::compute(task).expect_err("refused");
                assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{mode}");
                let name = gate["type"].as_str().expect("type");
                assert!(msg.contains(&format!("gate 1 is {name}")), "{mode}: {msg}");
            }
        }
    }

    /// An MPS site order only changes the order the sweep walks: each
    /// observable still reads the qubit its label names.
    #[test]
    fn a_site_order_leaves_each_observable_on_its_qubit() {
        // Qubit 3 is |1⟩, the rest |+⟩ entangled through qubit 0.
        let g = |t: &str, p: serde_json::Value| serde_json::json!({"type": t, "params": p});
        let circuit = [
            g("H", 0.into()),
            g("CNOT", serde_json::json!([0, 1])),
            g("CNOT", serde_json::json!([0, 2])),
            g("X", 3.into()),
        ];
        let n = 4;
        let obs: Vec<_> = (0..n)
            .map(|q| {
                let label: String = (0..n)
                    .map(|i| if n - 1 - i == q { 'Z' } else { 'I' })
                    .collect();
                serde_json::json!({"id": format!("z{q}"),
                    "terms": [{"label": label, "coeff": {"real": 1.0, "imag": 0.0}}]})
            })
            .collect();
        for order in [None, Some(vec![1, 2, 0, 3]), Some(vec![3, 0, 2, 1])] {
            let mut task = serde_json::json!({
                "task_id": "o", "circuit_id": "c", "qubit_count": n, "original_qubit_count": n,
                "slice_id": "0", "slice_assignments": [], "output_mode": "expectation",
                "observables": obs, "circuit": circuit,
                // The orchestrator sends v1 expectation with a noise model,
                // often an empty one, and a site order.
                "noise_model": {},
            });
            if let Some(order) = &order {
                task["mps_site_order"] = serde_json::json!(order);
            }
            let task: super::ComputeTask = serde_json::from_value(task).expect("task");
            let values = super::compute(task)
                .expect("computed")
                .expectation_result
                .expect("expectation")
                .values;
            for q in 0..n {
                let want = if q == 3 { -1.0 } else { 0.0 };
                let got = values[&format!("z{q}")].real;
                assert!((got - want).abs() < 1e-9, "order {order:?} z{q} = {got}");
            }
        }
    }

    #[test]
    fn committed_measurement_spec_hash_stays_logical_when_site_order_moves_measures() {
        let circuit = vec![
            Gate::CNOT(0, 2),
            Gate::MEASURE(MeasureParams { qubit: 0, cbit: 0 }),
            Gate::MEASURE(MeasureParams { qubit: 2, cbit: 1 }),
        ];
        let logical = committed_measurement_spec_hash(&circuit);
        // site_order[site] = logical. This permutation moves both measured qubits.
        let logical_to_site = crate::tn::site_order::logical_to_site_map(&[2, 0, 1]);
        let remapped =
            crate::tn::site_order::remap_gates(&circuit, &logical_to_site).expect("remap gates");
        let site = committed_measurement_spec_hash(&remapped);
        assert_ne!(
            logical, site,
            "site remap changes measure qubit indices and their hash"
        );
        assert_eq!(committed_measurement_spec_hash(&circuit), logical);
    }

    #[test]
    fn gates_list_the_split_capability_last() {
        // The CPU list: the served one follows the active backend, and on WebGPU
        // it leaves V1_PORTABLE_MATH out.
        let gates = super::supported_gates(crate::tn::backend::TnBackend::Cpu);
        assert!(gates.iter().any(|g| g == "CNOT"), "{gates:?}");
        // wqc-node maps these names to its capability bits: spelled out here
        // so a rename on one side fails before it reaches a network.
        for name in [
            "NOISY_TERMINAL_SAMPLES",
            "SAMPLING_RNG_CHACHA20",
            "MEASURE_EXACT_MARGINAL",
            "V1_PORTABLE_MATH",
            "CONTRACTION_PROOF",
            "NETWORK_EDGE_SLICE",
            "NETWORK_GATE_SPLIT",
        ] {
            let listed = gates.iter().filter(|g| *g == name).count();
            assert_eq!(listed, 1, "{name}: {gates:?}");
        }
        assert_eq!(gates.last().map(String::as_str), Some("NETWORK_GATE_SPLIT"));
    }
}
