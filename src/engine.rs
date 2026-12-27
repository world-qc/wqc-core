use serde::{Deserialize, Serialize};
use std::fmt;
use strum_macros::{Display, EnumIter};

// --- Shared task / result types (serialized by api and wqc-node) ---

/// Classical fixation on one tensor-network leg (edge) for this slice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SliceAssignment {
    /// Leg identifier from the orchestrator (e.g. `"e_0"`, `"e_1"`).
    pub edge_id: String,
    /// Classical bit value: `0` or `1`.
    pub value: u8,
}

/// Final scalar after full contraction of the slice tensor network.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ComplexResult {
    pub real: f64,
    pub imag: f64,
}

/// Published real/imag grid. CPU f64 and WebGPU f32 both land on this lattice
/// before a result is hashed or compared.
pub const AMPLITUDE_GRID: f64 = 1e-6;

/// Round one component onto [`AMPLITUDE_GRID`] (half away from zero).
///
/// `round(x * 1e6) / 1e6` matches Go `math.Round`.
pub fn snap_amplitude_component(value: f64) -> f64 {
    (value * 1e6).round() / 1e6
}

/// The scale of a slice's grid when `sliced` edges are fixed: `1e6 ·
/// 2^(sliced + 2)`, so the grid is [`AMPLITUDE_GRID`] / 2^(sliced + 2). The
/// rounding of 2^sliced slices then sums to at most a quarter of the parent
/// grid's half step. Both factors are exact in f64.
pub fn slice_grid_scale(sliced: usize) -> f64 {
    1e6 * (1u64 << (sliced + 2)) as f64
}

/// Snap both components onto the grid of a slice of a tree with `sliced`
/// edges (half away from zero); `sliced` 0 is [`snap_complex_result`].
pub fn snap_slice_result(result: ComplexResult, sliced: usize) -> ComplexResult {
    if sliced == 0 {
        return snap_complex_result(result);
    }
    let scale = slice_grid_scale(sliced);
    ComplexResult {
        real: (result.real * scale).round() / scale,
        imag: (result.imag * scale).round() / scale,
    }
}

/// Snap both components of a published amplitude.
pub fn snap_complex_result(result: ComplexResult) -> ComplexResult {
    ComplexResult {
        real: snap_amplitude_component(result.real),
        imag: snap_amplitude_component(result.imag),
    }
}

/// Canonical JSON for SHA3-256 hashing — must match orchestrator `ComplexResult.MarshalJSON`.
pub fn format_go_complex_result_json(result: &ComplexResult) -> String {
    fn format_go_float(val: f64) -> String {
        if val == (val as i64) as f64 {
            format!("{:.1}", val)
        } else {
            format!("{val}")
        }
    }

    format!(
        r#"{{"real":{},"imag":{}}}"#,
        format_go_float(result.real),
        format_go_float(result.imag),
    )
}

/// SHA3-256 of the canonical JSON-encoded complex result.
pub fn calculate_complex_result_hash(result: &ComplexResult) -> String {
    use sha3::{Digest, Sha3_256};
    let bytes = format_go_complex_result_json(result).into_bytes();
    hex::encode(Sha3_256::digest(&bytes))
}

// --- Error definitions for robustness ---

#[derive(Debug)]
pub enum EngineError {
    InvalidQubitCount(usize),
    QubitIndexOutOfBounds { index: usize, limit: usize },
    InsufficientMemory { required: u64, available: u64 },
    MismatchedRegister,
    InvalidAssignmentValue { edge_id: String, value: u8 },
    InvalidEdgeId(String),
    BasisIndexOutOfBounds { index: usize, dim: usize },
    ExecutionFailed(String),
}

impl std::error::Error for EngineError {}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::InvalidQubitCount(c) => {
                write!(f, "Invalid qubit count: {}. Max limit is 40.", c)
            }
            EngineError::QubitIndexOutOfBounds { index, limit } => {
                write!(f, "Qubit index {} out of bounds (limit: {})", index, limit)
            }
            EngineError::InsufficientMemory {
                required,
                available,
            } => {
                write!(
                    f,
                    "Insufficient memory: need {} bytes, only {} bytes allowed by host budget (total RAM minus reserve)",
                    required, available
                )
            }
            EngineError::MismatchedRegister => {
                write!(f, "Workspace/circuit qubit count mismatch")
            }
            EngineError::InvalidAssignmentValue { edge_id, value } => {
                write!(
                    f,
                    "Assignment for edge '{}' has invalid classical value {}",
                    edge_id, value
                )
            }
            EngineError::InvalidEdgeId(edge_id) => {
                write!(f, "Cannot parse tensor edge id '{}'", edge_id)
            }
            EngineError::BasisIndexOutOfBounds { index, dim } => {
                write!(
                    f,
                    "Contracted basis index {} out of workspace bounds (dim {})",
                    index, dim
                )
            }
            EngineError::ExecutionFailed(msg) => write!(f, "{}", msg),
        }
    }
}

// --- Step 1: Pre-allocation workspace ---

/// Working memory for MPS tensor contraction (`O(N · χ²)` with bond dimension χ).
pub struct ContractionWorkspace {
    state: crate::tn::MpsState,
    /// Global circuit width before slicing; used for compact-register boundary validation.
    pub original_qubit_count: usize,
    /// Rough byte estimate: `N · χ² · 32`.
    reserved_bytes: u64,
}

impl ContractionWorkspace {
    pub fn try_allocate(
        qubit_count: usize,
        original_qubit_count: usize,
    ) -> Result<Self, EngineError> {
        Self::try_allocate_with_bond(qubit_count, original_qubit_count, None)
    }

    pub fn try_allocate_with_bond(
        qubit_count: usize,
        original_qubit_count: usize,
        mps_max_bond_dim: Option<usize>,
    ) -> Result<Self, EngineError> {
        let chi = crate::tn::resolve_bond_dim(mps_max_bond_dim)?;
        let reserved_bytes = (qubit_count as u64)
            .saturating_mul(chi as u64)
            .saturating_mul(chi as u64)
            .saturating_mul(32);
        let state = crate::tn::MpsState::try_new_with_bond(qubit_count, chi)?;
        Ok(Self {
            state,
            original_qubit_count,
            reserved_bytes,
        })
    }

    pub fn qubit_count(&self) -> usize {
        self.state.qubit_count
    }

    pub fn register_mut(&mut self) -> &mut QuantumRegister {
        &mut self.state
    }

    pub fn tn_backend_label(&self) -> &'static str {
        self.state.backend_label()
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        self.state.peak_vram_bytes()
    }
}

// --- Step 2: Tensor network contraction executive ---

/// Partial tensor graph: pruned `circuit` plus boundary `assignments` for this slice.
pub struct TensorNetwork {
    qubit_count: usize,
    gates: Vec<Gate>,
    assignments: Vec<SliceAssignment>,
}

impl TensorNetwork {
    /// Builds the network and validates gates / assignments before any allocation-heavy work.
    pub fn from_parts(
        qubit_count: usize,
        gates: Vec<Gate>,
        assignments: Vec<SliceAssignment>,
    ) -> Result<Self, EngineError> {
        crate::tn::boundary::BoundaryConditions::from_assignments(&assignments)?;

        // Reject out-of-bounds qubit indices early (replaces panicking asserts).
        let mut circuit = Circuit::new(qubit_count);
        for gate in gates {
            circuit.add(gate)?;
        }

        Ok(Self {
            qubit_count,
            gates: circuit.gates,
            assignments,
        })
    }

    /// Gate-by-gate TN contraction on the compact register; returns scalar amplitude + STARK trace.
    pub fn contract(
        &self,
        workspace: &mut ContractionWorkspace,
    ) -> Result<(ComplexResult, Vec<f64>), EngineError> {
        if workspace.qubit_count() != self.qubit_count {
            return Err(EngineError::MismatchedRegister);
        }

        crate::tn::contract_slice(
            self.qubit_count,
            &self.gates,
            &self.assignments,
            workspace.original_qubit_count,
            &mut workspace.state,
        )
    }
}

// --- Gate definitions (API + STARK trace metadata) ---

/// Terminal Z-basis measurement mapping (Phase A).
#[derive(serde::Deserialize, serde::Serialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct MeasureParams {
    pub qubit: usize,
    pub cbit: usize,
}

/// Classical IF gate: apply nested gate when `classical[cbit] == value` (Phase C1).
#[derive(serde::Deserialize, serde::Serialize, Clone, Debug, PartialEq)]
pub struct IfParams {
    pub cbit: usize,
    pub value: u8,
    pub gate: Box<Gate>,
}

impl Default for IfParams {
    fn default() -> Self {
        Self {
            cbit: 0,
            value: 0,
            gate: Box::new(Gate::H(0)),
        }
    }
}

#[derive(serde::Deserialize, serde::Serialize, Clone, Debug, PartialEq, EnumIter, Display)]
#[serde(tag = "type", content = "params")]
#[strum(serialize_all = "UPPERCASE")]
#[allow(clippy::upper_case_acronyms)]
pub enum Gate {
    H(usize),
    X(usize),
    Y(usize),
    Z(usize),
    T(usize),
    S(usize),
    CNOT(usize, usize),
    CZ(usize, usize),
    RX(usize, f64),
    RY(usize, f64),
    RZ(usize, f64),
    CCNOT(usize, usize, usize),
    MEASURE(MeasureParams),
    /// Project qubit to |0⟩ (Phase C1).
    RESET(usize),
    /// Classically controlled single gate (Phase C1).
    IF(IfParams),
}

impl Gate {
    /// Maps gates to float identifiers for the STARK execution-trace constraint selector.
    pub fn to_stark_id(&self) -> Option<f64> {
        match self {
            Gate::X(_) => Some(1.0),
            Gate::Y(_) => Some(2.0),
            Gate::Z(_) => Some(3.0),
            Gate::H(_) => Some(4.0),
            Gate::S(_) => Some(5.0),
            Gate::T(_) => Some(6.0),
            Gate::CNOT(..) => Some(7.0),
            Gate::CZ(..) => Some(8.0),
            Gate::CCNOT(..) => Some(9.0),
            Gate::RX(..) => Some(10.0),
            Gate::RY(..) => Some(11.0),
            Gate::RZ(..) => Some(12.0),
            Gate::MEASURE(_) | Gate::RESET(_) | Gate::IF(_) => None,
        }
    }

    /// Extracts supplementary execution payload fields for the STARK 10-column chunk format.
    /// Returns `(ctrl_active, p_cos, p_sin)` — aligned with the `wqc-stark-core` ingest spec.
    pub fn to_stark_payload(&self, is_control_active: bool) -> (f64, f64, f64) {
        match self {
            Gate::CNOT(..) | Gate::CZ(..) | Gate::CCNOT(..) => {
                (if is_control_active { 1.0 } else { 0.0 }, 1.0, 0.0)
            }
            Gate::RX(_, theta) | Gate::RY(_, theta) | Gate::RZ(_, theta) => {
                // `(ctrl_active, p_cos, p_sin)` — callers take `(_, p_cos, p_sin)`.
                let (sin, cos) = crate::fmath::sin_cos(theta / 2.0);
                (0.0, cos, sin)
            }
            _ => (0.0, 1.0, 0.0),
        }
    }
}

/// Bond-truncated MPS TN state (default contraction backend).
pub use crate::tn::MpsState as QuantumRegister;

pub struct Circuit {
    pub qubit_count: usize,
    pub gates: Vec<Gate>,
}

impl Circuit {
    pub fn new(qubit_count: usize) -> Self {
        Self {
            qubit_count,
            gates: Vec::new(),
        }
    }

    /// Appends a gate after bound checking (replaces panicking `assert!`).
    pub fn add(&mut self, gate: Gate) -> Result<(), EngineError> {
        match &gate {
            // 1-qubit gates
            Gate::H(t) | Gate::X(t) | Gate::Y(t) | Gate::Z(t) | Gate::T(t) | Gate::S(t) => {
                if *t >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *t,
                        limit: self.qubit_count,
                    });
                }
            }
            // 1-qubit rotation gates
            Gate::RX(t, _) | Gate::RY(t, _) | Gate::RZ(t, _) => {
                if *t >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *t,
                        limit: self.qubit_count,
                    });
                }
            }
            // 2-qubit gates
            Gate::CNOT(c, t) | Gate::CZ(c, t) => {
                if *c >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *c,
                        limit: self.qubit_count,
                    });
                }
                if *t >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *t,
                        limit: self.qubit_count,
                    });
                }
            }
            Gate::CCNOT(c1, c2, t) => {
                if *c1 >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *c1,
                        limit: self.qubit_count,
                    });
                }
                if *c2 >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *c2,
                        limit: self.qubit_count,
                    });
                }
                if *t >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *t,
                        limit: self.qubit_count,
                    });
                }
            }
            Gate::MEASURE(spec) => {
                if spec.qubit >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: spec.qubit,
                        limit: self.qubit_count,
                    });
                }
            }
            Gate::RESET(q) => {
                if *q >= self.qubit_count {
                    return Err(EngineError::QubitIndexOutOfBounds {
                        index: *q,
                        limit: self.qubit_count,
                    });
                }
            }
            Gate::IF(params) => {
                if params.value > 1 {
                    return Err(EngineError::ExecutionFailed(
                        "IF value must be 0 or 1".into(),
                    ));
                }
                self.add(*params.gate.clone())?;
            }
        }
        self.gates.push(gate);
        Ok(())
    }

    /// Executes the circuit while capturing the 11-column STARK trace via the TN executor.
    pub fn execute_with_trace(&self, register: &mut QuantumRegister) -> Result<Vec<f64>, String> {
        if self.qubit_count != register.qubit_count {
            return Err("Register/circuit qubit count mismatch".to_string());
        }

        crate::tn::trace::execute_with_trace(self.qubit_count, &self.gates, register)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod trace_tests {
    use super::{Circuit, ContractionWorkspace, Gate};
    use wqc_stark_engine::trace_spec::TRACE_WIDTH;

    fn trace_at(trace: &[f64], row: usize, col: usize) -> f64 {
        trace[row * TRACE_WIDTH + col]
    }

    fn assert_approx_eq(a: f64, b: f64) {
        let diff = (a - b).abs();
        assert!(
            diff < 1e-12,
            "assert_approx_eq failed: left={a} right={b} diff={diff}"
        );
    }

    #[test]
    fn empty_circuit_emits_terminal_trace_row() {
        let mut workspace = ContractionWorkspace::try_allocate(3, 30).expect("allocate");
        let circuit = Circuit::new(3);
        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");
        assert_eq!(
            trace.len(),
            11,
            "empty circuit should emit one 11-column boundary row"
        );
    }

    #[test]
    fn h_gate_trace_has_expected_fields() {
        let mut workspace = ContractionWorkspace::try_allocate(1, 1).expect("allocate");
        let mut circuit = Circuit::new(1);
        circuit.add(Gate::H(0)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        // 1 gate => 3 rows (pre, post, terminal)
        assert_eq!(trace.len(), 3 * TRACE_WIDTH);

        // Pre-gate snapshot row
        assert_approx_eq(trace_at(&trace, 0, 0), 4.0); // H gate id
        assert_approx_eq(trace_at(&trace, 0, 9), 0.0); // target qubit
        assert_approx_eq(trace_at(&trace, 0, 5), 1.0); // v0_re for |0>

        // Post/terminal amplitudes are AIR-exact fixed-point (inv_sqrt2 → 7071/10000),
        // not raw f64 1/√2, so the host twin of QuantumExecutionAir stays air_sum=0.
        let inv_sqrt2_fp = 7071.0 / wqc_stark_engine::FIXED_POINT_SCALE;
        // Post-gate row
        assert_approx_eq(trace_at(&trace, 1, 0), 0.0);
        assert_approx_eq(trace_at(&trace, 1, 9), 0.0);
        assert_approx_eq(trace_at(&trace, 1, 5), inv_sqrt2_fp);
        assert_approx_eq(trace_at(&trace, 1, 7), inv_sqrt2_fp);

        // Terminal boundary row
        assert_approx_eq(trace_at(&trace, 2, 0), 0.0);
        assert_approx_eq(trace_at(&trace, 2, 9), 0.0);
        assert_approx_eq(trace_at(&trace, 2, 5), inv_sqrt2_fp);
        assert_approx_eq(trace_at(&trace, 2, 7), inv_sqrt2_fp);
    }

    #[test]
    fn cnot_with_control_zero_has_ctrl_active_zero() {
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::CNOT(0, 1)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        // 1 gate => 3 rows
        assert_eq!(trace.len(), 3 * TRACE_WIDTH);

        // Pre-gate snapshot row (before applying CNOT on |00>)
        assert_approx_eq(trace_at(&trace, 0, 0), 7.0); // CNOT gate id
        assert_approx_eq(trace_at(&trace, 0, 1), 0.0); // ctrl_active must be 0
        assert_approx_eq(trace_at(&trace, 0, 9), 1.0); // target qubit
        assert_approx_eq(trace_at(&trace, 0, 5), 1.0); // target v0_re for |00>
        assert_approx_eq(trace_at(&trace, 0, 7), 0.0); // target v1_re
    }

    #[test]
    fn cnot_with_control_one_discretizes_ctrl_active_to_one() {
        // Prepare control=1 by applying X on control qubit 0: |00> -> |01>, then CNOT(0,1): |01> -> |11>
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::X(0)).expect("add gate");
        circuit.add(Gate::CNOT(0, 1)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        // 2 gates => 5 rows
        assert_eq!(trace.len(), 5 * TRACE_WIDTH);

        // Pre-gate snapshot row for CNOT is row=2
        assert_approx_eq(trace_at(&trace, 2, 0), 7.0); // CNOT
        assert_approx_eq(trace_at(&trace, 2, 1), 1.0); // ctrl_active must be 1 (marginal prob = 1.0)
        assert_approx_eq(trace_at(&trace, 2, 9), 1.0); // target qubit
        assert_approx_eq(trace_at(&trace, 2, 5), 1.0); // target v0_re (target=0) for |01>
        assert_approx_eq(trace_at(&trace, 2, 7), 0.0); // target v1_re (target=1)

        // Terminal boundary row (after CNOT -> |11>, target qubit=1 => v0_re=0, v1_re=1)
        assert_approx_eq(trace_at(&trace, 4, 0), 0.0); // boundary
        assert_approx_eq(trace_at(&trace, 4, 9), 1.0);
        assert_approx_eq(trace_at(&trace, 4, 5), 0.0);
        assert_approx_eq(trace_at(&trace, 4, 7), 1.0);
    }

    #[test]
    fn cnot_control_half_probability_sets_ctrl_active_zero() {
        // H on control qubit => marginal control probability = 0.5, and we use strict `> 0.5` discretization.
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::H(0)).expect("add gate");
        circuit.add(Gate::CNOT(0, 1)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        // 2 gates => 5 rows; CNOT pre-gate snapshot is row=2
        assert_approx_eq(trace_at(&trace, 2, 0), 7.0); // CNOT
        assert_approx_eq(trace_at(&trace, 2, 1), 0.0); // ctrl_active should be 0 for prob == 0.5
    }

    #[test]
    fn cz_gate_trace_uses_gate_id_eight_and_discrete_control() {
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::X(0)).expect("add gate");
        circuit.add(Gate::CZ(0, 1)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        assert_eq!(trace.len(), 5 * TRACE_WIDTH);
        assert_approx_eq(trace_at(&trace, 2, 0), 8.0); // CZ gate id (pre-gate row)
        assert_approx_eq(trace_at(&trace, 2, 1), 1.0); // ctrl_active discretized to 1
    }

    #[test]
    fn ccnot_gate_trace_uses_gate_id_nine_and_dual_controls() {
        let mut workspace = ContractionWorkspace::try_allocate(3, 3).expect("allocate");
        let mut circuit = Circuit::new(3);
        circuit.add(Gate::X(0)).expect("add gate");
        circuit.add(Gate::X(1)).expect("add gate");
        circuit.add(Gate::CCNOT(0, 1, 2)).expect("add gate");

        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");

        assert_eq!(trace.len(), 7 * TRACE_WIDTH);
        assert_approx_eq(trace_at(&trace, 4, 0), 9.0); // CCNOT pre-gate row
        assert_approx_eq(trace_at(&trace, 4, 1), 1.0); // ctrl_active
        assert_approx_eq(trace_at(&trace, 4, 2), 1.0); // ctrl_active_2
        assert_approx_eq(trace_at(&trace, 4, 9), 2.0); // target qubit
    }

    #[test]
    fn executor_traces_satisfy_stark_air_for_h_and_cnot() {
        use p3_field::PrimeField32;
        use wqc_stark_engine::evaluate_execution_trace;

        let cases: Vec<(&str, Vec<Gate>)> = vec![
            ("h", vec![Gate::H(0)]),
            ("h_h_x_basis", vec![Gate::H(0), Gate::H(0)]),
            (
                "rx_rx_y_basis",
                vec![
                    Gate::RX(0, std::f64::consts::FRAC_PI_2),
                    Gate::RX(0, -std::f64::consts::FRAC_PI_2),
                ],
            ),
            ("rx_pi2", vec![Gate::RX(0, std::f64::consts::FRAC_PI_2)]),
            ("ry_pi2", vec![Gate::RY(0, std::f64::consts::FRAC_PI_2)]),
            ("rz_pi2", vec![Gate::RZ(0, std::f64::consts::FRAC_PI_2)]),
            // Entangled control: independent max-prob subspace picks can flip across RX.
            (
                "bell_rx0",
                vec![Gate::H(0), Gate::CNOT(0, 1), Gate::RX(0, 0.3)],
            ),
            (
                "keepalive_like",
                vec![
                    Gate::H(0),
                    Gate::RX(1, -0.7),
                    Gate::CNOT(0, 1),
                    Gate::RY(0, 0.3),
                    Gate::RZ(1, std::f64::consts::FRAC_PI_4),
                    Gate::CZ(0, 1),
                ],
            ),
            ("y", vec![Gate::Y(0)]),
            ("s", vec![Gate::S(0)]),
            ("t", vec![Gate::T(0)]),
            ("h_t", vec![Gate::H(0), Gate::T(0)]),
            ("h_s", vec![Gate::H(0), Gate::S(0)]),
            ("rx_pi", vec![Gate::RX(0, std::f64::consts::PI)]),
            (
                "ry_3pi2",
                vec![Gate::RY(0, 3.0 * std::f64::consts::PI / 2.0)],
            ),
            (
                "rz_neg_pi2",
                vec![Gate::RZ(0, -std::f64::consts::FRAC_PI_2)],
            ),
            ("rx_pi8", vec![Gate::RX(0, std::f64::consts::PI / 8.0)]),
            ("cnot_inactive", vec![Gate::CNOT(0, 1)]),
            ("h_ccnot_devnet", vec![Gate::H(0), Gate::CCNOT(0, 1, 2)]),
        ];

        for (name, gates) in cases {
            let qubits = gates
                .iter()
                .map(|gate| match gate {
                    Gate::CCNOT(_, _, t) | Gate::CNOT(_, t) | Gate::CZ(_, t) => *t + 1,
                    Gate::X(t)
                    | Gate::Y(t)
                    | Gate::Z(t)
                    | Gate::H(t)
                    | Gate::S(t)
                    | Gate::T(t)
                    | Gate::RX(t, _)
                    | Gate::RY(t, _)
                    | Gate::RZ(t, _) => *t + 1,
                    Gate::MEASURE(_) | Gate::RESET(_) | Gate::IF(_) => 1,
                })
                .max()
                .unwrap_or(1);

            let mut workspace =
                ContractionWorkspace::try_allocate(qubits, qubits).expect("allocate");
            let mut circuit = Circuit::new(qubits);
            for gate in gates {
                circuit.add(gate).expect("add gate");
            }

            let trace = circuit
                .execute_with_trace(workspace.register_mut())
                .expect("trace");

            let air_sum = evaluate_execution_trace(&trace)
                .unwrap_or_else(|| panic!("{name}: trace should expand to AIR"));
            assert_eq!(
                air_sum.as_canonical_u32(),
                0,
                "{name}: executor trace should satisfy AIR constraints"
            );
        }
    }

    /// Keepalive angles include π/2 and 3π/2. On one qubit those two rotations
    /// are a full turn (-I). Dropping the AIR snapshot after that turn makes
    /// the terminal row fail the identity link (`air_sum = 4·scale²`).
    #[test]
    fn full_turn_after_pauli_satisfies_air() {
        use p3_field::PrimeField32;
        use wqc_stark_engine::evaluate_execution_trace;

        let half = std::f64::consts::FRAC_PI_2;
        let three_half = 3.0 * std::f64::consts::PI / 2.0;
        let cases = [
            vec![Gate::Y(0), Gate::RX(0, half), Gate::RX(0, three_half)],
            vec![Gate::Y(0), Gate::RY(0, half), Gate::RY(0, three_half)],
            vec![Gate::X(0), Gate::RZ(0, half), Gate::RZ(0, three_half)],
            vec![Gate::Y(0), Gate::H(0), Gate::H(0)],
        ];
        for gates in cases {
            let mut workspace = ContractionWorkspace::try_allocate(1, 1).expect("allocate");
            let mut circuit = Circuit::new(1);
            for gate in &gates {
                circuit.add(gate.clone()).expect("add");
            }
            let trace = circuit
                .execute_with_trace(workspace.register_mut())
                .expect("trace");
            let air_sum = evaluate_execution_trace(&trace).expect("expand");
            assert_eq!(
                air_sum.as_canonical_u32(),
                0,
                "{gates:?}: air_sum={}",
                air_sum.as_canonical_u32()
            );
        }
    }

    /// CZ must keep |01>. Reversed control (CZ(1, 0)) used to drop that column
    /// and return a statevector whose norm was 1/2 or 0.
    #[test]
    fn cz_reversed_control_preserves_superposition() {
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        circuit.add(Gate::H(0)).expect("h");
        circuit.add(Gate::CZ(1, 0)).expect("cz");
        circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");
        let sv = workspace
            .register_mut()
            .contract_to_statevector()
            .expect("sv");
        let norm: f64 = sv.iter().map(|a| a.norm_sqr()).sum();
        assert!((norm - 1.0).abs() < 1e-9, "norm {norm} sv={sv:?}");
        let inv = 1.0 / 2.0f64.sqrt();
        assert!((sv[0].re - inv).abs() < 1e-9 && sv[0].im.abs() < 1e-9);
        assert!((sv[1].re - inv).abs() < 1e-9 && sv[1].im.abs() < 1e-9);
        assert!(sv[2].norm_sqr() < 1e-18 && sv[3].norm_sqr() < 1e-18);
    }

    /// CNOT(1, 0), CZ(0, 1), RX(0, π/2), CZ(1, 0). The last CZ has reversed
    /// control. The old tensor zeroed |01|, so this slice finished at norm 1/2
    /// while `air_sum` stayed 0.
    #[test]
    fn reversed_cz_after_rx_keeps_norm_and_air() {
        use p3_field::PrimeField32;
        use wqc_stark_engine::evaluate_execution_trace;

        let gates = [
            Gate::CNOT(1, 0),
            Gate::CZ(0, 1),
            Gate::RX(0, std::f64::consts::FRAC_PI_2),
            Gate::CZ(1, 0),
        ];
        let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
        let mut circuit = Circuit::new(2);
        for gate in &gates {
            circuit.add(gate.clone()).expect("add");
        }
        let trace = circuit
            .execute_with_trace(workspace.register_mut())
            .expect("trace");
        let air_sum = evaluate_execution_trace(&trace).expect("expand");
        assert_eq!(
            air_sum.as_canonical_u32(),
            0,
            "air_sum={}",
            air_sum.as_canonical_u32()
        );
        let sv = workspace
            .register_mut()
            .contract_to_statevector()
            .expect("sv");
        let norm: f64 = sv.iter().map(|a| a.norm_sqr()).sum();
        assert!((norm - 1.0).abs() < 1e-6, "norm {norm} sv={sv:?}");
    }

    #[test]
    fn keepalive_gate_pairs_keep_norm_and_air() {
        use p3_field::PrimeField32;
        use wqc_stark_engine::evaluate_execution_trace;

        let angles = [
            std::f64::consts::PI / 8.0,
            std::f64::consts::FRAC_PI_4,
            std::f64::consts::FRAC_PI_2,
            -std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            3.0 * std::f64::consts::PI / 2.0,
            0.3,
            -0.7,
        ];
        let mut catalog = Vec::new();
        for q in 0..2usize {
            catalog.push(Gate::H(q));
            catalog.push(Gate::X(q));
            catalog.push(Gate::Y(q));
            catalog.push(Gate::Z(q));
            catalog.push(Gate::S(q));
            catalog.push(Gate::T(q));
            for angle in angles {
                catalog.push(Gate::RX(q, angle));
                catalog.push(Gate::RY(q, angle));
                catalog.push(Gate::RZ(q, angle));
            }
        }
        catalog.push(Gate::CNOT(0, 1));
        catalog.push(Gate::CNOT(1, 0));
        catalog.push(Gate::CZ(0, 1));
        catalog.push(Gate::CZ(1, 0));

        let mut rng = 1u64;
        let mut samples: Vec<Vec<Gate>> = Vec::new();
        let n = catalog.len();
        for a in 0..n {
            for b in 0..n {
                samples.push(vec![catalog[a].clone(), catalog[b].clone()]);
            }
        }
        for depth in [3usize, 4] {
            for _ in 0..2_000 {
                let mut gates = Vec::with_capacity(depth);
                for _ in 0..depth {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    gates.push(catalog[rng as usize % n].clone());
                }
                samples.push(gates);
            }
        }

        for gates in &samples {
            let mut workspace = ContractionWorkspace::try_allocate(2, 2).expect("allocate");
            let mut circuit = Circuit::new(2);
            for gate in gates {
                circuit.add(gate.clone()).expect("add");
            }
            let trace = circuit
                .execute_with_trace(workspace.register_mut())
                .unwrap_or_else(|e| panic!("{gates:?}: {e}"));
            let air_sum = evaluate_execution_trace(&trace).expect("expand");
            assert_eq!(
                air_sum.as_canonical_u32(),
                0,
                "{gates:?}: air_sum={}",
                air_sum.as_canonical_u32()
            );
            let sv = workspace
                .register_mut()
                .contract_to_statevector()
                .expect("sv");
            let norm: f64 = sv.iter().map(|a| a.norm_sqr()).sum();
            assert!((norm - 1.0).abs() < 1e-6, "{gates:?}: norm {norm}");
        }
    }
}

#[cfg(test)]
mod gate_serde_tests {
    use super::{Gate, MeasureParams};

    #[test]
    fn measure_gate_deserializes_uppercase_type_tag() {
        let json = r#"{"type":"MEASURE","params":{"qubit":0,"cbit":1}}"#;
        let gate: Gate = serde_json::from_str(json).expect("deserialize MEASURE");
        assert_eq!(gate, Gate::MEASURE(MeasureParams { qubit: 0, cbit: 1 }));
    }

    #[test]
    fn measure_gate_serializes_uppercase_type_tag() {
        let gate = Gate::MEASURE(MeasureParams { qubit: 0, cbit: 1 });
        let json = serde_json::to_string(&gate).expect("serialize MEASURE");
        assert!(json.contains(r#""type":"MEASURE""#));
    }
}

#[cfg(test)]
mod hash_tests {
    use super::{calculate_complex_result_hash, format_go_complex_result_json, ComplexResult};

    #[test]
    fn complex_result_json_uses_go_integer_style() {
        let json = format_go_complex_result_json(&ComplexResult {
            real: 0.0,
            imag: 1.0,
        });
        assert_eq!(json, r#"{"real":0.0,"imag":1.0}"#);
    }

    #[test]
    fn snap_collapses_cpu_and_gpu_incident_amplitudes() {
        use super::{snap_amplitude_component, snap_complex_result};
        let gpu = snap_complex_result(ComplexResult {
            real: 0.4999999701976776,
            imag: -0.4999999701976776,
        });
        let cpu = snap_complex_result(ComplexResult {
            real: 0.5000000000000001,
            imag: -0.5000000000000001,
        });
        assert_eq!(gpu, cpu);
        assert_eq!(gpu.real, 0.5);
        assert_eq!(gpu.imag, -0.5);
        assert_eq!(
            calculate_complex_result_hash(&gpu),
            calculate_complex_result_hash(&cpu)
        );
        assert_eq!(
            snap_amplitude_component(gpu.real),
            gpu.real,
            "snap is stable on the published grid"
        );
        assert_eq!(snap_amplitude_component(gpu.imag), gpu.imag);
    }

    #[test]
    fn complex_result_hash_matches_orchestrator_for_zero_imag() {
        let hash = calculate_complex_result_hash(&ComplexResult {
            real: 0.7071067811865475,
            imag: 0.0,
        });
        // SHA3-256 of `{"real":0.7071067811865475,"imag":0.0}` — imag must be `0.0`, not `0`.
        assert_eq!(
            hash,
            "ee10cd493b1b6773f6e947b471b3fc8c94009eac7ac09d189e64ead838dfc0d5"
        );
    }
}
