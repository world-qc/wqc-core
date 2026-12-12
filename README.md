# wqc-core (The Engine)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Status: Beta](https://img.shields.io/badge/Status-Beta-orange.svg)]()
[![CI](https://github.com/world-qc/wqc-core/actions/workflows/ci.yml/badge.svg)](https://github.com/world-qc/wqc-core/actions/workflows/ci.yml)
[![API Reference](https://img.shields.io/badge/API-Reference-blue)](https://world-qc.github.io/wqc-docs/core/)

`wqc-core` is the computational heart of the World Quantum Computer (WQC) protocol.
It is a Rust quantum circuit executor optimized for **Decentralized Proof of Useful Work (D-PoUW)**:
each slice is contracted as a **tensor network** (default: MPS at the χ the task names), then proven with a zk-STARK.

## Role in the WQC pipeline

```
client → wqc-orchestrator → wqc-node → wqc-core (this repo)
```

In production, **[`wqc-node`](https://github.com/world-qc/wqc-node)** on the same host
starts this process and calls its HTTP API for each slice. Direct `/compute` access is
for local development, integration tests, and debugging — not for end-user clients.

This crate is not released on its own, and its crate version is not maintained.
It ships inside the [`wqc-miner`](https://github.com/world-qc/wqc-miner) release,
whose notes name the `wqc-core` commit each build used.

Swarm slice delivery (orchestrator split → libp2p dispatch → one core instance per slice)
is described in [wqc-docs `spec/architecture-current.md` §3](https://github.com/world-qc/wqc-docs/blob/main/spec/architecture-current.md#3-task-lifecycle)
(cut, dispatch, compute). MPI-style in-core state sharding is not a whitepaper goal.

## Key Features

- **Tensor-network execution**: Gate-by-gate MPS contraction with SVD splits at the task's χ (`O(N · χ²)` memory).
- **zk-STARK D-PoUW**: Plonky3 uni-STARK over the execution trace (`wqc-stark-engine`); no re-execution on verify.
- **Compact-register slices**: Width `qubit_count = N − |assignments|`; scalar output = ⟨0…0|ψ⟩ amplitude.
- **Gate set**: H, X, Y, Z, T, S, CNOT, CZ, RX, RY, RZ, CCNOT, terminal Z-basis **MEASURE**, mid-circuit **RESET** and classical **IF**.
- **Output modes**: `statevector_scalar` (default), `sample_counts` (seed-bound histograms, Qiskit bitstring order), and `expectation` (Pauli observables; no `MEASURE` gates).
- **Public-input binding**: `circuit_id`, `sub_task_id`, `node_id`, `slice_id`, `output_result_hash`, plus `measurement_spec_hash` and `security_level` when the proof binds them.
- **Exact MPS**: Per-task `mps_max_bond_dim` is the χ the circuit needs and is used as sent. A sweep that would truncate fails (`mps bond exceeded chi`) instead of returning an approximate result.
- **WebGPU MPS kernels**: `--features webgpu`, `WQC_TN_BACKEND=webgpu` (see `doc/tn-engine.md`).
- **WorkReport metrics**: `trace_rows`, `gate_count`, `compute_wall_ms`, `prove_wall_ms`, `proof_bytes`, plus `tn_backend` and `vram_peak_bytes` on the WebGPU path — forwarded upstream for gas settlement.

## Upcoming

- Physical QPU proxy.
- On-chain economic layer (orchestrator / L2).

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `WQC_MPS_MAX_BOND_DIM` | `512` | This node's χ limit. A task asking for more is refused (`400`); a task naming no χ runs at 128 |
| `WQC_TN_BACKEND` | `cpu` | `webgpu` offloads 1q/merge kernels (needs `--features webgpu`) |
| `WQC_CONNECTION_MODE` | `uds` | `uds` (Unix socket) or `tcp` |
| `WQC_SOCKET_PATH` | `/var/run/wqc-core.sock` | Unix socket path when `WQC_CONNECTION_MODE=uds` |
| `WQC_CORE_TCP_HOST` | `0.0.0.0` | IP address to listen on when `WQC_CONNECTION_MODE=tcp` (the miner on Windows passes `127.0.0.1`) |
| `WQC_CORE_TCP_PORT` | `3000` | TCP port when `WQC_CONNECTION_MODE=tcp` |
| `WQC_MAX_MEMORY_GB` | (unset) | PCS memory budget (GiB); unset disables the gate |
| `WQC_PCS_MEMORY_POLICY` | `refuse` | `refuse` (fail prove) or `spill` (auto-lower Mmcs chunk) when over budget. Exposed to nodes via `GET /sysinfo` → `pcs_memory_policy` for open-call bid eligibility. |
| `WQC_PCS_MMCS_GROUP_CHUNK` | `24` | Mmcs group chunk size for leaf/agg PCS prove (time vs wire trade-off) |
| `WQC_SV_STARK_V2` | on | `0`, `false` or `off`: do not prove v2 (sv-stark) leaves. `/sysinfo` then reports no `sv_seconds_per_row`, so the node does not advertise them |
| `WQC_SV_DYNAMIC` | on | `0`, `false` or `off`: report `sv_dynamic: false`, so the node does not advertise mid-circuit v2 leaves (capability bit 6) while still proving terminal ones |
| `WQC_SV_THREADS` | all cores | Threads v2 leaves prove on (their own pool; the global pool stays at `RAYON_NUM_THREADS`) |
| `WQC_GEMM_THREADS` | all cores | Threads the CPU contraction's GEMM runs on (its own pool; the sums are the same bits on any count) |
| `RAYON_NUM_THREADS` | `1` | Worker threads for prove (lower on memory-constrained hosts) |

Memory per slice: `≈ N · χ² · 32` bytes, at the χ the task names.

On Windows, `WQC_CONNECTION_MODE=uds` is unsupported; the process falls back to TCP automatically.

## API Reference

[`openapi/openapi.yaml`](openapi/openapi.yaml) is the source of truth for request and
response JSON. A rendered reference is published at
<https://world-qc.github.io/wqc-docs/core/>. The table below is an index only.

The spec's `info.version` counts changes to this contract on its own: bump the
minor version when a request or response field, route or status changes, and the
patch version when only the descriptions do. Bump it in the same PR.

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/compute` | Contract slice + generate STARK proof |
| `POST` | `/leaf_pcs` | Build leaf PCS bundle from an existing leaf STARK proof |
| `POST` | `/verify` | Stateless STARK verification |
| `GET` | `/gates` | Supported gate names (feature discovery) |
| `GET` | `/sysinfo` | Host RAM / CPU snapshot + TN backend + PCS memory policy + optional `vram_budget_bytes` (WebGPU) |
| `GET` | `/health` | Liveness probe polled by `wqc-node` |

A request body over 16 MiB gets `413 Payload Too Large`. That is twice the orchestrator's
8 MiB submission limit, because a dispatch adds the contraction tree and site order to the
circuit. `/leaf_pcs` and `/verify` carry a leaf proof in base64 and take up to 48 MiB: a
result carries at most 32 MiB.

There is no auth layer. No CORS headers are sent, and a request that carries an `Origin`
header gets `403 Forbidden`: the node, the miner and the orchestrator send none, and a
browser does, even from a page that rebinds its own name to the loopback. This API is for `wqc-node` on the same host; do not expose it to a
network. The default transport is a **Unix domain socket**. When
`WQC_CONNECTION_MODE=tcp`, the process binds `WQC_CORE_TCP_HOST` (**`0.0.0.0`**, all
interfaces, by default, for containers) with no TLS or auth; outside a container, pass
`127.0.0.1`.

## Payload semantics

JSON field types and required keys live in [`openapi/openapi.yaml`](openapi/openapi.yaml).
The notes below document **behavior that schemas alone cannot express** — validation
rules, cross-process normalization, and proof-binding edge cases specific to this process.

Gate grammar, measurement rules, `output_mode`, `counts` key order, determinism, and
scale limits are normative in
[wqc-docs `spec/circuit-payload.md`](https://github.com/world-qc/wqc-docs/blob/main/spec/circuit-payload.md).
They apply to the whole pipeline, not just this process.

**Gate `params` shape**: single-parameter gates (`H`, `X`, `Y`, `Z`, `T`, `S`, `RESET`)
take a **bare integer** here, not a one-element array — `{"type": "H", "params": [0]}` is
a `400`. Circuits submitted to the orchestrator may use `[0]`; `wqc-node` flattens
one-element arrays (`normalize_gate_params`), including inside `IF.params.gate`, before
calling `/compute`. Do not post a client payload to `/compute` unchanged.

**Unknown fields are ignored**, so `wqc-node` may send extra keys such as
`parent_task_id` or `required_votes`.

**`security_level`**: orchestrator tier (`low`, `normal`, `high`, `ultra`) copied onto
each slice. It selects the FRI query ladder for leaf prove/verify and is bound into STARK
public inputs when non-empty. Empty or absent uses the engine default (40 queries). See
[wqc-docs `spec/zk-STARK.md` §5.1](https://github.com/world-qc/wqc-docs/blob/main/spec/zk-STARK.md).

**`noise_model`**: optional depolarizing / readout noise for `sample_counts`, drawn per
shot: a noisy circuit is sampled one shot at a time on the dense state (at most 20 qubits),
whether it measures mid-circuit or only at the end. A model with neither field set is no
noise. Noise is **not bound into the STARK**; a noisy run downgrades
distribution binding to unbound. Treat as simulation/research, not verifiable production.
See [circuit-payload.md §6](https://github.com/world-qc/wqc-docs/blob/main/spec/circuit-payload.md).

**Sampling strategy**: terminal `MEASURE` uses full statevector projection. Mid-circuit
semantics (`RESET`, `IF`, or a unitary after the first `MEASURE`) switch to trajectory
sampling, which this process caps at `qubit_count ≤ 20`. Multi-slice `sample_counts` is
not supported; use single-slice or small circuits.

**`distribution_proof`** reports how strongly the transcript binds the sampled
distribution. `unitary_trace_only` means quorum still relies on the canonical counts
hash under the shared seed. The `*_linked_*` schemes are derived by the orchestrator, not
returned here.

**`complex_result`** is always present, even in `sample_counts` and `expectation`
modes: it is the amplitude at computational basis |0…0⟩ on free wires after TN
contraction.

**`/verify` is a local convenience path.** Consensus verification of worker proofs runs
in the orchestrator through `libwqc_stark_verifier` (FFI), not here.

**`pcs_memory_policy`** in `/sysinfo` mirrors this process's `WQC_PCS_MEMORY_POLICY`.
`wqc-node` requires `spill` before bidding on PCS open calls.

**Error bodies are `text/plain`**, except `/verify`, which returns a JSON
`VerifyResponse` on `403`. There is no `503` path and no `memory_cost_kb` request field.

**X/Y basis** helpers live in `src/basis.rs`; reference payloads are under
[`wqc-docs/examples/circuits/`](https://github.com/world-qc/wqc-docs/tree/main/examples/circuits).

## Testing

```bash
cargo test --release --locked          # CI suite, Plonky3 STARK prove/verify roundtrips included
cargo test --release --locked -- --ignored   # Timing and GPU measurements (local)
```

GitHub Actions runs the fast release suite only (`timeout-minutes: 45`). Heavy STARK
proves are `#[ignore]` — same policy as `wqc-stark-engine`. Before opening a pull request,
also run the full check list in [CONTRIBUTING.md](CONTRIBUTING.md) (`cargo test --locked`
without `--release` is acceptable for faster local iteration).

## Documentation

- [`doc/tn-engine.md`](doc/tn-engine.md) — MPS backend, χ configuration, execution flow
- [`doc/trace-spec.md`](doc/trace-spec.md) — STARK trace columns (v2, `TRACE_WIDTH = 11`)
- [wqc-docs `spec/architecture-current.md`](https://github.com/world-qc/wqc-docs/blob/main/spec/architecture-current.md) — live swarm topology and task lifecycle
- [wqc-docs `spec/circuit-payload.md`](https://github.com/world-qc/wqc-docs/blob/main/spec/circuit-payload.md) — shared payload semantics
- [wqc-docs `spec/zk-STARK.md`](https://github.com/world-qc/wqc-docs/blob/main/spec/zk-STARK.md) — proof system and verification
- [`wqc-stark-engine`](https://github.com/world-qc/wqc-stark-engine) — AIR prover/verifier crate this process calls

## Requirements

- **Rust**: 1.95+ (see `AGENTS.md`)
- **Build layout**: clone [`wqc-stark-engine`](https://github.com/world-qc/wqc-stark-engine) as a **sibling** directory (`../wqc-stark-engine/`). `Cargo.toml` `[patch]` uses the local checkout; see [CONTRIBUTING.md](CONTRIBUTING.md).
- **RAM**: Scales with circuit size; [`wqc-miner`](https://github.com/world-qc/wqc-miner) caps host usage via `max_memory_gb` in [`settings.toml`](https://github.com/world-qc/wqc-miner/blob/main/settings.toml.example). MPS results are exact: a task names the χ it needs, up to 512, and a sweep that would exceed it fails. `WQC_MPS_MAX_BOND_DIM` lowers this node's limit; tasks above it are refused and go to other nodes (see [`doc/tn-engine.md`](doc/tn-engine.md))
- **Key deps**: `nalgebra` (SVD), `wqc-stark-engine` (Plonky3), `axum`, `sha3`

### Quick start

```bash
git clone https://github.com/world-qc/wqc-core.git
git clone https://github.com/world-qc/wqc-stark-engine.git   # sibling: ../wqc-stark-engine
cd wqc-core && cargo build && cargo run
# curl --unix-socket /var/run/wqc-core.sock http://localhost/health
```

One concurrent `/compute` per process is recommended; the node orchestrates single-task execution per core instance.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, coding guidelines, and the pull request process.

## License

GNU General Public License v3.0 (GPLv3). See `LICENSE`.
