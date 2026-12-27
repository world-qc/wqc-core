//! Tensor-network contraction engine for `wqc-core`.
//!
//! Default backend: bond-truncated MPS (`O(N · χ²)` memory). Dense reference backend remains
//! in `dense.rs` for unit tests.

pub mod backend;
pub mod boundary;
pub mod contract;
pub mod dense;
pub mod engine_status;
mod exact;
pub mod gates;
pub mod mps;
mod network;
#[cfg(test)]
mod plan;
pub mod site_order;
pub mod svd_guard;
pub mod trace;
pub mod tree;

#[cfg(feature = "webgpu")]
pub mod gpu;

pub use contract::contract_slice;
pub use engine_status::{tn_engine_status, vram_budget_bytes_for_sysinfo};
pub use gates::resolve_bond_dim;
pub use mps::MpsState;
#[cfg(test)]
pub(crate) use network::measured_peak as network_measured_peak;
pub use network::tn_rates;
