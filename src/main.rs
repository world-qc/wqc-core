#![deny(unused_imports)]
#![allow(dead_code)] // Phase B/C APIs are wired incrementally across modules.

use axum::{extract::DefaultBodyLimit, response::IntoResponse, routing::post, Json, Router};
use colored::*;
#[cfg(unix)]
use hyper_util::rt::{TokioExecutor, TokioIo};
#[cfg(unix)]
use hyper_util::server::conn::auto;
#[cfg(unix)]
use hyper_util::service::TowerToHyperService;
use std::net::SocketAddr;
#[cfg(unix)]
use std::path::Path;
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;
#[cfg(unix)]
use tower::Service;

mod api;
mod basis;
mod cancel;
mod cproof;
mod distribution_proof;
mod engine;
mod expectation;
mod fmath;
mod memory_budget;
mod mid_circuit;
mod noise;
mod proof;
mod sample;
mod sv_leaf;
mod tn;
mod trajectory_proof;

/// The largest request body core reads. The orchestrator accepts a submission of at most
/// 8 MiB (about 100,000 gates of the longest kind) and a dispatch adds the contraction tree
/// and site order to its circuit, so core takes twice that. axum's default is 2 MiB.
const MAX_REQUEST_BYTES: usize = 16 << 20;

/// The largest body of `/leaf_pcs` and `/verify`, which carry a leaf proof as base64. A
/// result carries at most 32 MiB (the node and orchestrator frame limit), so its proof in
/// base64 is under 43 MiB; the rest is a few public inputs. This holds for v1 proofs,
/// whose `sv_state_b64` is empty: the orchestrator asks for a leaf PCS only for v1 leaves
/// (`requestLeafPcs` skips v2 ones). A v2 leaf PCS would add its state and need more.
const MAX_PROOF_REQUEST_BYTES: usize = 48 << 20;

/// Where core listens in TCP mode: `WQC_CORE_TCP_HOST` (an IP address, every
/// interface by default) and `WQC_CORE_TCP_PORT` (3000 by default). A
/// container is reached from outside it; the miner on Windows, where core
/// cannot use a socket file, passes the loopback, so nothing else on the
/// machine's network reaches it.
fn tcp_bind_addr(host: Option<&str>, port: Option<&str>) -> Result<SocketAddr, String> {
    let ip: std::net::IpAddr = match host {
        None => [0, 0, 0, 0].into(),
        Some(h) => h
            .parse()
            .map_err(|e| format!("WQC_CORE_TCP_HOST {h:?} is not an IP address: {e}"))?,
    };
    let port: u16 = match port {
        None => 3000,
        Some(p) => p
            .parse()
            .map_err(|e| format!("WQC_CORE_TCP_PORT {p:?} is not a port: {e}"))?,
    };
    Ok(SocketAddr::new(ip, port))
}

fn app() -> Router {
    Router::new()
        .route("/compute", post(api::handle_compute))
        .route(
            "/verify",
            post(api::handle_verify).layer(DefaultBodyLimit::max(MAX_PROOF_REQUEST_BYTES)),
        )
        .route(
            "/leaf_pcs",
            post(api::handle_leaf_pcs).layer(DefaultBodyLimit::max(MAX_PROOF_REQUEST_BYTES)),
        )
        .route("/gates", axum::routing::get(api::get_supported_gates))
        .route("/sysinfo", axum::routing::get(api::get_system_info))
        .route(
            "/health",
            axum::routing::get(|| async { Json(serde_json::json!({ "status": "UP" })) }),
        )
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .layer(axum::middleware::from_fn(refuse_browsers))
}

/// Refuses any request that carries an `Origin` header. Only the node, the
/// miner and the orchestrator call core, and none of them sends one; a
/// browser does on every POST, including from a page that rebinds its own
/// name to the loopback, which no CORS policy would stop.
async fn refuse_browsers(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    if req.headers().contains_key(axum::http::header::ORIGIN) {
        return axum::http::StatusCode::FORBIDDEN.into_response();
    }
    next.run(req).await
}

#[tokio::main]
async fn main() {
    // Cap Plonky3/rayon nested prove parallelism before the global pool is
    // created. Leaf PCS Keccak paths OOM easily with a wide thread pool.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }

    // --- 1. Read Connection Mode from Environment Variable ---
    // Default to "uds" if the variable is not explicitly set.
    let connection_mode = std::env::var("WQC_CONNECTION_MODE")
        .unwrap_or_else(|_| "uds".to_string())
        .to_lowercase();

    // --- 2. Build the Common Axum Routing Pipeline ---
    let app = app();

    // --- 3. Dynamic Listener Binding based on Configured Mode ---
    #[cfg(not(unix))]
    let connection_mode = if connection_mode == "uds" {
        println!("WQC_CONNECTION_MODE=uds is not supported on Windows; using tcp");
        "tcp".to_string()
    } else {
        connection_mode
    };

    match connection_mode.as_str() {
        #[cfg(unix)]
        "uds" => {
            let socket_path = std::env::var("WQC_SOCKET_PATH")
                .unwrap_or_else(|_| "/var/run/wqc-core.sock".to_string())
                .to_lowercase();

            // Safety: Unlink the socket path if a stale file exists from a previous crash
            if Path::new(&socket_path).exists() {
                std::fs::remove_file(socket_path.clone()).unwrap_or_else(|e| {
                    println!("Warning: Failed to clear stale socket file: {}", e);
                });
            }

            print_core_banner(connection_mode.as_str(), &socket_path);

            // Bind to POSIX system native local stream pipe
            let listener = UnixListener::bind(socket_path).unwrap();
            let mut make_service = app.into_make_service();

            loop {
                let (stream, _remote_addr) = match listener.accept().await {
                    Ok(conn) => conn,
                    Err(_) => continue,
                };
                let tower_service = match make_service.call(()).await {
                    Ok(svc) => svc,
                    Err(_) => continue,
                };
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let hyper_service = TowerToHyperService::new(tower_service);
                    let _ = auto::Builder::new(TokioExecutor::new())
                        .serve_connection(io, hyper_service)
                        .await;
                });
            }
        }
        _ => {
            // Default Fallback: Standard TCP Network Mode
            let host = std::env::var("WQC_CORE_TCP_HOST").ok();
            let port = std::env::var("WQC_CORE_TCP_PORT").ok();
            let addr = match tcp_bind_addr(host.as_deref(), port.as_deref()) {
                Ok(addr) => addr,
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            };

            let url = format!("http://{}", addr);
            print_core_banner(connection_mode.as_str(), &url);

            // Bind over the standard network stack listener
            let listener = TcpListener::bind(addr).await.unwrap();
            axum::serve(listener, app).await.unwrap();
        }
    }
}

fn print_core_banner(mode: &str, addr: &str) {
    // Probing may measure the GPU merge side for up to two minutes on the
    // first webgpu start. Do that before announcing that the core is ready.
    let tn = crate::tn::tn_engine_status();
    println!(
        "{}",
        "============================================================".bright_blue()
    );
    print!("{}", "   ▄▄▄▄▄".bright_cyan());
    println!("  {}", "wqc-core ───".bright_white().bold());
    print!("{}", " ▄█  ".bright_cyan());
    print!("{}", "█".bright_magenta().bold()); // Core nucleus energy
    print!("{}", "  █▄".bright_cyan());
    println!("  {}", "Plonky3 zk-STARKs Engine (Mersenne31)".dimmed());
    println!("{}", " ▀█▄▄█▄▄█▀".bright_cyan());
    println!(
        "{}",
        "============================================================".bright_blue()
    );

    match mode {
        "uds" => {
            println!("  🟢 {:8} {}", "STATUS".bold(), "Online & Ready".green());
            println!(
                "  ⚡ {:8} {}",
                "MODE".bold(),
                "Unix Domain Socket (High-Performance IPC)".bright_magenta()
            );
            println!(
                "  📁 {:8} {}",
                "SOCKET".bold(),
                addr.underline().bright_cyan()
            );
        }
        _ => {
            println!("  🟢 {:8} {}", "STATUS".bold(), "Online & Ready".green());
            println!(
                "  🌐 {:8} {}",
                "MODE".bold(),
                "TCP Network Listener".bright_yellow()
            );
            println!(
                "  🔗 {:8} {}",
                "ENDPOINT".bold(),
                addr.underline().bright_cyan()
            );
        }
    }
    println!("  🏷  {:8} {}", "BUILD".bold(), api::CORE_BUILD.dimmed());

    let engine_line = if tn.requested == tn.active {
        match tn.active.as_str() {
            "webgpu" => "WEBGPU MPS".bright_magenta().bold().to_string(),
            _ => "CPU MPS".bright_cyan().bold().to_string(),
        }
    } else {
        format!(
            "{} {} {}",
            tn.requested.to_ascii_uppercase().bright_yellow(),
            "→".dimmed(),
            tn.active.to_ascii_uppercase().bright_red().bold()
        )
    };
    println!(
        "  {} {:8} {}  (χ≤{})",
        "🧠".bright_magenta(),
        "TN".bold(),
        engine_line,
        tn.mps_max_bond_dim
    );
    if let Some(note) = &tn.note {
        println!("    {:8} {}", "↳".dimmed(), note.italic().bright_black());
    }
    // Measured before serving, so /sysinfo answers at once.
    let rates = match crate::tn::tn_rates() {
        Some(r) => format!(
            "{:.2} GB/s traffic, {:.2} Gflop/s",
            1e-9 / r.seconds_per_byte,
            1e-9 / r.seconds_per_flop
        )
        .bright_cyan(),
        None => "unavailable (nodes will not take announced work)".bright_red(),
    };
    println!("  ⏱ {:8} {}", "RATES".bold(), rates);
    let sv = match crate::sv_leaf::seconds_per_row() {
        Some(s) => format!("{:.0} µs per gate row", s * 1e6).bright_cyan(),
        None => "off (nodes will not advertise v2 leaves)".bright_red(),
    };
    println!("  ⏱ {:8} {}", "SV-STARK".bold(), sv);
    #[cfg(feature = "webgpu")]
    if tn.active == "webgpu" {
        let side = crate::tn::gpu::gemm_min_side();
        if side > 4096 {
            println!(
                "  📐 {:8} {}",
                "GEMM".bold(),
                "CPU (this GPU stayed slower)".bright_cyan()
            );
        } else {
            println!(
                "  📐 {:8} {}",
                "GEMM".bold(),
                format!("GPU when side ≥ {side}").bright_magenta()
            );
        }
    }
    println!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};

    async fn post_compute(bytes: usize) -> StatusCode {
        post_json_string("/compute", bytes).await
    }

    async fn post_json_string(path: &str, bytes: usize) -> StatusCode {
        // A JSON string of `bytes` in all: read in full, then refused as no request of the route.
        let body = format!("\"{}\"", "a".repeat(bytes - 2));
        let req = Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        tower::Service::call(&mut app(), req)
            .await
            .unwrap()
            .status()
    }

    /// Only the node and the orchestrator call core, never a browser. A page the
    /// operator opens elsewhere gets no CORS headers, so the browser keeps its
    /// requests to a core listening on TCP from being sent or read; the
    /// `Origin` check refuses them besides.
    #[tokio::test]
    async fn a_cross_origin_request_gets_no_cors_headers() {
        let preflight = Request::builder()
            .method("OPTIONS")
            .uri("/compute")
            .header("origin", "https://elsewhere.example")
            .header("access-control-request-method", "POST")
            .header("access-control-request-headers", "content-type")
            .body(Body::empty())
            .unwrap();
        let health = Request::get("/health")
            .header("origin", "https://elsewhere.example")
            .body(Body::empty())
            .unwrap();
        for req in [preflight, health] {
            let what = format!("{} {}", req.method(), req.uri());
            let res = tower::Service::call(&mut app(), req).await.unwrap();
            for (name, _) in res.headers() {
                assert!(
                    !name.as_str().starts_with("access-control-"),
                    "{what}: {name}"
                );
            }
        }
    }

    /// A page that rebinds its own name to the loopback is same-origin to the
    /// browser, so CORS does not stop it; its POST still carries an `Origin`.
    #[tokio::test]
    async fn a_request_from_a_browser_is_refused() {
        for (method, uri) in [
            ("POST", "/compute"),
            ("POST", "/verify"),
            ("GET", "/health"),
        ] {
            for origin in [
                "http://rebound.example:3000",
                "http://127.0.0.1:3000",
                "null",
            ] {
                let req = Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("origin", origin)
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap();
                let res = tower::Service::call(&mut app(), req).await.unwrap();
                assert_eq!(
                    res.status(),
                    StatusCode::FORBIDDEN,
                    "{method} {uri} {origin}"
                );
            }
        }
        let health = Request::get("/health").body(Body::empty()).unwrap();
        let res = tower::Service::call(&mut app(), health).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }

    /// TCP mode listens on every interface unless told otherwise; the miner on
    /// Windows, where core cannot use a socket file, tells it the loopback.
    #[test]
    fn the_tcp_address_comes_from_the_environment() {
        assert_eq!(
            tcp_bind_addr(None, None).unwrap(),
            SocketAddr::from(([0, 0, 0, 0], 3000))
        );
        assert_eq!(
            tcp_bind_addr(Some("127.0.0.1"), Some("39301")).unwrap(),
            SocketAddr::from(([127, 0, 0, 1], 39301))
        );
        assert_eq!(
            tcp_bind_addr(Some("::1"), None).unwrap(),
            "[::1]:3000".parse::<SocketAddr>().unwrap()
        );
        assert!(tcp_bind_addr(Some("localhost:1"), None).is_err());
        assert!(tcp_bind_addr(None, Some("port")).is_err());
    }

    /// A request over axum's 2 MiB default is read up to `MAX_REQUEST_BYTES`.
    #[tokio::test]
    async fn reads_requests_up_to_the_limit() {
        assert_eq!(
            post_compute(3 << 20).await,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            post_compute(MAX_REQUEST_BYTES).await,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            post_compute(MAX_REQUEST_BYTES + 1).await,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    /// A leaf proof of a 32 MiB result, in base64, fits `/leaf_pcs` and `/verify`; their
    /// limit is not the one of `/compute`.
    #[tokio::test]
    async fn proof_routes_read_requests_up_to_their_limit() {
        for path in ["/leaf_pcs", "/verify"] {
            assert_eq!(
                post_json_string(path, (32 << 20) * 4 / 3 + 1024).await,
                StatusCode::UNPROCESSABLE_ENTITY,
                "{path}"
            );
            assert_eq!(
                post_json_string(path, MAX_PROOF_REQUEST_BYTES + 1).await,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{path}"
            );
        }
    }
}
