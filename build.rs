//! Embeds the commits this core was built from as `WQC_CORE_BUILD`, e.g.
//! `wqc-core@653b11a2c4d1 wqc-stark-engine@8916c29e07aa`, so that `/sysinfo`
//! and the startup banner tell two builds apart.
//!
//! Each commit is taken from an environment variable when it is set (the
//! Docker build has no `.git`), otherwise from git: wqc-core's own checkout,
//! and the sibling `../wqc-stark-engine` that `[patch]` builds against. A tree
//! with uncommitted changes to tracked files gets `-dirty`. Without either,
//! the commit is `unknown`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The length of a commit as it is shown.
const SHORT: usize = 12;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    // A rerun-if line replaces cargo's default of building again on any
    // change in the package, so name the sources: an edit not yet added to
    // the index still marks the build dirty.
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
    let core = commit("WQC_CORE_GIT_SHA", &manifest);
    let sibling = manifest.join("../wqc-stark-engine");
    // The same for the sibling's crates that `[patch]` builds against: its
    // index does not change on an edit there either.
    for krate in ["wqc-stark-core", "wqc-sv-stark"] {
        let dir = sibling.join(krate);
        if dir.is_dir() {
            println!("cargo:rerun-if-changed={}", dir.display());
        }
    }
    let stark = commit("WQC_STARK_ENGINE_GIT_SHA", &sibling);
    println!("cargo:rustc-env=WQC_CORE_BUILD=wqc-core@{core} wqc-stark-engine@{stark}");
}

/// The commit of the checkout at dir, or the value of var when it is set.
fn commit(var: &str, dir: &Path) -> String {
    println!("cargo:rerun-if-env-changed={var}");
    if let Some(sha) = std::env::var(var)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
    {
        return sha;
    }
    let Some(sha) = git(dir, &["rev-parse", "HEAD"]) else {
        return "unknown".to_string();
    };
    // Build again when the checkout moves or its index changes: a commit, a
    // checkout and `git add` all write the index.
    for file in ["HEAD", "index"] {
        if let Some(path) = git(dir, &["rev-parse", "--git-path", file]) {
            println!("cargo:rerun-if-changed={}", dir.join(path).display());
        }
    }
    let mut short: String = sha.chars().take(SHORT).collect();
    if git(dir, &["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty()) {
        short.push_str("-dirty");
    }
    short
}

/// The trimmed output of git with args in dir, or None if it fails.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    if !dir.is_dir() {
        return None;
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}
