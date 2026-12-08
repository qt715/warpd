//! Shared CPU-only test helpers (fixture + bundle paths). No CUDA call is ever made from tests.
#![allow(dead_code)]

use serde_json::Value;
use std::path::PathBuf;
use std::sync::LazyLock;

pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn bundle_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("WARPD_BUNDLE_DIR") {
        let pb = PathBuf::from(p);
        if pb.join("warp_meta.json").exists() {
            return Some(pb);
        }
    }
    let local = manifest_dir().join("bundle");
    if local.join("warp_meta.json").exists() {
        return Some(local);
    }
    None
}

pub fn wire() -> Value {
    let p = manifest_dir().join("tests/fixtures/wire.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

static GOLDEN: LazyLock<Value> = LazyLock::new(|| {
    let p = manifest_dir().join("tests/fixtures/golden.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
});

static TOKENIZER: LazyLock<Option<tokenizers::Tokenizer>> = LazyLock::new(|| {
    let p = bundle_dir()?.join("tokenizer/tokenizer.json");
    tokenizers::Tokenizer::from_file(p).ok()
});

pub fn golden() -> &'static Value {
    &GOLDEN
}

pub fn tokenizer() -> Option<&'static tokenizers::Tokenizer> {
    TOKENIZER.as_ref()
}
