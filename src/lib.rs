//! warpd — native Rust + CUDA serving daemon for the WARP looped Hua-4B (Qwen3.5) engine.

pub mod chat_template;
pub mod cuda;
pub mod model;
pub mod openai;
pub mod prefs;
pub mod pyjson;
pub mod sampling;
pub mod scheduler;
pub mod server;
