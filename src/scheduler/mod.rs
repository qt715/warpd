//! Continuous batching: HybridRadixTree V2 (`radix`), the paged swarm pool (`pool`) and the
//! dedicated GPU worker thread (`batcher`).

pub mod batcher;
pub mod pool;
pub mod radix;
