//! `warpd` CLI: OpenAI HTTP/SSE daemon (default), `--inspect` (CPU-only bundle validation),
//! `--bench-prompt` (C-way concurrent throughput/TTFT benchmark) and `--parity-dump` (greedy
//! per-step top-k logits for comparison against `tools/parity_ref.py` on the Python engine).

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tokio::sync::mpsc;
use warpd::chat_template::{TemplateOptions, render};
use warpd::model::arch::{ArchConfig, validate_bundle};
use warpd::model::bundle::Bundle;
use warpd::model::engine::EngineOptions;
use warpd::prefs::PreferenceDb;
use warpd::sampling::{SamplingOverrides, SamplingParams, SpecialTokenIds, ToolGrammarRegistry, build_tok_env};
use warpd::scheduler::batcher::{BatcherConfig, BatcherHandle, GenEvent, GenRequest, GenResult};
use warpd::server::prompt::TokPrefixCache;
use warpd::server::{AppState, ServerConfig, router};

#[derive(Parser, Debug)]
#[command(name = "warpd", about = "Native Rust + CUDA WARP serving daemon (OpenAI HTTP/SSE)")]
struct Cli {
    #[arg(long, env = "WARPD_BUNDLE_DIR", default_value = "./bundle")]
    bundle_dir: PathBuf,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    #[arg(long, default_value_t = 32768)]
    max_ctx: usize,
    #[arg(long, default_value_t = 3)]
    default_loops: usize,
    /// Isolated DeltaNet slots are sized for 1..=max_loops (default: max(3, default_loops)).
    #[arg(long)]
    max_loops: Option<usize>,
    /// Logical CUDA device index (after CUDA_VISIBLE_DEVICES; CUDA_DEVICE_ORDER defaults to PCI_BUS_ID).
    #[arg(long, default_value_t = 0)]
    gpu: i32,
    /// Refuse to run on any GPU whose PCI bus id differs (empty string disables the guard).
    #[arg(long, default_value = "")]
    require_pci: String,
    #[arg(long, default_value = "hua-4b-experimental")]
    model_name: String,
    #[arg(long, env = "WARP_SWARM_POOL_TOKENS")]
    pool_tokens: Option<usize>,
    #[arg(long, env = "WARP_MAX_BATCH", default_value_t = 16)]
    max_batch: usize,
    #[arg(long, default_value_t = 512)]
    prefill_chunk: usize,
    #[arg(long)]
    no_cuda_graph: bool,
    #[arg(long)]
    no_ncm: bool,
    #[arg(long)]
    no_overrefusal: bool,
    #[arg(long)]
    radix_gpu_ckpts: Option<usize>,
    #[arg(long)]
    radix_cpu_ckpts: Option<usize>,
    /// SQLite preference DB (used only if it already exists; empty disables).
    #[arg(long, default_value = "")]
    prefs_db: String,
    /// CPU-only: validate every tensor header/shape of the bundle and print a JSON report.
    #[arg(long)]
    inspect: bool,
    /// Benchmark mode: run this user prompt through the batcher and print TTFT / tok/s JSON.
    #[arg(long)]
    bench_prompt: Option<String>,
    #[arg(long, default_value_t = 256)]
    bench_tokens: usize,
    #[arg(long, default_value_t = 1)]
    bench_concurrency: usize,
    #[arg(long, default_value_t = 0.0)]
    bench_temperature: f32,
    /// Parity mode: greedy-decode `--parity-prompt` and write per-step top-k logits JSON here.
    #[arg(long)]
    parity_dump: Option<PathBuf>,
    #[arg(long, default_value = "Write a Rust function that reverses a linked list, then explain its complexity.")]
    parity_prompt: String,
    #[arg(long, default_value_t = 64)]
    parity_tokens: usize,
    #[arg(long, default_value_t = 8)]
    parity_topk: usize,
}

fn load_tokenizer(bundle: &Bundle) -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_file(&bundle.tokenizer_json).map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))
}

fn stop_ids(tok: &tokenizers::Tokenizer, eos: u32) -> HashSet<u32> {
    let mut s = HashSet::from([eos]);
    for t in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tok.token_to_id(t) {
            s.insert(id);
        }
    }
    s
}

fn engine_opts(cli: &Cli) -> EngineOptions {
    EngineOptions {
        gpu: cli.gpu,
        require_pci: Some(cli.require_pci.clone()).filter(|s| !s.is_empty()),
        max_seqs: cli.max_batch,
        pool_tokens: cli.pool_tokens,
        max_ctx: cli.max_ctx,
        max_loops: cli.max_loops.unwrap_or(cli.default_loops.max(3)),
        prefill_chunk: cli.prefill_chunk,
        use_cuda_graph: !cli.no_cuda_graph,
        enable_ncm: !cli.no_ncm,
        enable_overrefusal: !cli.no_overrefusal,
        max_gpu_ckpts: cli.radix_gpu_ckpts,
        max_cpu_ckpts: cli.radix_cpu_ckpts,
        ..EngineOptions::default()
    }
}

async fn run_generation(
    b: &BatcherHandle,
    ids: Vec<u32>,
    starts_in_think: bool,
    loops: usize,
    max_new: usize,
    params: SamplingParams,
    topk: usize,
) -> Result<(GenResult, Vec<Vec<(u32, f32)>>)> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (ctx, mut crx) = mpsc::unbounded_channel();
    b.submit(GenRequest {
        prompt_ids: ids,
        starts_in_think,
        num_loops: loops,
        max_new_tokens: max_new,
        params,
        tool_matcher: None,
        events: tx,
        cancel: Arc::new(AtomicBool::new(false)),
        capture_topk: topk,
        captured: if topk > 0 { Some(ctx) } else { None },
    })?;
    let res = loop {
        match rx.recv().await {
            Some(GenEvent::Token(_)) => {}
            Some(GenEvent::Done(r)) => break *r,
            Some(GenEvent::Error(e)) => bail!("generation failed: {e}"),
            None => bail!("worker dropped request"),
        }
    };
    let mut caps = Vec::new();
    while let Ok(c) = crx.try_recv() {
        caps.push(c);
    }
    Ok((res, caps))
}

fn user_prompt_ids(tok: &tokenizers::Tokenizer, text: &str) -> Result<(Vec<u32>, bool)> {
    let msgs = vec![json!({"role": "user", "content": text})];
    let rendered = render(&msgs, None, &TemplateOptions { add_generation_prompt: true, enable_thinking: None, add_vision_id: false })?;
    let ids = tok.encode(rendered.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
    Ok((ids, rendered.trim_end().ends_with("<think>")))
}

fn main() -> Result<()> {
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        // SAFETY: single-threaded at this point, before any CUDA call.
        unsafe { std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID") };
    }
    let cli = Cli::parse();
    let bundle = Bundle::open(&cli.bundle_dir).with_context(|| format!("open bundle {}", cli.bundle_dir.display()))?;

    if cli.inspect {
        let cfg = ArchConfig::from_bundle(&bundle, cli.max_loops.unwrap_or(cli.default_loops.max(3)))?;
        let report = validate_bundle(&bundle, &cfg)?;
        let tok = load_tokenizer(&bundle)?;
        let sp = SpecialTokenIds::from_tokenizer(&tok);
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "bundle": cli.bundle_dir,
                "report": report,
                "tokenizer_vocab": tok.get_vocab_size(true),
                "special_tokens": {
                    "think": [sp.think_start, sp.think_end],
                    "tool_call": [sp.tool_call_start, sp.tool_call_end],
                    "im_end": sp.im_end,
                    "dry_breakers": sp.dry_breakers.len(),
                },
            }))?
        );
        return Ok(());
    }

    let tokenizer = Arc::new(load_tokenizer(&bundle)?);
    let specials = SpecialTokenIds::from_tokenizer(&tokenizer);
    let stops = stop_ids(&tokenizer, bundle.meta.eos_token_id);
    let vocab = bundle.weights.entry("embed_tokens.weight").map(|e| e.shape[0]).unwrap_or(bundle.meta.vocab_size);
    let latent_available = bundle.ncm.as_ref().is_some_and(|n| n.contains("thought.bot_embed")) && !cli.no_ncm;
    let opts = engine_opts(&cli);
    let prefill_chunk = cli.prefill_chunk;
    drop(bundle);

    eprintln!("[warpd] loading bundle {} on CUDA device {} ...", cli.bundle_dir.display(), cli.gpu);
    let batcher = BatcherHandle::spawn(
        cli.bundle_dir.clone(),
        BatcherConfig { engine: opts.clone(), prefill_chunk },
        tokenizer.clone(),
        specials.clone(),
        stops.clone(),
    )?;
    let info = batcher.info.clone();
    eprintln!(
        "[warpd] engine ready in {:.2}s on GPU {} ({}, {} SMs): weights {:.2} GiB, KV/state pools {:.2} GiB, QSA={} NCM scales={} pool_tokens={}",
        info.load_time_s,
        info.device_index,
        info.pci_bus_id,
        info.sm_count,
        info.weights_bytes as f64 / (1u64 << 30) as f64,
        info.kv_bytes as f64 / (1u64 << 30) as f64,
        info.qsa_enabled,
        info.ncm_scales,
        info.pool_tokens
    );

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        // Warm-up B=1 graph so the first user turn has minimal TTFT (Python does the same).
        let warm_ids = tokenizer.encode("Hello", true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let greedy = SamplingParams::from_env_defaults(
            &SamplingOverrides { temperature: Some(0.0), ..Default::default() },
            &warpd::sampling::ProcessEnv,
        );
        run_generation(&batcher, warm_ids, false, cli.default_loops, 4, greedy.clone(), 0).await?;

        if let Some(path) = &cli.parity_dump {
            let (ids, sit) = user_prompt_ids(&tokenizer, &cli.parity_prompt)?;
            let t0 = Instant::now();
            let (res, caps) =
                run_generation(&batcher, ids.clone(), sit, cli.default_loops, cli.parity_tokens, greedy, cli.parity_topk).await?;
            let steps: Vec<Value> = caps.iter().map(|c| json!(c.iter().map(|(t, l)| json!([t, l])).collect::<Vec<_>>())).collect();
            let out = json!({
                "engine": "warpd",
                "prompt": cli.parity_prompt,
                "num_loops": cli.default_loops,
                "prompt_ids": ids,
                "generated_ids": res.generated_ids,
                "text": res.text,
                "topk_per_step": steps,
                "ttft_ms": res.ttft_s * 1000.0,
                "decode_tok_s": res.decode_tok_s,
                "wall_s": t0.elapsed().as_secs_f64(),
                "gpu_pci": info.pci_bus_id,
            });
            std::fs::write(path, serde_json::to_string_pretty(&out)?)?;
            eprintln!("[warpd] parity dump written to {} ({} tokens)", path.display(), res.completion_tokens);
            return Ok(());
        }

        if let Some(prompt) = &cli.bench_prompt {
            let (ids, sit) = user_prompt_ids(&tokenizer, prompt)?;
            let params = SamplingParams::from_env_defaults(
                &SamplingOverrides { temperature: Some(cli.bench_temperature), ..Default::default() },
                &warpd::sampling::ProcessEnv,
            );
            let t0 = Instant::now();
            let futs = (0..cli.bench_concurrency.max(1))
                .map(|_| run_generation(&batcher, ids.clone(), sit, cli.default_loops, cli.bench_tokens, params.clone(), 0));
            let results = futures::future::join_all(futs).await;
            let wall = t0.elapsed().as_secs_f64();
            let mut per = Vec::new();
            let mut total_tokens = 0usize;
            for r in results {
                let (res, _) = r?;
                total_tokens += res.completion_tokens;
                per.push(json!({
                    "completion_tokens": res.completion_tokens,
                    "ttft_ms": res.ttft_s * 1000.0,
                    "decode_tok_s": res.decode_tok_s,
                    "prefill_tok_s": res.prefill_tok_s,
                    "cached_tokens": res.cached_tokens,
                }));
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "prompt_tokens": ids.len(),
                    "concurrency": cli.bench_concurrency,
                    "num_loops": cli.default_loops,
                    "aggregate_tok_s": total_tokens as f64 / wall,
                    "wall_s": wall,
                    "requests": per,
                    "batcher": batcher.stats().await,
                }))?
            );
            return Ok(());
        }

        let registry = match specials.tool_call_end {
            Some(end) => {
                let tok_env = build_tok_env((*tokenizer).clone(), end, vocab)?;
                Some(Arc::new(ToolGrammarRegistry::new(tok_env, end)?))
            }
            None => None,
        };
        let prefs = if cli.prefs_db.is_empty() { None } else { PreferenceDb::open(std::path::Path::new(&cli.prefs_db)).ok() };
        let state = Arc::new(AppState {
            cfg: ServerConfig {
                model_name: cli.model_name.clone(),
                max_ctx: cli.max_ctx,
                default_loops: cli.default_loops,
                max_batch: cli.max_batch,
            },
            batcher,
            tokenizer,
            registry,
            specials,
            stop_ids: stops,
            prefs,
            prefix_cache: TokPrefixCache::default(),
            default_latent_thinking: latent_available,
            latent_available,
        });
        let addr = format!("{}:{}", cli.host, cli.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("[warpd] OpenAI HTTP/SSE listening on http://{addr} (C={} continuous batcher)", cli.max_batch);
        axum::serve(listener, router(state))
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok::<(), anyhow::Error>(())
    })
}
