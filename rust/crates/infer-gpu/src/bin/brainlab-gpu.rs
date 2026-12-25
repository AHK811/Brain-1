use anyhow::{ensure, Context, Result};
use brainlab_infer::model::Weights;
use brainlab_infer::sample::{pick, Rng, Sampler};
use brainlab_infer_gpu::{resolve_device, AcceleratorEngine, RuntimeConfig};
use brainlab_tokenizer::Tokenizer;
use clap::Parser;
use std::path::PathBuf;


#[derive(Debug, Parser)]
#[command(
    name = "brainlab-gpu",
    version,
    about = "BrainLab Rust inference using Candle CPU or optional NVIDIA CUDA"
)]
struct Args {
    #[arg(long, default_value = "models/model.safetensors")]
    model: PathBuf,
    #[arg(long, default_value = "models/tokenizer")]
    tokenizer_dir: PathBuf,
    #[arg(long, default_value = "rust/config/device.toml")]
    config: PathBuf,
    #[arg(long)]
    device: Option<String>,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 64)]
    max_new: usize,
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let runtime = RuntimeConfig::load(&args.config)
        .with_context(|| "read rust/config/device.toml or pass --config PATH")?;
    let requested = args
        .device
        .as_deref()
        .unwrap_or(runtime.runtime.backend.as_str());
    let (device, device_name) = resolve_device(
        requested,
        runtime.runtime.cuda_device,
        runtime.runtime.allow_cpu_fallback,
    )?;

    let weights = Weights::load(&args.model)
        .with_context(|| format!("loading model {}", args.model.display()))?;
    let tokenizer = Tokenizer::load(&args.tokenizer_dir)
        .with_context(|| format!("loading tokenizer {}", args.tokenizer_dir.display()))?;
    ensure!(
        tokenizer.vocab_size() == weights.spec.vocab_size,
        "tokenizer vocab {} != model vocab {}; use the tokenizer shipped with this model release",
        tokenizer.vocab_size(),
        weights.spec.vocab_size
    );

    let mut ids = tokenizer.encode_ids(&args.prompt);
    ensure!(!ids.is_empty(), "prompt must encode to at least one token");
    let eos_id = tokenizer
        .vocab()
        .special_id("<eos>")
        .context("tokenizer has no <eos> id")?;
    let sampler = Sampler {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
    };
    let mut rng = Rng::new(args.seed);

    println!(
        "model={} params={} runtime={} precision=fp32",
        weights.spec.name,
        weights.spec.param_count(),
        device_name
    );
    let engine = AcceleratorEngine::from_weights(&weights, device)?;
    let mut generated = Vec::with_capacity(args.max_new);
    for _ in 0..args.max_new {
        ensure!(
            ids.len() <= weights.spec.context_len,
            "generation reached context_len {}; reduce --max-new or prompt length",
            weights.spec.context_len
        );
        let logits = engine.forward_last(&ids)?;
        let next = pick(&logits, &sampler, &mut rng) as u32;
        if next == eos_id {
            break;
        }
        ids.push(next);
        generated.push(next);
    }

    println!("{}", tokenizer.decode(&generated)?);
    Ok(())
}
