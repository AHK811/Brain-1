use anyhow::Result;
use brainlab_infer::golden::GoldenSet;
use brainlab_infer::model::{Engine, Weights};
use brainlab_infer_gpu::AcceleratorEngine;
use candle_core::Device;
use std::path::PathBuf;


fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../tests/golden")
}

#[test]
fn candle_cpu_forward_matches_rust_reference_for_one_token() -> Result<()> {
    let root = golden_dir();
    if !root.join("index.json").is_file() {
        eprintln!("SKIP: golden tensors are absent; run just golden -- --model --raw");
        return Ok(());
    }

    let golden = GoldenSet::open(&root)?;
    let record = golden.record("forward_fp32_1x512")?;
    let arrays = golden.load(record)?;
    let ids = arrays
        .get("ids")
        .expect("forward workload has ids")
        .data
        .first()
        .copied()
        .expect("forward workload contains tokens") as u32;
    let expected = &arrays
        .get(&record.output)
        .expect("forward workload has reference logits")
        .data[..golden.index.spec.vocab_size];

    let weights = Weights::load(golden.model_path()?)?;
    let mut reference = Engine::new(&weights)?;
    let mut reference_logits = vec![0.0f32; weights.spec.vocab_size];
    reference.forward(&[ids], &mut reference_logits)?;

    let accelerator = AcceleratorEngine::from_weights(&weights, Device::Cpu)?;
    let actual = accelerator.forward_last(&[ids])?;

    let mut worst = 0.0f32;
    for ((got, cpu), expected) in actual.iter().zip(&reference_logits).zip(expected) {
        worst = worst.max((got - cpu).abs()).max((got - expected).abs());
    }
    assert!(
        worst <= 5.0e-3,
        "Candle CPU implementation diverged: max_abs={worst}"
    );
    Ok(())
}

#[test]
fn automatic_runtime_resolves_to_cpu_without_cuda_feature() {
    #[cfg(not(feature = "cuda"))]
    {
        let (device, name) =
            brainlab_infer_gpu::resolve_device("auto", 0, true).expect("CPU fallback");
        assert!(matches!(device, Device::Cpu));
        assert!(name.contains("cpu"));
    }
}
