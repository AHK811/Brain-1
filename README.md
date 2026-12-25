<!--
  Brain-1 | Repository README
  Repository: https://github.com/AHK811/Brain-1
  Keep architecture values synchronized with spec/model_config.toml.
-->

<div align="center">

# Brain-1

### A small language model. A serious model-engineering experiment.

**One model specification. Multiple implementations. Correctness before performance.**

[![Repository](https://img.shields.io/badge/GitHub-AHK811%2FBrain--1-181717?style=flat-square&logo=github)](https://github.com/AHK811/Brain-1)
[![Status](https://img.shields.io/badge/status-research%20%2F%20experimental-d97706?style=flat-square)](#project-status)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-reference%20implementation-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Rust](https://img.shields.io/badge/Rust-CPU%20&%20GPU%20inference-000000?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)

[![Visiters](https://hits.sh/github.com/AHK811.svg?label=PROFILE%20VIEWS&style=for-the-badge&color=50C878)](https://github.com/AHK811/Karachi-Street-Stories.git) [![Total Stars](https://img.shields.io/github/stars/AHK811?affiliations=OWNER&style=for-the-badge&color=50C878&label=TOTAL%20STARS)](https://github.com/AHK811/Karachi-Street-Stories.git?tab=repositories)

</div>

---

## Overview

**Brain-1** is an experimental language-model and systems-engineering project built around a 104,882,688-parameter decoder-only Transformer with grouped-query attention and sparse top-2 expert routing.

The project has two connected goals:

1. Develop and study a compact language-model pipeline, with an explicit architecture, tokenizer, data format, training configuration, evaluation path, and weight format.
2. Understand how the same mathematical model behaves across different implementation technologies. PyTorch acts as the reference; alternative implementations and kernels are checked against shared reference outputs before their performance is compared.

This is a research codebase, not a hosted AI service or a claim of production-grade assistant capability. The emphasis is on inspectable specifications, reproducible experiments, numerical parity, and measured engineering decisions.

## At a glance

| Component | Current design |
|---|---|
| Model | `Brain 1` |
| Architecture | Decoder-only causal Transformer |
| Parameters | **105 M** |
| Width | 512 |
| Transformer blocks | 8 |
| Attention | 8 query / 2 KV heads, head_dim 64 (GQA) |
| MLP | SwiGLU, hidden width 1,344 |
| Vocabulary | 32,768 tokens (byte-level BPE) |
| Context length | 4,096 tokens |
| Normalization | Pre-norm RMSNorm, ε = 1e-6 |
| Position encoding | Split-half RoPE, θ = 10,000 |
| Embeddings | Untied input/output embeddings |
| Biases | None |
| Canonical specification | [`spec/model_config.toml`](spec/model_config.toml) |

The configuration file is the source of truth. The table above is a human-readable summary, not a second configuration system.

## Architecture

```text
                         Token IDs
                             │
                             ▼
                Untied Token Embeddings
                      [32,768 × 512]
                             │
                             ▼
                 ┌───────────────────────┐
                 │  Transformer Block ×8│
                 │                       │
                 │  RMSNorm              │
                 │      │                │
                 │  Fused QKV            │
                 │      │                │
                 │  Split-half RoPE      │
                 │      │                │
                 │  GQA Attention        │
                 │  8 query / 2 KV heads │
                 │      │                │
                 │  Attention Projection │
                 │      │                │
                 │  Residual Connection  │
                 │      │                │
                 │  RMSNorm              │
                 │      │                │
                 │  Sparse MoE           │
                 │  4 experts / top-2    │
                 │      │                │
                 │  Residual Connection  │
                 └───────────┬───────────┘
                             │
                             ▼
                        Final RMSNorm
                             │
                             ▼
                    Untied LM Head
                    [512 × 32,768]
                             │
                             ▼
                       Next-token logits
```

### Design choices

- **RMSNorm** keeps normalization lightweight.
- **RoPE** provides position information through rotary transformations.
- **SwiGLU** supplies a gated feed-forward block.
- **Fused QKV** keeps the attention projection contract explicit across implementations.
- **Untied embeddings** keep the token input table and output projection weights separate.
- **A single model specification** defines tensor shapes, architecture values, and interoperability contracts.

The current specification uses grouped-query attention (8 query heads and 2 KV heads) and a 4-expert sparse MoE feed-forward block with top-2 routing. These are features of the canonical model, not future experiments.

## What is implemented

| Area | Implementation | Status |
|---|---|---|
| Model reference | PyTorch Transformer, model specification, weight export | Implemented |
| Training and evaluation | Python training, checkpoint, evaluation, and generation components | Experimental; validate data/tokenizer inputs before a full run |
| Tokenization | Byte-level BPE with Python reference and Rust implementation | Implemented; cross-language fixtures available |
| Data packing | Packed `uint16` token shards with manifests | Implemented; corpus-specific validation remains important |
| CPU inference | Rust inference engine, including cached decoding | Implemented; parity tests are recorded in the experiment log |
| Rust tensor runtime | Candle inference engine with optional CUDA feature, GQA, RoPE, and sparse expert dispatch | Implemented; CPU parity test added; CUDA build/device validation pending |
| Python bindings | Rust / PyO3 bindings | Available |
| GPU kernels | CUDA and Triton operator kernels | Experimental; GPU measurements are pending |
| Mojo kernels | Mojo kernel experiments and driver | Experimental |
| Benchmark system | Shared workload definitions, reference tensors, parity checks, and timing harness | Implemented for the workloads currently defined |

**Important distinction:** Rust contains a full CPU inference path and a separate Candle tensor runtime. The latter can execute the model on CUDA when compiled with the optional feature; its first version is FP32, does not yet retain a device-side KV cache, and still needs real GPU validation. The pre-existing CUDA/Triton/Mojo folders remain operator-kernel experiments, not complete training stacks.

## Repository structure

```text
Brain-1/
│
├── spec/                       # Canonical model, weights, tokenizer and datapack contracts
│   ├── model_config.toml
│   ├── weights_format.md
│   ├── tokenizer_spec.md
│   └── datapack_format.md
│
├── python/brainlab/            # PyTorch reference, training, data, export and evaluation
├── rust/crates/                # Tokenizer, datapack, CPU + Candle GPU inference and PyO3 bindings
├── rust/config/device.toml     # Runtime backend, CUDA device, precision and fallback policy
├── triton_kernels/             # Triton operator kernels
├── cuda/                       # Hand-written CUDA kernels
├── mojo/                       # Mojo kernel experiments and driver
│
├── tests/
│   ├── parity/                 # Cross-implementation correctness tests
│   └── golden/                 # Reference tensors and fixtures
│
├── bench/
│   ├── harness/                # Shared backend and timing harness
│   └── results/                # Benchmark outputs and reports
│
├── scripts/                   # Setup, environment checks and verification scripts
├── notebooks/                  # Hosted-runtime notebooks (Kaggle training lane)
├── docs/                       # Engineering decisions and experiment log
├── justfile                    # Common development commands
└── pyproject.toml
```

## Getting started

### Requirements

- Python **3.11 or newer**
- PyTorch **2.4 or newer**
- NumPy and Safetensors
- [`just`](https://github.com/casey/just) for the documented task commands
- Rust toolchain for Rust components (the pinned toolchain is described in `rust-toolchain.toml`)
- NVIDIA driver and CUDA toolkit with nvcc to build the optional Rust CUDA feature; CUDA hardware is required to execute it

### 1. Clone the repository

```bash
git clone https://github.com/AHK811/Brain-1.git
cd Brain-1
```

### 2. Create a Python environment

```bash
python -m venv .venv
```

**Linux / WSL:**

```bash
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install the Python package

Install PyTorch for the machine you will train on, then install this project in the same environment.

CPU:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

NVIDIA GPU on Windows or Linux, with a compatible NVIDIA driver:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev]"
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Use a fresh environment when switching from a CPU-only PyTorch installation. If the CUDA check fails,
check the driver and use the wheel channel recommended by the [PyTorch installer](https://pytorch.org/get-started/locally/).
PyTorch training needs neither a separate CUDA toolkit nor Triton, Mojo, Rust, or `just`.

Optional extras are declared in `pyproject.toml`:

```bash
python -m pip install -e ".[gpu]"   # Triton dependencies
python -m pip install -e ".[data]"  # Hugging Face Hub tooling
```

### 4. Inspect available tasks

```bash
just --list
```

### 5. Run the reference checks and benchmark workflow

```bash
just golden -- --model --raw
just test
just bench-rmsnorm
just table
```

These commands exercise the reference/golden workflow and the benchmark harness. They are not evidence that a complete pretraining run has been performed.

Earlier verification recorded **85 passed, 7 skipped** on this host and **51 passed, 19 skipped** on a fresh
clone without golden tensors. Run the suite for current counts. GPU, external-binary and tokenizer checks
need their respective runtime or fixtures; missing golden-tensor checks explain how to generate them.


### Rust on Windows

The repository's documented native Rust verification lane is WSL2/Linux. The current Windows setup has toolchain/linker constraints; use WSL2 for the Rust workspace checks described by the `justfile`:

```bash
just wsl-check
just wsl-test
just wsl-bench
just table-rust
just wsl-verify
just wsl-clone      # a clean clone must import, and no ignore rule may hide source
just wsl-cli        # the exit codes the docs promise (leak fails, ppl helps) really happen
just wsl-resume     # kill a run mid-flight, resume it, and require the loss curve to match
```

## Training configuration

The checked-in configuration describes the current experiment recipe:

| Setting | Configured value |
|---|---:|
| Sequence length | 1,024 |
| Micro-batch size | 8 sequences |
| Gradient accumulation | 4 steps |
| Tokens per optimizer step | 32,768 |
| Total training steps | 8,000 |
| Configured token budget | 262,144,000 tokens |
| Warm-up | 200 steps |
| Schedule | Cosine decay |
| Compute precision | FP16 autocast |
| Master weights | FP32 |
| Optimizers | Muon + AdamW parameter groups |
| Gradient clipping | 1.0 |

These values describe the configuration—not a verified training result. The repository does not currently publish a validated pretrained checkpoint. Before a full run, verify dataset acquisition, official train/validation split handling, tokenizer/model vocabulary agreement, shard freshness, and resume reproducibility. See the specification files and engineering notes before changing the pipeline.

## Kaggle GPU training

The repository includes a hosted training workflow in
[notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb). It is designed
for a Kaggle notebook session with an NVIDIA GPU attached.

### Start a Kaggle run

1. Open the notebook in Kaggle and select **Settings → Accelerator → GPU**.
2. Run the notebook from the first cell, in order.
3. Confirm the hardware preflight reports a CUDA device, its compute
   capability, and its available and total VRAM.
4. Keep the configured-batch probe enabled. It tests the selected batch on the
   actual runtime before the budgeted training stage.

The notebook defaults to **DEVICE_REQUEST = "cuda"**. If CUDA is unavailable,
the run stops; it does not quietly switch to CPU. For an intentional CPU
smoke run, change this setting to **"cpu"**. **DTYPE = "auto"** selects BF16
when the CUDA device supports it and FP16 otherwise. The configured batch is
only a starting point, not a promise that a particular GPU will fit it. If
the probe runs out of memory, reduce **MICRO_BATCH**, **SEQ_LEN**, or other
memory-heavy settings, then use a new **RUN_NAME** for the changed experiment.

### Choose data deliberately

The notebook defaults to **DATA_MODE = "synthetic"** so the pipeline can be
smoke-tested without downloading or silently selecting a corpus. Synthetic
data and the fallback charlevel tokenizer are **not** valid evidence of
language-model quality and must not be used for a public model release.

For a real training run, set:

- **DATA_MODE = "corpus"**.
- **CORPUS_DIR** to an explicitly attached and prepared source corpus, or
  **PACKED_DIR** to an existing packed train/validation shard directory.
- **TOKENIZER_DIR** to the trained BrainLab BPE tokenizer that matches the
  model vocabulary and, when reusing shards, the tokenizer used to create
  those shards.

Use the original train/validation split and verify that the source data is
permitted for the intended use. The notebook checks shard/tokenizer
compatibility and validation leakage; those checks do not establish that a
corpus is representative or appropriately licensed.

### Checkpoints and session continuity

The default session budget is four hours, with checkpoints written at the
configured save interval. A Kaggle session ending is not the same as a
completed training schedule. The notebook reports the latest completed
checkpoint and preserves run provenance and logs in the run directory.

Kaggle working storage is not automatically restored in a new session. Save
the run artifacts, prepared shards, and tokenizer as notebook outputs or in
an explicitly managed Kaggle Dataset. In a later session, attach those
artifacts and set **RESUME_FROM** to the trusted checkpoint and **PACKED_DIR**
to the original packed data. Keep the same tokenizer and training contract:
the notebook rejects incompatible changes to data, tokenizer, batching,
sequence length, seed, or schedule. Device and precision may be changed for
a compatible resume. Do not assume that an interrupted session created a
new last checkpoint; use the checkpoint path the notebook actually reports.

### Package and publish a model (optional)

The final release cells are disabled by default. Enable
**CREATE_MODEL_RELEASE = True** only after a real-corpus run with the matching
trained BPE tokenizer has produced an export. The notebook packages the
weights, canonical model configuration, tokenizer files, model card, and
SHA-256 manifest, then runs the bundle verifier.

Publishing is a separate opt-in:

- Set **PUBLISH_TO_HF = True** and provide **HF_MODEL_REPO_ID**.
- Add a Hugging Face write token in Kaggle Secrets under the name
  **HF_TOKEN** (or change **HF_TOKEN_SECRET_NAME** to the secret's name).
- Keep **MODEL_PRIVATE = True** unless public release is intentional.
- For a public repository, choose and declare the actual model-weight license
  with **MODEL_LICENSE_ID**. The source-code license does not automatically
  apply to trained weights.

The SHA-256 verifier checks bundle integrity; it does **not** certify model
quality, training completion, dataset rights, or safety. Before publishing,
inspect the checkpoint step, training logs, evaluation results, tokenizer,
license, and the exact source revision. A short probe or synthetic run is not
a publishable model evaluation. No pretrained checkpoint is implied by the
notebook or by this packaging workflow.

## Rust GPU inference

The Rust tensor runtime is a separate crate named brainlab-infer-gpu. It uses
Candle tensor operations and supports CPU execution by default; NVIDIA CUDA is
an opt-in Cargo feature. Runtime selection is configured in
rust/config/device.toml.

CPU build (Candle CPU backend):

```bash
cargo --manifest-path rust/Cargo.toml run --release -p brainlab-infer-gpu --bin brainlab-gpu -- \
  --model models/model.safetensors \
  --tokenizer-dir models/tokenizer \
  --prompt "Explain grouped-query attention."
```

CUDA build and execution (Linux/WSL2 with a compatible NVIDIA driver and CUDA
toolkit):

```bash
cargo --manifest-path rust/Cargo.toml run --release -p brainlab-infer-gpu --features cuda --bin brainlab-gpu -- \
  --device cuda:0 \
  --model models/model.safetensors \
  --tokenizer-dir models/tokenizer \
  --prompt "Explain grouped-query attention."
```

CUDA is explicit. Selecting cuda on a binary built without that feature returns
an actionable error; explicit CUDA selection never silently falls back to CPU.
The auto backend may fall back according to rust/config/device.toml. This first
implementation uses FP32 and recomputes the full context for each generated
token; a persistent device KV cache, lower-precision inference, optimized
attention kernels, and GPU hardware measurements remain follow-up work.

## Model packaging and distribution

The packager refuses a checkpoint whose embedded model specification does not
match spec/model_config.toml, or a tokenizer with a different vocabulary. It
emits model.safetensors, the canonical model config, all three BrainLab
tokenizer files, a model card, and a SHA-256 manifest.

Install Hub support:

```bash
python -m pip install -e ".[data]"
hf auth login
```

Replace `YOUR_CHOSEN_SPDX_LICENSE` with the license actually selected for the model weights; the repository's source-code license does not automatically license trained model artifacts.

Build and verify a local model bundle:

```bash
brainlab distribute package \
  --checkpoint checkpoints/final.safetensors \
  --tokenizer-dir data/tokenizer \
  --out dist/brainlab-moe-105m \
  --license YOUR_CHOSEN_SPDX_LICENSE

brainlab distribute verify --bundle dist/brainlab-moe-105m
```

Upload to a Hugging Face model repository. Public upload requires a declared
model license:

```bash
brainlab distribute upload \
  --bundle dist/brainlab-moe-105m \
  --repo-id BraegnAI/brainlab-moe-105m
```

Download an immutable revision and verify the artifact hashes:

```bash
brainlab distribute download \
  --repo-id BraegnAI/brainlab-moe-105m \
  --revision FULL_40_CHARACTER_HUB_COMMIT_SHA \
  --out models/brainlab-moe-105m

brainlab distribute verify --bundle models/brainlab-moe-105m
```

The manifest detects missing, truncated, or modified files; the Hub commit SHA
pins the repository revision. No pretrained checkpoint is published by this
code change. A release should be created only after training, evaluation, and
licensing are completed.

## Correctness before speed

A benchmark is useful only when the implementations are doing equivalent work. Brain-1 uses a reference-driven process:

1. The PyTorch reference produces deterministic inputs and expected outputs for defined workloads.
2. Those inputs are exported in the formats required by the relevant backends.
3. Each backend runs the same workload with the same declared dtype and shape.
4. The harness—not the backend—compares the output against the reference using workload-specific absolute, relative, and relative-L2 tolerances.
5. Timing is collected separately from correctness, with warm-up, repeated measurements, hardware metadata, and distribution statistics.

The goal is to prevent a fast but numerically incorrect implementation from being presented as an optimization.

### Recorded host results

The experiment log documents the following FP32 RMSNorm measurement for a `4096 × 512` workload on one WSL2 host (4 vCPU, AVX2 + FMA; 40 repetitions; median):

| Backend | Parity / relative L2 | Throughput |
|---|---:|---:|
| Rust CPU | Pass / `5.12e-08` | **16.3 GB/s** |
| PyTorch compile | Pass / `5.92e-08` | 11.8 GB/s |
| PyTorch eager | Reference implementation | 1.4 GB/s |

These are historical, single-host measurements—not universal performance claims. PyTorch eager defines the reference for this comparison, so its zero reference error is self-consistency rather than independent corroboration. GPU measurements remain pending in the documented environment. Reproduce results on your own hardware before drawing performance conclusions.

See [`docs/experiment_log.md`](docs/experiment_log.md) for methodology, hardware details, additional workloads, and caveats. See [`docs/decisions.md`](docs/decisions.md) for the reasoning behind implementation choices.

## Project status

<details>
<summary><strong>Current maturity and limitations</strong></summary>

- This is an experimental research repository. Interfaces and implementation details may change.
- The project does not claim production readiness, instruction-following quality, or assistant-level capabilities.
- The committed configuration is not proof of a completed long-duration pretraining run.
- No validated pretrained checkpoint is currently published in the repository.
- CUDA, Triton, and Mojo work is at the kernel/experiment level; their performance must be measured on suitable hardware.
- Dataset and tokenizer compatibility must be checked before training. Do not assume an arbitrary corpus can be passed directly into the current pipeline.
- Benchmark numbers must always be read with their hardware, dtype, workload, and parity result.

</details>

## Roadmap

The next engineering priorities are:

- Harden dataset ingestion, including Parquet-capable sources and preservation of official dataset splits.
- Enforce exact tokenizer/model vocabulary compatibility before training or generation.
- Make data preparation idempotent and verify shard manifests and checksums.
- ~~Strengthen checkpoint resume so optimizer, RNG, data-order, and best-validation state are reproducible.~~ Done: the checkpoint carries the data cursor and best score, the config's peak LR wins over the saved one, and `just wsl-resume` requires a killed-and-resumed loss curve to match an uninterrupted run.
- Add a clean end-to-end smoke test: data → tokenizer → packed shards → forward/backward → checkpoint → resume → generation.
- Run and publish GPU parity and performance measurements on a documented device.
- Expand benchmark coverage only when the workload and correctness contract are explicit.

## Contributing

Contributions are welcome once they preserve the project's central rule: **correctness must be established before performance is reported.**

For a useful issue or pull request, include:

- The exact commit, operating system, hardware, and toolchain versions.
- The command used to reproduce the behavior.
- Expected and actual behavior, including logs or a minimal test where possible.
- For performance work, workload shape, dtype, warm-up, repetitions, median, and parity result.

Useful entry points:

- [Open an issue](https://github.com/AHK811/Brain-1/issues)
- [Open a pull request](https://github.com/AHK811/Brain-1/pulls)
- [View contributors](https://github.com/AHK811/Brain-1/graphs/contributors)

### Contributors

The contributor panel below is generated from the repository's GitHub contribution history and updates independently of this README.

<p align="center">
  <a href="https://github.com/AHK811/Brain-1/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=AHK811/Brain-1" alt="Brain-1 contributors" />
  </a>
</p>

---

<div align="center">

**Brain-1** · Research, implementation, and measurement.

[GitHub repository](https://github.com/AHK811/Brain-1) · [Issues](https://github.com/AHK811/Brain-1/issues) · [Discussions](https://github.com/AHK811/Brain-1/discussions)

</div>
