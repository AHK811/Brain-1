use anyhow::{bail, ensure, Context, Result};
use brainlab_infer::model::{route_topk, ModelSpec, Weights};
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RuntimeOptions {
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default)]
    pub cuda_device: usize,
    #[serde(default = "default_precision")]
    pub precision: String,
    #[serde(default = "default_allow_cpu_fallback")]
    pub allow_cpu_fallback: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RuntimeConfig {
    #[serde(default)]
    pub runtime: RuntimeOptions,
}

fn default_backend() -> String {
    "auto".to_string()
}
fn default_precision() -> String {
    "fp32".to_string()
}
fn default_allow_cpu_fallback() -> bool {
    true
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            backend: default_backend(),
            cuda_device: 0,
            precision: default_precision(),
            allow_cpu_fallback: true,
        }
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            runtime: RuntimeOptions::default(),
        }
    }
}

impl RuntimeConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path)
            .with_context(|| format!("reading runtime config {}", path.display()))?;
        let config: Self = toml::from_str(&source)
            .with_context(|| format!("parsing runtime config {}", path.display()))?;
        ensure!(
            config.runtime.precision == "fp32",
            "Rust accelerator currently supports precision = \"fp32\"; requested {:?}",
            config.runtime.precision
        );
        ensure!(
            matches!(config.runtime.backend.as_str(), "auto" | "cpu" | "cuda"),
            "runtime.backend must be auto, cpu, or cuda"
        );
        Ok(config)
    }
}

pub fn resolve_device(
    requested: &str,
    cuda_device: usize,
    allow_cpu_fallback: bool,
) -> Result<(Device, String)> {
    if requested == "cpu" {
        return Ok((Device::Cpu, "cpu".to_string()));
    }
    if requested == "auto" {
        #[cfg(feature = "cuda")]
        {
            match Device::new_cuda(cuda_device) {
                Ok(device) => return Ok((device, format!("cuda:{cuda_device}"))),
                Err(error) if !allow_cpu_fallback => {
                    return Err(error)
                        .context("CUDA initialization failed and CPU fallback is disabled");
                }
                Err(_) => {}
            }
        }
        #[cfg(not(feature = "cuda"))]
        if !allow_cpu_fallback {
            bail!(
                "this binary was built without CUDA support; rebuild with --features cuda or allow CPU fallback"
            );
        }
        return Ok((Device::Cpu, "cpu (auto fallback)".to_string()));
    }
    let index = if requested == "cuda" {
        cuda_device
    } else if let Some(raw) = requested.strip_prefix("cuda:") {
        raw.parse::<usize>()
            .with_context(|| format!("invalid CUDA device selector {requested:?}"))?
    } else {
        bail!("device must be auto, cpu, cuda, or cuda:N");
    };
    #[cfg(feature = "cuda")]
    {
        let device = Device::new_cuda(index)
            .with_context(|| format!("could not initialize CUDA device {index}"))?;
        Ok((device, format!("cuda:{index}")))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = index;
        bail!(
            "CUDA support is not compiled into this binary; rebuild with cargo build --release -p brainlab-infer-gpu --features cuda"
        )
    }
}

pub struct AcceleratorEngine {
    spec: ModelSpec,
    device: Device,
    tensors: BTreeMap<String, Tensor>,
}

impl AcceleratorEngine {
    /// Copies the validated canonical safetensors weights once to the selected runtime device.
    pub fn from_weights(weights: &Weights, device: Device) -> Result<Self> {
        weights.spec.validate()?;
        let mut tensors = BTreeMap::new();
        for (name, shape) in weights.spec.expected_shapes() {
            let values = weights.tensor(&name)?;
            let tensor = Tensor::from_vec(values.to_vec(), shape.as_slice(), &device)
                .with_context(|| format!("moving tensor {name} to accelerator"))?;
            tensors.insert(name, tensor);
        }
        Ok(Self {
            spec: weights.spec.clone(),
            device,
            tensors,
        })
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("checkpoint has no tensor {name}"))
    }

    fn linear(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        input.matmul(&weight.t()?).map_err(Into::into)
    }

    fn rmsnorm(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let mean_square = input.sqr()?.mean_keepdim(1)?;
        let denominator = mean_square
            .affine(1.0, self.spec.rms_norm_eps as f64)?
            .sqrt()?
            .recip()?;
        let normalized = input.broadcast_mul(&denominator)?;
        normalized
            .broadcast_mul(&weight.reshape((1, self.spec.d_model))?)
            .map_err(Into::into)
    }

    fn rotate_half(&self, input: &Tensor, sequence: usize) -> Result<Tensor> {
        let half = self.spec.head_dim / 2;
        let mut cosine = Vec::with_capacity(sequence * half);
        let mut sine = Vec::with_capacity(sequence * half);
        for position in 0..sequence {
            for index in 0..half {
                let inverse_frequency = self.spec.rope_theta.powf(-(index as f32) / (half as f32));
                let angle = position as f32 * inverse_frequency;
                cosine.push(angle.cos());
                sine.push(angle.sin());
            }
        }
        let shape = (1, 1, sequence, half);
        let cos = Tensor::from_vec(cosine, shape, &self.device)?;
        let sin = Tensor::from_vec(sine, shape, &self.device)?;
        let first = input.narrow(3, 0, half)?;
        let second = input.narrow(3, half, half)?;
        let first_rotated = first
            .broadcast_mul(&cos)?
            .broadcast_sub(&second.broadcast_mul(&sin)?)?;
        let second_rotated = second
            .broadcast_mul(&cos)?
            .broadcast_add(&first.broadcast_mul(&sin)?)?;
        Tensor::cat(&[&first_rotated, &second_rotated], 3).map_err(Into::into)
    }

    fn causal_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        sequence: usize,
    ) -> Result<Tensor> {
        let heads = self.spec.n_heads;
        let kv_heads = self.spec.n_kv_heads;
        let group_size = heads / kv_heads;
        let head_dim = self.spec.head_dim;
        let key = key
            .reshape((1, kv_heads, 1, sequence, head_dim))?
            .broadcast_as((1, kv_heads, group_size, sequence, head_dim))?
            .reshape((1, heads, sequence, head_dim))?;
        let value = value
            .reshape((1, kv_heads, 1, sequence, head_dim))?
            .broadcast_as((1, kv_heads, group_size, sequence, head_dim))?
            .reshape((1, heads, sequence, head_dim))?;

        let mut mask = vec![0.0f32; sequence * sequence];
        for row in 0..sequence {
            for column in (row + 1)..sequence {
                mask[row * sequence + column] = -1.0e9;
            }
        }
        let mask = Tensor::from_vec(mask, (1, 1, sequence, sequence), &self.device)?;
        let scores = query
            .matmul(&key.transpose(2, 3)?)?
            .affine(self.spec.attn_scale() as f64, 0.0)?
            .broadcast_add(&mask)?;
        softmax(&scores, 3)?.matmul(&value).map_err(Into::into)
    }

    fn expert(&self, input: &Tensor, prefix: &str) -> Result<Tensor> {
        let gate = self.linear(input, self.tensor(&format!("{prefix}mlp_gate.weight"))?)?;
        let up = self.linear(input, self.tensor(&format!("{prefix}mlp_up.weight"))?)?;
        let hidden = gate.silu()?.broadcast_mul(&up)?;
        self.linear(&hidden, self.tensor(&format!("{prefix}mlp_down.weight"))?)
            .map_err(Into::into)
    }

    fn feed_forward(&self, input: &Tensor, layer: usize) -> Result<Tensor> {
        let prefix = format!("layers.{layer}.");
        if self.spec.n_experts == 1 {
            return self.expert(input, &prefix);
        }

        let router = self.linear(input, self.tensor(&(prefix.clone() + "mlp_router.weight"))?)?;
        let router_rows = router.to_vec2::<f32>()?;
        let mut positions = vec![Vec::<u32>::new(); self.spec.n_experts];
        let mut gates = vec![Vec::<f32>::new(); self.spec.n_experts];
        for (position, row) in router_rows.iter().enumerate() {
            for (expert, probability) in route_topk(row, self.spec.experts_per_token)? {
                positions[expert].push(position as u32);
                gates[expert].push(probability);
            }
        }

        let mut output = Tensor::zeros(
            (router_rows.len(), self.spec.d_model),
            DType::F32,
            &self.device,
        )?;
        for expert in 0..self.spec.n_experts {
            if positions[expert].is_empty() {
                continue;
            }
            let indices = Tensor::from_vec(
                positions[expert].clone(),
                (positions[expert].len(),),
                &self.device,
            )?;
            let selected = input.index_select(&indices, 0)?;
            let expert_output = self.expert(&selected, &format!("{prefix}experts.{expert}."))?;
            let probabilities = Tensor::from_vec(
                gates[expert].clone(),
                (gates[expert].len(), 1),
                &self.device,
            )?;
            let weighted = expert_output.broadcast_mul(&probabilities)?;
            output = output.index_add(&indices, &weighted, 0)?;
        }
        Ok(output)
    }

    fn forward_inner(&self, ids: &[u32], last_only: bool) -> Result<Vec<Vec<f32>>> {
        ensure!(!ids.is_empty(), "input must contain at least one token");
        ensure!(
            ids.len() <= self.spec.context_len,
            "sequence length {} exceeds context_len {}",
            ids.len(),
            self.spec.context_len
        );
        ensure!(
            ids.iter().all(|id| (*id as usize) < self.spec.vocab_size),
            "input contains a token outside vocabulary size {}",
            self.spec.vocab_size
        );

        let sequence = ids.len();
        let token_ids = Tensor::new(ids, &self.device)?;
        let mut hidden = self.tensor("token_emb.weight")?.embedding(&token_ids)?;

        for layer in 0..self.spec.n_layers {
            let prefix = format!("layers.{layer}.");
            let normalized = self.rmsnorm(
                &hidden,
                self.tensor(&(prefix.clone() + "attn_norm.weight"))?,
            )?;
            let qkv = self.linear(
                &normalized,
                self.tensor(&(prefix.clone() + "attn_qkv.weight"))?,
            )?;
            let d_model = self.spec.d_model;
            let kv_width = self.spec.kv_width();
            let query = qkv.narrow(1, 0, d_model)?
                .reshape((1, sequence, self.spec.n_heads, self.spec.head_dim))?
                .transpose(1, 2)?;
            let key = qkv.narrow(1, d_model, kv_width)?
                .reshape((1, sequence, self.spec.n_kv_heads, self.spec.head_dim))?
                .transpose(1, 2)?;
            let value = qkv.narrow(1, d_model + kv_width, kv_width)?
                .reshape((1, sequence, self.spec.n_kv_heads, self.spec.head_dim))?
                .transpose(1, 2)?;

            let query = self.rotate_half(&query, sequence)?;
            let key = self.rotate_half(&key, sequence)?;
            let attended = self.causal_attention(&query, &key, &value, sequence)?
                .transpose(1, 2)?
                .reshape((sequence, d_model))?;
            let attention_update = self.linear(
                &attended,
                self.tensor(&(prefix.clone() + "attn_proj.weight"))?,
            )?;
            hidden = hidden.broadcast_add(&attention_update)?;

            let normalized = self.rmsnorm(&hidden, self.tensor(&(prefix + "mlp_norm.weight"))?)?;
            let feed_forward = self.feed_forward(&normalized, layer)?;
            hidden = hidden.broadcast_add(&feed_forward)?;
        }

        let normalized = self.rmsnorm(&hidden, self.tensor("final_norm.weight")?)?;
        let normalized = if last_only {
            normalized.narrow(0, sequence - 1, 1)?
        } else {
            normalized
        };
        let logits = self.linear(
            &normalized,
            self.tensor(if self.spec.tie_embeddings {
                "token_emb.weight"
            } else {
                "lm_head.weight"
            })?,
        )?;
        logits.to_vec2::<f32>().map_err(Into::into)
    }

    /// Runs the full sequence and returns [sequence, vocabulary] FP32 logits.
    pub fn forward(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.forward_inner(ids, false)
    }

    /// Runs the full context but projects only the final row to vocabulary logits.
    /// This initial version recomputes context for each generated token; it has no device KV cache.
    pub fn forward_last(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let rows = self.forward_inner(ids, true)?;
        rows.into_iter()
            .next()
            .context("accelerator returned no final logits row")
    }
}

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
