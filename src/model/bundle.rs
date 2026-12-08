//! Memory-mapped WARP bundle loader (`warp_w4a16.safetensors`, `warp_qsa.safetensors`,
//! `warp_ncm_pyramid.safetensors`, `warp_meta.json`, `tokenizer/tokenizer.json`).
//! Pure CPU: header parsing + zero-copy tensor views over the mmap.

use anyhow::{Context, Result, anyhow, bail};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl TensorEntry {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One memory-mapped `.safetensors` file with a pre-parsed tensor index.
pub struct SafetensorsFile {
    pub path: PathBuf,
    mmap: Mmap,
    data_offset: usize,
    tensors: HashMap<String, TensorEntry>,
    pub metadata: HashMap<String, String>,
}

/// Zero-copy view of one tensor inside the mmap.
pub struct TensorRef<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

impl TensorRef<'_> {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Convert F32/BF16/F16 to an owned f32 vector (exact for bf16/f16 -> f32).
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let b = self.bytes;
        Ok(match self.dtype {
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::BF16 => b.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            other => bail!("tensor {} has dtype {other:?}, expected a float dtype", self.name),
        })
    }

    /// Convert any float dtype to BF16 bits with round-to-nearest-even (PyTorch `.to(torch.bfloat16)`).
    pub fn to_bf16_bits(&self) -> Result<Vec<u16>> {
        if self.dtype == Dtype::BF16 {
            return Ok(self.bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
        }
        Ok(self.to_f32_vec()?.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect())
    }

    pub fn to_bool_vec(&self) -> Result<Vec<bool>> {
        match self.dtype {
            Dtype::BOOL | Dtype::U8 => Ok(self.bytes.iter().map(|&v| v != 0).collect()),
            other => bail!("tensor {} has dtype {other:?}, expected bool", self.name),
        }
    }

    pub fn expect(&self, dtype: Dtype, shape: &[usize]) -> Result<()> {
        if self.dtype != dtype || self.shape != shape {
            bail!("tensor {}: expected {dtype:?}{shape:?}, found {:?}{:?}", self.name, self.dtype, self.shape);
        }
        Ok(())
    }
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the bundle files are immutable while the daemon runs.
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        let (header_len, meta) =
            SafeTensors::read_metadata(&mmap).map_err(|e| anyhow!("{}: invalid safetensors header: {e:?}", path.display()))?;
        let data_offset = 8 + header_len;
        let mut tensors = HashMap::new();
        for (name, info) in meta.tensors() {
            let (start, end) = info.data_offsets;
            if data_offset + end > mmap.len() {
                bail!("{}: tensor {name} data out of bounds", path.display());
            }
            tensors.insert(name, TensorEntry { dtype: info.dtype, shape: info.shape.clone(), start, end });
        }
        let metadata = meta.metadata().clone().unwrap_or_default();
        Ok(Self { path, mmap, data_offset, tensors, metadata })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn entry(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn get(&self, name: &str) -> Result<TensorRef<'_>> {
        let (k, e) = self.tensors.get_key_value(name).ok_or_else(|| anyhow!("{}: missing tensor {name}", self.path.display()))?;
        Ok(TensorRef {
            name: k.as_str(),
            dtype: e.dtype,
            shape: &e.shape,
            bytes: &self.mmap[self.data_offset + e.start..self.data_offset + e.end],
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.tensors.values().map(|e| e.end - e.start).sum()
    }
}

/// Parsed `warp_meta.json`.
#[derive(Debug, Clone)]
pub struct WarpMeta {
    pub raw: serde_json::Value,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub eos_token_id: u32,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub layer_types: Vec<String>,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub default_loops: usize,
    pub max_loops: usize,
    pub overrefusal_layers: Vec<usize>,
    pub overrefusal_strength: f32,
    pub base_model: String,
}

fn get_usize(v: &serde_json::Value, path: &str) -> Result<usize> {
    v.pointer(path).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| anyhow!("warp_meta.json: missing integer {path}"))
}

fn get_f64(v: &serde_json::Value, path: &str) -> Result<f64> {
    v.pointer(path).and_then(|x| x.as_f64()).ok_or_else(|| anyhow!("warp_meta.json: missing number {path}"))
}

impl WarpMeta {
    pub fn parse(raw: serde_json::Value) -> Result<Self> {
        let layer_types: Vec<String> = raw
            .pointer("/text_config/layer_types")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("warp_meta.json: missing text_config.layer_types"))?
            .iter()
            .map(|x| x.as_str().unwrap_or("").to_string())
            .collect();
        let overrefusal_layers = raw
            .pointer("/loop_config/overrefusal_layers")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
            .unwrap_or_default();
        Ok(Self {
            hidden_size: get_usize(&raw, "/text_config/hidden_size")?,
            intermediate_size: get_usize(&raw, "/text_config/intermediate_size")?,
            num_layers: get_usize(&raw, "/text_config/num_hidden_layers")?,
            vocab_size: get_usize(&raw, "/text_config/vocab_size")?,
            rms_norm_eps: get_f64(&raw, "/text_config/rms_norm_eps")? as f32,
            eos_token_id: get_usize(&raw, "/text_config/eos_token_id")? as u32,
            head_dim: get_usize(&raw, "/text_config/head_dim")?,
            num_attention_heads: get_usize(&raw, "/text_config/num_attention_heads")?,
            num_key_value_heads: get_usize(&raw, "/text_config/num_key_value_heads")?,
            rope_theta: get_f64(&raw, "/text_config/rope_parameters/rope_theta")?,
            partial_rotary_factor: get_f64(&raw, "/text_config/rope_parameters/partial_rotary_factor")?,
            linear_num_key_heads: get_usize(&raw, "/text_config/linear_num_key_heads")?,
            linear_num_value_heads: get_usize(&raw, "/text_config/linear_num_value_heads")?,
            linear_key_head_dim: get_usize(&raw, "/text_config/linear_key_head_dim")?,
            linear_value_head_dim: get_usize(&raw, "/text_config/linear_value_head_dim")?,
            linear_conv_kernel_dim: get_usize(&raw, "/text_config/linear_conv_kernel_dim")?,
            core_start: get_usize(&raw, "/loop_config/core_start")?,
            core_end: get_usize(&raw, "/loop_config/core_end")?,
            default_loops: get_usize(&raw, "/loop_config/default_loops")?,
            max_loops: get_usize(&raw, "/loop_config/max_loops")?,
            overrefusal_strength: get_f64(&raw, "/loop_config/overrefusal_strength")? as f32,
            overrefusal_layers,
            base_model: raw.get("base_model").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            layer_types,
            raw,
        })
    }
}

/// All CPU-side bundle artefacts (no GPU state).
pub struct Bundle {
    pub dir: PathBuf,
    pub meta: WarpMeta,
    pub weights: SafetensorsFile,
    pub qsa: Option<SafetensorsFile>,
    pub ncm: Option<SafetensorsFile>,
    pub tokenizer_json: PathBuf,
}

impl Bundle {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let meta_raw: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("warp_meta.json")).with_context(|| format!("read {}/warp_meta.json", dir.display()))?,
        )
        .context("parse warp_meta.json")?;
        let meta = WarpMeta::parse(meta_raw)?;
        let weights = SafetensorsFile::open(dir.join("warp_w4a16.safetensors"))?;
        let qsa_path = dir.join("warp_qsa.safetensors");
        let qsa = if qsa_path.exists() && std::env::var("WARP_DISABLE_QSA").as_deref() != Ok("1") {
            Some(SafetensorsFile::open(qsa_path)?)
        } else {
            None
        };
        let ncm_path = dir.join("warp_ncm_pyramid.safetensors");
        let ncm = if ncm_path.exists() { Some(SafetensorsFile::open(ncm_path)?) } else { None };
        let tokenizer_json = dir.join("tokenizer").join("tokenizer.json");
        if !tokenizer_json.exists() {
            bail!("missing {}", tokenizer_json.display());
        }
        Ok(Self { dir, meta, weights, qsa, ncm, tokenizer_json })
    }
}
