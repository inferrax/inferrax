//! Generic, architecture-agnostic PEFT LoRA adapter loader & shared GPU packer.
//!
//! Validates `adapter_config.json` and SafeTensors shapes at the boundary so
//! `OpsTape` models can attach both standard 2D linear LoRAs (`A: [r, K]`, `B: [N, r]`)
//! and 3D stacked MoE expert LoRAs (`A: [E_a, r, K]`, `B: [E_b, N, r]` with shared or
//! per-expert factors) evaluated unmerged in BF16 without re-quantizing base weights,
//! sharing a single GPU LoRA buffer across concurrent requests.

use crate::checkpoint::Checkpoint;
use crate::linear::Linear;
use crate::ops::{OpsBuf, OpsBuffer};
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

#[derive(Clone, Debug)]
struct TensorLoc {
    shard: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
}

/// Validated descriptor for a standard 2D LoRA pair (`A: [r, in_dim]`, `B: [out_dim, r]`).
#[derive(Clone, Debug)]
pub(crate) struct DenseLora {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scale: f32,
    a: TensorLoc,
    b: TensorLoc,
}

/// Validated descriptor for a 3D stacked MoE expert LoRA pair:
/// `A: [E_a, r, in_dim]`, `B: [E_b, out_dim, r]` where `E_a, E_b ∈ {1, num_experts}`.
#[derive(Clone, Debug)]
pub(crate) struct MoeLora {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub experts_a: usize,
    pub experts_b: usize,
    pub scale: f32,
    a: TensorLoc,
    b: TensorLoc,
}

/// Packed byte offsets inside a shared GPU BF16 LoRA buffer for one 2D linear adapter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseLoraGpu {
    pub a_off: usize,
    pub b_off: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
}

/// Packed byte offsets inside a shared GPU BF16 LoRA buffer for one 3D MoE expert adapter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeLoraGpu {
    pub a_off: usize,
    pub b_off: usize,
    pub rank: usize,
    pub shared_a: bool,
    pub shared_b: bool,
    pub scale: f32,
}

/// Builder that packs all matched LoRA BF16 tensors for a model into a single
/// 256-byte-aligned GPU `OpsBuffer` cached on [`Checkpoint`].
pub(crate) struct LoraGpuPacker {
    bytes: Vec<u8>,
    offset: usize,
    cache_hit: bool,
    pub max_dense_rank: usize,
    pub max_moe_rank: usize,
}

impl LoraGpuPacker {
    pub fn new(c: &Checkpoint) -> Self {
        Self {
            bytes: Vec::new(),
            offset: 0,
            cache_hit: c.has_cached_lora_gpu(),
            max_dense_rank: 0,
            max_moe_rank: 0,
        }
    }

    fn alloc_bytes(&mut self, data: Option<Vec<u8>>, byte_len: usize) -> usize {
        let aligned = (self.offset + 255) & !255;
        if !self.cache_hit {
            if let Some(raw) = data {
                self.bytes.resize(aligned, 0);
                self.bytes.extend_from_slice(&raw);
            }
        }
        self.offset = aligned + byte_len;
        aligned
    }

    pub fn add_dense(&mut self, adapter: &LoraAdapter, d: &DenseLora) -> Result<DenseLoraGpu, String> {
        let a_len = d.rank * d.in_dim * 2;
        let b_len = d.out_dim * d.rank * 2;
        let (a_data, b_data) = if self.cache_hit {
            (None, None)
        } else {
            (Some(adapter.dense_a_bf16(d)?), Some(adapter.dense_b_bf16(d)?))
        };
        let a_off = self.alloc_bytes(a_data, a_len);
        let b_off = self.alloc_bytes(b_data, b_len);
        self.max_dense_rank = self.max_dense_rank.max(d.rank);
        Ok(DenseLoraGpu {
            a_off,
            b_off,
            in_dim: d.in_dim,
            out_dim: d.out_dim,
            rank: d.rank,
            scale: d.scale,
        })
    }

    pub fn add_moe(&mut self, adapter: &LoraAdapter, m: &MoeLora) -> Result<MoeLoraGpu, String> {
        let a_len = m.experts_a * m.rank * m.in_dim * 2;
        let b_len = m.experts_b * m.out_dim * m.rank * 2;
        let (a_data, b_data) = if self.cache_hit {
            (None, None)
        } else {
            (Some(adapter.moe_a_bf16(m)?), Some(adapter.moe_b_bf16(m)?))
        };
        let a_off = self.alloc_bytes(a_data, a_len);
        let b_off = self.alloc_bytes(b_data, b_len);
        self.max_moe_rank = self.max_moe_rank.max(m.rank);
        Ok(MoeLoraGpu {
            a_off,
            b_off,
            rank: m.rank,
            shared_a: m.experts_a == 1,
            shared_b: m.experts_b == 1,
            scale: m.scale,
        })
    }

    pub fn finish(self, c: &Checkpoint, gpu: &Linear) -> Result<Option<Rc<OpsBuffer>>, String> {
        if self.offset == 0 {
            return Ok(None);
        }
        let expected_len = self.offset;
        let raw = self.bytes;
        let buf = c.cached_lora_gpu(|| {
            let mut b = OpsBuffer::new(gpu, expected_len, true)?;
            b.as_mut_slice::<u8>(raw.len()).copy_from_slice(&raw);
            Ok(b)
        })?;
        Ok(Some(buf))
    }
}

/// Helper for encoding a dense LoRA delta onto an [`crate::ops::OpsTape`].
#[inline]
pub(crate) fn emit_dense_lora(
    tape: &mut crate::ops::OpsTape,
    lora_buf: Option<&Rc<OpsBuffer>>,
    tmp: OpsBuf,
    x: OpsBuf,
    y: OpsBuf,
    spec: Option<DenseLoraGpu>,
    count: usize,
) {
    if let (Some(lb), Some(d)) = (lora_buf, spec) {
        tape.lora_add(
            x,
            lb.at(d.a_off),
            lb.at(d.b_off),
            tmp,
            y,
            count,
            d.in_dim,
            d.out_dim,
            d.rank,
            d.scale,
        );
    }
}

/// Immutable, validated PEFT LoRA adapter backed by read-only mmap'd SafeTensors shards.
pub struct LoraAdapter {
    dir: PathBuf,
    default_rank: usize,
    shards: Vec<Mmap>,
    dense: HashMap<String, DenseLora>,
    moe: HashMap<String, MoeLora>,
}

impl LoraAdapter {
    /// Open and validate a PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`).
    ///
    /// # Safety
    /// The SafeTensors files inside `dir` must not be modified or truncated while this
    /// adapter is alive (standard `memmap2` file-backing invariant).
    pub unsafe fn open(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("adapter_config.json");
        let cfg_file = File::open(&cfg_path)
            .map_err(|e| format!("failed to open {}: {e}", cfg_path.display()))?;
        let cfg: Value = serde_json::from_reader(std::io::BufReader::new(cfg_file))
            .map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;

        let peft_type = cfg.get("peft_type").and_then(Value::as_str).unwrap_or("LORA");
        if !peft_type.eq_ignore_ascii_case("LORA") {
            return Err(format!(
                "unsupported peft_type {peft_type:?}; only LORA is supported"
            ));
        }
        for flag in ["use_dora", "lora_bias", "fan_in_fan_out"] {
            if cfg.get(flag).and_then(Value::as_bool).unwrap_or(false) {
                return Err(format!("unsupported lora option {flag}=true"));
            }
        }
        let default_rank = cfg
            .get("r")
            .and_then(Value::as_u64)
            .filter(|&v| v > 0)
            .ok_or("adapter_config.json: missing or invalid rank `r`")? as usize;
        let default_alpha = cfg
            .get("lora_alpha")
            .and_then(Value::as_f64)
            .ok_or("adapter_config.json: missing or invalid `lora_alpha`")? as f32;
        if !default_alpha.is_finite() {
            return Err("adapter_config.json: non-finite lora_alpha".into());
        }
        let use_rslora = cfg.get("use_rslora").and_then(Value::as_bool).unwrap_or(false);
        let alpha_pattern = parse_pattern_map(cfg.get("alpha_pattern"))?;
        let rank_pattern = parse_pattern_map(cfg.get("rank_pattern"))?;

        let shard_names = resolve_adapter_shards(dir)?;
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut pairs: HashMap<String, (Option<TensorLoc>, Option<TensorLoc>)> = HashMap::new();

        for (shard_idx, name) in shard_names.iter().enumerate() {
            let file = File::open(dir.join(name))
                .map_err(|e| format!("failed to open lora shard {name}: {e}"))?;
            // SAFETY: caller guarantees files in `dir` stay immutable for the adapter's lifetime.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(|e| format!("failed to mmap lora shard {name}: {e}"))?;
            let (header_len, _) = SafeTensors::read_metadata(&mmap)
                .map_err(|e| format!("invalid safetensors header in {name}: {e}"))?;
            let data_start = 8usize
                .checked_add(header_len)
                .ok_or("safetensors header overflow")?;
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| format!("failed to parse {name}: {e}"))?;
            for (tname, view) in st.tensors() {
                let dtype = view.dtype();
                if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
                    return Err(format!("unsupported lora tensor dtype {dtype:?} on {tname}"));
                }
                let Some((module, is_b)) = split_lora_tensor_name(&tname) else {
                    return Err(format!("unrecognized lora tensor name: {tname}"));
                };
                let ptr_off = (view.data().as_ptr() as usize)
                    .checked_sub(mmap.as_ptr() as usize)
                    .ok_or_else(|| format!("invalid slice offset for {tname}"))?;
                if ptr_off < data_start || ptr_off + view.data().len() > mmap.len() {
                    return Err(format!("lora tensor {tname} out of shard bounds"));
                }
                let loc = TensorLoc {
                    shard: shard_idx,
                    range: ptr_off..ptr_off + view.data().len(),
                    dtype,
                    shape: view.shape().to_vec(),
                };
                let entry = pairs.entry(module.clone()).or_insert((None, None));
                let slot = if is_b { &mut entry.1 } else { &mut entry.0 };
                if slot.is_some() {
                    return Err(format!("duplicate lora tensor for module {module}"));
                }
                *slot = Some(loc);
            }
            shards.push(mmap);
        }

        if pairs.is_empty() {
            return Err(format!("no LoRA A/B tensor pairs found in {}", dir.display()));
        }

        let mut dense = HashMap::new();
        let mut moe = HashMap::new();
        for (module, (a_opt, b_opt)) in pairs {
            let (Some(a), Some(b)) = (a_opt, b_opt) else {
                return Err(format!("lora module {module} is missing either lora_A or lora_B"));
            };
            let alpha = lookup_pattern(&alpha_pattern, &module).unwrap_or(default_alpha);
            let cfg_rank = lookup_pattern(&rank_pattern, &module)
                .map_or(default_rank, |v| v.round() as usize);

            match (a.shape.as_slice(), b.shape.as_slice()) {
                ([ra, in_dim], [out_dim, rb]) => {
                    if *ra == 0 || *ra != *rb || *in_dim == 0 || *out_dim == 0 {
                        return Err(format!(
                            "lora module {module}: invalid 2D shapes A={:?} B={:?}",
                            a.shape, b.shape
                        ));
                    }
                    let eff_r = (*ra).max(1);
                    let _ = cfg_rank;
                    let scale = if use_rslora {
                        alpha / (eff_r as f32).sqrt()
                    } else {
                        alpha / (eff_r as f32)
                    };
                    dense.insert(
                        module,
                        DenseLora {
                            rank: *ra,
                            in_dim: *in_dim,
                            out_dim: *out_dim,
                            scale,
                            a,
                            b,
                        },
                    );
                }
                ([ea, ra, in_dim], [eb, out_dim, rb]) => {
                    if *ea == 0 || *eb == 0 || *ra == 0 || *ra != *rb || *in_dim == 0 || *out_dim == 0 {
                        return Err(format!(
                            "lora module {module}: invalid 3D MoE shapes A={:?} B={:?}",
                            a.shape, b.shape
                        ));
                    }
                    let eff_r = (*ra).max(1);
                    let _ = cfg_rank;
                    let scale = if use_rslora {
                        alpha / (eff_r as f32).sqrt()
                    } else {
                        alpha / (eff_r as f32)
                    };
                    moe.insert(
                        module,
                        MoeLora {
                            rank: *ra,
                            in_dim: *in_dim,
                            out_dim: *out_dim,
                            experts_a: *ea,
                            experts_b: *eb,
                            scale,
                            a,
                            b,
                        },
                    );
                }
                _ => {
                    return Err(format!(
                        "lora module {module}: mismatched ranks A={:?} B={:?}",
                        a.shape, b.shape
                    ));
                }
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            default_rank,
            shards,
            dense,
            moe,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn default_rank(&self) -> usize {
        self.default_rank
    }

    pub fn dense_count(&self) -> usize {
        self.dense.len()
    }

    pub fn moe_count(&self) -> usize {
        self.moe.len()
    }

    pub(crate) fn dense_for(
        &self,
        checkpoint_key: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Option<&DenseLora>, String> {
        let canon = canonical_module_key(checkpoint_key);
        let Some(d) = self.dense.get(canon) else {
            return Ok(None);
        };
        if d.in_dim != in_dim || d.out_dim != out_dim {
            return Err(format!(
                "lora dimension mismatch on {canon}: adapter [{}, {}] vs base [{out_dim}, {in_dim}]",
                d.out_dim, d.in_dim
            ));
        }
        Ok(Some(d))
    }

    pub(crate) fn dense_for_any(
        &self,
        keys: &[&str],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Option<&DenseLora>, String> {
        for k in keys {
            if let Some(d) = self.dense_for(k, out_dim, in_dim)? {
                return Ok(Some(d));
            }
        }
        Ok(None)
    }

    pub(crate) fn moe_for(
        &self,
        checkpoint_key: &str,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Option<&MoeLora>, String> {
        let canon = canonical_module_key(checkpoint_key);
        let Some(m) = self.moe.get(canon) else {
            return Ok(None);
        };
        let ok_ea = m.experts_a == 1 || m.experts_a == num_experts;
        let ok_eb = m.experts_b == 1 || m.experts_b == num_experts;
        if !ok_ea || !ok_eb || m.in_dim != in_dim || m.out_dim != out_dim {
            return Err(format!(
                "moe lora shape mismatch on {canon}: adapter A=[{},{},{}] B=[{},{},{}] vs base E={num_experts} [{out_dim}, {in_dim}]",
                m.experts_a, m.rank, m.in_dim, m.experts_b, m.out_dim, m.rank
            ));
        }
        Ok(Some(m))
    }

    pub(crate) fn moe_for_any(
        &self,
        keys: &[&str],
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Option<&MoeLora>, String> {
        for k in keys {
            if let Some(m) = self.moe_for(k, num_experts, out_dim, in_dim)? {
                return Ok(Some(m));
            }
        }
        Ok(None)
    }

    pub(crate) fn dense_a_bf16(&self, d: &DenseLora) -> Result<Vec<u8>, String> {
        self.to_bf16_bytes(&d.a)
    }

    pub(crate) fn dense_b_bf16(&self, d: &DenseLora) -> Result<Vec<u8>, String> {
        self.to_bf16_bytes(&d.b)
    }

    pub(crate) fn moe_a_bf16(&self, m: &MoeLora) -> Result<Vec<u8>, String> {
        self.to_bf16_bytes(&m.a)
    }

    pub(crate) fn moe_b_bf16(&self, m: &MoeLora) -> Result<Vec<u8>, String> {
        self.to_bf16_bytes(&m.b)
    }

    /// Reference CPU dense LoRA evaluation (BF16-quantized weights matching GPU path):
    /// `out[o] += scale * sum_r B[o, r] * sum_k A[r, k] * x[k]`.
    #[allow(dead_code)]
    pub(crate) fn apply_dense_cpu(
        &self,
        d: &DenseLora,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if x.len() != d.in_dim || out.len() != d.out_dim {
            return Err(format!(
                "dense lora cpu shape mismatch: x={} out={} vs [{}, {}]",
                x.len(),
                out.len(),
                d.out_dim,
                d.in_dim
            ));
        }
        let a = self.to_bf16_f32_vec(&d.a)?;
        let b = self.to_bf16_f32_vec(&d.b)?;
        let mut h = vec![0.0f32; d.rank];
        for (r, hr) in h.iter_mut().enumerate() {
            let ar = &a[r * d.in_dim..(r + 1) * d.in_dim];
            *hr = ar.iter().zip(x).map(|(&av, &xv)| av * xv).sum();
        }
        for (o, dst) in out.iter_mut().enumerate() {
            let br = &b[o * d.rank..(o + 1) * d.rank];
            let dot: f32 = br.iter().zip(&h).map(|(&bv, &hv)| bv * hv).sum();
            *dst += dot * d.scale;
        }
        Ok(())
    }

    /// Reference CPU 3D MoE expert LoRA evaluation for a single `(expert, x)` pair.
    #[allow(dead_code)]
    pub(crate) fn apply_moe_cpu(
        &self,
        m: &MoeLora,
        expert: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if x.len() != m.in_dim || out.len() != m.out_dim {
            return Err("moe lora cpu shape mismatch".into());
        }
        let a = self.to_bf16_f32_vec(&m.a)?;
        let b = self.to_bf16_f32_vec(&m.b)?;
        let ea = if m.experts_a == 1 { 0 } else { expert };
        let eb = if m.experts_b == 1 { 0 } else { expert };
        let a_base = ea * m.rank * m.in_dim;
        let b_base = eb * m.out_dim * m.rank;
        let mut h = vec![0.0f32; m.rank];
        for (r, hr) in h.iter_mut().enumerate() {
            let ar = &a[a_base + r * m.in_dim..a_base + (r + 1) * m.in_dim];
            *hr = ar.iter().zip(x).map(|(&av, &xv)| av * xv).sum();
        }
        for (o, dst) in out.iter_mut().enumerate() {
            let br = &b[b_base + o * m.rank..b_base + (o + 1) * m.rank];
            let dot: f32 = br.iter().zip(&h).map(|(&bv, &hv)| bv * hv).sum();
            *dst += dot * m.scale;
        }
        Ok(())
    }

    fn raw_slice(&self, loc: &TensorLoc) -> &[u8] {
        &self.shards[loc.shard][loc.range.clone()]
    }

    fn to_f32_vec(&self, loc: &TensorLoc) -> Result<Vec<f32>, String> {
        let bytes = self.raw_slice(loc);
        let out: Vec<f32> = match loc.dtype {
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Dtype::BF16 => bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            Dtype::F16 => bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            dt => return Err(format!("unsupported lora dtype {dt:?}")),
        };
        if !out.iter().all(|v| v.is_finite()) {
            return Err("non-finite weight in lora adapter".into());
        }
        Ok(out)
    }

    #[allow(dead_code)]
    fn to_bf16_f32_vec(&self, loc: &TensorLoc) -> Result<Vec<f32>, String> {
        Ok(self
            .to_f32_vec(loc)?
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect())
    }

    fn to_bf16_bytes(&self, loc: &TensorLoc) -> Result<Vec<u8>, String> {
        let bytes = self.raw_slice(loc);
        if loc.dtype == Dtype::BF16 {
            for ch in bytes.chunks_exact(2) {
                if !bf16::from_le_bytes([ch[0], ch[1]]).to_f32().is_finite() {
                    return Err("non-finite bf16 weight in lora adapter".into());
                }
            }
            return Ok(bytes.to_vec());
        }
        let vals = self.to_f32_vec(loc)?;
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        Ok(out)
    }
}

/// Strip wrapper prefixes and trailing `.weight` so adapter keys and base checkpoint keys
/// canonicalize identically across PEFT, HuggingFace, MLX, and Tinker layouts.
pub(crate) fn canonical_module_key(key: &str) -> &str {
    let mut s = key.strip_suffix(".weight").unwrap_or(key);
    loop {
        let next = s
            .strip_prefix("base_model.model.")
            .or_else(|| s.strip_prefix("model.llm."))
            .or_else(|| s.strip_prefix("model.language_model."))
            .or_else(|| s.strip_prefix("language_model.model."))
            .or_else(|| s.strip_prefix("language_model."))
            .or_else(|| s.strip_prefix("llm."))
            .or_else(|| s.strip_prefix("model."));
        match next {
            Some(rest) => s = rest,
            None => return s,
        }
    }
}

fn split_lora_tensor_name(name: &str) -> Option<(String, bool)> {
    for (suf, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_A.default.weight", false),
        (".lora_B.default.weight", true),
        (".lora_A", false),
        (".lora_B", true),
    ] {
        if let Some(stem) = name.strip_suffix(suf) {
            return Some((canonical_module_key(stem).to_owned(), is_b));
        }
    }
    None
}

fn parse_pattern_map(val: Option<&Value>) -> Result<HashMap<String, f32>, String> {
    let mut out = HashMap::new();
    let Some(obj) = val.and_then(Value::as_object) else {
        return Ok(out);
    };
    for (k, v) in obj {
        let num = v
            .as_f64()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| format!("invalid lora pattern value for {k}"))? as f32;
        out.insert(k.clone(), num);
    }
    Ok(out)
}

fn lookup_pattern(map: &HashMap<String, f32>, module: &str) -> Option<f32> {
    if let Some(&v) = map.get(module) {
        return Some(v);
    }
    map.iter()
        .find(|(k, _)| module.ends_with(k.as_str()))
        .map(|(_, &v)| v)
}

fn resolve_adapter_shards(dir: &Path) -> Result<Vec<String>, String> {
    let index = dir.join("adapter_model.safetensors.index.json");
    if index.try_exists().map_err(|e| e.to_string())? {
        let f = File::open(&index).map_err(|e| format!("{}: {e}", index.display()))?;
        let v: Value = serde_json::from_reader(std::io::BufReader::new(f))
            .map_err(|e| format!("{}: {e}", index.display()))?;
        let map = v
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or("adapter_model.safetensors.index.json: missing weight_map")?;
        let mut names = BTreeSet::new();
        for fname in map.values() {
            let s = fname
                .as_str()
                .ok_or("invalid shard filename in adapter index")?;
            let p = Path::new(s);
            if p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
                return Err(format!("adapter shard path escapes directory: {s}"));
            }
            names.insert(s.to_owned());
        }
        return Ok(names.into_iter().collect());
    }
    let single = dir.join("adapter_model.safetensors");
    if single.try_exists().map_err(|e| e.to_string())? {
        return Ok(vec!["adapter_model.safetensors".to_owned()]);
    }
    Err(format!(
        "missing adapter_model.safetensors in {}",
        dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_module_key_matches_peft_tinker_and_hf_prefixes() {
        assert_eq!(
            canonical_module_key("model.llm.layers.0.attn.wq_du.weight"),
            "layers.0.attn.wq_du"
        );
        assert_eq!(
            canonical_module_key("language_model.layers.0.attn.wq_du"),
            "layers.0.attn.wq_du"
        );
        assert_eq!(
            canonical_module_key(
                "base_model.model.model.language_model.layers.3.self_attn.q_proj.weight"
            ),
            "layers.3.self_attn.q_proj"
        );
        assert_eq!(
            split_lora_tensor_name("language_model.layers.0.mlp.experts.w1.lora_A.weight"),
            Some(("layers.0.mlp.experts.w1".into(), false))
        );
        assert_eq!(
            split_lora_tensor_name("base_model.model.layers.2.self_attn.o_proj.lora_B.default.weight"),
            Some(("layers.2.self_attn.o_proj".into(), true))
        );
    }

    #[test]
    fn gpu_dense_and_moe_lora_kernels_match_cpu_reference() {
        use crate::ops::OpsTape;

        let gpu = Linear::new().expect("Metal device");

        let make_det = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((s >> 32) as u32 as f64) / (u32::MAX as f64);
                    ((u * 2.0 - 1.0) as f32) * scale
                })
                .collect()
        };
        let to_bf16 = |vals: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            let mut exact = Vec::with_capacity(vals.len());
            for &v in vals {
                let b = bf16::from_f32(v);
                raw.extend_from_slice(&b.to_le_bytes());
                exact.push(b.to_f32());
            }
            (raw, exact)
        };
        let upload_bytes = |data: &[u8]| -> OpsBuffer {
            let mut b = OpsBuffer::new(&gpu, data.len().max(256), true).unwrap();
            b.as_mut_slice::<u8>(data.len()).copy_from_slice(data);
            b
        };
        let upload_f32 = |data: &[f32]| -> OpsBuffer {
            let mut b = OpsBuffer::new(&gpu, (data.len() * 4).max(256), true).unwrap();
            b.as_mut_slice::<f32>(data.len()).copy_from_slice(data);
            b
        };

        // 1) Dense LoRA kernel parity across aligned (in_dim % 4 == 0) and unaligned shapes.
        for &(count, in_dim, out_dim, rank) in &[(1usize, 64, 48, 8), (5, 37, 29, 6)] {
            let x = make_det(count * in_dim, 11 + count as u64, 0.8);
            let y0 = make_det(count * out_dim, 22 + in_dim as u64, 0.5);
            let (a_raw, a_f32) = to_bf16(&make_det(rank * in_dim, 33, 0.4));
            let (b_raw, b_f32) = to_bf16(&make_det(out_dim * rank, 44, 0.4));
            let scale = 1.75f32;

            let xb = upload_f32(&x);
            let ab = upload_bytes(&a_raw);
            let bb = upload_bytes(&b_raw);
            let tb = OpsBuffer::new(&gpu, (count * rank * 4).max(256), false).unwrap();
            let yb = upload_f32(&y0);

            let mut tape = OpsTape::default();
            tape.lora_add(
                xb.as_buf(),
                ab.as_buf(),
                bb.as_buf(),
                tb.as_buf(),
                yb.as_buf(),
                count,
                in_dim,
                out_dim,
                rank,
                scale,
            );
            tape.execute(&gpu, &[]).unwrap();
            let got = yb.as_slice::<f32>(count * out_dim);

            let mut max_diff = 0.0f32;
            for t in 0..count {
                let xt = &x[t * in_dim..(t + 1) * in_dim];
                let mut h = vec![0.0f32; rank];
                for r in 0..rank {
                    h[r] = a_f32[r * in_dim..(r + 1) * in_dim]
                        .iter()
                        .zip(xt)
                        .map(|(&a, &xv)| a * xv)
                        .sum();
                }
                for o in 0..out_dim {
                    let dot: f32 = b_f32[o * rank..(o + 1) * rank]
                        .iter()
                        .zip(&h)
                        .map(|(&b, &hv)| b * hv)
                        .sum();
                    let expected = y0[t * out_dim + o] + dot * scale;
                    max_diff = max_diff.max((got[t * out_dim + o] - expected).abs());
                }
            }
            assert!(
                max_diff < 1e-4,
                "dense lora_add mismatch ({count}x{in_dim}->{out_dim} r={rank}): {max_diff:.3e}"
            );
        }

        // 2) Stacked MoE LoRA A + W2 weighted combine parity (shared/per-expert, f32 & f16 inputs).
        for &(shared_a, shared_b, in_f16) in &[
            (true, false, false),
            (false, true, true),
            (false, false, true),
            (true, true, false),
        ] {
            let count = 4usize;
            let top_k = 2usize;
            let n_exp = 4usize;
            let in_dim = 48usize;
            let hidden = 36usize;
            let rank = 6usize;
            let scale = 1.25f32;
            let top_ids: Vec<u32> = vec![0, 3, 2, 1, 1, 0, 3, 2];
            let top_wts: Vec<f32> = vec![0.7, 0.3, 0.6, 0.4, 0.8, 0.2, 0.55, 0.45];

            let per_slot_in = in_f16;
            let x_rows = if per_slot_in { count * top_k } else { count };
            let x_f32_raw = make_det(x_rows * in_dim, 101, 0.7);
            let (x_buf, x_exact): (OpsBuffer, Vec<f32>) = if in_f16 {
                let mut raw = Vec::with_capacity(x_f32_raw.len() * 2);
                let mut ex = Vec::with_capacity(x_f32_raw.len());
                for &v in &x_f32_raw {
                    let h = f16::from_f32(v);
                    raw.extend_from_slice(&h.to_le_bytes());
                    ex.push(h.to_f32());
                }
                (upload_bytes(&raw), ex)
            } else {
                (upload_f32(&x_f32_raw), x_f32_raw)
            };

            let ea_n = if shared_a { 1 } else { n_exp };
            let eb_n = if shared_b { 1 } else { n_exp };
            let (a_raw, a_f32) = to_bf16(&make_det(ea_n * rank * in_dim, 202, 0.35));
            let (b_raw, b_f32) = to_bf16(&make_det(eb_n * hidden * rank, 303, 0.35));
            let out0 = make_det(count * hidden, 404, 0.25);

            let mut ids_buf = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            ids_buf.as_mut_slice::<u32>(count * top_k).copy_from_slice(&top_ids);
            let wts_buf = upload_f32(&top_wts);
            let a_buf = upload_bytes(&a_raw);
            let b_buf = upload_bytes(&b_raw);
            let h_buf = OpsBuffer::new(&gpu, (count * top_k * rank * 4).max(256), true).unwrap();
            let out_buf = upload_f32(&out0);

            let mut tape = OpsTape::default();
            tape.moe_lora_a(
                x_buf.as_buf(),
                ids_buf.as_buf(),
                a_buf.as_buf(),
                h_buf.as_buf(),
                count,
                top_k,
                in_dim,
                rank,
                shared_a,
                per_slot_in,
                in_f16,
            );
            if per_slot_in {
                tape.moe_lora_w2_add(
                    wts_buf.as_buf(),
                    ids_buf.as_buf(),
                    h_buf.as_buf(),
                    b_buf.as_buf(),
                    out_buf.as_buf(),
                    count,
                    top_k,
                    hidden,
                    rank,
                    shared_b,
                    scale,
                );
            }
            tape.execute(&gpu, &[]).unwrap();

            let h_rows = if shared_a && !per_slot_in { count } else { count * top_k };
            let got_h = h_buf.as_slice::<f32>(h_rows * rank);
            let mut max_h_diff = 0.0f32;
            let mut ref_h = vec![0.0f32; h_rows * rank];
            for row in 0..h_rows {
                let x_row = if shared_a && !per_slot_in {
                    row
                } else if per_slot_in {
                    row
                } else {
                    row / top_k
                };
                let ea = if shared_a { 0 } else { top_ids[row] as usize };
                let xr = &x_exact[x_row * in_dim..(x_row + 1) * in_dim];
                for r in 0..rank {
                    let ar = &a_f32[(ea * rank + r) * in_dim..(ea * rank + r + 1) * in_dim];
                    let val: f32 = ar.iter().zip(xr).map(|(&a, &xv)| a * xv).sum();
                    ref_h[row * rank + r] = val;
                    max_h_diff = max_h_diff.max((got_h[row * rank + r] - val).abs());
                }
            }
            assert!(
                max_h_diff < 1e-4,
                "moe_lora_a mismatch (sa={shared_a} sb={shared_b} f16={in_f16}): {max_h_diff:.3e}"
            );

            if per_slot_in {
                let got_out = out_buf.as_slice::<f32>(count * hidden);
                let mut max_o_diff = 0.0f32;
                for t in 0..count {
                    for o in 0..hidden {
                        let mut acc = out0[t * hidden + o];
                        for k in 0..top_k {
                            let slot = t * top_k + k;
                            let eb = if shared_b { 0 } else { top_ids[slot] as usize };
                            let br = &b_f32[(eb * hidden + o) * rank..(eb * hidden + o + 1) * rank];
                            let hr = &ref_h[slot * rank..(slot + 1) * rank];
                            let dot: f32 = br.iter().zip(hr).map(|(&b, &hv)| b * hv).sum();
                            acc += top_wts[slot] * dot * scale;
                        }
                        max_o_diff = max_o_diff.max((got_out[t * hidden + o] - acc).abs());
                    }
                }
                assert!(
                    max_o_diff < 1e-4,
                    "moe_lora_w2_add mismatch (sa={shared_a} sb={shared_b}): {max_o_diff:.3e}"
                );
            }
        }
    }
}
