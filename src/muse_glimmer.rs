//! Muse Glimmer (1.0 / 1.5 / text-only) dense transformer decoder built directly
//! on `inferrax`'s shared modular Metal 4.1/3.2 primitives (`crate::ops`).
//!
//! Supports all Muse Glimmer generation checkpoints and quantization layouts:
//! - Official Hugging Face (`model.language_model.*` + `lm_head`): BF16 (`Muse-Glimmer-30B`,
//!   `Muse-Glimmer-1.5-30B`), Meta `fractional_q4` INT4 (`Muse-Glimmer-1.5-30B-INT4`), and
//!   NVIDIA ModelOpt NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4`).
//! - MLX / community quants (`language_model.model.*` + `language_model.lm_head`): 4/5/6/8-bit
//!   & mixed-precision affine (`oQ4e`, `oQ6e`, `oQ3h`, `MLX-4bit` BF16 & F16 scales/biases).
//! - Standalone text exports (`model.*` + `lm_head`, `model_type: "muse_glimmer_text"`).
//! - On-load `--quant` re-quantization, FP16 & INT8 KV caches, bounded shared-memory streaming
//!   (`0 B` swap), prefix caching (`snapshot_prompt`, `restore_prompt_snapshot`, `clone_live`),
//!   and full DFlash2 target tap capture + linear & branching-tree verification.

use crate::checkpoint::{Checkpoint, KvCacheMode};
use crate::linear::{BufferSnapshot, Linear, NativeProjection, Packed, all_finite};
use crate::ops::{
    OpsAttnParams, OpsBatchSeqItem, OpsBuf, OpsBuffer, OpsPostPreNormXhParams, OpsQkRopeKvParams,
    OpsTape, OpsTreeKvLayerItem, OpsTreeKvParams, OpsTreeMeta,
};
use safetensors::Dtype;
use serde_json::Value;
use std::ffi::c_void;

/// Maximum tokens per chunked prefill GPU submission (2048 keeps the sliding ring at the exact
/// same 4096-slot power-of-2 cap while halving GPU syncs & weight passes on 4K..131K!).
const PREFILL_CHUNK: usize = 2048;
/// Maximum trailing prompt tokens captured for DFlash2 context (matches Qwen4's 256-token capture window).
const DFLASH_CAPTURE_TAIL: usize = 256;
/// Initial per-layer KV allocation for full (global) attention layers.
const INITIAL_GLOBAL_KV_CAP: usize = 256;
/// Maximum speculative batch / tree verification window per sequence (`<= 16` tokens).
pub(crate) const MAX_VERIFY_TOKENS: usize = 16;
/// Maximum combined tokens across concurrent sequences in `forward_batch_capturing` (`<= 32` tokens).
pub(crate) const MAX_BATCH_TOKENS: usize = 32;

#[derive(Clone, Debug)]
pub(crate) struct MuseGlimmerConfig {
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) num_layers: usize,
    pub(crate) nq: usize,
    pub(crate) nk: usize,
    pub(crate) head_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) unpadded_vocab: usize,
    pub(crate) max_pos: usize,
    pub(crate) sliding_window: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) post_norm_eps: f32,
    pub(crate) qk_scale_factor: f32,
    pub(crate) output_multiplier: f32,
    pub(crate) final_logit_softcap: f32,
    pub(crate) normalize_tok_embeddings: bool,
    pub(crate) layer_is_sliding: Vec<bool>,
    pub(crate) layer_rope_theta: Vec<f32>,
    pub(crate) prefix: &'static str,
    pub(crate) head_base: &'static str,
}

impl MuseGlimmerConfig {
    pub(crate) fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let cfg = c.text();
        let req_usize = |key: &str| -> Result<usize, String> {
            cfg.get(key)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("muse_glimmer config missing or invalid {key}"))
        };
        let hidden = req_usize("hidden_size")?;
        let inter = req_usize("intermediate_size")?;
        let num_layers = req_usize("num_hidden_layers")?;
        let nq = req_usize("num_attention_heads")?;
        let nk = cfg
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(nq);
        let head_dim = cfg
            .get("head_dim")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(hidden / nq);
        let vocab = req_usize("vocab_size")?;
        let unpadded_vocab = c.unpadded_vocab_size().min(vocab);
        let max_pos = cfg
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(1_048_576);
        let sliding_window = cfg
            .get("sliding_window")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(2048);

        if !hidden.is_multiple_of(4) || !inter.is_multiple_of(4) {
            return Err(format!(
                "muse_glimmer hidden_size ({hidden}) and intermediate_size ({inter}) must be multiples of 4"
            ));
        }
        if nq == 0 || nk == 0 || !nq.is_multiple_of(nk) {
            return Err(format!(
                "muse_glimmer num_attention_heads ({nq}) must be divisible by num_key_value_heads ({nk})"
            ));
        }
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(4) {
            return Err(format!(
                "muse_glimmer unsupported head_dim {head_dim} (expected multiple of 4 in 4..=128)"
            ));
        }

        let rms_norm_eps = cfg
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32;
        let post_norm_eps = cfg
            .get("post_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-8) as f32;
        let qk_scale_factor = cfg
            .get("qk_scale_factor")
            .and_then(Value::as_f64)
            .unwrap_or(3.87) as f32;
        let output_multiplier = cfg
            .get("output_multiplier")
            .and_then(Value::as_f64)
            .unwrap_or(0.196_116_135_138_184_04) as f32;
        let final_logit_softcap = match cfg.get("final_logit_softcapping") {
            Some(Value::Null) => 0.0,
            Some(v) => v.as_f64().unwrap_or(20.0) as f32,
            None => 20.0,
        };
        let normalize_tok_embeddings = cfg
            .get("normalize_tok_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if !rms_norm_eps.is_finite()
            || rms_norm_eps <= 0.0
            || !post_norm_eps.is_finite()
            || post_norm_eps <= 0.0
            || !qk_scale_factor.is_finite()
            || !output_multiplier.is_finite()
            || !final_logit_softcap.is_finite()
            || final_logit_softcap < 0.0
        {
            return Err("muse_glimmer config contains invalid non-finite hyperparameter".into());
        }

        // Layer types: explicit `layer_types` array, or default every 4th layer from the end is full.
        let layer_is_sliding: Vec<bool> = if let Some(arr) = cfg.get("layer_types").and_then(Value::as_array) {
            if arr.len() != num_layers {
                return Err(format!(
                    "muse_glimmer layer_types length {} != num_hidden_layers {}",
                    arr.len(),
                    num_layers
                ));
            }
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => Err(format!("muse_glimmer unsupported layer_type: {other:?}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..num_layers)
                .map(|i| (num_layers - 1 - i) % 4 != 0)
                .collect()
        };

        // Per-layer RoPE theta (`0.0` = NoPE for full_attention layers!).
        let default_theta = cfg
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| cfg.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(500_000.0) as f32;
        let layer_rope_theta: Vec<f32> = if let Some(arr) = cfg.get("layer_rope_theta").and_then(Value::as_array) {
            if arr.len() != num_layers {
                return Err(format!(
                    "muse_glimmer layer_rope_theta length {} != num_hidden_layers {}",
                    arr.len(),
                    num_layers
                ));
            }
            arr.iter()
                .map(|v| {
                    let th = v.as_f64().unwrap_or(0.0) as f32;
                    if !th.is_finite() || th < 0.0 {
                        return Err(format!("muse_glimmer invalid layer_rope_theta entry: {v}"));
                    }
                    Ok(th)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            layer_is_sliding
                .iter()
                .map(|&sl| if sl { default_theta } else { 0.0 })
                .collect()
        };

        // Detect tensor prefix across official HF, MLX, and standalone text checkpoints.
        let (prefix, default_head) = if c.has_matrix("model.language_model.embed_tokens") {
            ("model.language_model", "lm_head")
        } else if c.has_matrix("language_model.model.embed_tokens") {
            ("language_model.model", "language_model.lm_head")
        } else if c.has_matrix("model.embed_tokens") {
            ("model", "lm_head")
        } else {
            return Err("muse_glimmer checkpoint missing embed_tokens tensor".into());
        };

        let tie = cfg
            .get("tie_word_embeddings")
            .or_else(|| c.config.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let head_base = if !tie && c.has_matrix(default_head) {
            default_head
        } else if !tie && c.has_matrix("lm_head") {
            "lm_head"
        } else if !tie && c.has_matrix("language_model.lm_head") {
            "language_model.lm_head"
        } else if prefix == "model.language_model" {
            "model.language_model.embed_tokens"
        } else if prefix == "language_model.model" {
            "language_model.model.embed_tokens"
        } else {
            "model.embed_tokens"
        };

        Ok(Self {
            hidden,
            inter,
            num_layers,
            nq,
            nk,
            head_dim,
            vocab,
            unpadded_vocab,
            max_pos,
            sliding_window,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcap,
            normalize_tok_embeddings,
            layer_is_sliding,
            layer_rope_theta,
            prefix,
            head_base,
        })
    }

    pub(crate) fn embed_base(&self) -> String {
        format!("{}.embed_tokens", self.prefix)
    }

    pub(crate) fn layer_prefix(&self, layer: usize) -> String {
        format!("{}.layers.{layer}", self.prefix)
    }
}

#[derive(Clone, Copy)]
struct LayerProjs {
    q: NativeProjection,
    k: NativeProjection,
    v: NativeProjection,
    gate: NativeProjection,
    o: NativeProjection,
    mlp_gate: NativeProjection,
    mlp_up: NativeProjection,
    mlp_down: NativeProjection,
}

struct LayerWeights {
    input_norm: OpsBuffer,
    post_attn_norm: OpsBuffer,
    pre_ffn_norm: OpsBuffer,
    post_ffn_norm: OpsBuffer,
    /// `Some` when all 8 projections are resident in `Checkpoint`'s shared cache;
    /// `None` when bounded-residency streaming packs this layer transiently.
    projs: Option<LayerProjs>,
}

struct LayerKvCache {
    is_sliding: bool,
    sliding_window: usize,
    nk: usize,
    hd: usize,
    kv_cap: usize,
    kv_int8: bool,
    k: OpsBuffer,
    v: OpsBuffer,
    ks: Option<OpsBuffer>,
    vs: Option<OpsBuffer>,
}

impl LayerKvCache {
    fn new(
        gpu: &Linear,
        is_sliding: bool,
        sliding_window: usize,
        nk: usize,
        hd: usize,
        kv_cap: usize,
        kv_int8: bool,
    ) -> Result<Self, String> {
        let eb = if kv_int8 { 1usize } else { 2usize };
        let kv_bytes = kv_cap
            .checked_mul(nk)
            .and_then(|n| n.checked_mul(hd))
            .and_then(|n| n.checked_mul(eb))
            .ok_or("muse_glimmer KV cache size overflow")?;
        let k = OpsBuffer::new(gpu, kv_bytes, false)?;
        let v = OpsBuffer::new(gpu, kv_bytes, false)?;
        let (ks, vs) = if kv_int8 {
            let s_bytes = kv_cap * nk * 2;
            (
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            is_sliding,
            sliding_window,
            nk,
            hd,
            kv_cap,
            kv_int8,
            k,
            v,
            ks,
            vs,
        })
    }

    fn prepare_grow(
        &self,
        gpu: &Linear,
        need: usize,
        valid_pos: usize,
        tape: &mut OpsTape,
    ) -> Result<Option<(usize, OpsBuffer, OpsBuffer, Option<OpsBuffer>, Option<OpsBuffer>)>, String> {
        if self.is_sliding || need <= self.kv_cap {
            return Ok(None);
        }
        let mut new_cap = self.kv_cap.max(INITIAL_GLOBAL_KV_CAP);
        while new_cap < need {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or("muse_glimmer global KV capacity overflow")?;
        }
        let eb = if self.kv_int8 { 1usize } else { 2usize };
        let new_bytes = new_cap * self.nk * self.hd * eb;
        let new_k = OpsBuffer::new(gpu, new_bytes, false)?;
        let new_v = OpsBuffer::new(gpu, new_bytes, false)?;
        let (new_ks, new_vs) = if self.kv_int8 {
            let s_bytes = new_cap * self.nk * 2;
            (
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
            )
        } else {
            (None, None)
        };
        let copy_rows = valid_pos.min(self.kv_cap);
        if copy_rows > 0 {
            let copy_kv = copy_rows * self.nk * self.hd * eb;
            tape.copy_buf(self.k.as_buf(), new_k.as_buf(), copy_kv);
            tape.copy_buf(self.v.as_buf(), new_v.as_buf(), copy_kv);
            if self.kv_int8 {
                let copy_s = copy_rows * self.nk * 2;
                tape.copy_buf(self.ks.as_ref().unwrap().as_buf(), new_ks.as_ref().unwrap().as_buf(), copy_s);
                tape.copy_buf(self.vs.as_ref().unwrap().as_buf(), new_vs.as_ref().unwrap().as_buf(), copy_s);
            }
        }
        Ok(Some((new_cap, new_k, new_v, new_ks, new_vs)))
    }

    fn ensure_cap(&mut self, gpu: &Linear, need: usize, valid_pos: usize) -> Result<bool, String> {
        let mut tape = OpsTape::default();
        if let Some((new_cap, new_k, new_v, new_ks, new_vs)) =
            self.prepare_grow(gpu, need, valid_pos, &mut tape)?
        {
            if !tape.is_empty() {
                tape.execute(gpu, &[])?;
            }
            self.k = new_k;
            self.v = new_v;
            self.ks = new_ks;
            self.vs = new_vs;
            self.kv_cap = new_cap;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn raw_ptrs(&self, out: &mut Vec<*mut c_void>) {
        out.push(self.k.raw());
        out.push(self.v.raw());
        if let Some(ks) = &self.ks {
            out.push(ks.raw());
        }
        if let Some(vs) = &self.vs {
            out.push(vs.raw());
        }
    }
}

struct Scratch {
    cap: usize,
    splits_cap: usize,
    batch_rows_cap: usize,
    logits_rows: usize,
    need_mlp_f32_tmp: bool,
    x_in: OpsBuffer,
    x_cur: OpsBuffer,
    x_norm: OpsBuffer,
    branch_out: OpsBuffer,
    q: OpsBuffer,
    k: OpsBuffer,
    v: OpsBuffer,
    gate: OpsBuffer,
    attn_out: OpsBuffer,
    mlp_gate: OpsBuffer,
    mlp_up: OpsBuffer,
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    mlp_xh: OpsBuffer,
    mlp_xsum: OpsBuffer,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    tree_meta: OpsBuffer,
}

impl Scratch {
    fn new(
        gpu: &Linear,
        cfg: &MuseGlimmerConfig,
        cap: usize,
        splits_cap: usize,
        need_mlp_f32_tmp: bool,
    ) -> Result<Self, String> {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.head_dim;
        let kv_dim = cfg.nk * cfg.head_dim;
        let inter = cfg.inter;
        let xh_w = h.max(q_dim);
        let mlp_tmp_bytes = if need_mlp_f32_tmp { cap * inter * 4 } else { 256 };
        let n_tiles = cfg.unpadded_vocab.div_ceil(512).max(1);
        let logits_rows = MAX_VERIFY_TOKENS.min(cap.max(1));
        let batch_rows_cap = MAX_VERIFY_TOKENS;
        Ok(Self {
            cap,
            splits_cap,
            batch_rows_cap,
            logits_rows,
            need_mlp_f32_tmp,
            x_in: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_norm: OpsBuffer::new(gpu, cap * h * 4, false)?,
            branch_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            gate: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            mlp_gate: OpsBuffer::new(gpu, mlp_tmp_bytes, false)?,
            mlp_up: OpsBuffer::new(gpu, mlp_tmp_bytes, false)?,
            x_h: OpsBuffer::new(gpu, cap * xh_w * 2, false)?,
            x_sum: OpsBuffer::new(gpu, cap * xh_w.div_ceil(64) * 4, false)?,
            mlp_xh: OpsBuffer::new(gpu, cap * inter * 2, false)?,
            mlp_xsum: OpsBuffer::new(gpu, cap * inter.div_ceil(64) * 4, false)?,
            logits: OpsBuffer::new(gpu, logits_rows * cfg.vocab * 4, true)?,
            win_ids: OpsBuffer::new(gpu, batch_rows_cap * n_tiles * 4, true)?,
            win_vals: OpsBuffer::new(gpu, batch_rows_cap * n_tiles * 4, true)?,
            part_ml: OpsBuffer::new(gpu, batch_rows_cap * cfg.nq * splits_cap * 8, false)?,
            part_o: OpsBuffer::new(gpu, batch_rows_cap * cfg.nq * splits_cap * cfg.head_dim * 4, false)?,
            tree_meta: OpsBuffer::new(gpu, std::mem::size_of::<OpsTreeMeta>().max(256), true)?,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need: usize) -> Result<(), String> {
        if need <= self.cap {
            return Ok(());
        }
        let mut next = self.cap.max(MAX_VERIFY_TOKENS);
        while next < need {
            next = (next * 2).min(PREFILL_CHUNK.max(need));
        }
        let prev_batch_rows = self.batch_rows_cap;
        *self = Self::new(gpu, cfg, next, self.splits_cap, self.need_mlp_f32_tmp)?;
        if prev_batch_rows > self.batch_rows_cap {
            self.ensure_batch_rows(gpu, cfg, prev_batch_rows, self.splits_cap)?;
        }
        Ok(())
    }

    fn ensure_batch_rows(
        &mut self,
        gpu: &Linear,
        cfg: &MuseGlimmerConfig,
        need_rows: usize,
        need_splits: usize,
    ) -> Result<(), String> {
        let rows_grow = need_rows > self.batch_rows_cap;
        let splits_grow = need_splits > self.splits_cap;
        if !rows_grow && !splits_grow {
            return Ok(());
        }
        let next_rows = if rows_grow {
            need_rows.next_power_of_two().min(MAX_BATCH_TOKENS).max(need_rows)
        } else {
            self.batch_rows_cap
        };
        let next_splits = if splits_grow {
            need_splits.next_power_of_two().min(128).max(need_splits)
        } else {
            self.splits_cap
        };
        if rows_grow {
            let n_tiles = cfg.unpadded_vocab.div_ceil(512).max(1);
            self.win_ids = OpsBuffer::new(gpu, next_rows * n_tiles * 4, true)?;
            self.win_vals = OpsBuffer::new(gpu, next_rows * n_tiles * 4, true)?;
        }
        self.part_ml = OpsBuffer::new(gpu, next_rows * cfg.nq * next_splits * 8, false)?;
        self.part_o = OpsBuffer::new(gpu, next_rows * cfg.nq * next_splits * cfg.head_dim * 4, false)?;
        self.batch_rows_cap = next_rows;
        self.splits_cap = next_splits;
        Ok(())
    }

    fn ensure_splits(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need_splits: usize) -> Result<(), String> {
        self.ensure_batch_rows(gpu, cfg, self.batch_rows_cap, need_splits)
    }

    fn ensure_logits_rows(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need_rows: usize) -> Result<(), String> {
        if need_rows <= self.logits_rows {
            return Ok(());
        }
        let next = need_rows.min(MAX_BATCH_TOKENS).max(1);
        self.logits = OpsBuffer::new(gpu, next * cfg.vocab * 4, true)?;
        self.logits_rows = next;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct PendingTreeAccept {
    base_pos: usize,
    keep: usize,
    path: [u8; 16],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkMode {
    Advance,
    EmitLast { need_logits: bool },
    VerifyAll,
}

pub(crate) struct MuseGlimmerPromptSnap {
    pub(crate) pos: usize,
    kv_caps: Vec<usize>,
    bufs: Option<BufferSnapshot>,
}

pub(crate) struct MuseGlimmer {
    cfg: MuseGlimmerConfig,
    embed_base: String,
    embed_id: usize,
    layers: Vec<LayerWeights>,
    final_norm: OpsBuffer,
    lm_head: Option<NativeProjection>,
    all_u4_nax: bool,
    kv: Vec<LayerKvCache>,
    kv_int8: bool,
    limit: usize,
    scratch: Scratch,
    taps: Option<OpsBuffer>,
    taps_count: usize,
    taps_cap: usize,
    tree_kv_tbl: OpsBuffer,
    tree_kv_dirty: bool,
    batch_seq_tbl: Option<OpsBuffer>,
    batch_seq_cap: usize,
    pending_tree_accept: Option<PendingTreeAccept>,
    tape: OpsTape,
    emb_scratch: Vec<f32>,
}

fn upload_f32_vec(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, vals.len() * 4, true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(buf)
}

fn det_kv_splits_info(base_pos: usize, count: usize, sliding: usize) -> (u32, u32) {
    let k_hi = base_pos + count;
    if sliding > 0 {
        let k_lo_min = (base_pos + 1).saturating_sub(sliding);
        let b0 = k_lo_min >> 7;
        let b1 = if k_hi > 0 { (k_hi - 1) >> 7 } else { 0 };
        (b0 as u32, (b1.saturating_sub(b0) + 1).max(1) as u32)
    } else {
        let s = if k_hi <= 256 {
            ((k_hi + 63) >> 6).max(1)
        } else if k_hi <= 4096 {
            4 + ((k_hi - 256 + 255) >> 8)
        } else if k_hi <= 16_384 {
            19 + ((k_hi - 4096 + 511) >> 9)
        } else if k_hi <= 65_536 {
            43 + ((k_hi - 16_384 + 1023) >> 10)
        } else if k_hi <= 131_072 {
            91 + ((k_hi - 65_536 + 2047) >> 11)
        } else if k_hi <= 393_216 {
            123 + ((k_hi - 131_072 + 65_535) >> 16)
        } else {
            128
        };
        (0u32, s as u32)
    }
}

fn det_kv_splits_needed(base_pos: usize, count: usize, sliding: usize) -> usize {
    det_kv_splits_info(base_pos, count, sliding).1 as usize
}

impl MuseGlimmer {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        let has_native_nax = OpsTape::has_native_nax(gpu);
        let embed_base = cfg.embed_base();
        let embed_id = c
            .matrix_entry_id(&embed_base)
            .ok_or_else(|| format!("missing embedding tensor for {embed_base}"))?;

        let mut all_u4_nax = has_native_nax
            && cfg.hidden >= 64
            && cfg.hidden.is_multiple_of(64)
            && (cfg.nq * cfg.head_dim) >= 64
            && (cfg.nq * cfg.head_dim).is_multiple_of(64)
            && cfg.inter >= 64
            && cfg.inter.is_multiple_of(64);

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let lp = cfg.layer_prefix(l);
            // Pre-add `+1.0f32` to the 4 centered layernorm weights so every fused boundary
            // kernel computes `x * inv * gamma` directly with 0-ULP parity and zero offset add!
            let load_centered_norm = |suffix: &str| -> Result<OpsBuffer, String> {
                let name = format!("{lp}.{suffix}");
                let mut v = c.cached_values(&name)?.into_owned();
                if v.len() != cfg.hidden {
                    return Err(format!("{name}: expected len {}, got {}", cfg.hidden, v.len()));
                }
                for val in &mut v {
                    *val += 1.0;
                }
                upload_f32_vec(gpu, &v)
            };
            let input_norm = load_centered_norm("input_layernorm.weight")?;
            let post_attn_norm = load_centered_norm("post_attention_layernorm.weight")?;
            let pre_ffn_norm = load_centered_norm("pre_feedforward_layernorm.weight")?;
            let post_ffn_norm = load_centered_norm("post_feedforward_layernorm.weight")?;

            let mut try_proj = |sub: &str| -> Result<Option<NativeProjection>, String> {
                let base = format!("{lp}.{sub}");
                let m = c.projection_matrix(&base, None)?;
                let is_u4 = m.quant.is_none()
                    && m.packed.is_some()
                    && m.affine.is_some_and(|a| {
                        a.bits == 4 && a.group == 64 && matches!(a.dtype, Dtype::F16 | Dtype::BF16)
                    })
                    && m.width.is_multiple_of(64);
                if !is_u4 {
                    all_u4_nax = false;
                }
                if m.packed.is_some() {
                    Ok(Some(NativeProjection::matrix(&m)?))
                } else {
                    Ok(None)
                }
            };
            let p_q = try_proj("self_attn.q_proj")?;
            let p_k = try_proj("self_attn.k_proj")?;
            let p_v = try_proj("self_attn.v_proj")?;
            let p_gate = try_proj("self_attn.gate_proj")?;
            let p_o = try_proj("self_attn.o_proj")?;
            let p_mg = try_proj("mlp.gate_proj")?;
            let p_mu = try_proj("mlp.up_proj")?;
            let p_md = try_proj("mlp.down_proj")?;

            let projs = match (p_q, p_k, p_v, p_gate, p_o, p_mg, p_mu, p_md) {
                (Some(q), Some(k), Some(v), Some(gate), Some(o), Some(mlp_gate), Some(mlp_up), Some(mlp_down)) => {
                    Some(LayerProjs { q, k, v, gate, o, mlp_gate, mlp_up, mlp_down })
                }
                _ => {
                    all_u4_nax = false;
                    None
                }
            };
            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                projs,
            });
        }

        // Standard (non-centered) final RMSNorm with `output_multiplier` folded in linearly
        // so `lm_head(final_norm_scaled(x)) == lm_head(final_norm(x)) * output_multiplier`,
        // leaving the shared target `lm_head` unmodified for DFlash2.
        let norm_name = format!("{}.norm.weight", cfg.prefix);
        let mut final_w = c.cached_values(&norm_name)?.into_owned();
        if final_w.len() != cfg.hidden {
            return Err(format!("{norm_name}: expected len {}, got {}", cfg.hidden, final_w.len()));
        }
        if cfg.output_multiplier != 1.0 {
            for v in &mut final_w {
                *v *= cfg.output_multiplier;
            }
        }
        let final_norm = upload_f32_vec(gpu, &final_w)?;

        let lm_head = {
            let m = c.projection_matrix(cfg.head_base, None)?;
            if m.rows != cfg.vocab || m.width != cfg.hidden {
                return Err(format!(
                    "{}: expected [{}, {}], got [{}, {}]",
                    cfg.head_base, cfg.vocab, cfg.hidden, m.rows, m.width
                ));
            }
            if m.packed.is_some() {
                Some(NativeProjection::matrix(&m)?)
            } else {
                None
            }
        };

        let kv_int8 = c.kv_cache() == KvCacheMode::Int8;
        // Sliding ring cap is a power of 2 >= sliding_window + PREFILL_CHUNK so neither
        // chunked prefill nor speculative verify rollback can overwrite live sliding entries.
        let sliding_kv_cap = cfg
            .sliding_window
            .checked_add(PREFILL_CHUNK)
            .and_then(usize::checked_next_power_of_two)
            .ok_or("muse_glimmer sliding_window capacity overflow")?
            .max(64);
        let global_init_cap = INITIAL_GLOBAL_KV_CAP.min(cfg.max_pos.next_power_of_two().max(64));

        let mut kv = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let is_sliding = cfg.layer_is_sliding[l];
            let cap = if is_sliding { sliding_kv_cap } else { global_init_cap };
            kv.push(LayerKvCache::new(
                gpu,
                is_sliding,
                if is_sliding { cfg.sliding_window } else { 0 },
                cfg.nk,
                cfg.head_dim,
                cap,
                kv_int8,
            )?);
        }

        let scratch = Scratch::new(gpu, &cfg, MAX_VERIFY_TOKENS, 16, !all_u4_nax)?;
        let tree_kv_tbl = OpsBuffer::new(
            gpu,
            cfg.num_layers.max(1) * std::mem::size_of::<OpsTreeKvLayerItem>(),
            true,
        )?;
        let limit = cfg.max_pos;

        let mut model = Self {
            cfg,
            embed_base,
            embed_id,
            layers,
            final_norm,
            lm_head,
            all_u4_nax,
            kv,
            kv_int8,
            limit,
            scratch,
            taps: None,
            taps_count: 0,
            taps_cap: 0,
            tree_kv_tbl,
            tree_kv_dirty: true,
            batch_seq_tbl: None,
            batch_seq_cap: 0,
            pending_tree_accept: None,
            tape: OpsTape::default(),
            emb_scratch: Vec::new(),
        };
        model.sync_tree_kv_table();
        Ok(model)
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn set_context_limit(&mut self, limit: usize) {
        self.limit = limit.min(self.cfg.max_pos);
    }

    pub(crate) fn head_base(&self) -> &'static str {
        self.cfg.head_base
    }

    pub(crate) fn can_verify(&self) -> bool {
        true
    }

    fn sync_tree_kv_table(&mut self) {
        if !self.tree_kv_dirty {
            return;
        }
        let items = self.tree_kv_tbl.as_mut_slice::<OpsTreeKvLayerItem>(self.kv.len());
        for (dst, kv) in items.iter_mut().zip(&self.kv) {
            *dst = OpsTreeKvLayerItem {
                k_addr: kv.k.gpu_address(),
                v_addr: kv.v.gpu_address(),
                ks_addr: kv.ks.as_ref().map_or(0, OpsBuffer::gpu_address),
                vs_addr: kv.vs.as_ref().map_or(0, OpsBuffer::gpu_address),
                nk: kv.nk as u32,
                head_dim: kv.hd as u32,
                kv_cap: kv.kv_cap as u32,
                sliding: kv.sliding_window as u32,
            };
        }
        self.tree_kv_dirty = false;
    }

    fn encode_pending_tree_accept(&mut self, pta: PendingTreeAccept) {
        self.sync_tree_kv_table();
        let mut resident_bufs = Vec::with_capacity(self.kv.len() * 4);
        for kv in &self.kv {
            resident_bufs.push(kv.k.as_buf());
            resident_bufs.push(kv.v.as_buf());
            if let Some(ks) = &kv.ks {
                resident_bufs.push(ks.as_buf());
            }
            if let Some(vs) = &kv.vs {
                resident_bufs.push(vs.as_buf());
            }
        }
        let params = OpsTreeKvParams {
            base_pos: pta.base_pos as u32,
            keep: pta.keep as u32,
            nk: self.cfg.nk as u32,
            head_dim: self.cfg.head_dim as u32,
            kv_cap: 0,
            sliding: 0,
            kv_int8: u32::from(self.kv_int8),
            pad0: self.kv.len() as u32,
            path: pta.path,
        };
        self.tape.tree_accept_kv_batch(
            self.tree_kv_tbl.as_buf(),
            self.kv.len(),
            self.cfg.nk,
            params,
            &resident_bufs,
        );
    }

    fn flush_pending_tree_accept(&mut self, gpu: &Linear) -> Result<(), String> {
        if let Some(pta) = self.pending_tree_accept.take() {
            self.tape.clear();
            self.encode_pending_tree_accept(pta);
            self.tape.execute(gpu, &[])?;
            self.tape.clear();
        }
        Ok(())
    }

    fn ensure_kv_cap(&mut self, gpu: &Linear, need_pos: usize, valid_pos: usize) -> Result<(), String> {
        let needs_grow = self.kv.iter().any(|kv| !kv.is_sliding && need_pos > kv.kv_cap);
        if needs_grow {
            // Compact any deferred tree KV slots BEFORE copying KV caches into larger buffers!
            self.flush_pending_tree_accept(gpu)?;
            let mut tape = OpsTape::default();
            let mut pending = Vec::new();
            for (idx, kv) in self.kv.iter().enumerate() {
                if let Some(grown) = kv.prepare_grow(gpu, need_pos, valid_pos, &mut tape)? {
                    pending.push((idx, grown));
                }
            }
            if !tape.is_empty() {
                tape.execute(gpu, &[])?;
            }
            if !pending.is_empty() {
                for (idx, (new_cap, new_k, new_v, new_ks, new_vs)) in pending {
                    let kv = &mut self.kv[idx];
                    kv.k = new_k;
                    kv.v = new_v;
                    kv.ks = new_ks;
                    kv.vs = new_vs;
                    kv.kv_cap = new_cap;
                }
                self.tree_kv_dirty = true;
            }
        }
        Ok(())
    }

    fn ensure_taps(&mut self, gpu: &Linear, n_taps: usize, rows: usize) -> Result<(), String> {
        if n_taps == 0 || rows == 0 {
            return Ok(());
        }
        if self.taps.is_some() && self.taps_count >= n_taps && self.taps_cap >= rows {
            return Ok(());
        }
        let cap_rows = rows.max(MAX_VERIFY_TOKENS);
        let bytes = n_taps
            .checked_mul(cap_rows)
            .and_then(|n| n.checked_mul(self.cfg.hidden))
            .and_then(|n| n.checked_mul(4))
            .ok_or("muse_glimmer taps buffer overflow")?;
        self.taps = Some(OpsBuffer::new(gpu, bytes, true)?);
        self.taps_count = n_taps;
        self.taps_cap = cap_rows;
        Ok(())
    }

    fn embed_tokens(&mut self, c: &Checkpoint, tokens: &[u32]) -> Result<(), String> {
        let h = self.cfg.hidden;
        let total = tokens.len() * h;
        self.emb_scratch.clear();
        self.emb_scratch.reserve(total);
        for &tok in tokens {
            c.row_into_by_id(self.embed_id, &self.embed_base, tok as usize, &mut self.emb_scratch)?;
        }
        if self.emb_scratch.len() != total || !all_finite(&self.emb_scratch) {
            return Err("non-finite muse_glimmer token embedding".into());
        }
        self.scratch.x_in.as_mut_slice::<f32>(total).copy_from_slice(&self.emb_scratch);
        Ok(())
    }

    fn load_transient_layer(&self, c: &Checkpoint, layer: usize) -> Result<(Vec<Packed>, LayerProjs), String> {
        let lp = self.cfg.layer_prefix(layer);
        let mut owned = Vec::with_capacity(8);
        let mut pack = |sub: &str| -> Result<NativeProjection, String> {
            let base = format!("{lp}.{sub}");
            let (pk, np) = c.pack_transient_projection(&base)?;
            owned.push(pk);
            Ok(np)
        };
        let q = pack("self_attn.q_proj")?;
        let k = pack("self_attn.k_proj")?;
        let v = pack("self_attn.v_proj")?;
        let gate = pack("self_attn.gate_proj")?;
        let o = pack("self_attn.o_proj")?;
        let mlp_gate = pack("mlp.gate_proj")?;
        let mlp_up = pack("mlp.up_proj")?;
        let mlp_down = pack("mlp.down_proj")?;
        Ok((owned, LayerProjs { q, k, v, gate, o, mlp_gate, mlp_up, mlp_down }))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        tape: &mut OpsTape,
        cfg: &MuseGlimmerConfig,
        lw: &LayerWeights,
        projs: &LayerProjs,
        kv: &LayerKvCache,
        scratch: &Scratch,
        next_pre_gamma: Option<OpsBuf>,
        next_pre_last_only: bool,
        next_write_xnorm: bool,
        taps_buf: Option<OpsBuf>,
        next_tap_slot: Option<usize>,
        n_taps: usize,
        tree_buf: Option<OpsBuf>,
        layer_idx: usize,
        count: usize,
        base_pos: usize,
        kv_int8: bool,
        all_u4_nax: bool,
    ) {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.head_dim;
        let inter = cfg.inter;
        let eps = cfg.rms_norm_eps;
        let post_eps = cfg.post_norm_eps;
        let theta = cfg.layer_rope_theta[layer_idx];
        let attn_scale = (cfg.head_dim as f32).sqrt().recip();

        let h_aligned = h >= 64 && h.is_multiple_of(64);
        let q_aligned = q_dim >= 64 && q_dim.is_multiple_of(64);
        let i_aligned = inter >= 64 && inter.is_multiple_of(64);

        // Use NAX prefill GEMMs only for chunked prefill (`count > MAX_VERIFY_TOKENS`),
        // keeping `count == 1` decode and `count <= 16` speculative verify on identical
        // FP32-accumulated paths for 100% bit-exact greedy parity.
        let use_nax_h = count > MAX_VERIFY_TOKENS && h_aligned;
        let use_nax_q = count > MAX_VERIFY_TOKENS && q_aligned;
        let use_nax_i = count > MAX_VERIFY_TOKENS && i_aligned;
        let write_xnorm = count <= MAX_VERIFY_TOKENS || !all_u4_nax || !h_aligned;

        let xh = scratch.x_h.as_buf();
        let xs = scratch.x_sum.as_buf();
        let mxh = scratch.mlp_xh.as_buf();
        let mxs = scratch.mlp_xsum.as_buf();

        // 1) Fused 4-way Q / K / V / Gate projection consuming prepped (x_h, x_sum) from
        //    entry or previous layer's fused post_pre_norm_xh! (1 launch, 0 multi_prep_xh!)
        tape.project_multi_prepped(
            &[
                (projs.q, scratch.q.as_buf()),
                (projs.k, scratch.k.as_buf()),
                (projs.v, scratch.v.as_buf()),
                (projs.gate, scratch.gate.as_buf()),
            ],
            scratch.x_norm.as_buf(),
            xh,
            xs,
            count,
            use_nax_h,
            h_aligned,
        );

        // 2) Single-launch fused Q-norm+RoPE + K-norm+RoPE + FP16/INT8 KV write (tree-depth-aware!).
        //    Replaces 3 launches + 2 barriers; K never round-trips back to DRAM!
        let sliding = if kv.is_sliding { kv.sliding_window as u32 } else { 0u32 };
        tape.qk_rope_kv_write(
            scratch.q.as_buf(),
            scratch.k.as_buf(),
            scratch.v.as_buf(),
            None,
            None,
            kv.k.as_buf(),
            kv.v.as_buf(),
            kv.ks.as_ref().map(OpsBuffer::as_buf),
            kv.vs.as_ref().map(OpsBuffer::as_buf),
            tree_buf,
            OpsQkRopeKvParams {
                count: count as u32,
                nq: cfg.nq as u32,
                nk: cfg.nk as u32,
                head_dim: cfg.head_dim as u32,
                base_pos: base_pos as u32,
                kv_cap: kv.kv_cap as u32,
                sliding,
                kv_int8: u32::from(kv_int8),
                q_norm_mode: 2,
                k_norm_mode: 2,
                eps,
                rope_theta: theta,
                q_scale: cfg.qk_scale_factor,
                k_scale: 1.0,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            },
        );

        // 3) Attention with fused sigmoid(gate) + direct FP16 out_h (and out_xsum on decode/verify!)
        //    Hits BM=64 NAX on prefill and L2-friendly zero-rel Split-K NAX on decode/verify (global + sliding!).
        let splits = if count <= MAX_VERIFY_TOKENS {
            scratch.splits_cap.min(128) as u32
        } else {
            1u32
        };
        let attn_p = OpsAttnParams {
            count: count as u32,
            base_pos: base_pos as u32,
            nq: cfg.nq as u32,
            nk: cfg.nk as u32,
            head_dim: cfg.head_dim as u32,
            kv_cap: kv.kv_cap as u32,
            sliding,
            d_rel: 0,
            rel_extent: 0,
            has_sink: 0,
            has_gate: 1,
            kv_int8: u32::from(kv_int8),
            scale: attn_scale,
            splits,
            k_clip_thresh: 0.0,
            v_norm_eps: 0.0,
        };
        tape.attn_flash_tree_with_xh_xsum(
            scratch.q.as_buf(),
            kv.k.as_buf(),
            kv.v.as_buf(),
            kv.ks.as_ref().map(OpsBuffer::as_buf),
            kv.vs.as_ref().map(OpsBuffer::as_buf),
            None,
            None,
            None,
            Some(scratch.gate.as_buf()),
            scratch.attn_out.as_buf(),
            if q_aligned { Some(xh) } else { None },
            if q_aligned && count <= MAX_VERIFY_TOKENS { Some(xs) } else { None },
            if count <= MAX_VERIFY_TOKENS { Some(scratch.part_ml.as_buf()) } else { None },
            if count <= MAX_VERIFY_TOKENS { Some(scratch.part_o.as_buf()) } else { None },
            tree_buf,
            attn_p,
        );

        // 4) o_proj consuming prepped (x_h, x_sum) directly from attention!
        tape.project_with_prepped_xh(
            projs.o,
            scratch.attn_out.as_buf(),
            xh,
            xs,
            scratch.branch_out.as_buf(),
            count,
            use_nax_q,
            q_aligned,
        );

        // 5) Fused post_attention_layernorm + residual add (x_cur) + pre_feedforward_layernorm
        //    -> direct FP16 x_h + exact group-64 x_sum (+ optional x_norm)! (1 launch vs 4!)
        let mut mid_flags = 1u32 | 2u32 | 8u32; // post_norm | resid_add | pre_norm
        if h_aligned {
            mid_flags |= 16u32 | 32u32; // write_xh | write_xsum
        }
        if write_xnorm {
            mid_flags |= 64u32; // write_xnorm
        }
        tape.post_pre_norm_xh(
            Some(scratch.branch_out.as_buf()),
            scratch.x_cur.as_buf(),
            Some(lw.post_attn_norm.as_buf()),
            Some(lw.pre_ffn_norm.as_buf()),
            if h_aligned { Some(xh) } else { None },
            if h_aligned { Some(xs) } else { None },
            if write_xnorm { Some(scratch.x_norm.as_buf()) } else { None },
            None,
            OpsPostPreNormXhParams {
                count: count as u32,
                dim: h as u32,
                flags: mid_flags,
                tap_stride: 0,
                tap_offset: 0,
                post_eps,
                pre_eps: eps,
                pad0: 0,
            },
        );

        // 6) Fused Gate + Up + SwiGLU -> direct FP16 mlp_xh (1 NAX launch on Metal 4.1 4-bit,
        //    eliminating ~12.8 GB/chunk DRAM traffic; automatic seamless fallback on Metal 3.2/non-4bit!).
        let need_mlp_f32 = scratch.need_mlp_f32_tmp || !all_u4_nax || !i_aligned;
        tape.affine4_swiglu(
            projs.mlp_gate,
            projs.mlp_up,
            scratch.x_norm.as_buf(),
            xh,
            xs,
            mxh,
            if need_mlp_f32 { Some(scratch.mlp_gate.as_buf()) } else { None },
            if scratch.need_mlp_f32_tmp { Some(scratch.mlp_gate.as_buf()) } else { None },
            if scratch.need_mlp_f32_tmp { Some(scratch.mlp_up.as_buf()) } else { None },
            if i_aligned { Some(mxs) } else { None },
            count,
            use_nax_h,
        );

        // 7) mlp_down consuming prepped (mlp_xh, mlp_xsum) directly!
        tape.project_with_prepped_xh(
            projs.mlp_down,
            scratch.mlp_gate.as_buf(),
            mxh,
            mxs,
            scratch.branch_out.as_buf(),
            count,
            use_nax_i,
            i_aligned,
        );

        // 8) Fused post_feedforward_layernorm + residual add (x_cur) + optional interleaved DFlash2 tap
        //    capture for layer `l + 1` + next layer's input_layernorm (or final_norm!) -> (x_h, x_sum)!
        let mut end_flags = 1u32 | 2u32; // post_norm | resid_add
        let (tap_dst, tap_stride, tap_offset) = match (taps_buf, next_tap_slot) {
            (Some(tb), Some(ti)) => {
                end_flags |= 4u32;
                (Some(tb), (n_taps * h) as u32, (ti * h) as u32)
            }
            _ => (None, 0u32, 0u32),
        };
        if next_pre_gamma.is_some() {
            end_flags |= 8u32; // pre_norm
            if h_aligned {
                end_flags |= 16u32 | 32u32; // write_xh | write_xsum
            }
            if next_write_xnorm {
                end_flags |= 64u32;
            }
            if next_pre_last_only {
                end_flags |= 128u32;
            }
        }
        tape.post_pre_norm_xh(
            Some(scratch.branch_out.as_buf()),
            scratch.x_cur.as_buf(),
            Some(lw.post_ffn_norm.as_buf()),
            next_pre_gamma,
            if next_pre_gamma.is_some() && h_aligned { Some(xh) } else { None },
            if next_pre_gamma.is_some() && h_aligned { Some(xs) } else { None },
            if next_pre_gamma.is_some() && next_write_xnorm { Some(scratch.x_norm.as_buf()) } else { None },
            tap_dst,
            OpsPostPreNormXhParams {
                count: count as u32,
                dim: h as u32,
                flags: end_flags,
                tap_stride,
                tap_offset,
                post_eps,
                pre_eps: eps,
                pad0: 0,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_gpu(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        mode: ChunkMode,
        external_taps: Option<&[usize]>,
        capture_skip: usize,
        tree: Option<&OpsTreeMeta>,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<Vec<f32>>), String> {
        let count = tokens.len();
        if count == 0 {
            return Err("empty muse_glimmer chunk".into());
        }
        let gpu = c.gpu()?;
        self.scratch.ensure_cap(gpu, &self.cfg, count)?;
        if count <= MAX_VERIFY_TOKENS {
            let need_splits = self
                .kv
                .iter()
                .map(|kv| det_kv_splits_needed(base_pos, count, if kv.is_sliding { kv.sliding_window } else { 0 }))
                .max()
                .unwrap_or(1)
                .min(128);
            self.scratch.ensure_splits(gpu, &self.cfg, need_splits)?;
        }
        if mode == ChunkMode::VerifyAll {
            self.scratch.ensure_logits_rows(gpu, &self.cfg, count)?;
        }
        self.ensure_kv_cap(gpu, base_pos + count, base_pos)?;

        let n_taps = external_taps.map_or(0, |t| t.len());
        let n_cap_rows = if n_taps > 0 { count.saturating_sub(capture_skip) } else { 0 };
        if n_taps > 0 && n_cap_rows > 0 {
            // Allocate interleaved `[count, n_taps, hidden]` so fused post_pre_norm_xh writes
            // every row directly with ZERO extra copy_buf launches and ZERO CPU transpose!
            self.ensure_taps(gpu, n_taps, count)?;
        }
        let taps_buf = if n_taps > 0 && n_cap_rows > 0 {
            self.taps.as_ref().map(OpsBuffer::as_buf)
        } else {
            None
        };

        let tree_buf = if let Some(tm) = tree {
            self.scratch.tree_meta.as_mut_slice::<OpsTreeMeta>(1)[0] = *tm;
            Some(self.scratch.tree_meta.as_buf())
        } else {
            None
        };

        self.embed_tokens(c, tokens)?;

        self.tape.clear();
        // Flush any deferred speculative tree KV compaction at the start of this command buffer.
        if let Some(pta) = self.pending_tree_accept.take() {
            self.encode_pending_tree_accept(pta);
        }

        let h = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps;
        let h_aligned = h >= 64 && h.is_multiple_of(64);
        let base_write_xnorm = count <= MAX_VERIFY_TOKENS || !self.all_u4_nax || !h_aligned;

        // Scaleless MuseGlimmerTextNormedEmbedding: x / sqrt(mean(x^2) + rms_norm_eps).
        if self.cfg.normalize_tok_embeddings {
            self.tape.rms_norm(
                self.scratch.x_in.as_buf(),
                None,
                None,
                self.scratch.x_cur.as_buf(),
                count,
                h,
                eps,
                0.0,
            );
        } else {
            self.tape.copy_buf(
                self.scratch.x_in.as_buf(),
                self.scratch.x_cur.as_buf(),
                count * h * 4,
            );
        }

        // Entry fused layer-0 input_layernorm + optional tap_id==0 capture -> (x_h, x_sum, optional x_norm).
        let tap_slot_0 = external_taps.and_then(|ext| ext.iter().position(|&id| id == 0));
        let entry_write_xnorm = base_write_xnorm || self.layers[0].projs.is_none();
        let mut entry_flags = 8u32; // pre_norm
        let (tap0_dst, tap0_stride, tap0_offset) = match (taps_buf, tap_slot_0) {
            (Some(tb), Some(ti)) => {
                entry_flags |= 4u32;
                (Some(tb), (n_taps * h) as u32, (ti * h) as u32)
            }
            _ => (None, 0u32, 0u32),
        };
        if h_aligned {
            entry_flags |= 16u32 | 32u32; // write_xh | write_xsum
        }
        if entry_write_xnorm {
            entry_flags |= 64u32;
        }
        self.tape.post_pre_norm_xh(
            None,
            self.scratch.x_cur.as_buf(),
            None,
            Some(self.layers[0].input_norm.as_buf()),
            if h_aligned { Some(self.scratch.x_h.as_buf()) } else { None },
            if h_aligned { Some(self.scratch.x_sum.as_buf()) } else { None },
            if entry_write_xnorm { Some(self.scratch.x_norm.as_buf()) } else { None },
            tap0_dst,
            OpsPostPreNormXhParams {
                count: count as u32,
                dim: h as u32,
                flags: entry_flags,
                tap_stride: tap0_stride,
                tap_offset: tap0_offset,
                post_eps: eps,
                pre_eps: eps,
                pad0: 0,
            },
        );

        let num_layers = self.cfg.num_layers;
        for l in 0..num_layers {
            let next_tap_slot = external_taps.and_then(|ext| ext.iter().position(|&id| id == l + 1));
            let (next_pre_gamma, next_pre_last_only, next_write_xnorm) = if l + 1 < num_layers {
                let nw = base_write_xnorm || self.layers[l + 1].projs.is_none();
                (Some(self.layers[l + 1].input_norm.as_buf()), false, nw)
            } else {
                match mode {
                    ChunkMode::Advance => (None, false, false),
                    ChunkMode::VerifyAll => (Some(self.final_norm.as_buf()), false, true),
                    ChunkMode::EmitLast { .. } => (Some(self.final_norm.as_buf()), true, true),
                }
            };
            if let Some(projs) = self.layers[l].projs {
                Self::encode_layer(
                    &mut self.tape,
                    &self.cfg,
                    &self.layers[l],
                    &projs,
                    &self.kv[l],
                    &self.scratch,
                    next_pre_gamma,
                    next_pre_last_only,
                    next_write_xnorm,
                    taps_buf,
                    next_tap_slot,
                    n_taps,
                    tree_buf,
                    l,
                    count,
                    base_pos,
                    self.kv_int8,
                    self.all_u4_nax,
                );
            } else {
                // Bounded-residency layer streaming (`0 B` swap): execute prior tape, pack
                // only this layer transiently, run it on GPU, and release immediately.
                if !self.tape.is_empty() {
                    self.tape.execute(gpu, &[])?;
                    self.tape.clear();
                }
                let (_transient_owned, projs) = self.load_transient_layer(c, l)?;
                Self::encode_layer(
                    &mut self.tape,
                    &self.cfg,
                    &self.layers[l],
                    &projs,
                    &self.kv[l],
                    &self.scratch,
                    next_pre_gamma,
                    next_pre_last_only,
                    next_write_xnorm,
                    taps_buf,
                    next_tap_slot,
                    n_taps,
                    tree_buf,
                    l,
                    count,
                    base_pos,
                    self.kv_int8,
                    self.all_u4_nax,
                );
                self.tape.execute(gpu, &[])?;
                self.tape.clear();
            }
        }

        let n_tiles = self.cfg.unpadded_vocab.div_ceil(512).max(1);
        let encode_head = |tape: &mut OpsTape, lm_head: NativeProjection, scratch: &Scratch, cfg: &MuseGlimmerConfig| {
            match mode {
                ChunkMode::Advance => {}
                ChunkMode::VerifyAll => {
                    tape.lm_head_batch_prepped(
                        lm_head,
                        scratch.x_norm.as_buf(),
                        scratch.x_h.as_buf(),
                        scratch.x_sum.as_buf(),
                        h_aligned,
                        Some(scratch.win_ids.as_buf()),
                        Some(scratch.win_vals.as_buf()),
                        None,
                        scratch.logits.as_buf(),
                        count,
                        h,
                        cfg.vocab,
                        cfg.unpadded_vocab,
                        false,
                        cfg.final_logit_softcap,
                        n_tiles,
                    );
                }
                ChunkMode::EmitLast { need_logits } => {
                    if need_logits {
                        tape.project_with_prepped_xh(
                            lm_head,
                            scratch.x_norm.as_buf(),
                            scratch.x_h.as_buf(),
                            scratch.x_sum.as_buf(),
                            scratch.logits.as_buf(),
                            1,
                            false,
                            h_aligned,
                        );
                        tape.logit_softcap_greedy(
                            scratch.logits.as_buf(),
                            scratch.win_ids.as_buf(),
                            scratch.win_vals.as_buf(),
                            cfg.vocab,
                            cfg.unpadded_vocab,
                            cfg.final_logit_softcap,
                        );
                    } else {
                        tape.lm_head_greedy_prepped(
                            lm_head,
                            scratch.x_norm.as_buf(),
                            if h_aligned { Some(scratch.x_h.as_buf()) } else { None },
                            if h_aligned { Some(scratch.x_sum.as_buf()) } else { None },
                            scratch.win_ids.as_buf(),
                            scratch.win_vals.as_buf(),
                            scratch.logits.as_buf(),
                            cfg.vocab,
                            cfg.unpadded_vocab,
                            cfg.final_logit_softcap,
                        );
                    }
                }
            }
        };

        if mode != ChunkMode::Advance {
            if let Some(lm_head) = self.lm_head {
                encode_head(&mut self.tape, lm_head, &self.scratch, &self.cfg);
                self.tape.execute(gpu, &[])?;
                self.tape.clear();
            } else {
                if !self.tape.is_empty() {
                    self.tape.execute(gpu, &[])?;
                    self.tape.clear();
                }
                let (_transient_head, lm_head) = c.pack_transient_projection(self.cfg.head_base)?;
                encode_head(&mut self.tape, lm_head, &self.scratch, &self.cfg);
                self.tape.execute(gpu, &[])?;
                self.tape.clear();
            }
        } else if !self.tape.is_empty() {
            self.tape.execute(gpu, &[])?;
            self.tape.clear();
        }

        let mut captured = Vec::new();
        if n_taps > 0 && n_cap_rows > 0 {
            let row_elems = n_taps * h;
            let taps_sl = self.taps.as_ref().unwrap().as_slice::<f32>(count * row_elems);
            captured.reserve(n_cap_rows);
            for row in capture_skip..count {
                let off = row * row_elems;
                captured.push(taps_sl[off..off + row_elems].to_vec());
            }
        }

        if mode == ChunkMode::Advance {
            return Ok((Vec::new(), Vec::new(), captured));
        }

        let n_rows = if mode == ChunkMode::VerifyAll { count } else { 1 };
        let wids = self.scratch.win_ids.as_slice::<u32>(n_rows * n_tiles);
        let wvals = self.scratch.win_vals.as_slice::<f32>(n_rows * n_tiles);
        let mut winners = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = u32::MAX;
            let r_off = row * n_tiles;
            for (&id, &v) in wids[r_off..r_off + n_tiles]
                .iter()
                .zip(wvals[r_off..r_off + n_tiles].iter())
            {
                if v.is_nan() {
                    return Err(format!("non-finite muse_glimmer logit at row {row}"));
                }
                if v > best_v || (v == best_v && id < best_i) {
                    best_v = v;
                    best_i = id;
                }
            }
            if !best_v.is_finite() || best_i as usize >= self.cfg.unpadded_vocab {
                return Err(format!("invalid muse_glimmer greedy token at row {row}"));
            }
            winners.push(best_i);
        }

        let logits = if matches!(mode, ChunkMode::EmitLast { need_logits: true }) {
            self.scratch.logits.as_slice::<f32>(self.cfg.unpadded_vocab).to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, winners, captured))
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let (logits, tok, _) =
            self.forward_tokens_capturing(c, tokens, start_pos, need_logits, true, None)?;
        Ok((logits, tok))
    }

    pub(crate) fn advance_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), String> {
        let _ = self.forward_tokens_capturing(c, tokens, start_pos, false, false, None)?;
        Ok(())
    }

    pub(crate) fn forward_tokens_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<f32>, Option<u32>, Vec<Vec<f32>>), String> {
        if tokens.is_empty() {
            return Err("empty muse_glimmer token slice".into());
        }
        if start_pos + tokens.len() > self.limit {
            return Err(format!(
                "muse_glimmer context length {} exceeds limit {}",
                start_pos + tokens.len(),
                self.limit
            ));
        }
        let total = tokens.len();
        // Pre-grow all global KV caches ONCE for the entire prompt before chunking (0 mid-prefill KV realloc/copies!).
        if total > 1 {
            let gpu = c.gpu()?;
            self.ensure_kv_cap(gpu, start_pos + total, start_pos)?;
        }
        let cap_start = if capture_layers.is_some() {
            total.saturating_sub(DFLASH_CAPTURE_TAIL)
        } else {
            total
        };
        let mut all_captured = Vec::new();
        let mut offset = 0usize;
        let mut last_logits = Vec::new();
        let mut last_tok = None;

        while offset < total {
            let chunk_len = (total - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == total;
            let chunk = &tokens[offset..offset + chunk_len];
            let mode = if !is_last {
                ChunkMode::Advance
            } else if need_logits {
                ChunkMode::EmitLast { need_logits: true }
            } else if emit_greedy {
                ChunkMode::EmitLast { need_logits: false }
            } else {
                ChunkMode::Advance
            };
            let (ext_taps, cap_skip) = if let Some(ext) = capture_layers {
                if offset + chunk_len <= cap_start {
                    (None, chunk_len)
                } else {
                    (Some(ext), cap_start.saturating_sub(offset))
                }
            } else {
                (None, chunk_len)
            };
            let (logits, winners, mut cap) =
                self.run_chunk_gpu(c, chunk, start_pos + offset, mode, ext_taps, cap_skip, None)?;
            if !cap.is_empty() {
                all_captured.append(&mut cap);
            }
            if is_last {
                last_logits = logits;
                last_tok = winners.first().copied();
            }
            offset += chunk_len;
        }
        Ok((last_logits, last_tok, all_captured))
    }

    /// Linear speculative verification (`1..=16` tokens) with zero rollback replay cost
    /// (sliding ring `kv_cap >= sliding_window + PREFILL_CHUNK` ensures rejected slots never
    /// collide with live entries).
    pub(crate) fn verify_greedy_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_TOKENS {
            return Err(format!(
                "muse_glimmer verify window {} out of 1..={MAX_VERIFY_TOKENS}",
                tokens.len()
            ));
        }
        if start_pos + tokens.len() > self.limit {
            return Err(format!(
                "muse_glimmer verify length {} exceeds limit {}",
                start_pos + tokens.len(),
                self.limit
            ));
        }
        let (_, mut ids, mut captured) = self.run_chunk_gpu(
            c,
            tokens,
            start_pos,
            ChunkMode::VerifyAll,
            capture_layers,
            0,
            None,
        )?;
        let accepted = ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        ids.truncate(keep);
        if capture_layers.is_some() {
            captured.truncate(keep);
        }
        Ok((ids, 0, captured))
    }

    /// Branching-tree speculative verification (`2..=16` nodes, `parents[0] == -1`).
    /// Compacts accepted path KV slots (`base_pos + path[j] -> base_pos + j`) cleanly
    /// via a single-dispatch batched Metal kernel across all layers.
    pub(crate) fn verify_tree_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        parents: &[i8],
        start_pos: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        if tokens.len() != parents.len() || !(2..=MAX_VERIFY_TOKENS).contains(&tokens.len()) {
            return Err("invalid muse_glimmer speculative tree window".into());
        }
        let tree = crate::linear::attention::TreeMeta::from_parents(parents)?;
        let max_depth = tree.depth[..tokens.len()].iter().copied().max().unwrap_or(0) as usize;
        if start_pos + max_depth >= self.limit {
            return Err(format!(
                "muse_glimmer tree verify pos {} exceeds limit {}",
                start_pos + max_depth,
                self.limit
            ));
        }
        let ops_tree = OpsTreeMeta {
            tree_mode: 1,
            parents: tree.parent,
            depths: tree.depth,
            anc_mask: tree.anc_mask,
        };
        let (_, target_ids, mut captured) = self.run_chunk_gpu(
            c,
            tokens,
            start_pos,
            ChunkMode::VerifyAll,
            capture_layers,
            0,
            Some(&ops_tree),
        )?;

        // Walk root (0) along target greedy predictions.
        let mut path_arr = [0u8; 16];
        let mut keep = 0usize;
        let mut emitted = Vec::with_capacity(tokens.len());
        let mut cur = 0usize;
        path_arr[keep] = 0;
        keep += 1;
        loop {
            let pred = target_ids[cur];
            emitted.push(pred);
            if let Some(child) =
                (cur + 1..tokens.len()).find(|&j| parents[j] as usize == cur && tokens[j] == pred)
            {
                path_arr[keep] = child as u8;
                keep += 1;
                cur = child;
            } else {
                break;
            }
        }

        let path_captured = if capture_layers.is_some() && captured.len() == tokens.len() {
            (0..keep)
                .map(|j| std::mem::take(&mut captured[path_arr[j] as usize]))
                .collect()
        } else {
            Vec::new()
        };

        let needs_compact = (0..keep).any(|j| path_arr[j] as usize != j);
        if needs_compact {
            self.pending_tree_accept = Some(PendingTreeAccept {
                base_pos: start_pos,
                keep,
                path: path_arr,
            });
        }
        Ok((emitted, 0, path_captured))
    }

    pub(crate) fn snapshot_prompt(&mut self, c: &Checkpoint, pos: usize) -> Option<MuseGlimmerPromptSnap> {
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut ptrs = Vec::with_capacity(self.kv.len() * 4);
        let mut kv_caps = Vec::with_capacity(self.kv.len());
        for kv in &self.kv {
            kv_caps.push(kv.kv_cap);
            // Global (non-sliding) KV layers are append-only: rolling back to `pos` never
            // overwrote slots `< pos`, so only sliding-window rings need buffer snapshots.
            if kv.is_sliding {
                kv.raw_ptrs(&mut ptrs);
            }
        }
        let bufs = if ptrs.is_empty() {
            None
        } else {
            Some(gpu.clone_buffers(&ptrs)?)
        };
        Some(MuseGlimmerPromptSnap { pos, kv_caps, bufs })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &MuseGlimmerPromptSnap) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        self.pending_tree_accept = None;
        if snap.kv_caps.len() != self.kv.len() {
            return false;
        }
        for (kv, &cap) in self.kv.iter_mut().zip(&snap.kv_caps) {
            if kv.is_sliding {
                if kv.kv_cap != cap {
                    return false;
                }
            } else if kv.kv_cap < snap.pos {
                return false;
            }
        }
        let mut ptrs = Vec::with_capacity(self.kv.len() * 4);
        for kv in &self.kv {
            if kv.is_sliding {
                kv.raw_ptrs(&mut ptrs);
            }
        }
        match (&snap.bufs, ptrs.is_empty()) {
            (None, true) => true,
            (Some(bufs), false) => gpu.restore_buffers(bufs, &ptrs),
            _ => false,
        }
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint, pos: usize) -> Option<Self> {
        if pos == 0 {
            return None;
        }
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut cloned = Self::new(c).ok()?;
        cloned.set_context_limit(self.limit);
        for (dst, src) in cloned.kv.iter_mut().zip(&self.kv) {
            if dst.kv_cap < src.kv_cap {
                if dst.ensure_cap(gpu, src.kv_cap, 0).is_err() {
                    return None;
                }
                cloned.tree_kv_dirty = true;
            }
        }
        let mut tape = OpsTape::default();
        for (dst, src) in cloned.kv.iter().zip(&self.kv) {
            let rows = if src.is_sliding { src.kv_cap } else { pos.min(src.kv_cap) };
            if rows == 0 {
                continue;
            }
            let eb = if src.kv_int8 { 1usize } else { 2usize };
            let copy_kv = rows * src.nk * src.hd * eb;
            tape.copy_buf(src.k.as_buf(), dst.k.as_buf(), copy_kv);
            tape.copy_buf(src.v.as_buf(), dst.v.as_buf(), copy_kv);
            if src.kv_int8 {
                let copy_s = rows * src.nk * 2;
                tape.copy_buf(src.ks.as_ref()?.as_buf(), dst.ks.as_ref()?.as_buf(), copy_s);
                tape.copy_buf(src.vs.as_ref()?.as_buf(), dst.vs.as_ref()?.as_buf(), copy_s);
            }
        }
        if !tape.is_empty() && tape.execute(gpu, &[]).is_err() {
            return None;
        }
        Some(cloned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, json};
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_bf16_bytes(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut exact = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = (v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
            raw.extend_from_slice(&b.to_le_bytes());
            exact.push(f32::from_bits(u32::from(b) << 16));
        }
        (raw, exact)
    }

    #[test]
    fn muse_glimmer_direct_taps_and_snapshot_clone_live_parity() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax_mg_unit_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (h, inter, nq, nk, hd, vocab, n_layers) = (64usize, 128usize, 2usize, 1usize, 64usize, 32usize, 4usize);
        let (q_dim, kv_dim) = (nq * hd, nk * hd);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 32) as f64) / (u32::MAX as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        };

        let mut header = Map::new();
        let mut data = Vec::new();
        let mut push_bf16 = |name: &str, shape: &[usize], vals: &[f32]| -> Vec<f32> {
            while !data.len().is_multiple_of(8) {
                data.push(0);
            }
            let (raw, exact) = make_bf16_bytes(vals);
            let start = data.len();
            data.extend_from_slice(&raw);
            let end = data.len();
            header.insert(
                name.to_owned(),
                json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
            );
            exact
        };

        let emb_vals: Vec<f32> = (0..vocab * h).map(|_| next_f(0.4)).collect();
        let emb_exact = push_bf16("model.language_model.embed_tokens.weight", &[vocab, h], &emb_vals);
        for l in 0..n_layers {
            let lp = format!("model.language_model.layers.{l}");
            for n in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                let v: Vec<f32> = (0..h).map(|_| next_f(0.1)).collect();
                push_bf16(&format!("{lp}.{n}"), &[h], &v);
            }
            for (s, r, c) in [
                ("self_attn.q_proj", q_dim, h),
                ("self_attn.k_proj", kv_dim, h),
                ("self_attn.v_proj", kv_dim, h),
                ("self_attn.gate_proj", q_dim, h),
                ("self_attn.o_proj", h, q_dim),
                ("mlp.gate_proj", inter, h),
                ("mlp.up_proj", inter, h),
                ("mlp.down_proj", h, inter),
            ] {
                let v: Vec<f32> = (0..r * c).map(|_| next_f(0.1)).collect();
                push_bf16(&format!("{lp}.{s}.weight"), &[r, c], &v);
            }
        }
        let fn_v: Vec<f32> = (0..h).map(|_| 1.0 + next_f(0.1)).collect();
        push_bf16("model.language_model.norm.weight", &[h], &fn_v);
        let lh_v: Vec<f32> = (0..vocab * h).map(|_| next_f(0.25)).collect();
        push_bf16("lm_head.weight", &[vocab, h], &lh_v);

        let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut sf = Vec::with_capacity(8 + hb.len() + data.len());
        sf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        sf.extend_from_slice(&hb);
        sf.extend_from_slice(&data);
        fs::write(dir.join("model.safetensors"), sf).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&json!({
                "model_type": "muse_glimmer",
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "vocab_size": vocab,
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": n_layers,
                    "num_attention_heads": nq,
                    "num_key_value_heads": nk,
                    "head_dim": hd,
                    "max_position_embeddings": 1024,
                    "sliding_window": 8,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.2,
                    "final_logit_softcapping": 20.0,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                    "tie_word_embeddings": false
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let ckpt = unsafe { Checkpoint::open(&dir) }.unwrap();
        let mut mg = MuseGlimmer::new(&ckpt).unwrap();

        // 1) Tap ID 0 captures the exact scaleless-RMSNormed input entering layer 0 (matches SGLang/llama.cpp).
        let prompt = [3u32, 7, 11, 2];
        let (_, _, taps) = mg
            .forward_tokens_capturing(&ckpt, &prompt, 0, true, true, Some(&[0, 2]))
            .unwrap();
        assert_eq!(taps.len(), prompt.len());
        assert_eq!(taps[0].len(), 2 * h);
        for (row, &tok) in prompt.iter().enumerate() {
            let raw = &emb_exact[tok as usize * h..(tok as usize + 1) * h];
            let msq = raw.iter().map(|&v| v * v).sum::<f32>() / (h as f32);
            let inv = (msq + 1e-5f32).sqrt().recip();
            for c in 0..h {
                let expected = raw[c] * inv;
                assert!(
                    (taps[row][c] - expected).abs() < 1e-5,
                    "tap[0] row={row} col={c}: got {}, expected {expected}",
                    taps[row][c]
                );
            }
        }

        // 2) snapshot_prompt -> advance past INITIAL_GLOBAL_KV_CAP (256) -> restore_prompt_snapshot
        //    AND clone_live -> independent divergence -> bit-exact parity with fresh decoder!
        let snap = mg.snapshot_prompt(&ckpt, prompt.len()).unwrap();
        let mut cloned = mg.clone_live(&ckpt, prompt.len()).unwrap();
        assert_eq!(cloned.taps_count, 0, "clone_live must start with taps_count == 0");

        // Advance original past global KV growth (pos > 256).
        let grow_toks: Vec<u32> = (0..260).map(|i| (i % vocab) as u32).collect();
        mg.advance_tokens(&ckpt, &grow_toks, prompt.len()).unwrap();
        assert!(mg.kv[3].kv_cap >= 512, "expected global KV layer to grow past 256");

        // Restore smaller snapshot onto already-grown KV buffers!
        assert!(mg.restore_prompt_snapshot(&ckpt, &snap));
        let (lg_restored, tok_restored) = mg.forward_tokens(&ckpt, &[5, 9], prompt.len(), true).unwrap();
        let (lg_cloned, tok_cloned) = cloned.forward_tokens(&ckpt, &[5, 9], prompt.len(), true).unwrap();

        let mut fresh = MuseGlimmer::new(&ckpt).unwrap();
        let full = [3u32, 7, 11, 2, 5, 9];
        let (lg_fresh, tok_fresh) = fresh.forward_tokens(&ckpt, &full, 0, true).unwrap();
        assert_eq!(tok_restored, tok_fresh);
        assert_eq!(tok_cloned, tok_fresh);
        let d1 = lg_restored.iter().zip(&lg_fresh).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d2 = lg_cloned.iter().zip(&lg_fresh).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d1 < 1e-4, "restore_prompt_snapshot after KV growth diverged: {d1}");
        assert!(d2 < 1e-4, "clone_live diverged: {d2}");

        let _ = fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// Persistent SSD prefix cache (`IRXKV001`) state export / import.
// ---------------------------------------------------------------------------

const MUSE_SSD_TAG: u8 = 1;
const MUSE_SSD_VERSION: u8 = 1;

impl LayerKvCache {
    /// Expected byte lengths per buffer in `raw_ptrs` order for a snapshot at `pos`.
    fn ssd_expected_lens(&self, pos: usize) -> Option<(usize, usize)> {
        let rows = if self.is_sliding { self.kv_cap } else { pos };
        let eb = if self.kv_int8 { 1usize } else { 2usize };
        let kv_bytes = rows.checked_mul(self.nk)?.checked_mul(self.hd)?.checked_mul(eb)?;
        let s_bytes = rows.checked_mul(self.nk)?.checked_mul(2)?;
        Some((kv_bytes, s_bytes))
    }

    /// SSD plan in `raw_ptrs` order: sliding rings whole (`0`), global layers
    /// (`[kv_cap, nk, hd]` pos-major, see `prepare_grow`) trimmed to `pos` rows.
    fn ssd_plan(&self, pos: usize, out: &mut Vec<(*mut c_void, usize)>) -> Option<()> {
        let (kv_bytes, s_bytes) = if self.is_sliding {
            (0usize, 0usize)
        } else {
            self.ssd_expected_lens(pos)?
        };
        out.push((self.k.raw(), kv_bytes));
        out.push((self.v.raw(), kv_bytes));
        if let Some(ks) = &self.ks {
            out.push((ks.raw(), s_bytes));
        }
        if let Some(vs) = &self.vs {
            out.push((vs.raw(), s_bytes));
        }
        Some(())
    }
}

impl MuseGlimmer {
    /// Export the complete decoder state at `pos` (same buffer set as `clone_live`:
    /// every layer's K/V[/scales]; global layers trimmed to `pos` rows) as CPU
    /// metadata plus CPU-visible buffer copies. `None` if unsupported/unclean.
    pub(crate) fn export_state(&mut self, c: &Checkpoint, pos: usize) -> Option<(Vec<u8>, crate::linear::SharedBuffers)> {
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        if pos == 0 || pos > self.limit {
            return None;
        }
        let mut w = crate::kv_store::MetaWriter::default();
        w.u8(MUSE_SSD_TAG).u8(MUSE_SSD_VERSION).bool(self.kv_int8).usize(self.kv.len());
        let mut plan = Vec::with_capacity(self.kv.len() * 4);
        for kv in &self.kv {
            if !kv.is_sliding && pos > kv.kv_cap {
                return None;
            }
            w.bool(kv.is_sliding).usize(kv.sliding_window).usize(kv.nk).usize(kv.hd).usize(kv.kv_cap);
            kv.ssd_plan(pos, &mut plan)?;
        }
        let bufs = crate::deepseek::ssd_snapshot(c, &plan)?;
        Some((w.0, bufs))
    }

    /// Rebuild a fresh decoder's state at `pos` from `export_state` output.
    pub(crate) fn import_state(&mut self, c: &Checkpoint, pos: usize, meta: &[u8], bufs: &crate::linear::SharedBuffers) -> bool {
        use crate::kv_store::PayloadSource;
        let Ok(gpu) = c.gpu() else { return false };
        if pos == 0 || pos > self.limit {
            return false;
        }
        let mut r = crate::kv_store::MetaReader::new(meta);
        if (r.u8(), r.u8(), r.bool(), r.usize())
            != (Some(MUSE_SSD_TAG), Some(MUSE_SSD_VERSION), Some(self.kv_int8), Some(self.kv.len()))
        {
            return false;
        }
        let per_layer = if self.kv_int8 { 4usize } else { 2usize };
        if self.kv.len().checked_mul(per_layer) != Some(bufs.len()) {
            return false;
        }
        let bound = crate::deepseek::ssd_cap_bound(self.limit);
        let mut bi = 0usize;
        for kv in &self.kv {
            let (Some(sliding), Some(win), Some(nk), Some(hd), Some(cap)) = (r.bool(), r.usize(), r.usize(), r.usize(), r.usize()) else {
                return false;
            };
            if sliding != kv.is_sliding || win != kv.sliding_window || nk != kv.nk || hd != kv.hd {
                return false;
            }
            let ok = if sliding {
                cap == kv.kv_cap
            } else {
                cap >= pos && cap <= kv.kv_cap.max(bound) && cap.is_power_of_two()
            };
            if !ok {
                return false;
            }
            // Validate staged buffer byte sizes before allocating or growing any GPU buffer.
            let Some((kv_bytes, s_bytes)) = kv.ssd_expected_lens(pos) else { return false };
            if PayloadSource::bytes(bufs, bi).len() != kv_bytes
                || PayloadSource::bytes(bufs, bi + 1).len() != kv_bytes
            {
                return false;
            }
            bi += 2;
            if self.kv_int8 {
                if PayloadSource::bytes(bufs, bi).len() != s_bytes
                    || PayloadSource::bytes(bufs, bi + 1).len() != s_bytes
                {
                    return false;
                }
                bi += 2;
            }
        }
        if !r.is_empty() || bi != bufs.len() {
            return false;
        }
        // Grow global KV caches ONLY to `pos` (never attacker-controlled `cap`) so a tiny
        // snapshot with a huge legal `cap` cannot trigger a multi-GiB GPU OOM allocation.
        for kv in &mut self.kv {
            if !kv.is_sliding && kv.kv_cap < pos {
                if kv.ensure_cap(gpu, pos, 0).is_err() || kv.kv_cap < pos {
                    return false;
                }
                self.tree_kv_dirty = true;
            }
        }
        let mut plan = Vec::with_capacity(bufs.len());
        for kv in &self.kv {
            if kv.ssd_plan(pos, &mut plan).is_none() {
                return false;
            }
        }
        if !crate::deepseek::ssd_restore(c, bufs, &plan) {
            return false;
        }
        self.pending_tree_accept = None;
        true
    }

    /// Cross-request batched decode and linear verify across `rows.len() >= 2` sequences
    /// sharing the same checkpoint (`total_tokens <= 32`, each row `<= 16`). Reads all dense
    /// layer weights and `lm_head` once for the entire batch while running zero-barrier batched
    /// QK-norm/RoPE + KV write and Split-K NAX + exact tail attention across all sequences.
    pub(crate) fn forward_batch_capturing(
        c: &Checkpoint,
        rows: &mut [(&mut Self, &[u32], usize)],
        capture_layers: Option<&[usize]>,
        emit_greedy: bool,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>), String> {
        let total_tokens: usize = rows.iter().map(|(_, t, _)| t.len()).sum();
        if rows.is_empty()
            || rows.len() > 16
            || total_tokens == 0
            || total_tokens > MAX_BATCH_TOKENS
            || rows.iter().any(|(_, t, _)| t.len() > MAX_VERIFY_TOKENS)
        {
            return Err(format!("muse_glimmer invalid batch total_tokens={total_tokens}"));
        }
        let gpu = c.gpu()?;

        // Flush any deferred tree KV compactions, validate bounds, and ensure KV capacity.
        let mut max_splits = 1usize;
        for (mg, toks, base_pos) in rows.iter_mut() {
            if toks.is_empty() {
                return Err("empty muse_glimmer batch row".into());
            }
            let need_pos = *base_pos + toks.len();
            if need_pos > mg.limit {
                return Err(format!(
                    "muse_glimmer context length {need_pos} exceeds limit {}",
                    mg.limit
                ));
            }
            mg.flush_pending_tree_accept(gpu)?;
            mg.ensure_kv_cap(gpu, need_pos, *base_pos)?;
            for kv in &mg.kv {
                let s = det_kv_splits_needed(
                    *base_pos,
                    toks.len(),
                    if kv.is_sliding { kv.sliding_window } else { 0 },
                );
                max_splits = max_splits.max(s).min(128);
            }
        }

        let cfg = rows[0].0.cfg.clone();
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.head_dim;
        let inter = cfg.inter;
        let eps = cfg.rms_norm_eps;
        let post_eps = cfg.post_norm_eps;
        let kv_int8 = rows[0].0.kv_int8;
        let num_layers = cfg.num_layers;
        let n_seqs = rows.len();
        let tap_ids: &[usize] = capture_layers.unwrap_or(&[]);
        let n_taps = tap_ids.len();

        let h_aligned = h >= 64 && h.is_multiple_of(64);
        let q_aligned = q_dim >= 64 && q_dim.is_multiple_of(64);
        let i_aligned = inter >= 64 && inter.is_multiple_of(64);

        let mut row_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(n_seqs);
        let mut cursor = 0usize;
        for (_, toks, base_pos) in rows.iter() {
            row_spans.push((cursor, toks.len(), *base_pos));
            cursor += toks.len();
        }
        let mut layer_seq_items: Vec<OpsBatchSeqItem> = Vec::with_capacity(num_layers * n_seqs);
        let mut layer_kv_bufs: Vec<Vec<OpsBuf>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut kv_bufs = Vec::with_capacity(n_seqs * 4);
            for (r_idx, (mg, _, _)) in rows.iter().enumerate() {
                let (tok_off, r_len, base_pos) = row_spans[r_idx];
                let kv = &mg.kv[l];
                let sliding = if kv.is_sliding { kv.sliding_window } else { 0 };
                let (det_base_blk, det_splits) = det_kv_splits_info(base_pos, r_len, sliding);
                layer_seq_items.push(OpsBatchSeqItem {
                    k_cache_addr: kv.k.gpu_address(),
                    v_cache_addr: kv.v.gpu_address(),
                    ks_addr: kv.ks.as_ref().map_or(0, OpsBuffer::gpu_address),
                    vs_addr: kv.vs.as_ref().map_or(0, OpsBuffer::gpu_address),
                    tok_off: tok_off as u32,
                    count: r_len as u32,
                    base_pos: base_pos as u32,
                    kv_cap: kv.kv_cap as u32,
                    sliding: sliding as u32,
                    det_base_blk,
                    det_splits: det_splits.min(128),
                    pad0: 0,
                });
                kv_bufs.push(kv.k.as_buf());
                kv_bufs.push(kv.v.as_buf());
                kv_bufs.push(kv.ks.as_ref().map_or(OpsBuf::NULL, OpsBuffer::as_buf));
                kv_bufs.push(kv.vs.as_ref().map_or(OpsBuf::NULL, OpsBuffer::as_buf));
            }
            layer_kv_bufs.push(kv_bufs);
        }

        let embed_id = rows[0].0.embed_id;
        let embed_base = rows[0].0.embed_base.clone();
        let mut all_embeds = Vec::with_capacity(total_tokens * h);
        for (_, toks, _) in rows.iter() {
            for &tok in *toks {
                c.row_into_by_id(embed_id, &embed_base, tok as usize, &mut all_embeds)?;
            }
        }
        if all_embeds.len() != total_tokens * h || !all_finite(&all_embeds) {
            return Err("non-finite muse_glimmer batch token embedding".into());
        }

        let first = &mut *rows[0].0;
        first.scratch.ensure_cap(gpu, &cfg, total_tokens)?;
        first.scratch.ensure_batch_rows(gpu, &cfg, total_tokens, max_splits)?;
        if emit_greedy {
            first.scratch.ensure_logits_rows(gpu, &cfg, total_tokens)?;
        }
        if n_taps > 0 {
            first.ensure_taps(gpu, n_taps, total_tokens)?;
        }
        let need_items = num_layers * n_seqs;
        if first.batch_seq_tbl.is_none() || first.batch_seq_cap < need_items {
            let cap_items = (num_layers * 16).max(need_items);
            first.batch_seq_tbl = Some(OpsBuffer::new(
                gpu,
                cap_items * std::mem::size_of::<OpsBatchSeqItem>(),
                true,
            )?);
            first.batch_seq_cap = cap_items;
        }
        let seq_tbl_buf = first.batch_seq_tbl.as_mut().unwrap();
        seq_tbl_buf.as_mut_slice::<OpsBatchSeqItem>(need_items).copy_from_slice(&layer_seq_items);
        let seq_tbl_base = seq_tbl_buf.as_buf();
        first.scratch.x_in.as_mut_slice::<f32>(total_tokens * h).copy_from_slice(&all_embeds);

        let taps_buf = if n_taps > 0 {
            first.taps.as_ref().map(OpsBuffer::as_buf)
        } else {
            None
        };
        let xh = first.scratch.x_h.as_buf();
        let xs = first.scratch.x_sum.as_buf();
        let mxh = first.scratch.mlp_xh.as_buf();
        let mxs = first.scratch.mlp_xsum.as_buf();
        let attn_scale = (cfg.head_dim as f32).sqrt().recip();
        let splits_cap = first.scratch.splits_cap.min(128);
        let splits = splits_cap as u32;
        let all_u4_nax = first.all_u4_nax;
        let item_bytes = std::mem::size_of::<OpsBatchSeqItem>();

        first.tape.clear();

        // 1) Scaleless embedding RMSNorm + Layer 0 input norm (+ optional tap_id == 0).
        if cfg.normalize_tok_embeddings {
            first.tape.rms_norm(
                first.scratch.x_in.as_buf(),
                None,
                None,
                first.scratch.x_cur.as_buf(),
                total_tokens,
                h,
                eps,
                0.0,
            );
        } else {
            first.tape.copy_buf(
                first.scratch.x_in.as_buf(),
                first.scratch.x_cur.as_buf(),
                total_tokens * h * 4,
            );
        }
        let tap_slot_0 = tap_ids.iter().position(|&id| id == 0);
        let mut entry_flags = 8u32 | 64u32; // pre_norm | write_xnorm
        let (tap0_dst, tap0_stride, tap0_offset) = match (taps_buf, tap_slot_0) {
            (Some(tb), Some(ti)) => {
                entry_flags |= 4u32;
                (Some(tb), (n_taps * h) as u32, (ti * h) as u32)
            }
            _ => (None, 0u32, 0u32),
        };
        if h_aligned {
            entry_flags |= 16u32 | 32u32; // write_xh | write_xsum
        }
        first.tape.post_pre_norm_xh(
            None,
            first.scratch.x_cur.as_buf(),
            None,
            Some(first.layers[0].input_norm.as_buf()),
            if h_aligned { Some(xh) } else { None },
            if h_aligned { Some(xs) } else { None },
            Some(first.scratch.x_norm.as_buf()),
            tap0_dst,
            OpsPostPreNormXhParams {
                count: total_tokens as u32,
                dim: h as u32,
                flags: entry_flags,
                tap_stride: tap0_stride,
                tap_offset: tap0_offset,
                post_eps: eps,
                pre_eps: eps,
                pad0: 0,
            },
        );

        let encode_batch_layer = |tape: &mut OpsTape,
                                  lw: &LayerWeights,
                                  projs: &LayerProjs,
                                  scratch: &Scratch,
                                  l: usize,
                                  next_pre_gamma: Option<OpsBuf>,
                                  next_tap_slot: Option<usize>| {
            let theta = cfg.layer_rope_theta[l];
            tape.project_multi_prepped(
                &[
                    (projs.q, scratch.q.as_buf()),
                    (projs.k, scratch.k.as_buf()),
                    (projs.v, scratch.v.as_buf()),
                    (projs.gate, scratch.gate.as_buf()),
                ],
                scratch.x_norm.as_buf(),
                xh,
                xs,
                total_tokens,
                false,
                h_aligned,
            );

            let seq_tbl_l = OpsBuf {
                buf: seq_tbl_base.buf,
                off: seq_tbl_base.off + (l * n_seqs * item_bytes) as u64,
            };
            tape.qk_rope_kv_write_batch(
                scratch.q.as_buf(),
                scratch.k.as_buf(),
                scratch.v.as_buf(),
                None,
                None,
                seq_tbl_l,
                n_seqs,
                &layer_kv_bufs[l],
                OpsQkRopeKvParams {
                    count: total_tokens as u32,
                    nq: cfg.nq as u32,
                    nk: cfg.nk as u32,
                    head_dim: cfg.head_dim as u32,
                    base_pos: n_seqs as u32,
                    kv_cap: 0,
                    sliding: 0,
                    kv_int8: u32::from(kv_int8),
                    q_norm_mode: 2,
                    k_norm_mode: 2,
                    eps,
                    rope_theta: theta,
                    q_scale: cfg.qk_scale_factor,
                    k_scale: 1.0,
                    k_clip_thresh: 0.0,
                    v_norm_eps: 0.0,
                },
            );
            let attn_p = OpsAttnParams {
                count: total_tokens as u32,
                base_pos: n_seqs as u32,
                nq: cfg.nq as u32,
                nk: cfg.nk as u32,
                head_dim: cfg.head_dim as u32,
                kv_cap: 0,
                sliding: 0,
                d_rel: 0,
                rel_extent: 0,
                has_sink: 0,
                has_gate: 1,
                kv_int8: u32::from(kv_int8),
                scale: attn_scale,
                splits,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            };
            tape.attn_flash_batch(
                scratch.q.as_buf(),
                None,
                None,
                None,
                Some(scratch.gate.as_buf()),
                scratch.attn_out.as_buf(),
                scratch.part_ml.as_buf(),
                scratch.part_o.as_buf(),
                if q_aligned { Some(xh) } else { None },
                if q_aligned { Some(xs) } else { None },
                seq_tbl_l,
                n_seqs,
                &layer_kv_bufs[l],
                attn_p,
            );

            tape.project_with_prepped_xh(
                projs.o,
                scratch.attn_out.as_buf(),
                xh,
                xs,
                scratch.branch_out.as_buf(),
                total_tokens,
                false,
                q_aligned,
            );
            let mut mid_flags = 1u32 | 2u32 | 8u32 | 64u32; // post_norm | resid_add | pre_norm | write_xnorm
            if h_aligned {
                mid_flags |= 16u32 | 32u32;
            }
            tape.post_pre_norm_xh(
                Some(scratch.branch_out.as_buf()),
                scratch.x_cur.as_buf(),
                Some(lw.post_attn_norm.as_buf()),
                Some(lw.pre_ffn_norm.as_buf()),
                if h_aligned { Some(xh) } else { None },
                if h_aligned { Some(xs) } else { None },
                Some(scratch.x_norm.as_buf()),
                None,
                OpsPostPreNormXhParams {
                    count: total_tokens as u32,
                    dim: h as u32,
                    flags: mid_flags,
                    tap_stride: 0,
                    tap_offset: 0,
                    post_eps,
                    pre_eps: eps,
                    pad0: 0,
                },
            );
            let need_mlp_f32 = scratch.need_mlp_f32_tmp || !all_u4_nax || !i_aligned;
            tape.affine4_swiglu(
                projs.mlp_gate,
                projs.mlp_up,
                scratch.x_norm.as_buf(),
                xh,
                xs,
                mxh,
                if need_mlp_f32 { Some(scratch.mlp_gate.as_buf()) } else { None },
                if scratch.need_mlp_f32_tmp { Some(scratch.mlp_gate.as_buf()) } else { None },
                if scratch.need_mlp_f32_tmp { Some(scratch.mlp_up.as_buf()) } else { None },
                if i_aligned { Some(mxs) } else { None },
                total_tokens,
                false,
            );
            tape.project_with_prepped_xh(
                projs.mlp_down,
                scratch.mlp_gate.as_buf(),
                mxh,
                mxs,
                scratch.branch_out.as_buf(),
                total_tokens,
                false,
                i_aligned,
            );
            let mut end_flags = 1u32 | 2u32;
            let (tap_dst, tap_stride, tap_offset) = match (taps_buf, next_tap_slot) {
                (Some(tb), Some(ti)) => {
                    end_flags |= 4u32;
                    (Some(tb), (n_taps * h) as u32, (ti * h) as u32)
                }
                _ => (None, 0u32, 0u32),
            };
            if next_pre_gamma.is_some() {
                end_flags |= 8u32 | 64u32;
                if h_aligned {
                    end_flags |= 16u32 | 32u32;
                }
            }
            tape.post_pre_norm_xh(
                Some(scratch.branch_out.as_buf()),
                scratch.x_cur.as_buf(),
                Some(lw.post_ffn_norm.as_buf()),
                next_pre_gamma,
                if next_pre_gamma.is_some() && h_aligned { Some(xh) } else { None },
                if next_pre_gamma.is_some() && h_aligned { Some(xs) } else { None },
                if next_pre_gamma.is_some() { Some(scratch.x_norm.as_buf()) } else { None },
                tap_dst,
                OpsPostPreNormXhParams {
                    count: total_tokens as u32,
                    dim: h as u32,
                    flags: end_flags,
                    tap_stride,
                    tap_offset,
                    post_eps,
                    pre_eps: eps,
                    pad0: 0,
                },
            );
            let _ = q_aligned;
        };

        for l in 0..num_layers {
            let next_tap_slot = tap_ids.iter().position(|&id| id == l + 1);
            let next_pre_gamma = if l + 1 < num_layers {
                Some(first.layers[l + 1].input_norm.as_buf())
            } else if emit_greedy {
                Some(first.final_norm.as_buf())
            } else {
                None
            };
            if let Some(projs) = first.layers[l].projs {
                encode_batch_layer(
                    &mut first.tape,
                    &first.layers[l],
                    &projs,
                    &first.scratch,
                    l,
                    next_pre_gamma,
                    next_tap_slot,
                );
            } else {
                if !first.tape.is_empty() {
                    first.tape.execute(gpu, &[])?;
                    first.tape.clear();
                }
                let (_transient_owned, projs) = first.load_transient_layer(c, l)?;
                encode_batch_layer(
                    &mut first.tape,
                    &first.layers[l],
                    &projs,
                    &first.scratch,
                    l,
                    next_pre_gamma,
                    next_tap_slot,
                );
                first.tape.execute(gpu, &[])?;
                first.tape.clear();
            }
        }

        let n_tiles = cfg.unpadded_vocab.div_ceil(512).max(1);
        if emit_greedy {
            if let Some(lm_head) = first.lm_head {
                first.tape.lm_head_batch_prepped(
                    lm_head,
                    first.scratch.x_norm.as_buf(),
                    xh,
                    xs,
                    h_aligned,
                    Some(first.scratch.win_ids.as_buf()),
                    Some(first.scratch.win_vals.as_buf()),
                    None,
                    first.scratch.logits.as_buf(),
                    total_tokens,
                    h,
                    cfg.vocab,
                    cfg.unpadded_vocab,
                    false,
                    cfg.final_logit_softcap,
                    n_tiles,
                );
                first.tape.execute(gpu, &[])?;
                first.tape.clear();
            } else {
                if !first.tape.is_empty() {
                    first.tape.execute(gpu, &[])?;
                    first.tape.clear();
                }
                let (_transient_head, lm_head) = c.pack_transient_projection(cfg.head_base)?;
                first.tape.lm_head_batch_prepped(
                    lm_head,
                    first.scratch.x_norm.as_buf(),
                    xh,
                    xs,
                    h_aligned,
                    Some(first.scratch.win_ids.as_buf()),
                    Some(first.scratch.win_vals.as_buf()),
                    None,
                    first.scratch.logits.as_buf(),
                    total_tokens,
                    h,
                    cfg.vocab,
                    cfg.unpadded_vocab,
                    false,
                    cfg.final_logit_softcap,
                    n_tiles,
                );
                first.tape.execute(gpu, &[])?;
                first.tape.clear();
            }
        } else if !first.tape.is_empty() {
            first.tape.execute(gpu, &[])?;
            first.tape.clear();
        }

        let mut all_ids: Vec<Vec<u32>> = Vec::with_capacity(row_spans.len());
        if emit_greedy {
            let wids = first.scratch.win_ids.as_slice::<u32>(total_tokens * n_tiles);
            let wvals = first.scratch.win_vals.as_slice::<f32>(total_tokens * n_tiles);
            for &(off, r_len, _) in &row_spans {
                let mut ids = Vec::with_capacity(r_len);
                for row in off..off + r_len {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = u32::MAX;
                    let r_off = row * n_tiles;
                    for (&id, &v) in wids[r_off..r_off + n_tiles]
                        .iter()
                        .zip(wvals[r_off..r_off + n_tiles].iter())
                    {
                        if v.is_nan() {
                            return Err(format!("non-finite muse_glimmer batch logit at row {row}"));
                        }
                        if v > best_v || (v == best_v && id < best_i) {
                            best_v = v;
                            best_i = id;
                        }
                    }
                    if !best_v.is_finite() || best_i as usize >= cfg.unpadded_vocab {
                        return Err(format!("invalid muse_glimmer batch greedy token at row {row}"));
                    }
                    ids.push(best_i);
                }
                all_ids.push(ids);
            }
        } else {
            for _ in &row_spans {
                all_ids.push(Vec::new());
            }
        }

        let mut all_caps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(row_spans.len());
        if n_taps > 0 {
            let row_elems = n_taps * h;
            let taps_sl = first.taps.as_ref().unwrap().as_slice::<f32>(total_tokens * row_elems);
            for &(off, r_len, _) in &row_spans {
                let mut caps = Vec::with_capacity(r_len);
                for row in off..off + r_len {
                    let s = row * row_elems;
                    caps.push(taps_sl[s..s + row_elems].to_vec());
                }
                all_caps.push(caps);
            }
        } else {
            for _ in &row_spans {
                all_caps.push(Vec::new());
            }
        }

        Ok((all_ids, all_caps))
    }
}
