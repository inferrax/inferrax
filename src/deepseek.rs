//! DeepSeek-V4.1 (mHC + Engram + Sliding/Compressed Sparse Attention + 3-bit MoE + DSpark/MTP)
//! and DeepSeek-V3/V3.2/V4 (Absorbed-Latent MLA + Grouped MoE) GPU decoders for Apple Silicon.

use crate::checkpoint::{Checkpoint, JangPlaneLayout, KvCacheMode};
use crate::experts::MAX_RESIDENT_EXPERTS;
use crate::linear::{BufferSnapshot, NativeProjection, Packed};
use crate::metal_error;
use crate::quant::QuantMatrix;
use half::{bf16, f16};
use safetensors::Dtype;
use serde_json::Value;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokenizers::{Normalizer, Tokenizer, normalizers};

// ============================================================================
// Native Metal Bridge FFI (defined in native/deepseek.inc)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DsJangProjParam {
    kind: u32,
    kbits_x4: u32,
    w_words: u32,
    n_out_eff: u32,
    has_cs: u32,
    has_rot: u32,
    off_scale: u32,
    off_wout: u32,
    off_ocol: u32,
    off_cs: u32,
    mult: u32,
    p_sum: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    xrot_by_slot: u32,
    mu0: f32,
    mu1: f32,
    isd0: f32,
    isd1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsV41LayerDesc {
    layer_id: u32,
    compress_ratio: u32,
    is_kv_source: u32,
    is_index_source: u32,
    is_candidate_source: u32,
    uses_candidates: u32,
    has_engram: u32,
    engram_idx: u32,
    capture_target_idx: u32,
    expert_kind: u32,
    has_shared_expert: u32,
    wo_a_num_groups: u32,
    aux_buf: *mut c_void,
    hc_attn_base_off: u32,
    hc_attn_scale_off: u32,
    attn_norm_off: u32,
    q_norm_off: u32,
    kv_norm_off: u32,
    attn_sink_off: u32,
    comp_norm_off: u32,
    idx_knorm_off: u32,
    hc_ffn_base_off: u32,
    hc_ffn_scale_off: u32,
    ffn_norm_off: u32,
    gate_bias_off: u32,
    has_gate_bias: u32,
    inv_freq_buf: *mut c_void,
    win_kv_buf: *mut c_void,
    win_scales_buf: *mut c_void,
    win_backup_buf: *mut c_void,
    win_backup_scales_buf: *mut c_void,
    comp_kv_buf: *mut c_void,
    comp_scales_buf: *mut c_void,
    comp_state_buf: *mut c_void,
    comp_snap_buf: *mut c_void,
    idx_k_buf: *mut c_void,
    idx_k_scales_buf: *mut c_void,
    expert_table_buf: *mut c_void,
    engram_qk_buf: *mut c_void,
    engram_wkv: NativeProjection,
    hc_attn_fn: NativeProjection,
    wq_a: NativeProjection,
    wq_b: NativeProjection,
    wkv: NativeProjection,
    wo_a: NativeProjection,
    wo_b: NativeProjection,
    wo_a_groups: [NativeProjection; 16],
    comp_wkv: NativeProjection,
    comp_wgate: NativeProjection,
    idx_wq_b: NativeProjection,
    idx_wk: NativeProjection,
    idx_wproj: NativeProjection,
    hc_ffn_fn: NativeProjection,
    gate: NativeProjection,
    sh_w1: NativeProjection,
    sh_w3: NativeProjection,
    sh_w2: NativeProjection,
    jang: [DsJangProjParam; 3],
    jang_su_buf: [*mut c_void; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsV41ModelDesc {
    dim: u32,
    hc_mult: u32,
    hc_sinkhorn_iters: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    q_lora_rank: u32,
    o_groups: u32,
    o_lora_rank: u32,
    window_size: u32,
    idx_heads: u32,
    idx_dim: u32,
    idx_topk: u32,
    cand_topk_blocks: u32,
    cand_block_size: u32,
    n_experts: u32,
    top_k: u32,
    inter: u32,
    vocab: u32,
    score_func: u32,
    norm_topk: u32,
    kv_mode: u32,
    n_layers: u32,
    n_targets: u32,
    engram_in_dim: u32,
    pad0: u32,
    norm_eps: f32,
    hc_eps: f32,
    route_scale: f32,
    swiglu_limit: f32,
    final_norm_buf: *mut c_void,
    lm_head: NativeProjection,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsV41MtpDesc {
    dim: u32,
    hc_mult: u32,
    hc_sinkhorn_iters: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    q_lora_rank: u32,
    o_groups: u32,
    o_lora_rank: u32,
    window_size: u32,
    n_experts: u32,
    top_k: u32,
    inter: u32,
    vocab: u32,
    score_func: u32,
    norm_topk: u32,
    kv_mode: u32,
    n_mtp_layers: u32,
    block_size: u32,
    markov_rank: u32,
    n_targets: u32,
    pad0: u32,
    norm_eps: f32,
    hc_eps: f32,
    route_scale: f32,
    swiglu_limit: f32,
    main_norm_buf: *mut c_void,
    out_norm_buf: *mut c_void,
    markov_embed_buf: *mut c_void,
    markov_head_buf: *mut c_void,
    confidence_w_buf: *mut c_void,
    main_proj: NativeProjection,
    lm_head: NativeProjection,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DsPrefillTile {
    exp_idx: u32,
    row_start: u32,
    m_count: u32,
    n_start: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsScatterTok {
    tok: u32,
    n: u32,
    rows: [u32; 6],
    wts: [f32; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsPrefillInfo {
    streams_ptr: *mut f32,
    moe_ids_ptr: *mut u32,
    moe_wts_ptr: *mut f32,
    stage_ptrs: [*mut u8; 8],
    stage_gpu_addrs: [u64; 8],
    n_stage_slots: u32,
    max_mb_rows: u32,
    use_nax_u3: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsV3LayerDesc {
    is_moe: u32,
    expert_kind: u32,
    has_shared_expert: u32,
    has_q_lora: u32,
    aux_buf: *mut c_void,
    input_norm_off: u32,
    q_norm_off: u32,
    kv_norm_off: u32,
    post_norm_off: u32,
    gate_bias_off: u32,
    has_gate_bias: u32,
    pad0: u32,
    pad1: u32,
    w_uk_buf: *mut c_void,
    w_uv_buf: *mut c_void,
    ckv_cache_buf: *mut c_void,
    ckv_scales_buf: *mut c_void,
    kpe_cache_buf: *mut c_void,
    expert_table_buf: *mut c_void,
    q_a: NativeProjection,
    q_b: NativeProjection,
    kv_a: NativeProjection,
    o_proj: NativeProjection,
    dense_w1: NativeProjection,
    dense_w3: NativeProjection,
    dense_w2: NativeProjection,
    gate: NativeProjection,
    sh_w1: NativeProjection,
    sh_w3: NativeProjection,
    sh_w2: NativeProjection,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsV3ModelDesc {
    dim: u32,
    n_heads: u32,
    qk_nope: u32,
    qk_rope: u32,
    v_dim: u32,
    kv_rank: u32,
    q_lora_rank: u32,
    dense_inter: u32,
    moe_inter: u32,
    n_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    vocab: u32,
    score_func: u32,
    norm_topk: u32,
    kv_mode: u32,
    n_layers: u32,
    pad0: u32,
    pad1: u32,
    norm_eps: f32,
    attn_scale: f32,
    route_scale: f32,
    swiglu_limit: f32,
    inv_freq_buf: *mut c_void,
    final_norm_buf: *mut c_void,
    lm_head: NativeProjection,
}

unsafe extern "C" {
    fn emlx_ds_v41_drain_overlap(
        handle: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_overlap_hits(
        handle: *mut c_void,
        m: *const DsV41ModelDesc,
        layers: *const DsV41LayerDesc,
        layer_idx: u32,
        count: u32,
        slabs: *const *mut c_void,
        slab_count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_read_prefetch(
        handle: *mut c_void,
        expected_layer: u32,
        count: u32,
        top_k: u32,
        out_ids: *mut u32,
        out_wts: *mut f32,
    ) -> bool;

    fn emlx_ds_v41_forward(
        handle: *mut c_void,
        m: *const DsV41ModelDesc,
        layers: *const DsV41LayerDesc,
        start_layer: u32,
        end_layer: u32,
        resume_mode: u32,
        save_verify_backup: bool,
        all_experts_resident: bool,
        base_pos: u32,
        count: u32,
        streams_in: *const f32,
        engram_inputs: *const *const f32,
        n_engram: u32,
        slabs: *const *mut c_void,
        slab_count: usize,
        run_head: bool,
        emit_greedy: bool,
        capture_main_hidden: bool,
        out_stop_layer: *mut u32,
        out_status: *mut u32,
        out_moe_ids: *mut u32,
        out_logits: *mut f32,
        out_greedy_ids: *mut u32,
        out_main_hidden: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_rollback(
        handle: *mut c_void,
        m: *const DsV41ModelDesc,
        layers: *const DsV41LayerDesc,
        start_pos: u32,
        keep: u32,
        count: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_mtp_seed(
        handle: *mut c_void,
        m: *const DsV41MtpDesc,
        layers: *const DsV41LayerDesc,
        base_pos: u32,
        count: u32,
        main_hidden_in: *const f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_mtp_draft(
        handle: *mut c_void,
        m: *const DsV41MtpDesc,
        layers: *const DsV41LayerDesc,
        start_layer: u32,
        resume_moe: bool,
        all_experts_resident: bool,
        draft_steps: u32,
        committed_pos: u32,
        anchor_token: u32,
        draft_streams_in: *const f32,
        rb_model: *const DsV41ModelDesc,
        rb_layers: *const DsV41LayerDesc,
        rb_start_pos: u32,
        rb_keep: u32,
        rb_count: u32,
        seed_base_pos: u32,
        seed_count: u32,
        slabs: *const *mut c_void,
        slab_count: usize,
        out_stop_layer: *mut u32,
        out_status: *mut u32,
        out_moe_ids: *mut u32,
        out_draft_tokens: *mut u32,
        out_confidences: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_prefill_begin(
        handle: *mut c_void,
        m: *const DsV41ModelDesc,
        total_tokens: u32,
        max_mb_rows: u32,
        max_mb_exps: u32,
        n_stage_slots: u32,
        stage_bytes_per_slot: usize,
        jang_mode: u32,
        out_info: *mut DsPrefillInfo,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;

    fn emlx_ds_v41_prefill_wait_attn(
        handle: *mut c_void,
        pf_ptr: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_prefill_wait_slot(
        handle: *mut c_void,
        pf_ptr: *mut c_void,
        slot: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_prefill_layer_attn(
        handle: *mut c_void,
        pf_ptr: *mut c_void,
        m: *const DsV41ModelDesc,
        layers: *const DsV41LayerDesc,
        layer_idx: u32,
        base_pos: u32,
        tok_start: u32,
        tok_count: u32,
        engram_in: *const f32,
        capture_main_hidden: bool,
        async_submit: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    #[allow(clippy::too_many_arguments)]
    fn emlx_ds_v41_prefill_submit_microbatch(
        handle: *mut c_void,
        pf_ptr: *mut c_void,
        m: *const DsV41ModelDesc,
        layer_desc: *const DsV41LayerDesc,
        slot: u32,
        stage_slot: u32,
        planes_u64: *const u64,
        n_exps: u32,
        row_toks: *const u32,
        row_exp: *const u32,
        n_rows: u32,
        tiles_w13_128: *const DsPrefillTile,
        n_w13_128: u32,
        tiles_w13_64: *const DsPrefillTile,
        n_w13_64: u32,
        tiles_w13_16: *const DsPrefillTile,
        n_w13_16: u32,
        tiles_w2_128: *const DsPrefillTile,
        n_w2_128: u32,
        tiles_w2_64: *const DsPrefillTile,
        n_w2_64: u32,
        tiles_w2_16: *const DsPrefillTile,
        n_w2_16: u32,
        tiles_simt: *const DsPrefillTile,
        n_simt: u32,
        scatter: *const DsScatterTok,
        n_touched: u32,
        extra_slabs: *const *mut c_void,
        extra_slab_count: usize,
        apply_hc_post: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_prefill_finish(
        handle: *mut c_void,
        pf_ptr: *mut c_void,
        m: *const DsV41ModelDesc,
        slabs: *const *mut c_void,
        slab_count: usize,
        run_head: bool,
        emit_greedy: bool,
        out_logits: *mut f32,
        out_greedy_id: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_v41_prefill_abort(handle: *mut c_void, pf_ptr: *mut c_void);

    fn emlx_ds_v3_forward(
        handle: *mut c_void,
        m: *const DsV3ModelDesc,
        layers: *const DsV3LayerDesc,
        start_layer: u32,
        resume_moe: bool,
        base_pos: u32,
        count: u32,
        x_in: *const f32,
        slabs: *const *mut c_void,
        slab_count: usize,
        run_head: bool,
        emit_greedy: bool,
        out_stop_layer: *mut u32,
        out_status: *mut u32,
        out_moe_ids: *mut u32,
        out_logits: *mut f32,
        out_greedy_ids: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_ds_alloc_buf(handle: *mut c_void, bytes: usize, shared: bool) -> *mut c_void;
    fn emlx_ds_upload_buf(handle: *mut c_void, data: *const c_void, bytes: usize) -> *mut c_void;
    fn emlx_ds_write_buf(buf: *mut c_void, offset: usize, data: *const c_void, bytes: usize) -> bool;
    fn emlx_ds_buf_gpu_addr(buf: *mut c_void) -> u64;
    fn emlx_ds_free_buf(buf: *mut c_void);
}

struct GpuBuf {
    ptr: *mut c_void,
}

impl GpuBuf {
    fn alloc(handle: *mut c_void, bytes: usize, shared: bool) -> Result<Self, String> {
        let sz = bytes.max(256);
        let ptr = unsafe { emlx_ds_alloc_buf(handle, sz, shared) };
        if ptr.is_null() {
            return Err(format!("DeepSeek GPU buffer allocation failed ({sz} bytes)"));
        }
        Ok(Self { ptr })
    }

    fn upload_bytes(handle: *mut c_void, data: &[u8]) -> Result<Self, String> {
        if data.is_empty() {
            return Self::alloc(handle, 256, true);
        }
        let ptr = unsafe { emlx_ds_upload_buf(handle, data.as_ptr().cast(), data.len()) };
        if ptr.is_null() {
            return Err(format!("DeepSeek GPU upload failed ({} bytes)", data.len()));
        }
        Ok(Self { ptr })
    }

    fn upload_f32(handle: *mut c_void, data: &[f32]) -> Result<Self, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        Self::upload_bytes(handle, bytes)
    }

    fn upload_u64_triples(handle: *mut c_void, data: &[[u64; 3]]) -> Result<Self, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        Self::upload_bytes(handle, bytes)
    }

    fn write_u64_triples(&self, data: &[[u64; 3]]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        if !unsafe { emlx_ds_write_buf(self.ptr, 0, bytes.as_ptr().cast(), bytes.len()) } {
            return Err("DeepSeek GPU expert table update failed".into());
        }
        Ok(())
    }

    fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    fn gpu_addr(&self) -> u64 {
        unsafe { emlx_ds_buf_gpu_addr(self.ptr) }
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { emlx_ds_free_buf(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

// ============================================================================
// Exact NumPy SeedSequence + PCG64 + Lemire & Engram Primitives
// ============================================================================

/// Deterministic Miller-Rabin primality test exact for all 64-bit unsigned integers.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d & 1 == 0 {
        d >>= 1;
        s += 1;
    }
    let mod_pow = |mut base: u128, mut exp: u64, m: u128| -> u128 {
        let mut res = 1u128;
        base %= m;
        while exp > 0 {
            if exp & 1 == 1 {
                res = (res * base) % m;
            }
            base = (base * base) % m;
            exp >>= 1;
        }
        res
    };
    let m = n as u128;
    for &a in &SMALL {
        if a >= n {
            continue;
        }
        let mut x = mod_pow(a as u128, d, m);
        if x == 1 || x == m - 1 {
            continue;
        }
        let mut comp = true;
        for _ in 1..s {
            x = (x * x) % m;
            if x == m - 1 {
                comp = false;
                break;
            }
        }
        if comp {
            return false;
        }
    }
    true
}

/// Exact match to DeepSeek `inference/engram.py::find_next_prime`.
pub fn find_next_prime(start: u64, seen: &mut HashSet<u64>) -> u64 {
    let mut c = start.saturating_add(1);
    while !is_prime_u64(c) || seen.contains(&c) {
        c += 1;
    }
    seen.insert(c);
    c
}

/// Exact match to DeepSeek `EngramLayout.from_args` prime allocation.
/// Returns `primes[layer_idx][ngram_idx][head_idx]`.
pub fn engram_layer_primes(
    n_layers: usize,
    max_ngram_size: usize,
    n_heads: usize,
    engram_vocab_size: u64,
) -> Vec<Vec<Vec<u64>>> {
    let mut seen = HashSet::new();
    let mut primes = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let mut per_ngram = Vec::with_capacity(max_ngram_size.saturating_sub(1));
        for _ in 0..max_ngram_size.saturating_sub(1) {
            let mut sizes = Vec::with_capacity(n_heads);
            let mut current = engram_vocab_size.saturating_sub(1);
            for _ in 0..n_heads {
                current = find_next_prime(current, &mut seen);
                sizes.push(current);
            }
            per_ngram.push(sizes);
        }
        primes.push(per_ngram);
    }
    primes
}

/// Bit-exact Rust implementation of NumPy's `SeedSequence(seed)` + `PCG64` + `bounded_lemire_uint64`.
/// Verified to all 53 mantissa bits against `np.random.default_rng(12345)`.
pub struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;
    const PCG_MULT: u128 = (0x2360_ed05_1fc6_5da4u128 << 64) | 0x4385_df64_9fcc_f645u128;

    fn seed_sequence_u64(seed: u64) -> [u64; 4] {
        // Coerce non-negative int into little-endian u32 words (NumPy SeedSequence convention)
        let mut entropy = Vec::new();
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        entropy.push(lo);
        if hi != 0 {
            entropy.push(hi);
        }
        let mut pool = [0u32; 4];
        let mut hash_const = Self::INIT_A;
        let hashmix = |mut val: u32, hc: &mut u32| -> u32 {
            val ^= *hc;
            *hc = hc.wrapping_mul(Self::MULT_A);
            val = val.wrapping_mul(*hc);
            val ^= val >> Self::XSHIFT;
            val
        };
        let mix = |x: u32, y: u32| -> u32 {
            let mut r = Self::MIX_MULT_L.wrapping_mul(x).wrapping_sub(Self::MIX_MULT_R.wrapping_mul(y));
            r ^= r >> Self::XSHIFT;
            r
        };
        for i in 0..4 {
            let v = entropy.get(i).copied().unwrap_or(0);
            pool[i] = hashmix(v, &mut hash_const);
        }
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    pool[j] = mix(pool[j], hashmix(pool[i], &mut hash_const));
                }
            }
        }
        for i in 4..entropy.len() {
            for j in 0..4 {
                pool[j] = mix(pool[j], hashmix(entropy[i], &mut hash_const));
            }
        }
        // generate_state(4, dtype=uint64) -> 8 u32 words -> 4 u64 words (little-endian pairs)
        let mut hc_b = Self::INIT_B;
        let mut words = [0u32; 8];
        for i in 0..8 {
            let mut v = pool[i & 3] ^ hc_b;
            hc_b = hc_b.wrapping_mul(Self::MULT_B);
            v = v.wrapping_mul(hc_b);
            v ^= v >> Self::XSHIFT;
            words[i] = v;
        }
        let mut out = [0u64; 4];
        for i in 0..4 {
            out[i] = (words[2 * i] as u64) | ((words[2 * i + 1] as u64) << 32);
        }
        out
    }

    pub fn from_seed(seed: u64) -> Self {
        let st = Self::seed_sequence_u64(seed);
        let init_state = ((st[0] as u128) << 64) | (st[1] as u128);
        let init_seq = ((st[2] as u128) << 64) | (st[3] as u128);
        let inc = (init_seq << 1) | 1u128;
        let mut rng = Self { state: 0, inc };
        rng.step();
        rng.state = rng.state.wrapping_add(init_state);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::PCG_MULT).wrapping_add(self.inc);
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        let rot = (self.state >> 122) as u32;
        (hi ^ lo).rotate_right(rot)
    }

    /// NumPy `default_rng().random()` (f64 in [0, 1)) for test vector validation.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// Exact match to NumPy `random_bounded_uint64` (Lemire's algorithm, `0 <= x < bound_excl`).
    pub fn bounded_u64(&mut self, bound_excl: u64) -> u64 {
        if bound_excl <= 1 {
            return 0;
        }
        let rng = bound_excl - 1;
        let mut m = (self.next_u64() as u128) * ((rng as u128) + 1);
        let mut leftover = m as u64;
        if leftover < rng.wrapping_add(1) {
            let threshold = (0u64.wrapping_sub(bound_excl)) % bound_excl;
            while leftover < threshold {
                m = (self.next_u64() as u128) * ((rng as u128) + 1);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Exact match to DeepSeek `inference/engram.py::compute_hash_multipliers`.
pub fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<u64>> {
    let max_long = i64::MAX as u64;
    let bound = ((max_long / (compressed_vocab_size.max(1) as u64)) / 2).max(1);
    layer_ids
        .iter()
        .map(|&lid| {
            let mut rng = NumpyPcg64::from_seed(10007u64.wrapping_mul(lid as u64));
            (0..max_ngram_size)
                .map(|_| rng.bounded_u64(bound).wrapping_mul(2).wrapping_add(1))
                .collect()
        })
        .collect()
}

/// Exact match to DeepSeek `inference/engram.py::build_compressed_token_map`.
pub fn build_compressed_token_map(tokenizer: &Tokenizer) -> Result<(Vec<i64>, usize), String> {
    let sentinel = "\u{e000}";
    let normalizer = normalizers::Sequence::new(vec![
        normalizers::NFKC.into(),
        normalizers::NFD.into(),
        normalizers::StripAccents.into(),
        normalizers::Lowercase.into(),
        normalizers::Replace::new(
            normalizers::replace::ReplacePattern::Regex(r"[ \t\r\n]+".to_owned()),
            " ",
        )
            .map_err(|e| format!("replace: {e}"))?
            .into(),
        normalizers::Replace::new(
            normalizers::replace::ReplacePattern::Regex(r"^ $".to_owned()),
            sentinel,
        )
            .map_err(|e| format!("replace: {e}"))?
            .into(),
        normalizers::Strip::new(true, true).into(),
        normalizers::Replace::new(sentinel, " ")
            .map_err(|e| format!("replace: {e}"))?
            .into(),
    ]);

    let vocab_len = tokenizer.get_vocab_size(true);
    let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(vocab_len);
    let mut lookup = vec![0i64; vocab_len];
    for token_id in 0..vocab_len {
        let text = tokenizer
            .decode(&[token_id as u32], false)
            .map_err(|e| format!("engram decode token {token_id}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer
                .id_to_token(token_id as u32)
                .unwrap_or_else(|| text.clone())
        } else {
            let mut ns = tokenizers::NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut ns)
                .map_err(|e| format!("engram normalize token {token_id}: {e}"))?;
            let norm = ns.get();
            if norm.is_empty() {
                text
            } else {
                norm.to_owned()
            }
        };
        let next_id = key_to_new.len() as i64;
        let new_id = *key_to_new.entry(key).or_insert(next_id);
        lookup[token_id] = new_id;
    }
    Ok((lookup, key_to_new.len()))
}

// ============================================================================
// Zero-RAM On-Demand `pread` Engram Table Reader (NEVER loads 122.88 GB!)
// ============================================================================

#[derive(Clone, Copy)]
enum EngramTableFormat {
    Affine4G32Bf16 {
        w_off: u64,
        w_stride: usize,
        s_off: u64,
        b_off: u64,
        p_stride: usize,
    },
    AffineGen {
        w_off: u64,
        w_stride: usize,
        s_off: u64,
        b_off: u64,
        p_stride: usize,
        bits: usize,
        group: usize,
        p_dtype: Dtype,
    },
    Fp8E4M3Ue8m0 {
        w_off: u64,
        w_stride: usize,
        s_off: u64,
        s_stride: usize,
    },
    Dense {
        w_off: u64,
        w_stride: usize,
        dtype: Dtype,
    },
}

/// Bounded direct-mapped L1 row cache (default 32 MiB across all Engram tables)
/// so repeated n-grams (common bigrams/trigrams/keywords) resolve in nanoseconds!
const ENGRAM_CACHE_SLOTS: usize = 32768; // 32768 * 256 * 4B = 32 MiB max!

#[cfg(target_os = "macos")]
fn configure_engram_fd(f: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_RDAHEAD: i32 = 45;
    const F_NOCACHE: i32 = 48;
    let fd = f.as_raw_fd();
    // Disable speculative sequential read-ahead on random 16B/128B Engram seeks AND bypass
    // macOS page cache so 122.88 GB Engram shards NEVER cause RAM pressure or swap!
    unsafe {
        let _ = fcntl(fd, F_RDAHEAD, 0);
        let _ = fcntl(fd, F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn configure_engram_fd(_f: &File) {}

struct EngramTableReader {
    w_file: File,
    s_file: Option<File>,
    b_file: Option<File>,
    rows: usize,
    head_dim: usize,
    fmt: EngramTableFormat,
    cache_keys: Vec<u64>,
    cache_vals: Vec<f32>,
}

/// Parse ONLY the 8-byte header length + JSON header of safetensors files inside `engram_dir`
/// (NEVER mmap 189 GiB files or call SafeTensors::deserialize which rejects `F8_E8M0`!) to locate
/// an FP8 E4M3 + UE8M0 Engram table `{base}.weight` + `{base}.scale`.
fn find_fp8_engram_in_dir(
    ckpt_dir: &Path,
    engram_dir: &str,
    base: &str,
    head_dim: usize,
) -> Result<Option<(PathBuf, usize, u64, usize, u64, usize)>, String> {
    let mut comps = Path::new(engram_dir).components();
    if !matches!(comps.next(), Some(Component::Normal(_))) || comps.next().is_some() {
        return Ok(None);
    }
    let dir = ckpt_dir.join(engram_dir);
    if !dir.is_dir() {
        return Ok(None);
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("read {}: {e}", dir.display()))?
        .filter_map(|res| res.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                && p.file_name().and_then(|s| s.to_str()) != Some("engram_aux.safetensors")
        })
        .collect();
    paths.sort();

    let w_key = format!("{base}.weight");
    let s_key_1 = format!("{base}.scale");
    let s_key_2 = format!("{base}.scales");

    for path in paths {
        let mut f = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        if f.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let hdr_len = u64::from_le_bytes(len_buf);
        if hdr_len == 0 || hdr_len > (64 << 20) {
            continue;
        }
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        if f.read_exact(&mut hdr_bytes).is_err() {
            continue;
        }
        let Ok(hdr) = serde_json::from_slice::<Value>(&hdr_bytes) else {
            continue;
        };
        let Some(w_obj) = hdr.get(&w_key) else {
            continue;
        };
        let s_obj = hdr.get(&s_key_1).or_else(|| hdr.get(&s_key_2)).ok_or_else(|| {
            format!("{}: found {w_key} but missing {s_key_1}/{s_key_2}", path.display())
        })?;
        let w_dtype = w_obj.get("dtype").and_then(Value::as_str).unwrap_or("");
        let s_dtype = s_obj.get("dtype").and_then(Value::as_str).unwrap_or("");
        if w_dtype != "F8_E4M3" || !matches!(s_dtype, "F8_E8M0" | "U8") {
            return Err(format!(
                "{}: unsupported FP8 Engram dtypes weight={w_dtype} scale={s_dtype}",
                path.display()
            ));
        }
        let w_shape = w_obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{}: missing {w_key} shape", path.display()))?;
        let s_shape = s_obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{}: missing {s_key_1} shape", path.display()))?;
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Err(format!("{}: expected 2D FP8 Engram table", path.display()));
        }
        let rows = w_shape[0].as_u64().unwrap_or(0) as usize;
        let w_cols = w_shape[1].as_u64().unwrap_or(0) as usize;
        let s_rows = s_shape[0].as_u64().unwrap_or(0) as usize;
        let s_cols = s_shape[1].as_u64().unwrap_or(0) as usize;
        if rows == 0
            || s_rows != rows
            || w_cols != head_dim
            || !head_dim.is_multiple_of(32)
            || s_cols != head_dim / 32
        {
            return Err(format!(
                "{}: invalid FP8 Engram shapes [{rows}, {w_cols}] / [{s_rows}, {s_cols}] for head_dim={head_dim}",
                path.display()
            ));
        }
        let parse_off = |obj: &Value| -> Result<(u64, u64), String> {
            let arr = obj
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("{}: missing data_offsets", path.display()))?;
            let a = arr[0].as_u64().ok_or("invalid offset")?;
            let b = arr[1].as_u64().ok_or("invalid offset")?;
            Ok((a, b))
        };
        let (wa, wb) = parse_off(w_obj)?;
        let (sa, sb) = parse_off(s_obj)?;
        let data_base = 8u64 + hdr_len;
        let w_len = (wb - wa) as usize;
        let s_len = (sb - sa) as usize;
        if w_len != rows * w_cols || s_len != rows * s_cols {
            return Err(format!("{}: FP8 Engram byte lengths mismatch", path.display()));
        }
        return Ok(Some((path, rows, data_base + wa, w_cols, data_base + sa, s_cols)));
    }
    Ok(None)
}

impl EngramTableReader {
    fn open(c: &Checkpoint, base: &str, head_dim: usize) -> Result<Self, String> {
        if !c.has(&format!("{base}.weight")) {
            let engram_dir = c
                .config
                .get("runtime")
                .and_then(|r| r.get("engram_dir"))
                .and_then(Value::as_str)
                .unwrap_or("engram");
            if let Some((path, rows, w_off, w_stride, s_off, s_stride)) =
                find_fp8_engram_in_dir(c.checkpoint_dir(), engram_dir, base, head_dim)?
            {
                let w_file = File::open(&path)
                    .map_err(|e| format!("open FP8 Engram {}: {e}", path.display()))?;
                let s_file = w_file
                    .try_clone()
                    .map_err(|e| format!("clone FP8 Engram fd: {e}"))?;
                configure_engram_fd(&w_file);
                configure_engram_fd(&s_file);
                return Ok(Self {
                    w_file,
                    s_file: Some(s_file),
                    b_file: None,
                    rows,
                    head_dim,
                    fmt: EngramTableFormat::Fp8E4M3Ue8m0 {
                        w_off,
                        w_stride,
                        s_off,
                        s_stride,
                    },
                    cache_keys: vec![u64::MAX; ENGRAM_CACHE_SLOTS],
                    cache_vals: vec![0.0f32; ENGRAM_CACHE_SLOTS * head_dim],
                });
            }
        }
        let (w_ref, w_off_sz, w_len, w_dtype, w_shape) =
            c.tensor_file_range(&format!("{base}.weight"))?;
        if w_shape.len() != 2 {
            return Err(format!("{base}.weight: expected 2D Engram table, got {w_shape:?}"));
        }
        let rows = w_shape[0];
        let w_stride = w_len / rows.max(1);
        let w_off = w_off_sz as u64;
        let w_file = w_ref.try_clone().map_err(|e| format!("clone Engram weight fd: {e}"))?;
        configure_engram_fd(&w_file);

        let (fmt, s_file, b_file) = if w_dtype == Dtype::U32 && c.has(&format!("{base}.scales")) {
            let (s_ref, s_off_sz, s_len, s_dtype, s_shape) =
                c.tensor_file_range(&format!("{base}.scales"))?;
            let (b_ref, b_off_sz, _b_len, _b_dtype, _b_shape) =
                c.tensor_file_range(&format!("{base}.biases"))?;
            let sf = s_ref.try_clone().map_err(|e| format!("clone Engram scales fd: {e}"))?;
            let bf = b_ref.try_clone().map_err(|e| format!("clone Engram biases fd: {e}"))?;
            configure_engram_fd(&sf);
            configure_engram_fd(&bf);
            let p_stride = s_len / rows.max(1);
            let groups = s_shape[1];
            let group = head_dim / groups.max(1);
            let bits = (w_shape[1] * 32) / head_dim.max(1);
            let s_off = s_off_sz as u64;
            let b_off = b_off_sz as u64;
            let fmt = if bits == 4
                && group == 32
                && s_dtype == Dtype::BF16
                && w_stride <= 256
                && p_stride <= 64
            {
                EngramTableFormat::Affine4G32Bf16 {
                    w_off,
                    w_stride,
                    s_off,
                    b_off,
                    p_stride,
                }
            } else {
                EngramTableFormat::AffineGen {
                    w_off,
                    w_stride,
                    s_off,
                    b_off,
                    p_stride,
                    bits,
                    group,
                    p_dtype: s_dtype,
                }
            };
            (fmt, Some(sf), Some(bf))
        } else {
            (
                EngramTableFormat::Dense {
                    w_off,
                    w_stride,
                    dtype: w_dtype,
                },
                None,
                None,
            )
        };

        Ok(Self {
            w_file,
            s_file,
            b_file,
            rows,
            head_dim,
            fmt,
            cache_keys: vec![u64::MAX; ENGRAM_CACHE_SLOTS],
            cache_vals: vec![0.0f32; ENGRAM_CACHE_SLOTS * head_dim],
        })
    }

    /// Thread-safe raw `pread` + dequantize of ONE row (`head_dim` f32s) directly from disk.
    fn pread_row_raw(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= self.rows {
            return Err(format!("Engram row {row} out of bounds ({})", self.rows));
        }
        match self.fmt {
            EngramTableFormat::Affine4G32Bf16 {
                w_off,
                w_stride,
                s_off,
                b_off,
                p_stride,
            } => {
                let mut wb = [0u8; 256];
                let mut sb = [0u8; 64];
                let mut bb = [0u8; 64];
                let w_slice = &mut wb[..w_stride];
                let s_slice = &mut sb[..p_stride];
                let b_slice = &mut bb[..p_stride];
                self.w_file
                    .read_exact_at(w_slice, w_off + (row as u64) * (w_stride as u64))
                    .map_err(|e| format!("Engram pread w[{row}]: {e}"))?;
                self.s_file
                    .as_ref()
                    .unwrap()
                    .read_exact_at(s_slice, s_off + (row as u64) * (p_stride as u64))
                    .map_err(|e| format!("Engram pread s[{row}]: {e}"))?;
                self.b_file
                    .as_ref()
                    .unwrap()
                    .read_exact_at(b_slice, b_off + (row as u64) * (p_stride as u64))
                    .map_err(|e| format!("Engram pread b[{row}]: {e}"))?;
                let groups = self.head_dim / 32;
                for g in 0..groups {
                    let sc = f32::from_bits(
                        u32::from(u16::from_le_bytes([s_slice[2 * g], s_slice[2 * g + 1]])) << 16,
                    );
                    let bi = f32::from_bits(
                        u32::from(u16::from_le_bytes([b_slice[2 * g], b_slice[2 * g + 1]])) << 16,
                    );
                    let chunk = &w_slice[g * 16..(g + 1) * 16];
                    let out = &mut dst[g * 32..(g + 1) * 32];
                    for (pair, &byte) in out.chunks_exact_mut(2).zip(chunk) {
                        pair[0] = (byte & 0x0f) as f32 * sc + bi;
                        pair[1] = (byte >> 4) as f32 * sc + bi;
                    }
                }
                Ok(())
            }
            EngramTableFormat::AffineGen {
                w_off,
                w_stride,
                s_off,
                b_off,
                p_stride,
                bits,
                group,
                p_dtype,
            } => {
                let mut wb = vec![0u8; w_stride];
                let mut sb = vec![0u8; p_stride];
                let mut bb = vec![0u8; p_stride];
                self.w_file
                    .read_exact_at(&mut wb, w_off + (row as u64) * (w_stride as u64))
                    .map_err(|e| format!("Engram pread w[{row}]: {e}"))?;
                self.s_file
                    .as_ref()
                    .unwrap()
                    .read_exact_at(&mut sb, s_off + (row as u64) * (p_stride as u64))
                    .map_err(|e| format!("Engram pread s[{row}]: {e}"))?;
                self.b_file
                    .as_ref()
                    .unwrap()
                    .read_exact_at(&mut bb, b_off + (row as u64) * (p_stride as u64))
                    .map_err(|e| format!("Engram pread b[{row}]: {e}"))?;
                let scales = decode_floats(p_dtype, &sb)?;
                let biases = decode_floats(p_dtype, &bb)?;
                let mask = (1u16 << bits) - 1;
                for i in 0..self.head_dim {
                    let bit = i * bits;
                    let pos = bit / 8;
                    let pair = u16::from_le_bytes([wb[pos], wb.get(pos + 1).copied().unwrap_or(0)]);
                    let code = (pair >> (bit & 7)) & mask;
                    dst[i] = code as f32 * scales[i / group] + biases[i / group];
                }
                Ok(())
            }
            EngramTableFormat::Fp8E4M3Ue8m0 {
                w_off,
                w_stride,
                s_off,
                s_stride,
            } => {
                let mut wb = [0u8; 512];
                let mut sb = [0u8; 64];
                if w_stride <= wb.len() && s_stride <= sb.len() {
                    let w_slice = &mut wb[..w_stride];
                    let s_slice = &mut sb[..s_stride];
                    self.w_file
                        .read_exact_at(w_slice, w_off + (row as u64) * (w_stride as u64))
                        .map_err(|e| format!("FP8 Engram pread w[{row}]: {e}"))?;
                    self.s_file
                        .as_ref()
                        .unwrap()
                        .read_exact_at(s_slice, s_off + (row as u64) * (s_stride as u64))
                        .map_err(|e| format!("FP8 Engram pread s[{row}]: {e}"))?;
                    for (g, &sb_byte) in s_slice.iter().enumerate() {
                        let sc = crate::quant::ue8m0_to_f32(sb_byte);
                        let chunk = &w_slice[g * 32..(g + 1) * 32];
                        let out = &mut dst[g * 32..(g + 1) * 32];
                        for (o, &b) in out.iter_mut().zip(chunk) {
                            *o = crate::quant::fp8_e4m3_to_f32(b) * sc;
                        }
                    }
                } else {
                    let mut wv = vec![0u8; w_stride];
                    let mut sv = vec![0u8; s_stride];
                    self.w_file
                        .read_exact_at(&mut wv, w_off + (row as u64) * (w_stride as u64))
                        .map_err(|e| format!("FP8 Engram pread w[{row}]: {e}"))?;
                    self.s_file
                        .as_ref()
                        .unwrap()
                        .read_exact_at(&mut sv, s_off + (row as u64) * (s_stride as u64))
                        .map_err(|e| format!("FP8 Engram pread s[{row}]: {e}"))?;
                    for (g, &sb_byte) in sv.iter().enumerate() {
                        let sc = crate::quant::ue8m0_to_f32(sb_byte);
                        let chunk = &wv[g * 32..(g + 1) * 32];
                        let out = &mut dst[g * 32..(g + 1) * 32];
                        for (o, &b) in out.iter_mut().zip(chunk) {
                            *o = crate::quant::fp8_e4m3_to_f32(b) * sc;
                        }
                    }
                }
                Ok(())
            }
            EngramTableFormat::Dense {
                w_off,
                w_stride,
                dtype,
            } => {
                let mut wb = vec![0u8; w_stride];
                self.w_file
                    .read_exact_at(&mut wb, w_off + (row as u64) * (w_stride as u64))
                    .map_err(|e| format!("Engram pread dense[{row}]: {e}"))?;
                let vals = decode_floats(dtype, &wb)?;
                dst.copy_from_slice(&vals[..self.head_dim]);
                Ok(())
            }
        }
    }

    #[inline]
    fn cache_slot(row: u64) -> usize {
        // Fibonacci hash into ENGRAM_CACHE_SLOTS (power of two)
        ((row.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> (64 - 15)) as usize
    }

    /// Fetch a batch of `(row_ids)` into `out` (`rows.len() * head_dim` floats),
    /// serving hits from the 32 MiB L1 cache and reading all unique misses in parallel via Rayon `pread`!
    fn lookup_batch(&mut self, row_ids: &[u64], out: &mut [f32]) -> Result<(), String> {
        let hd = self.head_dim;
        let mut misses: Vec<u64> = Vec::new();
        for &r in row_ids {
            let slot = Self::cache_slot(r);
            if self.cache_keys[slot] != r {
                misses.push(r);
            }
        }
        let mut fetched_map: Option<(HashMap<u64, usize>, Vec<f32>)> = None;
        if !misses.is_empty() {
            misses.sort_unstable();
            misses.dedup();
            if misses.len() >= 4 {
                // Multi-threaded parallel NVMe `pread` across unique missing Engram rows (QD=16)!
                let n_threads = misses.len().div_ceil(4).clamp(2, 16);
                let chunk_sz = misses.len().div_ceil(n_threads);
                let this: &EngramTableReader = &*self;
                let n_miss = misses.len();
                let fetched: Vec<(u64, Vec<f32>)> = std::thread::scope(|sc| {
                    let handles: Vec<_> = misses
                        .chunks(chunk_sz)
                        .map(|chunk| {
                            sc.spawn(move || {
                                let mut local = Vec::with_capacity(chunk.len());
                                for &r in chunk {
                                    let mut buf = vec![0.0f32; hd];
                                    this.pread_row_raw(r as usize, &mut buf)?;
                                    local.push((r, buf));
                                }
                                Ok::<_, String>(local)
                            })
                        })
                        .collect();
                    let mut all = Vec::with_capacity(n_miss);
                    for h in handles {
                        all.extend(h.join().map_err(|_| "Engram pread thread panicked".to_owned())??);
                    }
                    Ok::<_, String>(all)
                })?;
                if fetched.len() > 64 {
                    // Large prefill batch: keep ALL fetched rows in a flat scratch map so
                    // direct-mapped cache collisions NEVER trigger single-threaded re-reads!
                    let mut idx_map = HashMap::with_capacity(fetched.len());
                    let mut flat = vec![0.0f32; fetched.len() * hd];
                    for (fi, (r, buf)) in fetched.into_iter().enumerate() {
                        flat[fi * hd..(fi + 1) * hd].copy_from_slice(&buf);
                        idx_map.insert(r, fi);
                        let slot = Self::cache_slot(r);
                        self.cache_keys[slot] = r;
                        self.cache_vals[slot * hd..(slot + 1) * hd].copy_from_slice(&buf);
                    }
                    fetched_map = Some((idx_map, flat));
                } else {
                    for (r, buf) in fetched {
                        let slot = Self::cache_slot(r);
                        self.cache_keys[slot] = r;
                        self.cache_vals[slot * hd..(slot + 1) * hd].copy_from_slice(&buf);
                    }
                }
            } else {
                let mut buf = vec![0.0f32; hd];
                for r in misses {
                    self.pread_row_raw(r as usize, &mut buf)?;
                    let slot = Self::cache_slot(r);
                    self.cache_keys[slot] = r;
                    self.cache_vals[slot * hd..(slot + 1) * hd].copy_from_slice(&buf);
                }
            }
        }
        for (i, &r) in row_ids.iter().enumerate() {
            let slot = Self::cache_slot(r);
            if self.cache_keys[slot] == r {
                out[i * hd..(i + 1) * hd].copy_from_slice(&self.cache_vals[slot * hd..(slot + 1) * hd]);
            } else if let Some((ref map, ref flat)) = fetched_map {
                if let Some(&fi) = map.get(&r) {
                    out[i * hd..(i + 1) * hd].copy_from_slice(&flat[fi * hd..(fi + 1) * hd]);
                } else {
                    self.pread_row_raw(r as usize, &mut out[i * hd..(i + 1) * hd])?;
                }
            } else {
                // Rare direct-mapped collision inside tiny batch: read directly!
                self.pread_row_raw(r as usize, &mut out[i * hd..(i + 1) * hd])?;
            }
        }
        Ok(())
    }
}

struct EngramRuntime {
    layer_ids: Vec<usize>,
    max_ngram_size: usize,
    n_heads: usize,
    head_dim: usize,
    n_hash_cols: usize,
    compressed_vocab_size: usize,
    token_map: Vec<i64>,
    pad_id: i64,
    primes: Vec<Vec<Vec<u64>>>,
    offsets: Vec<Vec<u64>>,
    multipliers: Vec<Vec<u64>>,
    tables: Vec<EngramTableReader>,
    /// Last `max_ngram_size - 1` committed compressed token IDs (at most 3 elements!).
    /// Enables O(1) snapshot, clone, and speculative rollback!
    history: Vec<i64>,
}

#[derive(Clone)]
struct EngramSnap {
    history: Vec<i64>,
}

impl EngramRuntime {
    fn new(c: &Checkpoint, cfg: &DeepSeekV41Config) -> Result<Option<Self>, String> {
        if cfg.engram_layer_ids.is_empty() {
            return Ok(None);
        }
        let max_ng = cfg.engram_max_ngram_size;
        let n_heads = cfg.engram_n_heads;
        let head_dim = cfg.engram_head_dim;
        let n_hash_cols = (max_ng - 1) * n_heads;

        // Fast-load precomputed `token_map` from `engram/engram_aux.safetensors` when present
        // (saves ~150 ms startup & guarantees 100% bit-exact match with JANGHT1.4 sidecar);
        // otherwise build exact compressed token map from tokenizer.json, or identity map for synthetic tests.
        let engram_dir = c
            .config
            .get("runtime")
            .and_then(|r| r.get("engram_dir"))
            .and_then(Value::as_str)
            .unwrap_or("engram");
        let mut engram_comps = Path::new(engram_dir).components();
        let valid_engram_dir =
            matches!(engram_comps.next(), Some(Component::Normal(_))) && engram_comps.next().is_none();
        let aux_path = valid_engram_dir
            .then(|| c.checkpoint_dir().join(engram_dir).join("engram_aux.safetensors"));
        let tok_path = c.checkpoint_dir().join("tokenizer.json");
        let (token_map, compressed_vocab_size) = if let Some(aux_path) = aux_path.filter(|p| p.is_file()) {
            let bytes = std::fs::read(&aux_path)
                .map_err(|e| format!("read {}: {e}", aux_path.display()))?;
            let st = safetensors::SafeTensors::deserialize(&bytes)
                .map_err(|e| format!("parse {}: {e}", aux_path.display()))?;
            let tm = st
                .tensor("token_map")
                .map_err(|e| format!("engram_aux token_map: {e}"))?;
            let mut map: Vec<i64> = match tm.dtype() {
                Dtype::I32 => tm
                    .data()
                    .chunks_exact(4)
                    .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64)
                    .collect(),
                Dtype::I64 => tm
                    .data()
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                    .collect(),
                other => return Err(format!("engram_aux token_map unexpected dtype {other:?}")),
            };
            let vlen = if cfg.engram_compressed_vocab_size > 0 {
                cfg.engram_compressed_vocab_size
            } else {
                (map.iter().copied().max().unwrap_or(0) + 1).max(1) as usize
            };
            if map.len() < cfg.vocab_size {
                map.resize(cfg.vocab_size, 0);
            }
            (map, vlen)
        } else if tok_path.is_file() {
            let tok = Tokenizer::from_file(&tok_path)
                .map_err(|e| format!("load tokenizer.json for Engram: {e}"))?;
            let (mut map, vlen) = build_compressed_token_map(&tok)?;
            if cfg.engram_compressed_vocab_size > 0 && vlen != cfg.engram_compressed_vocab_size {
                return Err(format!(
                    "Engram compressed vocab mismatch: built {vlen}, config expects {}",
                    cfg.engram_compressed_vocab_size
                ));
            }
            if map.len() < cfg.vocab_size {
                map.resize(cfg.vocab_size, 0);
            }
            (map, vlen)
        } else {
            let vlen = if cfg.engram_compressed_vocab_size > 0 {
                cfg.engram_compressed_vocab_size
            } else {
                cfg.vocab_size
            };
            let map: Vec<i64> = (0..cfg.vocab_size).map(|i| (i % vlen) as i64).collect();
            (map, vlen)
        };

        let pad_id = token_map
            .get(cfg.engram_pad_id)
            .copied()
            .unwrap_or(0);
        let primes = engram_layer_primes(
            cfg.engram_layer_ids.len(),
            max_ng,
            n_heads,
            cfg.engram_vocab_size,
        );
        let mut offsets = Vec::with_capacity(cfg.engram_layer_ids.len());
        for layer_primes in &primes {
            let mut off = Vec::with_capacity(n_hash_cols);
            let mut acc = 0u64;
            for per_ng in layer_primes {
                for &p in per_ng {
                    off.push(acc);
                    acc += p;
                }
            }
            offsets.push(off);
        }
        let multipliers = compute_hash_multipliers(
            &cfg.engram_layer_ids,
            max_ng,
            compressed_vocab_size,
        );
        let mut tables = Vec::with_capacity(cfg.engram_layer_ids.len());
        for &lid in &cfg.engram_layer_ids {
            let base = format!("{}layers.{lid}.engram.embed", cfg.prefix);
            tables.push(EngramTableReader::open(c, &base, head_dim)?);
        }

        Ok(Some(Self {
            layer_ids: cfg.engram_layer_ids.clone(),
            max_ngram_size: max_ng,
            n_heads,
            head_dim,
            n_hash_cols,
            compressed_vocab_size,
            token_map,
            pad_id,
            primes,
            offsets,
            multipliers,
            tables,
            history: Vec::new(),
        }))
    }

    fn snapshot(&self) -> EngramSnap {
        EngramSnap {
            history: self.history.clone(),
        }
    }

    fn restore(&mut self, snap: &EngramSnap) {
        self.history = snap.history.clone();
    }

    fn clone_runtime(&self, c: &Checkpoint, cfg: &DeepSeekV41Config) -> Result<Self, String> {
        let mut tables = Vec::with_capacity(self.layer_ids.len());
        for &lid in &self.layer_ids {
            let base = format!("{}layers.{lid}.engram.embed", cfg.prefix);
            tables.push(EngramTableReader::open(c, &base, self.head_dim)?);
        }
        Ok(Self {
            layer_ids: self.layer_ids.clone(),
            max_ngram_size: self.max_ngram_size,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            n_hash_cols: self.n_hash_cols,
            compressed_vocab_size: self.compressed_vocab_size,
            token_map: self.token_map.clone(),
            pad_id: self.pad_id,
            primes: self.primes.clone(),
            offsets: self.offsets.clone(),
            multipliers: self.multipliers.clone(),
            tables,
            history: self.history.clone(),
        })
    }

    /// Compute hash row IDs for all Engram layers without mutating `self.history`.
    fn compute_row_ids(&self, tokens: &[u32]) -> Vec<Vec<u64>> {
        let n_tok = tokens.len();
        let max_ng = self.max_ngram_size;
        let hist_len = self.history.len();

        let mut seq = Vec::with_capacity(hist_len + n_tok);
        seq.extend_from_slice(&self.history);
        for &tid in tokens {
            let cid = self.token_map.get(tid as usize).copied().unwrap_or(0);
            seq.push(cid);
        }

        let mut all_ids = Vec::with_capacity(self.tables.len());
        for li in 0..self.tables.len() {
            let mut row_ids = vec![0u64; n_tok * self.n_hash_cols];
            let mults = &self.multipliers[li];
            let lprimes = &self.primes[li];
            let loffs = &self.offsets[li];
            for t in 0..n_tok {
                let idx_in_seq = hist_len + t;
                let mut toks = [0u64; 8];
                let mut blocked = false;
                for sh in 0..max_ng {
                    if sh > idx_in_seq {
                        blocked = true;
                    } else {
                        let v = seq[idx_in_seq - sh];
                        if v < 0 {
                            blocked = true;
                        } else if !blocked {
                            toks[sh] = v as u64;
                        }
                    }
                    if blocked {
                        toks[sh] = self.pad_id as u64;
                    }
                }
                let mut rolling = toks[0].wrapping_mul(mults[0]);
                let mut col = 0usize;
                for ng in 1..max_ng {
                    rolling ^= toks[ng].wrapping_mul(mults[ng]);
                    for h in 0..self.n_heads {
                        let bucket = rolling % lprimes[ng - 1][h];
                        row_ids[t * self.n_hash_cols + col] = bucket + loffs[col];
                        col += 1;
                    }
                }
            }
            all_ids.push(row_ids);
        }
        all_ids
    }

    /// Compute Engram lookup embeddings for `tokens` across all layers in parallel!
    fn lookup_for_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        let n_tok = tokens.len();
        let all_ids = self.compute_row_ids(tokens);
        let in_dim = self.n_hash_cols * self.head_dim;
        if self.tables.len() <= 1 {
            let mut out = Vec::with_capacity(self.tables.len());
            for (li, row_ids) in all_ids.iter().enumerate() {
                let mut emb = vec![0.0f32; n_tok * in_dim];
                self.tables[li].lookup_batch(row_ids, &mut emb)?;
                out.push(emb);
            }
            return Ok(out);
        }
        std::thread::scope(|sc| {
            let handles: Vec<_> = self
                .tables
                .iter_mut()
                .zip(all_ids.iter())
                .map(|(tbl, row_ids)| {
                    sc.spawn(move || {
                        let mut emb = vec![0.0f32; n_tok * in_dim];
                        tbl.lookup_batch(row_ids, &mut emb)?;
                        Ok::<_, String>(emb)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                out.push(h.join().map_err(|_| "Engram layer thread panicked".to_owned())??);
            }
            Ok(out)
        })
    }

    fn commit_tokens(&mut self, tokens: &[u32]) {
        let keep_prev = self.max_ngram_size.saturating_sub(1);
        if keep_prev == 0 {
            return;
        }
        for &tid in tokens {
            let cid = self.token_map.get(tid as usize).copied().unwrap_or(0);
            self.history.push(cid);
        }
        if self.history.len() > keep_prev {
            let drop_n = self.history.len() - keep_prev;
            self.history.drain(..drop_n);
        }
    }
}

// ============================================================================
// Float & RoPE / YaRN Utilities
// ============================================================================

fn decode_floats(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        Dtype::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        Dtype::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        other => Err(format!("unsupported float dtype {other:?}")),
    }
}

/// Exact match to DeepSeek `inference/model.py::precompute_freqs_cis` inverse frequencies!
pub fn compute_v41_inv_freq(
    rope_dim: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / rope_dim as f64))
        .collect();
    if original_seq_len > 0 && factor > 1.0 {
        let corr = |rot: f64| -> f64 {
            (rope_dim as f64) * ((original_seq_len as f64) / (rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min((rope_dim - 1) as f64);
        let denom = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }
    freqs.into_iter().map(|v| v as f32).collect()
}

fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

fn kv_mode_code(mode: KvCacheMode) -> u32 {
    match mode {
        KvCacheMode::Fp32 => 0,
        KvCacheMode::Fp16 => 1,
        KvCacheMode::Int8 => 2,
    }
}

fn kv_elem_bytes(mode: KvCacheMode) -> usize {
    match mode {
        KvCacheMode::Fp32 => 4,
        KvCacheMode::Fp16 => 2,
        KvCacheMode::Int8 => 1,
    }
}

fn score_func_code(name: &str) -> u32 {
    match name {
        "sqrtsoftplus" => 0,
        "sigmoid" => 1,
        _ => 2, // softmax
    }
}

// ============================================================================
// DeepSeek-V4.1 Configuration
// ============================================================================

#[derive(Clone, Debug)]
pub struct DeepSeekV41Config {
    pub prefix: String,
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub norm_eps: f32,
    pub swiglu_limit: f32,
    pub window_size: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub candidate_source_layer: i32,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub n_routed_experts: usize,
    pub top_k: usize,
    pub n_shared_experts: usize,
    pub route_scale: f32,
    pub score_func: u32,
    pub norm_topk_prob: bool,
    pub engram_layer_ids: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_vocab_size: u64,
    pub engram_pad_id: usize,
    pub engram_compressed_vocab_size: usize,
    pub n_mtp_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_top_k: usize,
    pub max_position_embeddings: usize,
}

impl DeepSeekV41Config {
    pub fn parse(c: &Checkpoint) -> Result<Self, String> {
        let t = c.text();
        let u = |k: &str, def: usize| -> usize {
            t.get(k).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(def)
        };
        let f = |k: &str, def: f64| -> f64 {
            t.get(k).and_then(Value::as_f64).unwrap_or(def)
        };
        let uvec = |keys: &[&str]| -> Vec<usize> {
            for &k in keys {
                if let Some(arr) = t.get(k).and_then(Value::as_array) {
                    return arr.iter().filter_map(Value::as_u64).map(|v| v as usize).collect();
                }
            }
            Vec::new()
        };

        let prefix = if c.has("language_model.embed.weight") {
            "language_model.".to_owned()
        } else {
            String::new()
        };

        let n_layers = u("num_hidden_layers", 40);
        let n_mtp_layers = u("num_nextn_predict_layers", 0);
        let mut compress_ratios = uvec(&["compress_ratios"]);
        if compress_ratios.len() < n_layers {
            compress_ratios.resize(n_layers + n_mtp_layers, 0);
        }
        let kv_source_layers = uvec(&["kv_source_layer_ids", "kv_source_layers"]);
        let index_source_layers = uvec(&["index_source_layer_ids", "index_source_layers"]);
        let candidate_source_layer = t
            .get("candidate_source_layer_id")
            .or_else(|| t.get("candidate_source_layer"))
            .and_then(Value::as_i64)
            .unwrap_or(-1) as i32;

        let rs = t.get("rope_scaling");
        let original_seq_len = rs
            .and_then(|r| r.get("original_max_position_embeddings"))
            .and_then(Value::as_u64)
            .or_else(|| t.get("original_seq_len").and_then(Value::as_u64))
            .unwrap_or(0) as usize;
        let rope_factor = rs
            .and_then(|r| r.get("factor"))
            .and_then(Value::as_f64)
            .or_else(|| t.get("rope_factor").and_then(Value::as_f64))
            .unwrap_or(1.0);
        let beta_fast = rs
            .and_then(|r| r.get("beta_fast"))
            .and_then(Value::as_f64)
            .or_else(|| t.get("beta_fast").and_then(Value::as_f64))
            .unwrap_or(32.0);
        let beta_slow = rs
            .and_then(|r| r.get("beta_slow"))
            .and_then(Value::as_f64)
            .or_else(|| t.get("beta_slow").and_then(Value::as_f64))
            .unwrap_or(1.0);

        let score_func = t
            .get("scoring_func")
            .or_else(|| t.get("score_func"))
            .and_then(Value::as_str)
            .map(score_func_code)
            .unwrap_or(0);

        let engram_layer_ids = uvec(&["engram_layer_ids"]);
        let dspark_target_layer_ids = uvec(&["dspark_target_layer_ids"]);

        let head_dim = u("head_dim", 512);
        let rope_dim = u("qk_rope_head_dim", u("rope_head_dim", 64));
        let n_heads = u("num_attention_heads", u("n_heads", 64));
        let o_groups = u("o_groups", 8);
        let hc_mult = u("hc_mult", 4);
        let window_size = u("sliding_window", u("window_size", 128));
        let n_routed_experts = u("n_routed_experts", 384);
        let top_k = u("num_experts_per_tok", u("n_activated_experts", 6));
        let dspark_block_size = u("dspark_block_size", 5);
        let dspark_markov_rank = u("dspark_markov_rank", 256);
        let dspark_n_routed_experts = u("dspark_n_routed_experts", 128);
        let dspark_top_k = u("dspark_num_experts_per_tok", u("dspark_n_activated_experts", 3));

        if head_dim == 0 || head_dim > 512 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(format!("invalid DeepSeek-V4.1 head_dim={head_dim} rope_dim={rope_dim}"));
        }
        if n_heads == 0 || o_groups == 0 || o_groups > 16 || n_heads % o_groups != 0 {
            return Err(format!("invalid DeepSeek-V4.1 n_heads={n_heads} o_groups={o_groups} (max 16)"));
        }
        if hc_mult == 0 || hc_mult > 8 {
            return Err(format!("invalid DeepSeek-V4.1 hc_mult={hc_mult} (supported 1..=8)"));
        }
        if window_size == 0 {
            return Err("invalid DeepSeek-V4.1 window_size=0".into());
        }
        if n_routed_experts == 0 || n_routed_experts > 512 || top_k == 0 || top_k > 16 || top_k > n_routed_experts {
            return Err(format!(
                "invalid DeepSeek-V4.1 MoE n_routed_experts={n_routed_experts} (max 512) top_k={top_k} (max 16)"
            ));
        }
        if n_mtp_layers > 0 {
            if dspark_block_size == 0 {
                return Err("invalid DeepSeek-V4.1 dspark_block_size=0".into());
            }
            if dspark_markov_rank == 0 || dspark_markov_rank > 512 {
                return Err(format!(
                    "invalid DeepSeek-V4.1 dspark_markov_rank={dspark_markov_rank} (supported 1..=512)"
                ));
            }
            if dspark_n_routed_experts == 0
                || dspark_n_routed_experts > 512
                || dspark_top_k == 0
                || dspark_top_k > 16
                || dspark_top_k > dspark_n_routed_experts
            {
                return Err(format!(
                    "invalid DeepSeek-V4.1 MTP MoE experts={dspark_n_routed_experts} (max 512) top_k={dspark_top_k} (max 16)"
                ));
            }
        }

        Ok(Self {
            prefix,
            vocab_size: u("vocab_size", 129280),
            dim: u("hidden_size", u("dim", 5120)),
            moe_inter_dim: u("moe_intermediate_size", u("moe_inter_dim", 2304)),
            n_layers,
            n_heads,
            head_dim,
            rope_dim,
            q_lora_rank: u("q_lora_rank", 1280),
            o_lora_rank: u("o_lora_rank", 1024),
            o_groups,
            hc_mult,
            hc_sinkhorn_iters: u("hc_sinkhorn_iters", 20),
            hc_eps: f("hc_eps", 1e-6) as f32,
            norm_eps: f("rms_norm_eps", f("norm_eps", 1e-20)) as f32,
            swiglu_limit: f("swiglu_limit", 10.0) as f32,
            window_size,
            compress_ratios,
            kv_source_layers,
            index_source_layers,
            candidate_source_layer,
            candidate_topk_blocks: u("candidate_topk_blocks", 0),
            candidate_block_size: u("candidate_block_size", 8),
            index_n_heads: u("index_n_heads", 32),
            index_head_dim: u("index_head_dim", 128),
            index_topk: u("index_topk", 512),
            rope_theta: f("rope_theta", 10000.0),
            compress_rope_theta: f("compress_rope_theta", 160000.0),
            original_seq_len,
            rope_factor,
            beta_fast,
            beta_slow,
            n_routed_experts,
            top_k,
            n_shared_experts: u("n_shared_experts", 1),
            route_scale: f("routed_scaling_factor", f("route_scale", 1.5)) as f32,
            score_func,
            norm_topk_prob: t.get("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
            engram_layer_ids,
            engram_max_ngram_size: u("engram_max_ngram_size", 4),
            engram_n_heads: u("engram_n_heads", 8),
            engram_head_dim: u("engram_head_dim", 256),
            engram_vocab_size: t.get("engram_vocab_size").and_then(Value::as_u64).unwrap_or(16_000_000),
            engram_pad_id: u("engram_pad_token_id", u("engram_pad_id", 2)),
            engram_compressed_vocab_size: u("engram_compressed_vocab_size", 0),
            n_mtp_layers,
            dspark_block_size,
            dspark_noise_token_id: u("dspark_noise_token_id", 128799) as u32,
            dspark_target_layer_ids,
            dspark_markov_rank,
            dspark_n_routed_experts,
            dspark_top_k,
            max_position_embeddings: u("max_position_embeddings", 1_048_576),
        })
    }

    fn engram_in_dim(&self) -> usize {
        if self.engram_layer_ids.is_empty() {
            0
        } else {
            self.engram_max_ngram_size.saturating_sub(1) * self.engram_n_heads * self.engram_head_dim
        }
    }
}

// ============================================================================
// DeepSeek-V3 / V3.2 / V4 Configuration (Absorbed-Latent MLA + Grouped MoE)
// ============================================================================

#[derive(Clone, Debug)]
pub struct DeepSeekV3Config {
    pub prefix: String,
    pub head_name: String,
    pub vocab_size: usize,
    pub dim: usize,
    pub dense_inter: usize,
    pub moe_inter: usize,
    pub n_layers: usize,
    pub first_k_dense_replace: usize,
    pub n_heads: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_dim: usize,
    pub kv_rank: usize,
    pub q_lora_rank: usize,
    pub n_routed_experts: usize,
    pub top_k: usize,
    pub n_shared_experts: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub route_scale: f32,
    pub score_func: u32,
    pub norm_topk_prob: bool,
    pub norm_eps: f32,
    pub rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attn_scale: f32,
    pub max_position_embeddings: usize,
}

impl DeepSeekV3Config {
    pub fn parse(c: &Checkpoint) -> Result<Self, String> {
        let t = c.text();
        let u = |k: &str, def: usize| -> usize {
            t.get(k).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(def)
        };
        let f = |k: &str, def: f64| -> f64 {
            t.get(k).and_then(Value::as_f64).unwrap_or(def)
        };
        let prefix = if c.has("language_model.model.embed_tokens.weight") {
            "language_model.model.".to_owned()
        } else {
            "model.".to_owned()
        };
        let head_name = if c.has("language_model.lm_head.weight") {
            "language_model.lm_head".to_owned()
        } else if c.has("lm_head.weight") {
            "lm_head".to_owned()
        } else {
            format!("{prefix}embed_tokens")
        };

        let qk_nope = u("qk_nope_head_dim", 128);
        let qk_rope = u("qk_rope_head_dim", 64);
        let rs = t.get("rope_scaling");
        let rope_factor = rs.and_then(|r| r.get("factor")).and_then(Value::as_f64).unwrap_or(1.0);
        let original_seq_len = rs
            .and_then(|r| r.get("original_max_position_embeddings"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let beta_fast = rs.and_then(|r| r.get("beta_fast")).and_then(Value::as_f64).unwrap_or(32.0);
        let beta_slow = rs.and_then(|r| r.get("beta_slow")).and_then(Value::as_f64).unwrap_or(1.0);
        let mscale = rs.and_then(|r| r.get("mscale")).and_then(Value::as_f64).unwrap_or(1.0);
        let mscale_all = rs.and_then(|r| r.get("mscale_all_dim")).and_then(Value::as_f64).unwrap_or(0.0);
        let mut attn_scale = ((qk_nope + qk_rope) as f64).powf(-0.5);
        if original_seq_len > 0 && rope_factor > 1.0 && mscale_all > 0.0 {
            let ms = yarn_get_mscale(rope_factor, mscale_all);
            attn_scale *= ms * ms;
        } else if original_seq_len > 0 && rope_factor > 1.0 && mscale != 1.0 {
            let ms = yarn_get_mscale(rope_factor, mscale);
            attn_scale *= ms * ms;
        }

        let score_func = t
            .get("scoring_func")
            .and_then(Value::as_str)
            .map(score_func_code)
            .unwrap_or(1); // V3 defaults to sigmoid

        let kv_rank = u("kv_lora_rank", 512);
        let n_routed_experts = u("n_routed_experts", 256);
        let top_k = u("num_experts_per_tok", 8);
        let n_group = u("n_group", 8);
        let topk_group = u("topk_group", 4);
        if kv_rank == 0 || kv_rank > 512 {
            return Err(format!("invalid DeepSeek-V3 kv_lora_rank={kv_rank} (supported 1..=512)"));
        }
        if qk_rope % 2 != 0 {
            return Err(format!("invalid DeepSeek-V3 qk_rope_head_dim={qk_rope} (must be even)"));
        }
        if n_routed_experts > 512 {
            return Err(format!("invalid DeepSeek-V3 n_routed_experts={n_routed_experts} (max 512)"));
        }
        if n_routed_experts > 0 {
            if top_k == 0 || top_k > 16 || top_k > n_routed_experts {
                return Err(format!(
                    "invalid DeepSeek-V3 top_k={top_k} (max 16, n_routed_experts={n_routed_experts})"
                ));
            }
            if n_group == 0 || n_group > 64 || n_routed_experts % n_group != 0 {
                return Err(format!(
                    "invalid DeepSeek-V3 n_group={n_group} (supported 1..=64, must divide {n_routed_experts})"
                ));
            }
        }

        Ok(Self {
            prefix,
            head_name,
            vocab_size: u("vocab_size", 129280),
            dim: u("hidden_size", 7168),
            dense_inter: u("intermediate_size", 18432),
            moe_inter: u("moe_intermediate_size", 2048),
            n_layers: u("num_hidden_layers", 61),
            first_k_dense_replace: u("first_k_dense_replace", 3),
            n_heads: u("num_attention_heads", 128),
            qk_nope,
            qk_rope,
            v_dim: u("v_head_dim", 128),
            kv_rank,
            q_lora_rank: u("q_lora_rank", 0),
            n_routed_experts,
            top_k,
            n_shared_experts: u("n_shared_experts", 1),
            n_group,
            topk_group,
            route_scale: f("routed_scaling_factor", 2.5) as f32,
            score_func,
            norm_topk_prob: t.get("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
            norm_eps: f("rms_norm_eps", 1e-6) as f32,
            rope_theta: f("rope_theta", 10000.0),
            original_seq_len,
            rope_factor,
            beta_fast,
            beta_slow,
            attn_scale: attn_scale as f32,
            max_position_embeddings: u("max_position_embeddings", 163840),
        })
    }
}

// ============================================================================
// Expert Residency Helper (Unified SLRU Slab + Tiny Synthetic Fallback)
// ============================================================================

struct LayerExpertBinding {
    names: [String; 3],
    expert_kind: u32, // 0=u3, 1=mxfp4, 2=u4, 3=u8, 4=bf16, 5=jang (JANGT/JANGH)
    expected_bytes: [u32; 3],
    n_experts: usize,
    use_slabs: bool,
    table_buf: GpuBuf,
    table_host: Vec<[u64; 3]>,
    last_gens: [u64; 3],
    /// Non-empty for tiny/unslabbed test checkpoints AND shared resident JANGT DSpark MTP!
    resident_buf: Option<std::rc::Rc<GpuBuf>>,
    jang_layouts: Option<[JangPlaneLayout; 3]>,
    jang_params: [DsJangProjParam; 3],
    jang_su_bufs: [Option<GpuBuf>; 3],
}

fn build_jang_param(layout: &JangPlaneLayout, xrot_by_slot: u32) -> Result<DsJangProjParam, String> {
    match layout {
        JangPlaneLayout::Jangt(jt) => {
            let (mult, pat, mu, isd) = crate::checkpoint::jangt_rate_constants(jt.kbits_x4)?;
            let p_sum = pat[0] + pat[1] + pat[2] + pat[3];
            let d1 = pat[1];
            let d2 = pat[1] + pat[2];
            let d3 = pat[1] + pat[2] + pat[3];
            Ok(DsJangProjParam {
                kind: 1,
                kbits_x4: jt.kbits_x4,
                w_words: jt.w_words as u32,
                n_out_eff: jt.n_out_eff as u32,
                has_cs: u32::from(jt.cs.is_some()),
                has_rot: 1,
                off_scale: jt.off_scale,
                off_wout: jt.off_wout,
                off_ocol: jt.off_ocol,
                off_cs: jt.off_cs,
                mult,
                p_sum,
                d1,
                d2,
                d3,
                xrot_by_slot,
                mu0: mu[0],
                mu1: mu[1],
                isd0: isd[0],
                isd1: isd[1],
            })
        }
        JangPlaneLayout::Jangh(jh) => Ok(DsJangProjParam {
            kind: 2,
            kbits_x4: jh.bits,
            w_words: jh.w_words as u32,
            n_out_eff: 0,
            has_cs: 0,
            has_rot: u32::from(jh.has_h32),
            off_scale: jh.off_scales,
            off_wout: 0,
            off_ocol: 0,
            off_cs: 0,
            mult: 0,
            p_sum: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            xrot_by_slot: 0,
            mu0: 0.0,
            mu1: 0.0,
            isd0: 1.0,
            isd1: 1.0,
        }),
    }
}

fn detect_expert_kind(c: &Checkpoint, w1_base: &str) -> Result<(u32, [u32; 3]), String> {
    let w3_base = w1_base.replacen(".w1", ".w3", 1).replacen(".gate_proj", ".up_proj", 1);
    let w2_base = w1_base.replacen(".w1", ".w2", 1).replacen(".gate_proj", ".down_proj", 1);
    if let (Some(b1), Some(b3), Some(b2)) = (
        c.mxfp4_plane_bytes(w1_base)?,
        c.mxfp4_plane_bytes(&w3_base)?,
        c.mxfp4_plane_bytes(&w2_base)?,
    ) {
        return Ok((1, [b1, b3, b2]));
    }
    let b1 = c.expert_plane_bytes(w1_base)?;
    let b3 = c.expert_plane_bytes(&w3_base)?;
    let b2 = c.expert_plane_bytes(&w2_base)?;
    let kind = match c.expert_affine_spec(w1_base)? {
        Some((3, 64, Dtype::BF16)) => 0,
        Some((4, 64, Dtype::BF16)) => 2,
        Some((8, 64, Dtype::BF16)) => 3,
        None => 4, // dense BF16
        Some((bits, group, dtype)) => {
            return Err(format!(
                "{w1_base}: unsupported DeepSeek expert affine format ({bits}-bit g{group} {dtype:?})"
            ));
        }
    };
    Ok((kind, [b1, b3, b2]))
}

impl LayerExpertBinding {
    fn new(
        c: &Checkpoint,
        handle: *mut c_void,
        names: [String; 3],
        n_experts: usize,
    ) -> Result<Self, String> {
        Self::new_ex(c, handle, names, n_experts, 0, 0, false)
    }

    fn new_ex(
        c: &Checkpoint,
        handle: *mut c_void,
        names: [String; 3],
        n_experts: usize,
        hidden: usize,
        inter: usize,
        force_resident: bool,
    ) -> Result<Self, String> {
        if hidden > 0 && inter > 0 {
            if let Some(l0) = c.jang_plane_layout(&names[0], hidden)? {
                let l1 = c
                    .jang_plane_layout(&names[1], hidden)?
                    .ok_or_else(|| format!("{}: missing JANG up_proj layout", names[1]))?;
                let l2 = c
                    .jang_plane_layout(&names[2], inter)?
                    .ok_or_else(|| format!("{}: missing JANG down_proj layout", names[2]))?;
                let expected_bytes = [l0.slab_bytes(), l1.slab_bytes(), l2.slab_bytes()];
                let (gu_shared, su0_buf, su1_buf) = match (&l0, &l1) {
                    (JangPlaneLayout::Jangt(g), JangPlaneLayout::Jangt(u)) => {
                        let shared_ok = g.su == u.su
                            && g.cs.is_none()
                            && u.cs.is_none()
                            && g.shared_ocol.is_some()
                            && g.shared_ocol == u.shared_ocol;
                        if shared_ok {
                            let mut s_eff = g.su.clone();
                            if let Some(ref ocs) = g.shared_ocol {
                                for &col in ocs {
                                    if col >= 0 && (col as usize) < s_eff.len() {
                                        s_eff[col as usize] = 0.0;
                                    }
                                }
                            }
                            let b = GpuBuf::upload_f32(handle, &s_eff)?;
                            (true, Some(b), None)
                        } else {
                            (
                                false,
                                Some(GpuBuf::upload_f32(handle, &g.su)?),
                                Some(GpuBuf::upload_f32(handle, &u.su)?),
                            )
                        }
                    }
                    _ => (true, None, None),
                };
                let su2_buf = match &l2 {
                    JangPlaneLayout::Jangt(d) => Some(GpuBuf::upload_f32(handle, &d.su)?),
                    JangPlaneLayout::Jangh(_) => None,
                };
                let xrot_slot = u32::from(!gu_shared);
                let jang_params = [
                    build_jang_param(&l0, xrot_slot)?,
                    build_jang_param(&l1, xrot_slot)?,
                    build_jang_param(&l2, 0)?,
                ];
                let layouts = [l0, l1, l2];
                let slabs_ok = !force_resident
                    && c.slab_expert_cache().is_some()
                    && expected_bytes.iter().all(|&b| b >= 16384 && b % 256 == 0)
                    && n_experts <= MAX_RESIDENT_EXPERTS;

                let mut table_host = vec![[0u64; 3]; n_experts.max(1)];
                let mut resident_buf: Option<std::rc::Rc<GpuBuf>> = None;
                if !slabs_ok {
                    if force_resident {
                        // Share read-only resident JANGT DSpark MTP buffers ONCE on `Checkpoint`
                        // across all `Decoder`s and `prefix_cache` entries (saves 1.92 GiB/slot
                        // and eliminates ~10s re-pack stall on every new `serve` request!).
                        struct SharedResidentJang {
                            buf: std::rc::Rc<GpuBuf>,
                            table_host: Vec<[u64; 3]>,
                        }
                        let shared = c.get_or_init_resident_mtp(&names[0], || {
                            let align = |n: usize| (n + 255) & !255;
                            let p_stride: [usize; 3] = [
                                align(layouts[0].used_bytes() as usize),
                                align(layouts[1].used_bytes() as usize),
                                align(layouts[2].used_bytes() as usize),
                            ];
                            let per_exp = p_stride[0] + p_stride[1] + p_stride[2];
                            let mut blob = vec![0u8; n_experts * per_exp];
                            for e in 0..n_experts {
                                let mut cur = e * per_exp;
                                for j in 0..3 {
                                    c.pack_jang_expert_bytes(&layouts[j], e, &mut blob[cur..cur + p_stride[j]])?;
                                    cur += p_stride[j];
                                }
                            }
                            let buf = std::rc::Rc::new(GpuBuf::upload_bytes(handle, &blob)?);
                            let base_addr = buf.gpu_addr();
                            let mut th = vec![[0u64; 3]; n_experts.max(1)];
                            for e in 0..n_experts {
                                let off0 = (e * per_exp) as u64;
                                let off1 = off0 + p_stride[0] as u64;
                                let off2 = off1 + p_stride[1] as u64;
                                th[e] = [base_addr + off0, base_addr + off1, base_addr + off2];
                            }
                            Ok(SharedResidentJang { buf, table_host: th })
                        })?;
                        table_host = shared.table_host.clone();
                        resident_buf = Some(std::rc::Rc::clone(&shared.buf));
                    } else {
                        let align = |n: usize| (n + 255) & !255;
                        let p_stride: [usize; 3] = [
                            align(layouts[0].used_bytes() as usize),
                            align(layouts[1].used_bytes() as usize),
                            align(layouts[2].used_bytes() as usize),
                        ];
                        let per_exp = p_stride[0] + p_stride[1] + p_stride[2];
                        let mut blob = vec![0u8; n_experts * per_exp];
                        for e in 0..n_experts {
                            let mut cur = e * per_exp;
                            for j in 0..3 {
                                c.pack_jang_expert_bytes(&layouts[j], e, &mut blob[cur..cur + p_stride[j]])?;
                                cur += p_stride[j];
                            }
                        }
                        let buf = std::rc::Rc::new(GpuBuf::upload_bytes(handle, &blob)?);
                        let base_addr = buf.gpu_addr();
                        for e in 0..n_experts {
                            let off0 = (e * per_exp) as u64;
                            let off1 = off0 + p_stride[0] as u64;
                            let off2 = off1 + p_stride[1] as u64;
                            table_host[e] = [base_addr + off0, base_addr + off1, base_addr + off2];
                        }
                        resident_buf = Some(buf);
                    }
                }
                let table_buf = GpuBuf::upload_u64_triples(handle, &table_host)?;
                return Ok(Self {
                    names,
                    expert_kind: 5,
                    expected_bytes,
                    n_experts,
                    use_slabs: slabs_ok,
                    table_buf,
                    table_host,
                    last_gens: [u64::MAX; 3],
                    resident_buf,
                    jang_layouts: Some(layouts),
                    jang_params,
                    jang_su_bufs: [su0_buf, su1_buf, su2_buf],
                });
            }
        }

        let (expert_kind, expected_bytes) = detect_expert_kind(c, &names[0])?;
        let slabs_ok = !force_resident
            && c.slab_expert_cache().is_some()
            && expected_bytes.iter().all(|&b| b >= 16384 && b % 256 == 0)
            && n_experts <= MAX_RESIDENT_EXPERTS;

        let mut table_host = vec![[0u64; 3]; n_experts.max(1)];
        let mut resident_buf = None;
        if !slabs_ok {
            let align = |n: usize| (n + 255) & !255;
            let p_stride: [usize; 3] = [
                align(expected_bytes[0] as usize),
                align(expected_bytes[1] as usize),
                align(expected_bytes[2] as usize),
            ];
            let per_exp = p_stride[0] + p_stride[1] + p_stride[2];
            let mut blob = vec![0u8; n_experts * per_exp];
            for e in 0..n_experts {
                let mut cur = e * per_exp;
                for (j, name) in names.iter().enumerate() {
                    let m = c.projection_matrix(name, Some(e))?;
                    let mut pos = cur;
                    blob[pos..pos + m.data.len()].copy_from_slice(m.data);
                    pos += m.data.len();
                    if let Some(af) = m.affine {
                        blob[pos..pos + af.scales.len()].copy_from_slice(af.scales);
                        pos += af.scales.len();
                        blob[pos..pos + af.biases.len()].copy_from_slice(af.biases);
                    } else if let Some(nq) = m.native_quant {
                        blob[pos..pos + nq.scales.len()].copy_from_slice(nq.scales);
                    }
                    cur += p_stride[j];
                }
            }
            let buf = std::rc::Rc::new(GpuBuf::upload_bytes(handle, &blob)?);
            let base_addr = buf.gpu_addr();
            for e in 0..n_experts {
                let off0 = (e * per_exp) as u64;
                let off1 = off0 + p_stride[0] as u64;
                let off2 = off1 + p_stride[1] as u64;
                table_host[e] = [base_addr + off0, base_addr + off1, base_addr + off2];
            }
            resident_buf = Some(buf);
        }

        let table_buf = GpuBuf::upload_u64_triples(handle, &table_host)?;
        Ok(Self {
            names,
            expert_kind,
            expected_bytes,
            n_experts,
            use_slabs: slabs_ok,
            table_buf,
            table_host,
            last_gens: [u64::MAX; 3],
            resident_buf,
            jang_layouts: None,
            jang_params: [DsJangProjParam::default(); 3],
            jang_su_bufs: [None, None, None],
        })
    }

    fn jang_su_ptrs(&self) -> [*mut c_void; 3] {
        [
            self.jang_su_bufs[0].as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
            self.jang_su_bufs[1].as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
            self.jang_su_bufs[2].as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
        ]
    }

    /// Sync GPU `table_buf` from `ExpertCache::ready_addrs` ONLY when key generation changed!
    fn sync_from_cache(&mut self, c: &Checkpoint) -> Result<bool, String> {
        if !self.use_slabs {
            return Ok(true);
        }
        let Some(cache) = c.slab_expert_cache() else {
            return Ok(false);
        };
        let gens = [
            cache.key_generation(&self.names[0]),
            cache.key_generation(&self.names[1]),
            cache.key_generation(&self.names[2]),
        ];
        if gens == self.last_gens {
            let all = self.table_host.iter().all(|a| a[0] != 0 && a[1] != 0 && a[2] != 0);
            return Ok(all);
        }
        let mut all_ready = true;
        let t0 = cache.ready_addrs(&self.names[0]);
        let t1 = cache.ready_addrs(&self.names[1]);
        let t2 = cache.ready_addrs(&self.names[2]);
        for e in 0..self.n_experts {
            let (a0, l0) = t0.map_or((0, 0), |t| t[e]);
            let (a1, l1) = t1.map_or((0, 0), |t| t[e]);
            let (a2, l2) = t2.map_or((0, 0), |t| t[e]);
            if a0 != 0
                && a1 != 0
                && a2 != 0
                && l0 == self.expected_bytes[0]
                && l1 == self.expected_bytes[1]
                && l2 == self.expected_bytes[2]
            {
                self.table_host[e] = [a0, a1, a2];
            } else {
                self.table_host[e] = [0, 0, 0];
                all_ready = false;
            }
        }
        self.table_buf.write_u64_triples(&self.table_host)?;
        self.last_gens = gens;
        Ok(all_ready)
    }

    fn ensure_loaded(
        &mut self,
        c: &Checkpoint,
        unique_ids: &[u32],
        hot_ids: &[u32],
        touch_hits: bool,
    ) -> Result<(), String> {
        self.ensure_loaded_with_cb(c, unique_ids, hot_ids, touch_hits, || {})
    }

    fn ensure_loaded_with_cb<F: FnMut()>(
        &mut self,
        c: &Checkpoint,
        unique_ids: &[u32],
        hot_ids: &[u32],
        touch_hits: bool,
        on_early_progress: F,
    ) -> Result<(), String> {
        if !self.use_slabs || unique_ids.is_empty() {
            return Ok(());
        }
        if self.expert_kind == 5 {
            let layouts = self
                .jang_layouts
                .as_ref()
                .ok_or_else(|| format!("missing JANG layouts for {}", self.names[0]))?;
            c.ensure_jang_experts_resident_3_with_cb(
                &self.names,
                layouts,
                self.n_experts,
                unique_ids,
                hot_ids,
                touch_hits,
                on_early_progress,
            )?;
        } else if self.expert_kind == 1 {
            let ok = c.ensure_mxfp4_experts_resident_3(&self.names, unique_ids, self.expected_bytes)?;
            if !ok {
                return Err(format!("MTP MXFP4 experts {:?} could not fit in slab cache", self.names[0]));
            }
        } else {
            let _ = c.ensure_experts_resident_vec_ex(
                &self.names,
                self.n_experts,
                unique_ids,
                hot_ids,
                self.expected_bytes,
                touch_hits,
                on_early_progress,
            )?;
        }
        self.last_gens = [u64::MAX; 3];
        let _ = self.sync_from_cache(c)?;
        Ok(())
    }

    fn touch(&self, c: &Checkpoint, ids: &[u32]) {
        if self.use_slabs && !ids.is_empty() {
            let _ = c.touch_experts_3(&self.names, ids);
        }
    }
}

/// Load a packed GPU `NativeProjection` from the checkpoint's shared cache, falling back to
/// an owned transient Metal buffer when `shared_cache_bytes` is unset (e.g. direct `Checkpoint::open`).
fn load_proj(
    c: &Checkpoint,
    base: &str,
    owned: &mut Vec<Packed>,
) -> Result<NativeProjection, String> {
    if let Ok(p) = c.native_projection(base) {
        if p.is_packed() {
            return Ok(p);
        }
    }
    let (pk, np) = c.pack_transient_projection(base)?;
    owned.push(pk);
    Ok(np)
}

fn load_raw_proj(
    c: &Checkpoint,
    full_name: &str,
    owned: &mut Vec<Packed>,
) -> Result<NativeProjection, String> {
    if let Ok(p) = c.raw_native_projection(full_name) {
        if p.is_packed() {
            return Ok(p);
        }
    }
    let (dtype, shape, raw) = c.raw_tensor(full_name)?;
    if shape.len() != 2 {
        return Err(format!("{full_name}: expected 2D raw tensor, got {shape:?}"));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let pk = c
        .gpu()?
        .pack(cols, raw, None, usize::MAX)
        .ok_or_else(|| format!("{full_name}: failed to upload raw projection to GPU"))?;
    let m = crate::checkpoint::Matrix {
        rows,
        width: cols,
        dtype,
        data: raw,
        affine: None,
        native_quant: None,
        fractional_q4: None,
        packed: Some(&pk),
        quant: None,
    };
    let np = NativeProjection::matrix(&m)?;
    owned.push(pk);
    Ok(np)
}

/// Load `wo_a` and build per-group projections (`[o_groups, o_lora_rank, group_in]`):
/// - If `--quant` is active, quantize each group directly from mmap WITHOUT loading the
///   2.50 GiB dense BF16 `wo_a` into `shared_cache` (saves 2.50 GiB RAM + 4s boot + unlocks NAX!).
/// - Otherwise load dense BF16 `wo_a` and zero-copy slice its `o_groups`!
fn load_wo_a_and_groups(
    c: &Checkpoint,
    base: &str,
    o_groups: usize,
    o_lora_rank: usize,
    group_in: usize,
    owned: &mut Vec<Packed>,
) -> Result<(NativeProjection, [NativeProjection; 16], u32), String> {
    let mut groups = [NativeProjection::zeroed(); 16];
    if o_groups <= 16 {
        // 1. Native on-disk MXFP8 / MXFP4 / NVFP4 `wo_a` (`[o_groups * o_lora_rank, group_in]`):
        //    slice directly into `o_groups` per-group QuantMatrices (zero re-quantization, full NAX!).
        if let Ok(m) = c.inspect_matrix(base) {
            if let Some(nq) = m.native_quant {
                if m.rows == o_groups * o_lora_rank
                    && m.width == group_in
                    && m.data.len().is_multiple_of(o_groups)
                    && nq.scales.len().is_multiple_of(o_groups)
                {
                    let gpu = c.gpu()?;
                    let w_per = m.data.len() / o_groups;
                    let s_per = nq.scales.len() / o_groups;
                    let mut g_owned = Vec::with_capacity(o_groups);
                    let mut ok = true;
                    for g in 0..o_groups {
                        let w_sl = &m.data[g * w_per..(g + 1) * w_per];
                        let s_sl = &nq.scales[g * s_per..(g + 1) * s_per];
                        let qm = QuantMatrix::from_raw_planes(
                            nq.format,
                            o_lora_rank,
                            group_in,
                            w_sl,
                            s_sl,
                            nq.tensor_scale,
                        )?;
                        if let Some(pk) = gpu.upload_quant_packed(qm.as_bytes(), nq.format, qm.tensor_scale()) {
                            groups[g] = NativeProjection::from_quant_packed(&pk, o_lora_rank, group_in)?;
                            g_owned.push(pk);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        owned.extend(g_owned);
                        return Ok((NativeProjection::zeroed(), groups, o_groups as u32));
                    }
                }
            }
        }
        // 2. Runtime `--quant` on dense BF16/F16/F32 `wo_a`.
        if let Some(fmt) = c.target_quant() {
            if group_in.is_multiple_of(fmt.cols_alignment()) && o_lora_rank >= 64 {
                let (dtype, shape, raw) = c.raw_tensor(&format!("{base}.weight"))?;
                if shape == [o_groups * o_lora_rank, group_in] {
                    let elem_bytes = match dtype {
                        Dtype::BF16 | Dtype::F16 => 2,
                        Dtype::F32 => 4,
                        _ => 0,
                    };
                    if elem_bytes > 0 {
                        let gpu = c.gpu()?;
                        let g_bytes = o_lora_rank * group_in * elem_bytes;
                        let mut g_owned = Vec::with_capacity(o_groups);
                        let mut ok = true;
                        for g in 0..o_groups {
                            let slice = &raw[g * g_bytes..(g + 1) * g_bytes];
                            let qm = match dtype {
                                Dtype::BF16 => QuantMatrix::from_bf16_bytes(fmt, o_lora_rank, group_in, slice)?,
                                _ => {
                                    let vals = decode_floats(dtype, slice)?;
                                    QuantMatrix::from_f32(fmt, o_lora_rank, group_in, &vals)?
                                }
                            };
                            if let Some(pk) = gpu.upload_quant_packed(qm.as_bytes(), fmt, qm.tensor_scale()) {
                                groups[g] = NativeProjection::from_quant_packed(&pk, o_lora_rank, group_in)?;
                                g_owned.push(pk);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            owned.extend(g_owned);
                            return Ok((NativeProjection::zeroed(), groups, o_groups as u32));
                        }
                    }
                }
            }
        }
    }
    let wo_a_proj = load_proj(c, base, owned)?;
    if o_groups <= 16 {
        let mut sliced_ok = true;
        for g in 0..o_groups {
            if let Some(sl) = wo_a_proj.slice_dense_rows(g * o_lora_rank, o_lora_rank) {
                groups[g] = sl;
            } else {
                sliced_ok = false;
                break;
            }
        }
        if sliced_ok {
            return Ok((wo_a_proj, groups, o_groups as u32));
        }
    }
    Ok((wo_a_proj, [NativeProjection::zeroed(); 16], 0))
}

// ============================================================================
// DeepSeek-V4.1 GPU Execution Engine (40 Backbone + 3 DSpark/MTP Layers)
// ============================================================================

struct V41LayerState {
    _aux_buf: GpuBuf,
    win_kv_buf: GpuBuf,
    win_scales_buf: Option<GpuBuf>,
    _win_backup_buf: GpuBuf,
    _win_backup_scales_buf: Option<GpuBuf>,
    comp_kv_buf: Option<GpuBuf>,
    comp_scales_buf: Option<GpuBuf>,
    comp_state_buf: Option<GpuBuf>,
    _comp_snap_buf: Option<GpuBuf>,
    idx_k_buf: Option<GpuBuf>,
    _idx_k_scales_buf: Option<GpuBuf>,
    _engram_qk_buf: Option<GpuBuf>,
    experts: LayerExpertBinding,
    _owned_projs: Vec<Packed>,
}

struct V41MtpState {
    active: bool,
    committed_pos: usize,
    _main_norm_buf: GpuBuf,
    _out_norm_buf: GpuBuf,
    _markov_embed_buf: GpuBuf,
    _markov_head_buf: GpuBuf,
    _confidence_w_buf: Option<GpuBuf>,
    _owned_projs: Vec<Packed>,
    layers: Vec<V41LayerState>,
    desc: DsV41MtpDesc,
    layer_descs: Vec<DsV41LayerDesc>,
}

/// Deferred post-verify rollback + GPU-direct MTP seed fused into the start of the
/// very next `propose_mtp` MTL4 CB (saves 2 GPU waits + 2 CPU copies per verify step!).
#[derive(Clone, Copy)]
struct PendingMtpSync {
    rb_start_pos: u32,
    rb_keep: u32,
    rb_count: u32,
    seed_base_pos: u32,
    seed_count: u32,
}

struct GpuDeepSeekV41 {
    cfg: DeepSeekV41Config,
    max_seq: usize,
    embed_id: usize,
    embed_name: String,
    _base_inv_freq: GpuBuf,
    _comp_inv_freq: GpuBuf,
    _final_norm_buf: GpuBuf,
    _owned_projs: Vec<Packed>,
    layers: Vec<V41LayerState>,
    layer_descs: Vec<DsV41LayerDesc>,
    model_desc: DsV41ModelDesc,
    engram: Option<EngramRuntime>,
    mtp: Option<V41MtpState>,
    pending_mtp_sync: Cell<Option<PendingMtpSync>>,
    /// Reusable host buffers to keep decode allocation-free
    streams_host: Vec<f32>,
    status_host: Vec<u32>,
    moe_ids_host: Vec<u32>,
    /// EMA of layers with expert misses per forward pass (steers adaptive CB windowing!)
    ema_miss_layers: f32,
}

const V41_MAX_VERIFY: usize = 8;
/// RAII guard pinning the active layer's expert key prefix in `ExpertCache` so
/// neither probationary SLRU eviction nor slab reclamation can ever evict the
/// current layer's hit or newly-loaded experts during bulk load or GPU-I/O overlap.
struct ExpertPinGuard<'a>(&'a Checkpoint);

impl<'a> ExpertPinGuard<'a> {
    fn new(c: &'a Checkpoint, prefix: &str) -> Self {
        c.set_expert_pin(Some(prefix));
        Self(c)
    }
}

impl Drop for ExpertPinGuard<'_> {
    fn drop(&mut self) {
        self.0.set_expert_pin(None);
    }
}

fn layer_pin_prefix(name0: &str) -> String {
    match name0.rsplit_once('.') {
        Some((prefix, _)) => format!("{prefix}."),
        None => name0.to_owned(),
    }
}

/// Adaptive prefill chunk size:
/// - Whenever one full layer of routed experts fits comfortably inside `exp_budget`
///   with >= 25% eviction headroom (`full_layer_bytes * 4 <= exp_budget * 3`, e.g.
///   `>= 8g` on the real 355 GiB model where 1 layer = 5.54 GiB), amortize SSD reads
///   across 2048 tokens/chunk (protected against self-eviction by `ExpertPinGuard`).
/// - On tight streaming budgets (`exp_budget < 1.33 * full_layer_bytes`), bound the
///   chunk so worst-case `count * top_k` experts always fit inside 70% of `exp_budget`.
fn v41_prefill_chunk(
    exp_budget: usize,
    full_layer_bytes: usize,
    per_exp_bytes: usize,
    top_k: usize,
) -> usize {
    if exp_budget == 0 || full_layer_bytes == 0 || per_exp_bytes == 0 {
        return V41_PREFILL_CHUNK;
    }
    if exp_budget < (1 << 30) {
        if full_layer_bytes.saturating_mul(4) <= exp_budget.saturating_mul(3) {
            return V41_PREFILL_CHUNK;
        }
        let max_exps = (exp_budget / 2) / per_exp_bytes.max(1);
        return (max_exps / top_k.max(1)).clamp(1, V41_PREFILL_CHUNK);
    }
    if full_layer_bytes.saturating_mul(4) <= exp_budget.saturating_mul(3) {
        2048
    } else {
        let max_exps = (exp_budget.saturating_mul(7) / 10) / per_exp_bytes.max(1);
        (max_exps / top_k.max(1)).clamp(1, 512)
    }
}

const V41_PREFILL_CHUNK: usize = 128;

impl GpuDeepSeekV41 {
    fn new(c: &Checkpoint, cfg: DeepSeekV41Config, max_seq: usize) -> Result<Self, String> {
        let gpu = c.gpu()?;
        let handle = gpu.handle_ptr();
        let kv_mode = c.kv_cache();
        let kv_eb = kv_elem_bytes(kv_mode);
        let pfx = &cfg.prefix;

        let embed_name = format!("{pfx}embed");
        let embed_id = c
            .matrix_entry_id(&embed_name)
            .ok_or_else(|| format!("missing {embed_name}.weight"))?;
        let head_name = format!("{pfx}head");
        let mut model_owned = Vec::new();
        let lm_head = load_proj(c, &head_name, &mut model_owned)?;

        let base_inv = compute_v41_inv_freq(cfg.rope_dim, 0, cfg.rope_theta, 1.0, cfg.beta_fast, cfg.beta_slow);
        let comp_inv = compute_v41_inv_freq(
            cfg.rope_dim,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let base_inv_freq = GpuBuf::upload_f32(handle, &base_inv)?;
        let comp_inv_freq = GpuBuf::upload_f32(handle, &comp_inv)?;
        let final_norm_vals = c.values(&format!("{pfx}norm.weight"))?;
        let final_norm_buf = GpuBuf::upload_f32(handle, &final_norm_vals)?;

        let engram = EngramRuntime::new(c, &cfg)?;
        let group_in = (cfg.n_heads / cfg.o_groups) * cfg.head_dim;

        // Track active kv_source buffers so downstream layers share the exact same GPU buffer!
        let mut active_comp_kv: *mut c_void = ptr::null_mut();
        let mut active_comp_sc: *mut c_void = ptr::null_mut();
        let mut active_idx_k: *mut c_void = ptr::null_mut();
        let mut active_idx_sc: *mut c_void = ptr::null_mut();

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut layer_descs = Vec::with_capacity(cfg.n_layers);

        for li in 0..cfg.n_layers {
            let lp = format!("{pfx}layers.{li}");
            let ratio = cfg.compress_ratios.get(li).copied().unwrap_or(0);
            let is_kv_src = ratio > 0 && cfg.kv_source_layers.contains(&li);
            let is_idx_src = ratio > 0 && cfg.index_source_layers.contains(&li);
            let is_cand_src = cfg.candidate_source_layer >= 0 && li == cfg.candidate_source_layer as usize;
            let uses_cand = cfg.candidate_source_layer >= 0 && li > cfg.candidate_source_layer as usize;
            let engram_pos = cfg.engram_layer_ids.iter().position(|&id| id == li);
            let target_pos = cfg.dspark_target_layer_ids.iter().position(|&id| id == li);

            // Pack all per-layer small F32 vectors into one contiguous `aux_buf`
            let mut aux = Vec::<f32>::new();
            let mut push_aux = |vals: &[f32]| -> u32 {
                let off = aux.len() as u32;
                aux.extend_from_slice(vals);
                off
            };
            let hc_attn_base_off = push_aux(&c.values(&format!("{lp}.hc_attn_base"))?);
            let hc_attn_scale_off = push_aux(&c.values(&format!("{lp}.hc_attn_scale"))?);
            let attn_norm_off = push_aux(&c.values(&format!("{lp}.attn_norm.weight"))?);
            let q_norm_off = push_aux(&c.values(&format!("{lp}.attn.q_norm.weight"))?);
            let kv_norm_off = push_aux(&c.values(&format!("{lp}.attn.kv_norm.weight"))?);
            let attn_sink_off = push_aux(&c.values(&format!("{lp}.attn.attn_sink"))?);
            let comp_norm_off = if is_kv_src {
                push_aux(&c.values(&format!("{lp}.attn.compressor.norm.weight"))?)
            } else {
                0
            };
            let idx_knorm_off = if is_kv_src && is_idx_src {
                push_aux(&c.values(&format!("{lp}.attn.indexer.k_norm.weight"))?)
            } else {
                0
            };
            let hc_ffn_base_off = push_aux(&c.values(&format!("{lp}.hc_ffn_base"))?);
            let hc_ffn_scale_off = push_aux(&c.values(&format!("{lp}.hc_ffn_scale"))?);
            let ffn_norm_off = push_aux(&c.values(&format!("{lp}.ffn_norm.weight"))?);
            let (gate_bias_off, has_gate_bias) = if c.has(&format!("{lp}.ffn.gate.bias")) {
                (push_aux(&c.values(&format!("{lp}.ffn.gate.bias"))?), 1u32)
            } else {
                (0u32, 0u32)
            };
            let aux_buf = GpuBuf::upload_f32(handle, &aux)?;

            // Allocate window KV ring buffer + verify backup buffer
            let win_kv_buf = GpuBuf::alloc(handle, cfg.window_size * cfg.head_dim * kv_eb, true)?;
            let win_scales_buf = if kv_mode == KvCacheMode::Int8 {
                Some(GpuBuf::alloc(handle, cfg.window_size * 4, true)?)
            } else {
                None
            };
            let win_backup_buf = GpuBuf::alloc(handle, V41_MAX_VERIFY * cfg.head_dim * kv_eb, true)?;
            let win_backup_scales_buf = if kv_mode == KvCacheMode::Int8 {
                Some(GpuBuf::alloc(handle, V41_MAX_VERIFY * 4, true)?)
            } else {
                None
            };

            // Allocate compressed KV & indexer K caches ONLY on kv_source_layers (4 layers total!)
            let (comp_kv_buf, comp_scales_buf, comp_state_buf, comp_snap_buf, idx_k_buf, idx_k_scales_buf) =
                if is_kv_src {
                    let comp_slots = max_seq.div_ceil(ratio).max(64);
                    let ckv = GpuBuf::alloc(handle, comp_slots * cfg.head_dim * kv_eb, true)?;
                    let csc = if kv_mode == KvCacheMode::Int8 {
                        Some(GpuBuf::alloc(handle, comp_slots * 4, true)?)
                    } else {
                        None
                    };
                    let (cst, csn) = if ratio > 1 {
                        let floats_per = 2 * ratio * cfg.head_dim;
                        (
                            Some(GpuBuf::alloc(handle, floats_per * 4, true)?),
                            Some(GpuBuf::alloc(handle, V41_MAX_VERIFY * floats_per * 4, true)?),
                        )
                    } else {
                        (None, None)
                    };
                    let (ik, iks) = if is_idx_src {
                        let ik_eb = if kv_mode == KvCacheMode::Fp32 { 4 } else { 2 };
                        (Some(GpuBuf::alloc(handle, comp_slots * cfg.index_head_dim * ik_eb, true)?), None)
                    } else {
                        (None, None)
                    };
                    active_comp_kv = ckv.as_ptr();
                    active_comp_sc = csc.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr);
                    if let Some(ref b) = ik {
                        active_idx_k = b.as_ptr();
                        active_idx_sc = ptr::null_mut();
                    }
                    (Some(ckv), csc, cst, csn, ik, iks)
                } else {
                    (None, None, None, None, None, None)
                };

            let mut owned_projs = Vec::new();

            // Engram projections & pre-multiplied q_weight * k_weight!
            let (engram_qk_buf, engram_wkv) = if engram_pos.is_some() {
                let qw = c.values(&format!("{lp}.engram.q_weight"))?;
                let kw = c.values(&format!("{lp}.engram.k_weight"))?;
                let qk: Vec<f32> = qw.iter().zip(&kw).map(|(&a, &b)| a * b).collect();
                (
                    Some(GpuBuf::upload_f32(handle, &qk)?),
                    load_proj(c, &format!("{lp}.engram.wkv"), &mut owned_projs)?,
                )
            } else {
                (None, NativeProjection::zeroed())
            };

            // Dense / MXFP8 projections
            let hc_attn_fn = load_raw_proj(c, &format!("{lp}.hc_attn_fn"), &mut owned_projs)?;
            let wq_a = load_proj(c, &format!("{lp}.attn.wq_a"), &mut owned_projs)?;
            let wq_b = load_proj(c, &format!("{lp}.attn.wq_b"), &mut owned_projs)?;
            let wkv = load_proj(c, &format!("{lp}.attn.wkv"), &mut owned_projs)?;
            let (wo_a, wo_a_groups, wo_a_num_groups) = load_wo_a_and_groups(
                c,
                &format!("{lp}.attn.wo_a"),
                cfg.o_groups,
                cfg.o_lora_rank,
                group_in,
                &mut owned_projs,
            )?;
            let wo_b = load_proj(c, &format!("{lp}.attn.wo_b"), &mut owned_projs)?;

            let comp_wkv = if is_kv_src {
                load_proj(c, &format!("{lp}.attn.compressor.wkv"), &mut owned_projs)?
            } else {
                NativeProjection::zeroed()
            };
            let comp_wgate = if is_kv_src && ratio > 1 {
                load_proj(c, &format!("{lp}.attn.compressor.wgate"), &mut owned_projs)?
            } else {
                NativeProjection::zeroed()
            };
            let idx_wq_b = if is_idx_src {
                load_proj(c, &format!("{lp}.attn.indexer.wq_b"), &mut owned_projs)?
            } else {
                NativeProjection::zeroed()
            };
            let idx_wk = if is_kv_src && is_idx_src {
                load_proj(c, &format!("{lp}.attn.indexer.wk"), &mut owned_projs)?
            } else {
                NativeProjection::zeroed()
            };
            let idx_wproj = if is_idx_src {
                load_proj(c, &format!("{lp}.attn.indexer.weights_proj"), &mut owned_projs)?
            } else {
                NativeProjection::zeroed()
            };

            let hc_ffn_fn = load_raw_proj(c, &format!("{lp}.hc_ffn_fn"), &mut owned_projs)?;
            let gate = load_proj(c, &format!("{lp}.ffn.gate"), &mut owned_projs)?;
            let has_shared = cfg.n_shared_experts > 0
                && c.has_matrix(&format!("{lp}.ffn.shared_experts.w1"));
            let (sh_w1, sh_w3, sh_w2) = if has_shared {
                (
                    load_proj(c, &format!("{lp}.ffn.shared_experts.w1"), &mut owned_projs)?,
                    load_proj(c, &format!("{lp}.ffn.shared_experts.w3"), &mut owned_projs)?,
                    load_proj(c, &format!("{lp}.ffn.shared_experts.w2"), &mut owned_projs)?,
                )
            } else {
                (NativeProjection::zeroed(), NativeProjection::zeroed(), NativeProjection::zeroed())
            };

            let expert_names = if c.has(&format!("{lp}.ffn.experts.gate_proj.jt_packed"))
                || c.has(&format!("{lp}.ffn.experts.gate_proj.tq2_packed"))
            {
                [
                    format!("{lp}.ffn.experts.gate_proj"),
                    format!("{lp}.ffn.experts.up_proj"),
                    format!("{lp}.ffn.experts.down_proj"),
                ]
            } else {
                [
                    format!("{lp}.ffn.experts.w1"),
                    format!("{lp}.ffn.experts.w3"),
                    format!("{lp}.ffn.experts.w2"),
                ]
            };
            let experts = LayerExpertBinding::new_ex(
                c,
                handle,
                expert_names,
                cfg.n_routed_experts,
                cfg.dim,
                cfg.moe_inter_dim,
                false,
            )?;

            let desc = DsV41LayerDesc {
                layer_id: li as u32,
                compress_ratio: ratio as u32,
                is_kv_source: is_kv_src as u32,
                is_index_source: is_idx_src as u32,
                is_candidate_source: is_cand_src as u32,
                uses_candidates: uses_cand as u32,
                has_engram: engram_pos.is_some() as u32,
                engram_idx: engram_pos.unwrap_or(0) as u32,
                capture_target_idx: target_pos.map_or(u32::MAX, |i| i as u32),
                expert_kind: experts.expert_kind,
                has_shared_expert: has_shared as u32,
                wo_a_num_groups,
                aux_buf: aux_buf.as_ptr(),
                hc_attn_base_off,
                hc_attn_scale_off,
                attn_norm_off,
                q_norm_off,
                kv_norm_off,
                attn_sink_off,
                comp_norm_off,
                idx_knorm_off,
                hc_ffn_base_off,
                hc_ffn_scale_off,
                ffn_norm_off,
                gate_bias_off,
                has_gate_bias,
                inv_freq_buf: if ratio > 0 { comp_inv_freq.as_ptr() } else { base_inv_freq.as_ptr() },
                win_kv_buf: win_kv_buf.as_ptr(),
                win_scales_buf: win_scales_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                win_backup_buf: win_backup_buf.as_ptr(),
                win_backup_scales_buf: win_backup_scales_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                comp_kv_buf: if ratio > 0 { active_comp_kv } else { ptr::null_mut() },
                comp_scales_buf: if ratio > 0 { active_comp_sc } else { ptr::null_mut() },
                comp_state_buf: comp_state_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                comp_snap_buf: comp_snap_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                idx_k_buf: if ratio > 0 { active_idx_k } else { ptr::null_mut() },
                idx_k_scales_buf: if ratio > 0 { active_idx_sc } else { ptr::null_mut() },
                expert_table_buf: experts.table_buf.as_ptr(),
                engram_qk_buf: engram_qk_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                engram_wkv,
                hc_attn_fn,
                wq_a,
                wq_b,
                wkv,
                wo_a,
                wo_b,
                wo_a_groups,
                comp_wkv,
                comp_wgate,
                idx_wq_b,
                idx_wk,
                idx_wproj,
                hc_ffn_fn,
                gate,
                sh_w1,
                sh_w3,
                sh_w2,
                jang: experts.jang_params,
                jang_su_buf: experts.jang_su_ptrs(),
            };
            layer_descs.push(desc);
            layers.push(V41LayerState {
                _aux_buf: aux_buf,
                win_kv_buf,
                win_scales_buf,
                _win_backup_buf: win_backup_buf,
                _win_backup_scales_buf: win_backup_scales_buf,
                comp_kv_buf,
                comp_scales_buf,
                comp_state_buf,
                _comp_snap_buf: comp_snap_buf,
                idx_k_buf,
                _idx_k_scales_buf: idx_k_scales_buf,
                _engram_qk_buf: engram_qk_buf,
                experts,
                _owned_projs: owned_projs,
            });
        }

        // Load optional native DSpark / MTP 3-layer speculative drafter!
        let mtp = if c.has_deepseek_v41_mtp() {
            Some(Self::load_mtp(c, &cfg, handle, kv_mode, base_inv_freq.as_ptr(), lm_head)?)
        } else {
            None
        };

        let model_desc = DsV41ModelDesc {
            dim: cfg.dim as u32,
            hc_mult: cfg.hc_mult as u32,
            hc_sinkhorn_iters: cfg.hc_sinkhorn_iters as u32,
            n_heads: cfg.n_heads as u32,
            head_dim: cfg.head_dim as u32,
            rope_dim: cfg.rope_dim as u32,
            q_lora_rank: cfg.q_lora_rank as u32,
            o_groups: cfg.o_groups as u32,
            o_lora_rank: cfg.o_lora_rank as u32,
            window_size: cfg.window_size as u32,
            idx_heads: cfg.index_n_heads as u32,
            idx_dim: cfg.index_head_dim as u32,
            idx_topk: cfg.index_topk as u32,
            cand_topk_blocks: cfg.candidate_topk_blocks as u32,
            cand_block_size: cfg.candidate_block_size as u32,
            n_experts: cfg.n_routed_experts as u32,
            top_k: cfg.top_k as u32,
            inter: cfg.moe_inter_dim as u32,
            vocab: cfg.vocab_size as u32,
            score_func: cfg.score_func,
            norm_topk: cfg.norm_topk_prob as u32,
            kv_mode: kv_mode_code(kv_mode),
            n_layers: cfg.n_layers as u32,
            n_targets: cfg.dspark_target_layer_ids.len() as u32,
            engram_in_dim: cfg.engram_in_dim() as u32,
            pad0: 0,
            norm_eps: cfg.norm_eps,
            hc_eps: cfg.hc_eps,
            route_scale: cfg.route_scale,
            swiglu_limit: cfg.swiglu_limit,
            final_norm_buf: final_norm_buf.as_ptr(),
            lm_head,
        };

        let init_ema_miss = if layers.iter().any(|l| l.experts.use_slabs) {
            (cfg.n_layers as f32) * 0.8
        } else {
            0.0
        };
        Ok(Self {
            cfg,
            max_seq,
            embed_id,
            embed_name,
            _base_inv_freq: base_inv_freq,
            _comp_inv_freq: comp_inv_freq,
            _final_norm_buf: final_norm_buf,
            _owned_projs: model_owned,
            layers,
            layer_descs,
            model_desc,
            engram,
            mtp,
            pending_mtp_sync: Cell::new(None),
            streams_host: Vec::new(),
            status_host: Vec::new(),
            moe_ids_host: Vec::new(),
            ema_miss_layers: init_ema_miss,
        })
    }

    fn load_mtp(
        c: &Checkpoint,
        cfg: &DeepSeekV41Config,
        handle: *mut c_void,
        kv_mode: KvCacheMode,
        base_inv_ptr: *mut c_void,
        lm_head: NativeProjection,
    ) -> Result<V41MtpState, String> {
        let pfx = &cfg.prefix;
        let kv_eb = kv_elem_bytes(kv_mode);
        let group_in = (cfg.n_heads / cfg.o_groups) * cfg.head_dim;
        let last = cfg.n_mtp_layers - 1;

        let mut mtp_owned = Vec::new();
        let main_proj = load_proj(c, &format!("{pfx}mtp.0.main_proj"), &mut mtp_owned)?;
        let main_norm_buf = GpuBuf::upload_f32(handle, &c.values(&format!("{pfx}mtp.0.main_norm.weight"))?)?;
        let out_norm_buf = GpuBuf::upload_f32(handle, &c.values(&format!("{pfx}mtp.{last}.norm.weight"))?)?;

        // Upload Markov head tables as BF16 GPU buffers (tiny: 129280 * 256 * 2B = 66 MB each)
        let upload_bf16 = |name: &str| -> Result<GpuBuf, String> {
            let (dtype, _shape, raw) = c.raw_tensor(name)?;
            match dtype {
                Dtype::BF16 => GpuBuf::upload_bytes(handle, raw),
                _ => {
                    let vals = decode_floats(dtype, raw)?;
                    let mut b = Vec::with_capacity(vals.len() * 2);
                    for v in vals {
                        b.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                    GpuBuf::upload_bytes(handle, &b)
                }
            }
        };
        let markov_embed_buf = upload_bf16(&format!("{pfx}mtp.{last}.markov_head.embed.weight"))?;
        let markov_head_buf = upload_bf16(&format!("{pfx}mtp.{last}.markov_head.head.weight"))?;
        let conf_name = format!("{pfx}mtp.{last}.confidence_head.proj.weight");
        let confidence_w_buf = if c.has(&conf_name) {
            let w = c.values(&conf_name)?;
            if w.len() == cfg.dim + cfg.dspark_markov_rank {
                Some(GpuBuf::upload_f32(handle, &w)?)
            } else {
                None
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_mtp_layers);
        let mut layer_descs = Vec::with_capacity(cfg.n_mtp_layers);

        for mi in 0..cfg.n_mtp_layers {
            let mp = format!("{pfx}mtp.{mi}");
            let mut aux = Vec::<f32>::new();
            let mut push_aux = |vals: &[f32]| -> u32 {
                let off = aux.len() as u32;
                aux.extend_from_slice(vals);
                off
            };
            let hc_attn_base_off = push_aux(&c.values(&format!("{mp}.hc_attn_base"))?);
            let hc_attn_scale_off = push_aux(&c.values(&format!("{mp}.hc_attn_scale"))?);
            let attn_norm_off = push_aux(&c.values(&format!("{mp}.attn_norm.weight"))?);
            let q_norm_off = push_aux(&c.values(&format!("{mp}.attn.q_norm.weight"))?);
            let kv_norm_off = push_aux(&c.values(&format!("{mp}.attn.kv_norm.weight"))?);
            let attn_sink_off = push_aux(&c.values(&format!("{mp}.attn.attn_sink"))?);
            let hc_ffn_base_off = push_aux(&c.values(&format!("{mp}.hc_ffn_base"))?);
            let hc_ffn_scale_off = push_aux(&c.values(&format!("{mp}.hc_ffn_scale"))?);
            let ffn_norm_off = push_aux(&c.values(&format!("{mp}.ffn_norm.weight"))?);
            let (gate_bias_off, has_gate_bias) = if c.has(&format!("{mp}.ffn.gate.bias")) {
                (push_aux(&c.values(&format!("{mp}.ffn.gate.bias"))?), 1u32)
            } else {
                (0u32, 0u32)
            };
            let aux_buf = GpuBuf::upload_f32(handle, &aux)?;

            let win_kv_buf = GpuBuf::alloc(handle, cfg.window_size * cfg.head_dim * kv_eb, true)?;
            let win_scales_buf = if kv_mode == KvCacheMode::Int8 {
                Some(GpuBuf::alloc(handle, cfg.window_size * 4, true)?)
            } else {
                None
            };
            let win_backup_buf = GpuBuf::alloc(handle, 256, true)?;

            let mut owned_projs = Vec::new();
            let hc_attn_fn = load_raw_proj(c, &format!("{mp}.hc_attn_fn"), &mut owned_projs)?;
            let wq_a = load_proj(c, &format!("{mp}.attn.wq_a"), &mut owned_projs)?;
            let wq_b = load_proj(c, &format!("{mp}.attn.wq_b"), &mut owned_projs)?;
            let wkv = load_proj(c, &format!("{mp}.attn.wkv"), &mut owned_projs)?;
            let (wo_a, wo_a_groups, wo_a_num_groups) = load_wo_a_and_groups(
                c,
                &format!("{mp}.attn.wo_a"),
                cfg.o_groups,
                cfg.o_lora_rank,
                group_in,
                &mut owned_projs,
            )?;
            let wo_b = load_proj(c, &format!("{mp}.attn.wo_b"), &mut owned_projs)?;
            let hc_ffn_fn = load_raw_proj(c, &format!("{mp}.hc_ffn_fn"), &mut owned_projs)?;
            let gate = load_proj(c, &format!("{mp}.ffn.gate"), &mut owned_projs)?;
            let sh_w1 = load_proj(c, &format!("{mp}.ffn.shared_experts.w1"), &mut owned_projs)?;
            let sh_w3 = load_proj(c, &format!("{mp}.ffn.shared_experts.w3"), &mut owned_projs)?;
            let sh_w2 = load_proj(c, &format!("{mp}.ffn.shared_experts.w2"), &mut owned_projs)?;
            let expert_names = if c.has(&format!("{mp}.ffn.experts.gate_proj.jt_packed"))
                || c.has(&format!("{mp}.ffn.experts.gate_proj.tq2_packed"))
            {
                [
                    format!("{mp}.ffn.experts.gate_proj"),
                    format!("{mp}.ffn.experts.up_proj"),
                    format!("{mp}.ffn.experts.down_proj"),
                ]
            } else {
                [
                    format!("{mp}.ffn.experts.w1"),
                    format!("{mp}.ffn.experts.w3"),
                    format!("{mp}.ffn.experts.w2"),
                ]
            };
            // Resident JANGT DSpark MTP (`1.919 GiB` total across mtp.0..2): keep permanently in
            // dedicated GPU buffers on 48+ GiB Macs so drafting has 0 SSD misses (< 5 ms) and
            // zero cross-class slab interference with the 40 backbone layers!
            let is_mtp_jang = c.has(&format!("{mp}.ffn.experts.gate_proj.jt_packed"))
                || c.has(&format!("{mp}.ffn.experts.gate_proj.tq2_packed"));
            let host_bytes = crate::server::total_memory_bytes();
            let force_res_mtp = is_mtp_jang && (host_bytes == 0 || host_bytes >= (48 << 30));
            let experts = LayerExpertBinding::new_ex(
                c,
                handle,
                expert_names,
                cfg.dspark_n_routed_experts,
                cfg.dim,
                cfg.moe_inter_dim,
                force_res_mtp,
            )?;

            let desc = DsV41LayerDesc {
                layer_id: mi as u32,
                compress_ratio: 0,
                is_kv_source: 0,
                is_index_source: 0,
                is_candidate_source: 0,
                uses_candidates: 0,
                has_engram: 0,
                engram_idx: 0,
                capture_target_idx: u32::MAX,
                expert_kind: experts.expert_kind,
                has_shared_expert: 1,
                wo_a_num_groups,
                aux_buf: aux_buf.as_ptr(),
                hc_attn_base_off,
                hc_attn_scale_off,
                attn_norm_off,
                q_norm_off,
                kv_norm_off,
                attn_sink_off,
                comp_norm_off: 0,
                idx_knorm_off: 0,
                hc_ffn_base_off,
                hc_ffn_scale_off,
                ffn_norm_off,
                gate_bias_off,
                has_gate_bias,
                inv_freq_buf: base_inv_ptr,
                win_kv_buf: win_kv_buf.as_ptr(),
                win_scales_buf: win_scales_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                win_backup_buf: win_backup_buf.as_ptr(),
                win_backup_scales_buf: ptr::null_mut(),
                comp_kv_buf: ptr::null_mut(),
                comp_scales_buf: ptr::null_mut(),
                comp_state_buf: ptr::null_mut(),
                comp_snap_buf: ptr::null_mut(),
                idx_k_buf: ptr::null_mut(),
                idx_k_scales_buf: ptr::null_mut(),
                expert_table_buf: experts.table_buf.as_ptr(),
                engram_qk_buf: ptr::null_mut(),
                engram_wkv: NativeProjection::zeroed(),
                hc_attn_fn,
                wq_a,
                wq_b,
                wkv,
                wo_a,
                wo_b,
                wo_a_groups,
                comp_wkv: NativeProjection::zeroed(),
                comp_wgate: NativeProjection::zeroed(),
                idx_wq_b: NativeProjection::zeroed(),
                idx_wk: NativeProjection::zeroed(),
                idx_wproj: NativeProjection::zeroed(),
                hc_ffn_fn,
                gate,
                sh_w1,
                sh_w3,
                sh_w2,
                jang: experts.jang_params,
                jang_su_buf: experts.jang_su_ptrs(),
            };
            layer_descs.push(desc);
            layers.push(V41LayerState {
                _aux_buf: aux_buf,
                win_kv_buf,
                win_scales_buf,
                _win_backup_buf: win_backup_buf,
                _win_backup_scales_buf: None,
                comp_kv_buf: None,
                comp_scales_buf: None,
                comp_state_buf: None,
                _comp_snap_buf: None,
                idx_k_buf: None,
                _idx_k_scales_buf: None,
                _engram_qk_buf: None,
                experts,
                _owned_projs: owned_projs,
            });
        }

        let desc = DsV41MtpDesc {
            dim: cfg.dim as u32,
            hc_mult: cfg.hc_mult as u32,
            hc_sinkhorn_iters: cfg.hc_sinkhorn_iters as u32,
            n_heads: cfg.n_heads as u32,
            head_dim: cfg.head_dim as u32,
            rope_dim: cfg.rope_dim as u32,
            q_lora_rank: cfg.q_lora_rank as u32,
            o_groups: cfg.o_groups as u32,
            o_lora_rank: cfg.o_lora_rank as u32,
            window_size: cfg.window_size as u32,
            n_experts: cfg.dspark_n_routed_experts as u32,
            top_k: cfg.dspark_top_k as u32,
            inter: cfg.moe_inter_dim as u32,
            vocab: cfg.vocab_size as u32,
            score_func: cfg.score_func,
            norm_topk: cfg.norm_topk_prob as u32,
            kv_mode: kv_mode_code(kv_mode),
            n_mtp_layers: cfg.n_mtp_layers as u32,
            block_size: cfg.dspark_block_size as u32,
            markov_rank: cfg.dspark_markov_rank as u32,
            n_targets: cfg.dspark_target_layer_ids.len() as u32,
            pad0: 0,
            norm_eps: cfg.norm_eps,
            hc_eps: cfg.hc_eps,
            route_scale: cfg.route_scale,
            swiglu_limit: cfg.swiglu_limit,
            main_norm_buf: main_norm_buf.as_ptr(),
            out_norm_buf: out_norm_buf.as_ptr(),
            markov_embed_buf: markov_embed_buf.as_ptr(),
            markov_head_buf: markov_head_buf.as_ptr(),
            confidence_w_buf: confidence_w_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
            main_proj,
            lm_head,
        };

        Ok(V41MtpState {
            active: false,
            committed_pos: 0,
            _main_norm_buf: main_norm_buf,
            _out_norm_buf: out_norm_buf,
            _markov_embed_buf: markov_embed_buf,
            _markov_head_buf: markov_head_buf,
            _confidence_w_buf: confidence_w_buf,
            _owned_projs: mtp_owned,
            layers,
            desc,
            layer_descs,
        })
    }

    fn flush_pending_mtp_sync(&self, c: &Checkpoint) -> Result<(), String> {
        let Some(p) = self.pending_mtp_sync.take() else {
            return Ok(());
        };
        let handle = c.gpu()?.handle_ptr();
        let mut error_buf = [0u8; 1024];
        if p.rb_keep > 0 && p.rb_keep < p.rb_count {
            let ok = unsafe {
                emlx_ds_v41_rollback(
                    handle,
                    &self.model_desc,
                    self.layer_descs.as_ptr(),
                    p.rb_start_pos,
                    p.rb_keep,
                    p.rb_count,
                    error_buf.as_mut_ptr().cast(),
                    error_buf.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error_buf));
            }
        }
        if p.seed_count > 0 {
            if let Some(ref mtp) = self.mtp {
                if mtp.active {
                    let ok = unsafe {
                        emlx_ds_v41_mtp_seed(
                            handle,
                            &mtp.desc,
                            mtp.layer_descs.as_ptr(),
                            p.seed_base_pos,
                            p.seed_count,
                            ptr::null(),
                            error_buf.as_mut_ptr().cast(),
                            error_buf.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error_buf));
                    }
                }
            }
        }
        Ok(())
    }

    fn collect_slabs(&self, c: &Checkpoint, extra_mtp: bool) -> Vec<*mut c_void> {
        let mut slabs = c
            .slab_expert_cache()
            .map(|ro| ro.slab_handles().to_vec())
            .unwrap_or_default();
        for l in &self.layers {
            if let Some(ref b) = l.experts.resident_buf {
                slabs.push(b.as_ptr());
            }
        }
        if extra_mtp {
            if let Some(ref mtp) = self.mtp {
                for l in &mtp.layers {
                    if let Some(ref b) = l.experts.resident_buf {
                        slabs.push(b.as_ptr());
                    }
                }
            }
        }
        slabs
    }

    fn build_streams(&mut self, c: &Checkpoint, tokens: &[u32]) -> Result<(), String> {
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        self.streams_host.clear();
        self.streams_host.reserve(tokens.len() * hc * dim);
        let mut row = Vec::with_capacity(dim);
        for &tok in tokens {
            row.clear();
            c.row_into_by_id(self.embed_id, &self.embed_name, tok as usize, &mut row)?;
            if row.len() != dim {
                return Err(format!("embed row length {} != {dim}", row.len()));
            }
            for _ in 0..hc {
                self.streams_host.extend_from_slice(&row);
            }
        }
        Ok(())
    }

    /// Execute one span `tokens` (`1 <= tokens.len() <= V41_PREFILL_CHUNK`) through all 40 layers.
    /// When `count >= 16` (prefill), executes layer-by-layer so ALL MXFP8/BF16 projections hit
    /// Metal 4.1 NAX (zero `stop_addr` overhead) and SLRU misses pipeline cleanly!
    /// When `count < 16` (decode or MTP verify), executes ALL 40 layers in ONE single Metal CB
    /// with instant `resume_moe` continuation on any SLRU expert miss!
    fn run_span(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        run_head: bool,
        emit_greedy: bool,
        save_verify_backup: bool,
        capture_main_hidden: bool,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>), String> {
        let count = tokens.len();
        let n_layers = self.cfg.n_layers;
        let top_k = self.cfg.top_k;
        let handle = c.gpu()?.handle_ptr();
        let prof = {
            static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *P.get_or_init(|| std::env::var_os("EMLX_DS_PROFILE").is_some())
        };
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };

        self.build_streams(c, tokens)?;
        let t_emb = if prof { Some(std::time::Instant::now()) } else { None };

        self.status_host.resize(n_layers, 0);
        self.moe_ids_host.resize(n_layers * count * top_k, 0);
        let mut out_logits = if run_head && !emit_greedy {
            vec![0.0f32; self.cfg.vocab_size]
        } else {
            Vec::new()
        };
        let mut out_greedy = if run_head && emit_greedy {
            vec![0u32; count]
        } else {
            Vec::new()
        };
        let out_main_hid: Vec<f32> = Vec::new();

        // Determine adaptive CB chunk size:
        //  - Prefill (count >= 2 && !verify): chunk = 1 (and eff_chunk = 2 on resume_mode == 2!)
        //  - Decode & Verify (with stop-aware Metal 4.1 NAX!): chain 3..n_layers consecutive hit
        //    layers with ZERO unnecessary CPU waits!
        let any_slabs = self.layers.iter().any(|l| l.experts.use_slabs);
        let is_jang = self.layers.first().is_some_and(|l| l.experts.expert_kind == 5);
        let chunk = if count >= 2 && !save_verify_backup {
            1usize
        } else if !any_slabs {
            n_layers
        } else if is_jang {
            // JANGHT1.4 holds ~30-45% of experts in RAM so warm decode has 15-25 hit layers:
            // fuse consecutive hit layers into multi-layer MTL4 CBs to avoid ~20 empty waits!
            if self.ema_miss_layers >= 32.0 {
                1usize
            } else if self.ema_miss_layers >= 22.0 {
                3usize
            } else if self.ema_miss_layers >= 12.0 {
                5usize
            } else if self.ema_miss_layers >= 4.0 {
                8usize
            } else {
                n_layers
            }
        } else if self.ema_miss_layers >= 18.0 {
            // Streaming regime (>45% miss layers): chunk=1 (and eff_chunk=2 on resume_mode==2)
            // eliminates encoding/launching 2 extra stopped layers per CB while still fusing
            // layer L miss-resume + layer L+1 attention/gate in ONE single CB!
            1usize
        } else if self.ema_miss_layers >= 10.0 {
            3usize
        } else if self.ema_miss_layers >= 3.0 {
            6usize
        } else {
            n_layers
        };

        let n_engram = self.cfg.engram_layer_ids.len();
        let engram_layer_ids = self.cfg.engram_layer_ids.clone();
        let overlap_engram = self.engram.is_some() && chunk < n_layers && n_engram > 0;

        // If running single-CB warm mode, fetch all Engram layers in parallel upfront;
        // otherwise prefetch Engram on a background thread overlapped with Layer 0 & Layers 0..13!
        let mut eager_engram: Vec<Vec<f32>> = if !overlap_engram {
            match &mut self.engram {
                Some(eng) => eng.lookup_for_tokens(tokens)?,
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let mut eng_wait_ns = if prof {
            t_emb.unwrap().elapsed().as_nanos()
        } else {
            0u128
        };

        let mut error_buf = [0u8; 2048];
        let mut sync_ns = 0u128;
        let mut gpu_ns = 0u128;
        let mut io_ns = 0u128;
        let mut touch_ns = 0u128;
        let mut cbs = 0usize;
        let mut miss_layers = 0usize;
        let mut miss_experts = 0usize;
        let exp_budget = c.expert_cache_budget();
        let n_routed = self.cfg.n_routed_experts;

        let collect_slabs_fn = |layers: &[V41LayerState]| -> Vec<*mut c_void> {
            let mut slabs = c
                .slab_expert_cache()
                .map(|ro| ro.slab_handles().to_vec())
                .unwrap_or_default();
            for l in layers {
                if let Some(ref b) = l.experts.resident_buf {
                    slabs.push(b.as_ptr());
                }
            }
            slabs
        };

        let run_res: Result<(), String> = std::thread::scope(|sc| {
            // Start background Engram prefetcher overlapped with GPU execution!
            let bg_engram_rx = if overlap_engram {
                let eng = self.engram.as_mut().unwrap();
                let all_ids = eng.compute_row_ids(tokens);
                let in_dim = eng.n_hash_cols * eng.head_dim;
                let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<Vec<f32>, String>)>();
                sc.spawn(move || {
                    for (ei, row_ids) in all_ids.into_iter().enumerate() {
                        let mut emb = vec![0.0f32; count * in_dim];
                        let res = eng.tables[ei].lookup_batch(&row_ids, &mut emb).map(|()| emb);
                        if tx.send((ei, res)).is_err() {
                            break;
                        }
                    }
                });
                Some(rx)
            } else {
                None
            };
            let mut ready_engram: Vec<Option<Vec<f32>>> = if !overlap_engram {
                eager_engram.drain(..).map(Some).collect()
            } else {
                vec![None; n_engram]
            };
            let mut uploaded_engram = vec![false; n_engram];
            let mut engram_ptrs: Vec<*const f32> = vec![ptr::null(); n_engram];

            let layers = &mut self.layers;
            let model_desc = &self.model_desc;
            let layer_descs = &self.layer_descs;
            let streams_host = &self.streams_host;
            let status_host = &mut self.status_host;
            let moe_ids_host = &mut self.moe_ids_host;

            let mut start_layer = 0usize;
            let mut resume_mode = 0u32;

            while start_layer < n_layers {
                if crate::interrupted() {
                    let _ = unsafe { emlx_ds_v41_drain_overlap(handle, error_buf.as_mut_ptr().cast(), error_buf.len()) };
                    return Err("interrupted".into());
                }
                // Start Layer 0 alone when Engram background prefetch is active so GPU runs Layer 0
                // immediately at T=0 while Layer 1 Engram `pread`s complete in parallel -> 0.00ms stall!
                let eff_chunk = if start_layer == 0
                    && resume_mode == 0
                    && overlap_engram
                    && engram_layer_ids.first().copied().unwrap_or(0) > 0
                {
                    engram_layer_ids[0].min(chunk)
                } else if resume_mode != 0 {
                    chunk + 1
                } else {
                    chunk
                };
                let end_layer = (start_layer + eff_chunk).min(n_layers);

                // Ensure any Engram layer inside [start_layer..end_layer) has arrived from background thread!
                let mut any_eng_upload = false;
                for p in &mut engram_ptrs {
                    *p = ptr::null();
                }
                if n_engram > 0 {
                    for (ei, &lid) in engram_layer_ids.iter().enumerate() {
                        if !uploaded_engram[ei] && lid >= start_layer && lid < end_layer {
                            if ready_engram[ei].is_none() {
                                let te = if prof { Some(std::time::Instant::now()) } else { None };
                                if let Some(ref rx) = bg_engram_rx {
                                    while ready_engram[ei].is_none() {
                                        let (got_ei, res) = rx
                                            .recv()
                                            .map_err(|_| "Engram prefetch channel closed".to_owned())?;
                                        ready_engram[got_ei] = Some(res?);
                                    }
                                }
                                if let Some(te) = te { eng_wait_ns += te.elapsed().as_nanos(); }
                            }
                            if let Some(ref v) = ready_engram[ei] {
                                engram_ptrs[ei] = v.as_ptr();
                                uploaded_engram[ei] = true;
                                any_eng_upload = true;
                            }
                        }
                    }
                }

                let ts = if prof { Some(std::time::Instant::now()) } else { None };
                let mut all_res = true;
                for li in start_layer..end_layer {
                    all_res &= layers[li].experts.sync_from_cache(c)?;
                }
                let slabs = collect_slabs_fn(layers);
                if let Some(ts) = ts { sync_ns += ts.elapsed().as_nanos(); }

                let mut stop_layer = 0u32;
                let is_last = end_layer == n_layers;
                let tg = if prof { Some(std::time::Instant::now()) } else { None };
                let ok = unsafe {
                    emlx_ds_v41_forward(
                        handle,
                        model_desc,
                        layer_descs.as_ptr(),
                        start_layer as u32,
                        end_layer as u32,
                        resume_mode,
                        save_verify_backup,
                        all_res,
                        base_pos as u32,
                        count as u32,
                        if start_layer == 0 && resume_mode == 0 { streams_host.as_ptr() } else { ptr::null() },
                        if any_eng_upload { engram_ptrs.as_ptr() } else { ptr::null() },
                        n_engram as u32,
                        slabs.as_ptr(),
                        slabs.len(),
                        run_head && is_last,
                        emit_greedy && is_last,
                        capture_main_hidden,
                        &mut stop_layer,
                        status_host.as_mut_ptr(),
                        moe_ids_host.as_mut_ptr(),
                        if run_head && !emit_greedy && is_last { out_logits.as_mut_ptr() } else { ptr::null_mut() },
                        if run_head && emit_greedy && is_last { out_greedy.as_mut_ptr() } else { ptr::null_mut() },
                        ptr::null_mut(),
                        error_buf.as_mut_ptr().cast(),
                        error_buf.len(),
                    )
                };
                if let Some(tg) = tg { gpu_ns += tg.elapsed().as_nanos(); cbs += 1; }
                if !ok {
                    let _ = unsafe { emlx_ds_v41_drain_overlap(handle, error_buf.as_mut_ptr().cast(), error_buf.len()) };
                    return Err(metal_error(&error_buf));
                }

                let done_end = if stop_layer == 0 { end_layer } else { (stop_layer - 1) as usize };
                // Skip `start_layer` when resuming from a miss (`resume_mode != 0`): it was
                // already touched & loaded by `start_prefetch_experts_3` / `ensure_loaded`!
                // Touching it a second time here promoted every 1-shot cold miss directly into
                // the protected SLRU segment and flushed true Zipf-hot experts!
                let touch_start = if resume_mode != 0 { start_layer + 1 } else { start_layer };
                let tt = if prof { Some(std::time::Instant::now()) } else { None };
                for li in touch_start..done_end {
                    let slice = &moe_ids_host[li * count * top_k..(li + 1) * count * top_k];
                    layers[li].experts.touch(c, slice);
                }
                if let Some(tt) = tt { touch_ns += tt.elapsed().as_nanos(); }

                if stop_layer == 0 {
                    start_layer = end_layer;
                    resume_mode = 0;
                    continue;
                }

                // Expert miss at `miss_l`: overlap GPU (hc_ffn_fn + shared + HIT experts) with SSD `pread`!
                let miss_l = (stop_layer - 1) as usize;
                let slice = &moe_ids_host[miss_l * count * top_k..(miss_l + 1) * count * top_k];
                let (uniq, hot) = unique_and_hot_experts(slice, n_routed);
                let per_exp_bytes: usize = layers[miss_l]
                    .experts
                    .expected_bytes
                    .iter()
                    .map(|&b| b as usize)
                    .sum();
                let active_bytes = uniq.len().saturating_mul(per_exp_bytes);
                // Pin active layer's expert key prefix BEFORE prefetch & ensure_loaded so
                // probationary eviction & slab reclamation NEVER evict this layer's hit or
                // newly-loaded experts (fixes tight-cap bulk load + GPU-CPU slab race!).
                let pin_prefix = layer_pin_prefix(&layers[miss_l].experts.names[0]);
                let _pin_guard = ExpertPinGuard::new(c, &pin_prefix);

                // Require >= 2/3 unpinned slab headroom when overlapping GPU reads of hit
                // experts with CPU SSD prefetch + slab allocation so reclaim_slab_for passes
                // 0..2 always find unpinned slabs from other layers and never touch pinned hits.
                let can_overlap = layers[miss_l].experts.use_slabs
                    && exp_budget >= (64 << 20)
                    && active_bytes.saturating_mul(3) <= exp_budget;

                let tio = if prof { Some(std::time::Instant::now()) } else { None };
                let mut used_overlap = false;
                if can_overlap {
                    let (hits, n_miss_planes) = if let Some(ref jl) = layers[miss_l].experts.jang_layouts {
                        c.start_prefetch_jang_experts_3(&layers[miss_l].experts.names, jl, &uniq)?
                    } else {
                        let is_mxfp4 = layers[miss_l].experts.expert_kind == 1;
                        c.start_prefetch_experts_3(
                            &layers[miss_l].experts.names,
                            &uniq,
                            layers[miss_l].experts.expected_bytes,
                            is_mxfp4,
                        )?
                    };
                    if n_miss_planes > 0 && (hits > 0 || count < 16) {
                        let ov_ok = unsafe {
                            emlx_ds_v41_overlap_hits(
                                handle,
                                model_desc,
                                layer_descs.as_ptr(),
                                miss_l as u32,
                                count as u32,
                                slabs.as_ptr(),
                                slabs.len(),
                                error_buf.as_mut_ptr().cast(),
                                error_buf.len(),
                            )
                        };
                        if ov_ok {
                            used_overlap = true;
                        }
                    }
                }
                // Cross-Layer Speculative Prefetch helper: polls Point A gate_{L+1}(xnorm_L)
                // (~78% R@8) and enqueues top high-confidence missing experts of L+1 into the
                // 16-thread NVMe pool. Fires EARLY inside `ensure_loaded_with_cb` as soon as
                // miss_l's first 2 planes resolve (filling idle tail-wave NVMe threads!) and
                // falls back to firing right after `ensure_loaded_with_cb` if not ready yet!
                let next_pf_info = if used_overlap
                    && count < 16
                    && miss_l + 1 < n_layers
                    && layers[miss_l + 1].experts.use_slabs
                    && exp_budget >= (16 << 30)
                {
                    let max_pf: usize = {
                        static PFK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                        PFK.get_or_init(|| {
                            std::env::var("EMLX_DS_PREFETCH_K").ok().and_then(|s| s.parse().ok())
                        })
                        .unwrap_or_else(|| if count == 1 { 3 } else { 5 })
                    };
                    if max_pf > 0 {
                        let nl = &layers[miss_l + 1].experts;
                        Some((
                            nl.names.clone(),
                            nl.expected_bytes,
                            nl.expert_kind == 1,
                            nl.jang_layouts.clone(),
                            max_pf,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut pf_enqueued = false;
                let mut try_enqueue_next_pf = || {
                    if pf_enqueued {
                        return;
                    }
                    let Some((ref next_names, next_exp_bytes, next_mxfp4, ref next_jang, max_pf)) = next_pf_info else {
                        return;
                    };
                    let n_slots = count * top_k;
                    let mut p_ids = [0u32; V41_MAX_VERIFY * 8];
                    let mut p_wts = [0.0f32; V41_MAX_VERIFY * 8];
                    if n_slots <= p_ids.len()
                        && unsafe {
                            emlx_ds_v41_read_prefetch(
                                handle,
                                (miss_l + 1) as u32,
                                count as u32,
                                top_k as u32,
                                p_ids.as_mut_ptr(),
                                p_wts.as_mut_ptr(),
                            )
                        }
                    {
                        pf_enqueued = true;
                        let mut scored: Vec<(u32, f32, u32)> = Vec::with_capacity(n_slots);
                        for (&eid, &wt) in p_ids[..n_slots].iter().zip(&p_wts[..n_slots]) {
                            if (eid as usize) >= n_routed || wt <= 0.0 {
                                continue;
                            }
                            if let Some(entry) = scored.iter_mut().find(|(id, _, _)| *id == eid) {
                                entry.1 += wt;
                                entry.2 += 1;
                            } else {
                                scored.push((eid, wt, 1));
                            }
                        }
                        scored.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.total_cmp(&a.1)));
                        let top_wt = scored.first().map_or(0.0f32, |x| x.1);
                        let min_wt = if count == 1 { top_wt * 0.42 } else { 0.30 };
                        let mut pf_miss: Vec<u32> = Vec::with_capacity(max_pf);
                        if let Some(cache) = c.slab_expert_cache() {
                            let t0 = cache.ready_addrs(&next_names[0]);
                            for &(eid, wt, hits) in &scored {
                                if count > 1 && hits < 2 && wt < min_wt {
                                    continue;
                                }
                                if count == 1 && wt < min_wt {
                                    continue;
                                }
                                let resident = t0.is_some_and(|t| t[eid as usize].0 != 0);
                                if !resident {
                                    pf_miss.push(eid);
                                    if pf_miss.len() >= max_pf {
                                        break;
                                    }
                                }
                            }
                        }
                        if !pf_miss.is_empty() {
                            if let Some(jl) = next_jang {
                                let _ = c.start_prefetch_jang_experts_3(next_names, jl, &pf_miss);
                            } else {
                                let _ = c.start_prefetch_experts_3(
                                    next_names,
                                    &pf_miss,
                                    next_exp_bytes,
                                    next_mxfp4,
                                );
                            }
                        }
                    }
                };

                if let Err(e) = layers[miss_l].experts.ensure_loaded_with_cb(
                    c,
                    &uniq,
                    &hot,
                    !can_overlap,
                    &mut try_enqueue_next_pf,
                ) {
                    if used_overlap {
                        let _ = unsafe { emlx_ds_v41_drain_overlap(handle, error_buf.as_mut_ptr().cast(), error_buf.len()) };
                    }
                    return Err(e);
                }
                try_enqueue_next_pf();
                drop(_pin_guard);
                miss_layers += 1;
                if let Some(tio) = tio {
                    io_ns += tio.elapsed().as_nanos();
                    miss_experts += uniq.len();
                }
                start_layer = miss_l;
                resume_mode = if used_overlap { 2 } else { 1 };
            }
            Ok(())
        });
        run_res?;

        if count == 1 || save_verify_backup {
            self.ema_miss_layers = 0.7 * self.ema_miss_layers + 0.3 * (miss_layers as f32);
        }
        if prof {
            let tot = t0.unwrap().elapsed().as_secs_f64() * 1e3;
            let emb = t_emb.unwrap().duration_since(t0.unwrap()).as_secs_f64() * 1e3;
            eprintln!(
                "[ds_prof] pos={base_pos} n={count} chunk={chunk} tot={tot:.1}ms emb={emb:.2}ms eng_wait={:.2}ms sync={:.2}ms gpu={:.1}ms(cbs={cbs}) io={:.1}ms(ml={miss_layers},ue={miss_experts}) touch={:.2}ms",
                eng_wait_ns as f64 / 1e6,
                sync_ns as f64 / 1e6,
                gpu_ns as f64 / 1e6,
                io_ns as f64 / 1e6,
                touch_ns as f64 / 1e6,
            );
        }

        Ok((out_logits, out_greedy, out_main_hid))
    }

    fn seed_mtp_gpu_direct(&mut self, c: &Checkpoint, base_pos: usize, count: usize) -> Result<(), String> {
        let Some(ref mut mtp) = self.mtp else { return Ok(()) };
        if !mtp.active || count == 0 {
            return Ok(());
        }
        let handle = c.gpu()?.handle_ptr();
        let mut error_buf = [0u8; 1024];
        let ok = unsafe {
            emlx_ds_v41_mtp_seed(
                handle,
                &mtp.desc,
                mtp.layer_descs.as_ptr(),
                base_pos as u32,
                count as u32,
                ptr::null(),
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error_buf));
        }
        mtp.committed_pos = base_pos + count;
        Ok(())
    }

    /// Single-pass layer-by-layer double-buffered expert-microbatched prefill!
    /// Streams each layer's 3-bit affine experts ONCE across up to 32K tokens using 16-thread
    /// `F_NOCACHE=1` `pread` overlapped with Metal 4.1 NAX 3-bit GEMM (or Metal 3.2 SIMT),
    /// and zero-IO pins each layer's top-K prompt-hot experts into `ExpertCache` so post-prefill
    /// decode starts warm!
    fn prefill_single_pass(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        run_head: bool,
        emit_greedy: bool,
        capture_main_hidden: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        #[derive(Clone, Copy)]
        struct SendPtr(*mut u8);
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        struct PrefillGuard {
            handle: *mut c_void,
            pf_ptr: *mut c_void,
        }
        impl Drop for PrefillGuard {
            fn drop(&mut self) {
                if !self.pf_ptr.is_null() {
                    unsafe { emlx_ds_v41_prefill_abort(self.handle, self.pf_ptr) };
                }
            }
        }

        let total_tokens = tokens.len();
        let n_layers = self.cfg.n_layers;
        let n_experts = self.cfg.n_routed_experts;
        let top_k = self.cfg.top_k;
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let inter = self.cfg.moe_inter_dim;
        let handle = c.gpu()?.handle_ptr();
        let prof = {
            static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *P.get_or_init(|| std::env::var_os("EMLX_DS_PROFILE").is_some())
        };
        let t_start = if prof { Some(std::time::Instant::now()) } else { None };

        // Collect per-layer file layouts for all layers x 3 planes (supports BOTH 3-bit affine AND JANGT!).
        #[derive(Clone, Copy, Default)]
        struct PlaneReadSpec {
            segs: [(usize, u64, usize, usize); 5],
            n_segs: usize,
            used_bytes: usize,
            slab_bytes: usize,
        }
        let align256 = |n: usize| (n + 255) & !255;
        let is_jangt_sp = self.layers[0].experts.expert_kind == 5;
        let mut layer_layouts: Vec<[PlaneReadSpec; 3]> = Vec::with_capacity(n_layers);
        let mut layer_p_off: Vec<[usize; 3]> = Vec::with_capacity(n_layers);
        let mut layer_exp_stride: Vec<usize> = Vec::with_capacity(n_layers);
        let mut layer_per_exp_bytes: Vec<usize> = Vec::with_capacity(n_layers);
        let mut max_exp_stride = 0usize;
        for li in 0..n_layers {
            let mut pls = [PlaneReadSpec::default(); 3];
            if is_jangt_sp {
                let jl = self.layers[li]
                    .experts
                    .jang_layouts
                    .as_ref()
                    .ok_or("missing JANG layout for single-pass prefill")?;
                for j in 0..3 {
                    let JangPlaneLayout::Jangt(ref jt) = jl[j] else {
                        return Err("single-pass JANG prefill requires JANGT planes".into());
                    };
                    if jt.n_experts != n_experts {
                        return Err(format!("single-pass prefill expert count mismatch {} != {n_experts}", jt.n_experts));
                    }
                    let mut sp = PlaneReadSpec {
                        segs: [(0, 0, 0, 0); 5],
                        n_segs: 0,
                        used_bytes: jt.used_bytes as usize,
                        slab_bytes: jt.slab_bytes as usize,
                    };
                    sp.segs[sp.n_segs] = (jt.packed.0, jt.packed.1, jt.packed.2, 0);
                    sp.n_segs += 1;
                    sp.segs[sp.n_segs] = (jt.scale.0, jt.scale.1, jt.scale.2, jt.off_scale as usize);
                    sp.n_segs += 1;
                    if jt.n_out_eff > 0 {
                        sp.segs[sp.n_segs] = (jt.wout.0, jt.wout.1, jt.wout.2, jt.off_wout as usize);
                        sp.n_segs += 1;
                        sp.segs[sp.n_segs] = (jt.ocol.0, jt.ocol.1, jt.ocol.2, jt.off_ocol as usize);
                        sp.n_segs += 1;
                    }
                    if let Some(cs) = jt.cs {
                        sp.segs[sp.n_segs] = (cs.0, cs.1, cs.2, jt.off_cs as usize);
                        sp.n_segs += 1;
                    }
                    pls[j] = sp;
                }
            } else {
                for j in 0..3 {
                    let (w, s, b, n) = c.expert_affine_file_layout(&self.layers[li].experts.names[j])?;
                    if n != n_experts {
                        return Err(format!("single-pass prefill expert count mismatch {n} != {n_experts}"));
                    }
                    let tot = w.2 + s.2 + b.2;
                    pls[j] = PlaneReadSpec {
                        segs: [
                            (w.0, w.1, w.2, 0),
                            (s.0, s.1, s.2, w.2),
                            (b.0, b.1, b.2, w.2 + s.2),
                            (0, 0, 0, 0),
                            (0, 0, 0, 0),
                        ],
                        n_segs: 3,
                        used_bytes: tot,
                        slab_bytes: self.layers[li].experts.expected_bytes[j] as usize,
                    };
                }
            }
            let po = [
                0usize,
                align256(pls[0].used_bytes),
                align256(pls[0].used_bytes) + align256(pls[1].used_bytes),
            ];
            let es = po[2] + align256(pls[2].used_bytes);
            let pe: usize = pls.iter().map(|p| p.used_bytes).sum();
            max_exp_stride = max_exp_stride.max(es);
            layer_layouts.push(pls);
            layer_p_off.push(po);
            layer_exp_stride.push(es);
            layer_per_exp_bytes.push(pe);
        }

        let host_bytes = crate::server::total_memory_bytes();
        let avail_bytes = crate::server::available_memory_bytes();
        let long_ctx = total_tokens >= 12288;
        let (mb_exps, n_stage_slots) = if is_jangt_sp {
            // Compact ternary experts (~5.7 MiB each): 8 x 28 = 224 experts fits in ~1.3 GiB
            // and overlaps almost every missing expert behind Stage A attention!
            let jang_big = host_bytes >= (48 << 30)
                && total_tokens >= 1536
                && (avail_bytes == 0 || avail_bytes >= (4 << 30));
            let exps = (if long_ctx { 24 } else if jang_big { 28 } else { 16 })
                .min(n_experts)
                .max(1);
            let slots = if jang_big { 8 } else { 2 };
            (exps, slots)
        } else {
            let big_stage = host_bytes >= (56 << 30)
                && total_tokens >= 2048
                && (avail_bytes == 0 || avail_bytes >= (16 << 30));
            let exps = (if long_ctx { 16 } else if big_stage { 24 } else { 16 })
                .min(n_experts)
                .max(1);
            let slots = if long_ctx && big_stage { 8 } else if big_stage { 4 } else { 2 };
            (exps, slots)
        };
        let max_mb_rows: usize = (total_tokens * top_k)
            .min(if total_tokens >= 8192 { 16384 } else { 8192 })
            .max(1);
        let stage_bytes_per_slot = mb_exps * max_exp_stride;

        let files = c.open_prefill_reader_files()?;
        let mut error_buf = [0u8; 2048];
        let mut info = DsPrefillInfo {
            streams_ptr: ptr::null_mut(),
            moe_ids_ptr: ptr::null_mut(),
            moe_wts_ptr: ptr::null_mut(),
            stage_ptrs: [ptr::null_mut(); 8],
            stage_gpu_addrs: [0; 8],
            n_stage_slots: 0,
            max_mb_rows: 0,
            use_nax_u3: 0,
        };
        let pf_ptr = unsafe {
            emlx_ds_v41_prefill_begin(
                handle,
                &self.model_desc,
                total_tokens as u32,
                max_mb_rows as u32,
                mb_exps as u32,
                n_stage_slots as u32,
                stage_bytes_per_slot,
                u32::from(is_jangt_sp),
                &mut info,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if pf_ptr.is_null() {
            return Err(metal_error(&error_buf));
        }
        let mut guard = PrefillGuard { handle, pf_ptr };
        let use_nax_u3 = info.use_nax_u3 != 0;
        let use_nax_u3_128 = info.use_nax_u3 >= 2;
        let n_stage_slots = (info.n_stage_slots as usize).clamp(2, 8);

        // Fill embeddings directly into shared Metal `full_streams` (ZERO 2.68 GiB host Vec!)
        {
            let streams = unsafe {
                std::slice::from_raw_parts_mut(info.streams_ptr, total_tokens * hc * dim)
            };
            let mut row = Vec::with_capacity(dim);
            for (t, &tok) in tokens.iter().enumerate() {
                row.clear();
                c.row_into_by_id(self.embed_id, &self.embed_name, tok as usize, &mut row)?;
                if row.len() != dim {
                    return Err(format!("embed row length {} != {dim}", row.len()));
                }
                let base = t * hc * dim;
                for h in 0..hc {
                    streams[base + h * dim..base + (h + 1) * dim].copy_from_slice(&row);
                }
            }
        }

        // Reusable per-layer CPU workspace
        let mut buckets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_experts];
        let mut tok_slot = vec![u32::MAX; total_tokens];
        let mut planes_u64: Vec<u64> = Vec::with_capacity(n_experts * 3);
        let mut row_toks: Vec<u32> = Vec::with_capacity(max_mb_rows);
        let mut row_exp: Vec<u32> = Vec::with_capacity(max_mb_rows);
        let mut tiles_w13_128: Vec<DsPrefillTile> = Vec::new();
        let mut tiles_w13_64: Vec<DsPrefillTile> = Vec::new();
        let mut tiles_w13_16: Vec<DsPrefillTile> = Vec::new();
        let mut tiles_w2_128: Vec<DsPrefillTile> = Vec::new();
        let mut tiles_w2_64: Vec<DsPrefillTile> = Vec::new();
        let mut tiles_w2_16: Vec<DsPrefillTile> = Vec::new();
        let mut tiles_simt: Vec<DsPrefillTile> = Vec::new();
        let mut scatter: Vec<DsScatterTok> = Vec::with_capacity(total_tokens);
        let mut should_prime = vec![false; n_experts];
        let mut pre_set = vec![false; n_experts];
        let mut pre_counts = vec![0u32; n_experts];

        let exp_budget = c.expert_cache_budget();
        let avg_per_exp_bytes: usize =
            layer_per_exp_bytes.iter().sum::<usize>() / n_layers.max(1);
        let prime_cap_bytes = if is_jangt_sp {
            if total_tokens >= 24576 {
                (exp_budget / 4).min(6 << 30)
            } else if total_tokens >= 12288 {
                (exp_budget / 3).min(6 << 30)
            } else {
                (exp_budget / 4).min(6 << 30)
            }
        } else if total_tokens >= 24576 {
            (exp_budget / 3).min(6 << 30)
        } else if total_tokens >= 12288 {
            (exp_budget / 2).min(8 << 30)
        } else {
            (exp_budget / 2).min(10 << 30)
        };
        let prime_quota: usize = if exp_budget >= (256 << 20) && avg_per_exp_bytes > 0 {
            (prime_cap_bytes / (n_layers * avg_per_exp_bytes)).min(n_experts)
        } else {
            0
        };
        let n_readers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(4, 16))
            .unwrap_or(16);

        let mut attn_ns = 0u128;
        let mut ov_pread_ns = 0u128;
        let mut eng_io_ns = 0u128;
        let mut moe_io_ns = 0u128;
        let mut wait_slot_ns = 0u128;
        let mut pread_ns = 0u128;
        let mut submit_ns = 0u128;
        let mut prime_ns = 0u128;
        let mut total_ssd_bytes = 0usize;
        let mut total_res_exps = 0usize;
        let mut total_miss_exps = 0usize;

        type EngramLayerData = (usize, Vec<u64>, HashMap<u64, usize>, Vec<f32>);
        let engram_all_ids: Option<(Vec<usize>, usize, usize, Vec<Vec<u64>>)> =
            self.engram.as_ref().map(|eng| {
                let ids = eng.compute_row_ids(tokens);
                (self.cfg.engram_layer_ids.clone(), eng.n_hash_cols, eng.head_dim, ids)
            });

        struct ReadWave {
            wave_id: u64,
            shutdown: bool,
            batch: [usize; 32],
            pls: [PlaneReadSpec; 3],
            p_off: [usize; 3],
            exp_stride: usize,
            stage_ptr: SendPtr,
            total_jobs: usize,
            active_workers: usize,
            err: Option<String>,
        }
        struct PoolShutdown<'a> {
            st: &'a std::sync::Mutex<ReadWave>,
            cv: &'a std::sync::Condvar,
        }
        impl Drop for PoolShutdown<'_> {
            fn drop(&mut self) {
                let mut g = self.st.lock().unwrap();
                g.shutdown = true;
                self.cv.notify_all();
            }
        }

        let engram_tables_ref = self.engram.as_ref().map(|e| &e.tables);
        let layers = &mut self.layers;
        let model_desc = &self.model_desc;
        let layer_descs = &self.layer_descs;
        let engram_layer_ids = &self.cfg.engram_layer_ids;
        let pool_state = std::sync::Mutex::new(ReadWave {
            wave_id: 0,
            shutdown: false,
            batch: [0; 32],
            pls: [PlaneReadSpec::default(); 3],
            p_off: [0; 3],
            exp_stride: 0,
            stage_ptr: SendPtr(ptr::null_mut()),
            total_jobs: 0,
            active_workers: 0,
            err: None,
        });
        let pool_start_cv = std::sync::Condvar::new();
        let pool_done_cv = std::sync::Condvar::new();
        let pool_next = AtomicUsize::new(0);

        let run_layers_res: Result<(), String> = std::thread::scope(|outer_sc| {
            let _pool_guard = PoolShutdown {
                st: &pool_state,
                cv: &pool_start_cv,
            };
            for _ in 0..n_readers {
                let files_ref = &files;
                let st_ref = &pool_state;
                let start_cv = &pool_start_cv;
                let done_cv = &pool_done_cv;
                let next_ref = &pool_next;
                outer_sc.spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let (batch, pls, po, es, sp, total_jobs) = {
                            let mut g = st_ref.lock().unwrap();
                            while g.wave_id == seen_gen && !g.shutdown {
                                g = start_cv.wait(g).unwrap();
                            }
                            if g.shutdown {
                                return;
                            }
                            seen_gen = g.wave_id;
                            (g.batch, g.pls, g.p_off, g.exp_stride, g.stage_ptr, g.total_jobs)
                        };
                        let mut local_err: Option<String> = None;
                        loop {
                            let job = next_ref.fetch_add(1, Ordering::Relaxed);
                            if job >= total_jobs {
                                break;
                            }
                            let bi = job / 3;
                            let pj = job % 3;
                            let eid = batch[bi] as u64;
                            let spec = pls[pj];
                            let dst_base = unsafe { sp.0.add(bi * es + po[pj]) };
                            for si in 0..spec.n_segs {
                                let (sh, off0, len, dst_off) = spec.segs[si];
                                let dst = unsafe { std::slice::from_raw_parts_mut(dst_base.add(dst_off), len) };
                                if let Err(e) = files_ref[sh].read_exact_at(dst, off0 + eid * (len as u64)) {
                                    local_err = Some(format!("prefill pread failed: {e}"));
                                    break;
                                }
                            }
                            if local_err.is_some() {
                                break;
                            }
                        }
                        let mut g = st_ref.lock().unwrap();
                        if local_err.is_some() && g.err.is_none() {
                            g.err = local_err;
                        }
                        g.active_workers -= 1;
                        if g.active_workers == 0 {
                            done_cv.notify_one();
                        }
                    }
                });
            }

            let run_read_wave = |batch: &[usize],
                                 pls: [PlaneReadSpec; 3],
                                 po: [usize; 3],
                                 es: usize,
                                 sp: SendPtr|
             -> Result<(), String> {
                if batch.is_empty() {
                    return Ok(());
                }
                debug_assert!(batch.len() <= 32);
                let mut g = pool_state.lock().unwrap();
                for (i, &e) in batch.iter().enumerate() {
                    g.batch[i] = e;
                }
                g.pls = pls;
                g.p_off = po;
                g.exp_stride = es;
                g.stage_ptr = sp;
                g.total_jobs = batch.len() * 3;
                g.active_workers = n_readers;
                g.err = None;
                pool_next.store(0, Ordering::Release);
                g.wave_id = g.wave_id.wrapping_add(1);
                pool_start_cv.notify_all();
                while g.active_workers > 0 {
                    g = pool_done_cv.wait(g).unwrap();
                }
                if let Some(e) = g.err.take() {
                    return Err(e);
                }
                Ok(())
            };

            let bg_eng_rx = if let (Some(tables), Some((_, _, hd, all_ids))) =
                (engram_tables_ref, &engram_all_ids)
            {
                let (tx, rx) = std::sync::mpsc::channel::<Result<EngramLayerData, String>>();
                let all_ids_ref = all_ids;
                let hd_val = *hd;
                outer_sc.spawn(move || {
                    for (ei, layer_ids) in all_ids_ref.iter().enumerate() {
                        let tbl = &tables[ei];
                        let mut uniq: Vec<u64> = layer_ids.clone();
                        uniq.sort_unstable();
                        uniq.dedup();
                        let n_uniq = uniq.len();
                        let n_t = n_uniq.div_ceil(4).clamp(1, 16);
                        let chunk_sz = n_uniq.div_ceil(n_t).max(1);
                        let mut flat = vec![0.0f32; n_uniq * hd_val];
                        let fetch_res: Result<(), String> = std::thread::scope(|isc| {
                            let handles: Vec<_> = uniq
                                .chunks(chunk_sz)
                                .zip(flat.chunks_mut(chunk_sz * hd_val))
                                .map(|(id_ch, out_ch)| {
                                    isc.spawn(move || {
                                        for (k, &r) in id_ch.iter().enumerate() {
                                            tbl.pread_row_raw(
                                                r as usize,
                                                &mut out_ch[k * hd_val..(k + 1) * hd_val],
                                            )?;
                                        }
                                        Ok::<(), String>(())
                                    })
                                })
                                .collect();
                            for h in handles {
                                h.join().map_err(|_| "Engram prefill worker panicked".to_owned())??;
                            }
                            Ok(())
                        });
                        match fetch_res {
                            Ok(()) => {
                                let mut map = HashMap::with_capacity(n_uniq);
                                for (k, &r) in uniq.iter().enumerate() {
                                    map.insert(r, k);
                                }
                                if tx.send(Ok((ei, layer_ids.clone(), map, flat))).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                break;
                            }
                        }
                    }
                });
                Some(rx)
            } else {
                None
            };
            let n_eng = engram_all_ids.as_ref().map_or(0, |v| v.0.len());
            let mut ready_eng: Vec<Option<(Vec<u64>, HashMap<u64, usize>, Vec<f32>)>> =
                (0..n_eng).map(|_| None).collect();

            for li in 0..n_layers {
                if crate::interrupted() {
                    return Err("interrupted".into());
                }

                // Stage A: Engram + target capture + Attention + FFN Pre-Norm/Shared/Router!
                // For non-Engram layers with >= 2048 tokens, split into `0..1024` (sync) +
                // `1024..T` (ASYNC!) so the persistent 16-thread NVMe pool pre-reads up to
                // `n_stage_slots * mb_exps` (up to 96!) KNOWN-ACTIVE missing experts directly
                // into `stage[0..n_stage_slots]` 100% overlapped with `attn_gpu(1024..T)`!
                let ta = if prof { Some(std::time::Instant::now()) } else { None };
                let mut pre_batches: Vec<(u32, Vec<usize>)> = Vec::new();
                pre_set.fill(false);
                let mut layer_ssd_bytes = 0usize;
                let mut synced_cache = false;

                let engram_pos = engram_layer_ids.iter().position(|&id| id == li);
                if let (Some(ei), Some((_, n_hash_cols, hd, _))) = (engram_pos, &engram_all_ids) {
                    let te = if prof { Some(std::time::Instant::now()) } else { None };
                    if ready_eng[ei].is_none() {
                        if let Some(ref rx) = bg_eng_rx {
                            while ready_eng[ei].is_none() {
                                let (got_ei, lids, map, flat) = rx
                                    .recv()
                                    .map_err(|_| "Engram prefill channel closed".to_owned())??;
                                ready_eng[got_ei] = Some((lids, map, flat));
                            }
                        }
                    }
                    let (layer_ids, map, flat) = ready_eng[ei].take().unwrap();
                    if let Some(te) = te {
                        eng_io_ns += te.elapsed().as_nanos();
                    }
                    let n_hash_cols = *n_hash_cols;
                    let hd = *hd;
                    let in_dim = n_hash_cols * hd;
                    let fill_eng = |buf: &mut [f32], t0: usize, tn: usize| {
                        let id_slice = &layer_ids[t0 * n_hash_cols..(t0 + tn) * n_hash_cols];
                        for (i, &r) in id_slice.iter().enumerate() {
                            let fi = map[&r];
                            buf[i * hd..(i + 1) * hd]
                                .copy_from_slice(&flat[fi * hd..(fi + 1) * hd]);
                        }
                    };
                    if total_tokens >= 1536 && total_tokens <= 8192 {
                        let seed_n = 512usize;
                        let mut eng_seed = vec![0.0f32; seed_n * in_dim];
                        fill_eng(&mut eng_seed, 0, seed_n);
                        let ok = unsafe {
                            emlx_ds_v41_prefill_layer_attn(
                                handle,
                                guard.pf_ptr,
                                model_desc,
                                layer_descs.as_ptr(),
                                li as u32,
                                base_pos as u32,
                                0u32,
                                seed_n as u32,
                                eng_seed.as_ptr(),
                                capture_main_hidden,
                                false,
                                error_buf.as_mut_ptr().cast(),
                                error_buf.len(),
                            )
                        };
                        if !ok {
                            return Err(metal_error(&error_buf));
                        }
                        let _ = layers[li].experts.sync_from_cache(c)?;
                        synced_cache = true;
                        pre_counts.fill(0);
                        let ids_0 = unsafe {
                            std::slice::from_raw_parts(info.moe_ids_ptr, seed_n * top_k)
                        };
                        for &eid_u32 in ids_0 {
                            let eid = eid_u32 as usize;
                            if eid < n_experts {
                                pre_counts[eid] += 1;
                            }
                        }
                        let mut pre_cands: Vec<(u32, usize)> = Vec::with_capacity(n_experts);
                        for eid in 0..n_experts {
                            if pre_counts[eid] > 0 {
                                let a = layers[li].experts.table_host[eid];
                                if a[0] == 0 || a[1] == 0 || a[2] == 0 {
                                    pre_cands.push((pre_counts[eid], eid));
                                }
                            }
                        }
                        pre_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let pre_slots_cap = if n_stage_slots >= 6 { n_stage_slots - 2 } else { n_stage_slots };
                        let pre_limit = (pre_slots_cap * mb_exps).min(pre_cands.len());

                        let rest_n = total_tokens - seed_n;
                        let mut eng_rest = vec![0.0f32; rest_n * in_dim];
                        fill_eng(&mut eng_rest, seed_n, rest_n);
                        let ok = unsafe {
                            emlx_ds_v41_prefill_layer_attn(
                                handle,
                                guard.pf_ptr,
                                model_desc,
                                layer_descs.as_ptr(),
                                li as u32,
                                base_pos as u32,
                                seed_n as u32,
                                rest_n as u32,
                                eng_rest.as_ptr(),
                                capture_main_hidden,
                                true,
                                error_buf.as_mut_ptr().cast(),
                                error_buf.len(),
                            )
                        };
                        if !ok {
                            return Err(metal_error(&error_buf));
                        }
                        if pre_limit > 0 {
                            let tov = if prof { Some(std::time::Instant::now()) } else { None };
                            let pls = layer_layouts[li];
                            let po = layer_p_off[li];
                            let es = layer_exp_stride[li];
                            let pe_b = layer_per_exp_bytes[li];
                            let n_pre_slots = pre_limit.div_ceil(mb_exps).min(n_stage_slots);
                            let mut striped: Vec<Vec<usize>> = (0..n_pre_slots)
                                .map(|_| Vec::with_capacity(mb_exps))
                                .collect();
                            for (idx, &(_, eid)) in pre_cands[..pre_limit].iter().enumerate() {
                                striped[idx % n_pre_slots].push(eid);
                            }
                            for (si, ch) in striped.into_iter().enumerate() {
                                if ch.is_empty() {
                                    continue;
                                }
                                run_read_wave(&ch, pls, po, es, SendPtr(info.stage_ptrs[si]))?;
                                layer_ssd_bytes += ch.len() * pe_b;
                                for &e in &ch {
                                    pre_set[e] = true;
                                }
                                pre_batches.push((si as u32, ch));
                            }
                            if let Some(tov) = tov { ov_pread_ns += tov.elapsed().as_nanos(); }
                        }
                        let ok = unsafe {
                            emlx_ds_v41_prefill_wait_attn(
                                handle,
                                guard.pf_ptr,
                                error_buf.as_mut_ptr().cast(),
                                error_buf.len(),
                            )
                        };
                        if !ok {
                            return Err(metal_error(&error_buf));
                        }
                    } else {
                        let mut eng_chunk_buf = vec![0.0f32; 1024.min(total_tokens) * in_dim];
                        let mut t0 = 0usize;
                        while t0 < total_tokens {
                            let tn = (total_tokens - t0).min(1024);
                            fill_eng(&mut eng_chunk_buf, t0, tn);
                            let ok = unsafe {
                                emlx_ds_v41_prefill_layer_attn(
                                    handle,
                                    guard.pf_ptr,
                                    model_desc,
                                    layer_descs.as_ptr(),
                                    li as u32,
                                    base_pos as u32,
                                    t0 as u32,
                                    tn as u32,
                                    eng_chunk_buf.as_ptr(),
                                    capture_main_hidden,
                                    false,
                                    error_buf.as_mut_ptr().cast(),
                                    error_buf.len(),
                                )
                            };
                            if !ok {
                                return Err(metal_error(&error_buf));
                            }
                            t0 += tn;
                        }
                    }
                } else if total_tokens >= 1536 {
                    let seed_n = if total_tokens >= 8192 { 1024usize } else { 512usize };
                    let ok = unsafe {
                        emlx_ds_v41_prefill_layer_attn(
                            handle,
                            guard.pf_ptr,
                            model_desc,
                            layer_descs.as_ptr(),
                            li as u32,
                            base_pos as u32,
                            0u32,
                            seed_n as u32,
                            ptr::null(),
                            capture_main_hidden,
                            false,
                            error_buf.as_mut_ptr().cast(),
                            error_buf.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error_buf));
                    }
                    // Identify up to `n_stage_slots * mb_exps` known-active missing experts from tokens 0..seed_n!
                    let _ = layers[li].experts.sync_from_cache(c)?;
                    synced_cache = true;
                    pre_counts.fill(0);
                    let ids_0 = unsafe {
                        std::slice::from_raw_parts(info.moe_ids_ptr, seed_n * top_k)
                    };
                    for &eid_u32 in ids_0 {
                        let eid = eid_u32 as usize;
                        if eid < n_experts {
                            pre_counts[eid] += 1;
                        }
                    }
                    let mut pre_cands: Vec<(u32, usize)> = Vec::with_capacity(n_experts);
                    for eid in 0..n_experts {
                        if pre_counts[eid] > 0 {
                            let a = layers[li].experts.table_host[eid];
                            if a[0] == 0 || a[1] == 0 || a[2] == 0 {
                                pre_cands.push((pre_counts[eid], eid));
                            }
                        }
                    }
                    pre_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    // Keep 2 free stage slots when n_stage_slots >= 6 so Stage B immediately
                    // pipelines remaining NVMe preads concurrently with pre-staged GPU MoE!
                    let pre_slots_cap = if n_stage_slots >= 6 {
                        n_stage_slots - 2
                    } else {
                        n_stage_slots
                    };
                    let pre_limit = (pre_slots_cap * mb_exps).min(pre_cands.len());

                    // Launch remaining `1024..total_tokens` Stage A ASYNC on GPU!
                    let ok = unsafe {
                        emlx_ds_v41_prefill_layer_attn(
                            handle,
                            guard.pf_ptr,
                            model_desc,
                            layer_descs.as_ptr(),
                            li as u32,
                            base_pos as u32,
                            seed_n as u32,
                            (total_tokens - seed_n) as u32,
                            ptr::null(),
                            capture_main_hidden,
                            true,
                            error_buf.as_mut_ptr().cast(),
                            error_buf.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error_buf));
                    }

                    // Stream up to `n_stage_slots * mb_exps` experts from NVMe while GPU computes attn(1024..T)!
                    // Stripe hot/cold experts round-robin across stage slots so no single batch
                    // packs all 24 hottest experts and overflows `max_mb_rows`!
                    if pre_limit > 0 {
                        let tov = if prof { Some(std::time::Instant::now()) } else { None };
                        let pls = layer_layouts[li];
                        let po = layer_p_off[li];
                        let es = layer_exp_stride[li];
                        let pe_b = layer_per_exp_bytes[li];
                        let n_pre_slots = pre_limit.div_ceil(mb_exps).min(n_stage_slots);
                        let mut striped: Vec<Vec<usize>> = (0..n_pre_slots)
                            .map(|_| Vec::with_capacity(mb_exps))
                            .collect();
                        for (idx, &(_, eid)) in pre_cands[..pre_limit].iter().enumerate() {
                            striped[idx % n_pre_slots].push(eid);
                        }
                        for (si, ch) in striped.into_iter().enumerate() {
                            if ch.is_empty() {
                                continue;
                            }
                            run_read_wave(&ch, pls, po, es, SendPtr(info.stage_ptrs[si]))?;
                            layer_ssd_bytes += ch.len() * pe_b;
                            for &e in &ch {
                                pre_set[e] = true;
                            }
                            pre_batches.push((si as u32, ch));
                        }
                        if let Some(tov) = tov { ov_pread_ns += tov.elapsed().as_nanos(); }
                    }

                    let ok = unsafe {
                        emlx_ds_v41_prefill_wait_attn(
                            handle,
                            guard.pf_ptr,
                            error_buf.as_mut_ptr().cast(),
                            error_buf.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error_buf));
                    }
                } else {
                    let ok = unsafe {
                        emlx_ds_v41_prefill_layer_attn(
                            handle,
                            guard.pf_ptr,
                            model_desc,
                            layer_descs.as_ptr(),
                            li as u32,
                            base_pos as u32,
                            0u32,
                            total_tokens as u32,
                            ptr::null(),
                            capture_main_hidden,
                            false,
                            error_buf.as_mut_ptr().cast(),
                            error_buf.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error_buf));
                    }
                }
                if let Some(ta) = ta {
                    attn_ns += ta.elapsed().as_nanos();
                }

                // Stage B: Bucket all routing assignments by expert ID on CPU (<0.5 ms for 32K!)
                let tm = if prof { Some(std::time::Instant::now()) } else { None };
                for b in &mut buckets {
                    b.clear();
                }
                let ids_slice = unsafe {
                    std::slice::from_raw_parts(info.moe_ids_ptr, total_tokens * top_k)
                };
                let wts_slice = unsafe {
                    std::slice::from_raw_parts(info.moe_wts_ptr, total_tokens * top_k)
                };
                for tok in 0..total_tokens {
                    let base_s = tok * top_k;
                    for r in 0..top_k {
                        let eid = ids_slice[base_s + r] as usize;
                        if eid < n_experts {
                            buckets[eid].push((tok as u32, wts_slice[base_s + r]));
                        }
                    }
                }

                // Record prompt routing frequencies in Ghost-LFU-SLRU & choose top-K prime set!
                should_prime.fill(false);
                let mut freq_rank: Vec<(usize, usize)> = Vec::with_capacity(n_experts);
                for (eid, b) in buckets.iter().enumerate() {
                    if !b.is_empty() {
                        freq_rank.push((b.len(), eid));
                        if layers[li].experts.use_slabs {
                            c.record_expert_prefill_freq(
                                &layers[li].experts.names,
                                eid,
                                b.len().min(u16::MAX as usize) as u16,
                            );
                        }
                    }
                }
                if prime_quota > 0 && layers[li].experts.use_slabs {
                    freq_rank.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(_, eid) in freq_rank.iter().take(prime_quota) {
                        should_prime[eid] = true;
                    }
                }

                // Partition active experts into resident-cache hits vs SSD-streamed misses!
                if !synced_cache {
                    let _ = layers[li].experts.sync_from_cache(c)?;
                }
                let mut resident_exps: Vec<usize> = Vec::new();
                let mut rem_missing_exps: Vec<usize> = Vec::new();
                let mut miss_count_layer = pre_batches.iter().map(|(_, b)| b.len()).sum::<usize>();
                for eid in 0..n_experts {
                    if buckets[eid].is_empty() || pre_set[eid] {
                        continue;
                    }
                    let addrs = layers[li].experts.table_host[eid];
                    if addrs[0] != 0 && addrs[1] != 0 && addrs[2] != 0 {
                        resident_exps.push(eid);
                    } else {
                        rem_missing_exps.push(eid);
                        miss_count_layer += 1;
                    }
                }
                total_res_exps += resident_exps.len();
                total_miss_exps += miss_count_layer;

                // Helper closure to build tiles + scatter + submit one sub-batch (<= max_mb_rows)!
                let layer_desc_ref = &layer_descs[li];
                let mut submit_subbatch = |slot: u32,
                                           stage_slot: u32,
                                           planes: &[u64],
                                           n_exps_p: usize,
                                           items: &[(u32, &[(u32, f32)])],
                                           extra_slabs: &[*mut c_void],
                                           apply_hc_post: bool,
                                           err_buf: &mut [u8]|
                 -> Result<(), String> {
                    row_toks.clear();
                    row_exp.clear();
                    tiles_w13_128.clear();
                    tiles_w13_64.clear();
                    tiles_w13_16.clear();
                    tiles_w2_128.clear();
                    tiles_w2_64.clear();
                    tiles_w2_16.clear();
                    tiles_simt.clear();
                    scatter.clear();

                    for &(local_e, slice) in items {
                        let m_e = slice.len();
                        if m_e == 0 {
                            continue;
                        }
                        let r_start = row_toks.len() as u32;
                        for &(tok, wt) in slice {
                            let r_idx = row_toks.len() as u32;
                            row_toks.push(tok);
                            row_exp.push(local_e);
                            let ts = tok_slot[tok as usize];
                            if ts == u32::MAX {
                                let idx = scatter.len() as u32;
                                tok_slot[tok as usize] = idx;
                                let mut st_entry = DsScatterTok {
                                    tok,
                                    n: 1,
                                    rows: [0; 6],
                                    wts: [0.0; 6],
                                };
                                st_entry.rows[0] = r_idx;
                                st_entry.wts[0] = wt;
                                scatter.push(st_entry);
                            } else {
                                let entry = &mut scatter[ts as usize];
                                let k = entry.n as usize;
                                if k < 6 {
                                    entry.rows[k] = r_idx;
                                    entry.wts[k] = wt;
                                    entry.n += 1;
                                }
                            }
                        }
                        if use_nax_u3 {
                            let mut off = 0usize;
                            while off < m_e {
                                let rem_m = m_e - off;
                                let (mc, tier) = if use_nax_u3_128 && rem_m > 64 {
                                    (rem_m.min(128), 2u8)
                                } else if rem_m > 16 {
                                    (rem_m.min(64), 1u8)
                                } else {
                                    (rem_m, 0u8)
                                };
                                let mut n0 = 0usize;
                                while n0 < inter {
                                    let tile = DsPrefillTile {
                                        exp_idx: local_e,
                                        row_start: r_start + off as u32,
                                        m_count: mc as u32,
                                        n_start: n0 as u32,
                                    };
                                    match tier {
                                        2 => tiles_w13_128.push(tile),
                                        1 => tiles_w13_64.push(tile),
                                        _ => tiles_w13_16.push(tile),
                                    }
                                    n0 += 64;
                                }
                                let mut n0 = 0usize;
                                while n0 < dim {
                                    let tile = DsPrefillTile {
                                        exp_idx: local_e,
                                        row_start: r_start + off as u32,
                                        m_count: mc as u32,
                                        n_start: n0 as u32,
                                    };
                                    match tier {
                                        2 => tiles_w2_128.push(tile),
                                        1 => tiles_w2_64.push(tile),
                                        _ => tiles_w2_16.push(tile),
                                    }
                                    n0 += 64;
                                }
                                off += mc;
                            }
                        } else {
                            let mut off = 0usize;
                            while off < m_e {
                                let mc = (m_e - off).min(8);
                                tiles_simt.push(DsPrefillTile {
                                    exp_idx: local_e,
                                    row_start: r_start + off as u32,
                                    m_count: mc as u32,
                                    n_start: 0,
                                });
                                off += mc;
                            }
                        }
                    }
                    for st_entry in &scatter {
                        tok_slot[st_entry.tok as usize] = u32::MAX;
                    }

                    let ok = unsafe {
                        emlx_ds_v41_prefill_submit_microbatch(
                            handle,
                            guard.pf_ptr,
                            model_desc,
                            layer_desc_ref,
                            slot,
                            stage_slot,
                            planes.as_ptr(),
                            n_exps_p as u32,
                            row_toks.as_ptr(),
                            row_exp.as_ptr(),
                            row_toks.len() as u32,
                            tiles_w13_128.as_ptr(),
                            tiles_w13_128.len() as u32,
                            tiles_w13_64.as_ptr(),
                            tiles_w13_64.len() as u32,
                            tiles_w13_16.as_ptr(),
                            tiles_w13_16.len() as u32,
                            tiles_w2_128.as_ptr(),
                            tiles_w2_128.len() as u32,
                            tiles_w2_64.as_ptr(),
                            tiles_w2_64.len() as u32,
                            tiles_w2_16.as_ptr(),
                            tiles_w2_16.len() as u32,
                            tiles_simt.as_ptr(),
                            tiles_simt.len() as u32,
                            scatter.as_ptr(),
                            scatter.len() as u32,
                            extra_slabs.as_ptr(),
                            extra_slabs.len(),
                            apply_hc_post,
                            err_buf.as_mut_ptr().cast(),
                            err_buf.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(err_buf));
                    }
                    Ok(())
                };

                let mut cur_slot = 0u32;
                let mut resident_slots_used: [bool; 2] = [false, false];
                let any_missing = !pre_batches.is_empty() || !rem_missing_exps.is_empty();

                // 1. Submit ALL resident-hit experts first (0 B SSD read!)
                if !resident_exps.is_empty() {
                    let mut extra_slabs = c
                        .slab_expert_cache()
                        .map(|ro| ro.slab_handles().to_vec())
                        .unwrap_or_default();
                    for l in layers.iter() {
                        if let Some(ref b) = l.experts.resident_buf {
                            extra_slabs.push(b.as_ptr());
                        }
                    }
                    planes_u64.clear();
                    for &eid in &resident_exps {
                        let a = layers[li].experts.table_host[eid];
                        planes_u64.extend_from_slice(&a);
                    }
                    let mut sub_items: Vec<(u32, &[(u32, f32)])> = Vec::new();
                    let mut cur_rows = 0usize;
                    for (local_i, &eid) in resident_exps.iter().enumerate() {
                        let full_b = buckets[eid].as_slice();
                        let mut boff = 0usize;
                        while boff < full_b.len() {
                            let rem_cap = max_mb_rows - cur_rows;
                            if rem_cap == 0 {
                                submit_subbatch(cur_slot, u32::MAX, &planes_u64, resident_exps.len(), &sub_items, &extra_slabs, false, &mut error_buf)?;
                                resident_slots_used[cur_slot as usize] = true;
                                cur_slot ^= 1;
                                sub_items.clear();
                                cur_rows = 0;
                                continue;
                            }
                            let take = (full_b.len() - boff).min(rem_cap);
                            sub_items.push((local_i as u32, &full_b[boff..boff + take]));
                            cur_rows += take;
                            boff += take;
                        }
                    }
                    if !sub_items.is_empty() {
                        let is_last = !any_missing;
                        submit_subbatch(cur_slot, u32::MAX, &planes_u64, resident_exps.len(), &sub_items, &extra_slabs, is_last, &mut error_buf)?;
                        resident_slots_used[cur_slot as usize] = true;
                        cur_slot ^= 1;
                    }
                    let res_u32: Vec<u32> = resident_exps.iter().map(|&e| e as u32).collect();
                    layers[li].experts.touch(c, &res_u32);
                } else if !any_missing {
                    submit_subbatch(cur_slot, u32::MAX, &[], 0, &[], &[], true, &mut error_buf)?;
                    cur_slot ^= 1;
                }

                // 2. Producer-consumer ring over `stage[0..n_stage_slots]`:
                //    Interleaves pre-staged batches (overlapped with attn!) with on-demand
                //    persistent-pool preads into free stage slots so GPU MoE & NVMe pread run
                //    100% CONCURRENTLY with zero serial GPU-wait while SSD sits idle!
                if any_missing {
                    let pls = layer_layouts[li];
                    let po = layer_p_off[li];
                    let es = layer_exp_stride[li];
                    let pe_b = layer_per_exp_bytes[li];
                    let mut primed_any = false;
                    let mut drained_res = false;
                    let mut stage_owner: [Option<u32>; 8] = [None; 8];
                    let mut stage_in_use = [false; 8];

                    let mut ready_q: std::collections::VecDeque<(u32, Vec<usize>)> =
                        std::collections::VecDeque::with_capacity(n_stage_slots);
                    for (si, b) in pre_batches {
                        stage_in_use[si as usize] = true;
                        ready_q.push_back((si, b));
                    }
                    let mut free_stages: std::collections::VecDeque<u32> =
                        std::collections::VecDeque::with_capacity(n_stage_slots);
                    for si in 0..n_stage_slots {
                        if !stage_in_use[si] {
                            free_stages.push_back(si as u32);
                        }
                    }
                    let mut rem_chunks = rem_missing_exps.chunks(mb_exps).peekable();
                    let mut submitted_count = 0usize;

                    while !ready_q.is_empty() || rem_chunks.peek().is_some() {
                        if crate::interrupted() {
                            return Err("interrupted".into());
                        }
                        // Fill a free stage slot BEFORE waiting on GPU whenever we have already
                        // launched >= 1 GPU micro-batch (so NVMe pread overlaps 100% with GPU!)
                        // OR when ready_q is empty!
                        if rem_chunks.peek().is_some() && (ready_q.is_empty() || (submitted_count >= 1 && !free_stages.is_empty())) {
                            let s_idx = if let Some(fs) = free_stages.pop_front() {
                                fs
                            } else {
                                // All stage slots busy: wait on cur_slot to release its stage!
                                let tw = if prof { Some(std::time::Instant::now()) } else { None };
                                let ok = unsafe {
                                    emlx_ds_v41_prefill_wait_slot(
                                        handle,
                                        guard.pf_ptr,
                                        cur_slot,
                                        error_buf.as_mut_ptr().cast(),
                                        error_buf.len(),
                                    )
                                };
                                if let Some(tw) = tw { wait_slot_ns += tw.elapsed().as_nanos(); }
                                if !ok {
                                    return Err(metal_error(&error_buf));
                                }
                                resident_slots_used[cur_slot as usize] = false;
                                for s in 0..n_stage_slots {
                                    if stage_owner[s] == Some(cur_slot) {
                                        stage_owner[s] = None;
                                        free_stages.push_back(s as u32);
                                    }
                                }
                                free_stages.pop_front().unwrap_or(0)
                            };
                            if let Some(ow) = stage_owner[s_idx as usize] {
                                let tw = if prof { Some(std::time::Instant::now()) } else { None };
                                let ok = unsafe {
                                    emlx_ds_v41_prefill_wait_slot(
                                        handle,
                                        guard.pf_ptr,
                                        ow,
                                        error_buf.as_mut_ptr().cast(),
                                        error_buf.len(),
                                    )
                                };
                                if let Some(tw) = tw { wait_slot_ns += tw.elapsed().as_nanos(); }
                                if !ok {
                                    return Err(metal_error(&error_buf));
                                }
                                resident_slots_used[ow as usize] = false;
                                for s in 0..n_stage_slots {
                                    if stage_owner[s] == Some(ow) {
                                        stage_owner[s] = None;
                                        if s != s_idx as usize {
                                            free_stages.push_back(s as u32);
                                        }
                                    }
                                }
                            }
                            let ch = rem_chunks.next().unwrap();
                            let stage_ptr = SendPtr(info.stage_ptrs[s_idx as usize]);
                            let tpr = if prof { Some(std::time::Instant::now()) } else { None };
                            run_read_wave(ch, pls, po, es, stage_ptr)?;
                            if let Some(tpr) = tpr { pread_ns += tpr.elapsed().as_nanos(); }
                            layer_ssd_bytes += ch.len() * pe_b;
                            ready_q.push_back((s_idx, ch.to_vec()));
                        }

                        let Some((s_idx, batch)) = ready_q.pop_front() else {
                            continue;
                        };
                        let is_final_batch = ready_q.is_empty() && rem_chunks.peek().is_none();

                        let tw = if prof { Some(std::time::Instant::now()) } else { None };
                        let ok = unsafe {
                            emlx_ds_v41_prefill_wait_slot(
                                handle,
                                guard.pf_ptr,
                                cur_slot,
                                error_buf.as_mut_ptr().cast(),
                                error_buf.len(),
                            )
                        };
                        if let Some(tw) = tw { wait_slot_ns += tw.elapsed().as_nanos(); }
                        if !ok {
                            return Err(metal_error(&error_buf));
                        }
                        resident_slots_used[cur_slot as usize] = false;
                        for s in 0..n_stage_slots {
                            if stage_owner[s] == Some(cur_slot) {
                                stage_owner[s] = None;
                                free_stages.push_back(s as u32);
                            }
                        }

                        let stage_ptr = SendPtr(info.stage_ptrs[s_idx as usize]);
                        let tsub = if prof { Some(std::time::Instant::now()) } else { None };
                        let stage_gpu = info.stage_gpu_addrs[s_idx as usize];
                        planes_u64.clear();
                        for bi in 0..batch.len() {
                            let base = stage_gpu + (bi * es) as u64;
                            planes_u64.push(base + po[0] as u64);
                            planes_u64.push(base + po[1] as u64);
                            planes_u64.push(base + po[2] as u64);
                        }

                        let mut sub_batches: Vec<Vec<(u32, &[(u32, f32)])>> = Vec::new();
                        let mut cur_items: Vec<(u32, &[(u32, f32)])> = Vec::new();
                        let mut cur_rows = 0usize;
                        for (bi, &eid) in batch.iter().enumerate() {
                            let full_b = buckets[eid].as_slice();
                            let mut boff = 0usize;
                            while boff < full_b.len() {
                                let rem = max_mb_rows - cur_rows;
                                if rem == 0 {
                                    sub_batches.push(std::mem::take(&mut cur_items));
                                    cur_rows = 0;
                                    continue;
                                }
                                let take = (full_b.len() - boff).min(rem);
                                cur_items.push((bi as u32, &full_b[boff..boff + take]));
                                cur_rows += take;
                                boff += take;
                            }
                        }
                        if !cur_items.is_empty() {
                            sub_batches.push(cur_items);
                        }
                        let n_sub = sub_batches.len();
                        for (si, items) in sub_batches.into_iter().enumerate() {
                            let is_very_last = is_final_batch && (si + 1 == n_sub);
                            if si > 0 {
                                cur_slot ^= 1;
                                let ok = unsafe {
                                    emlx_ds_v41_prefill_wait_slot(
                                        handle,
                                        guard.pf_ptr,
                                        cur_slot,
                                        error_buf.as_mut_ptr().cast(),
                                        error_buf.len(),
                                    )
                                };
                                if !ok {
                                    return Err(metal_error(&error_buf));
                                }
                                resident_slots_used[cur_slot as usize] = false;
                                for s in 0..n_stage_slots {
                                    if stage_owner[s] == Some(cur_slot) {
                                        stage_owner[s] = None;
                                        free_stages.push_back(s as u32);
                                    }
                                }
                            }
                            submit_subbatch(cur_slot, s_idx, &planes_u64, batch.len(), &items, &[], is_very_last, &mut error_buf)?;
                        }
                        stage_owner[s_idx as usize] = Some(cur_slot);
                        submitted_count += 1;
                        if let Some(tsub) = tsub { submit_ns += tsub.elapsed().as_nanos(); }

                        let tpm = if prof { Some(std::time::Instant::now()) } else { None };
                        if prime_quota > 0 && layers[li].experts.use_slabs {
                            let any_to_prime = batch.iter().any(|&eid| should_prime[eid]);
                            if any_to_prime {
                                if !drained_res {
                                    for rs in 0..2u32 {
                                        if resident_slots_used[rs as usize] {
                                            let ok = unsafe {
                                                emlx_ds_v41_prefill_wait_slot(
                                                    handle,
                                                    guard.pf_ptr,
                                                    rs,
                                                    error_buf.as_mut_ptr().cast(),
                                                    error_buf.len(),
                                                )
                                            };
                                            if !ok {
                                                return Err(metal_error(&error_buf));
                                            }
                                            resident_slots_used[rs as usize] = false;
                                        }
                                    }
                                    drained_res = true;
                                }
                                let pin_prefix = layer_pin_prefix(&layers[li].experts.names[0]);
                                let _pin_guard = ExpertPinGuard::new(c, &pin_prefix);
                                for (bi, &eid) in batch.iter().enumerate() {
                                    if !should_prime[eid] {
                                        continue;
                                    }
                                    let p0 = unsafe {
                                        std::slice::from_raw_parts(
                                            stage_ptr.0.add(bi * es + po[0]),
                                            pls[0].used_bytes,
                                        )
                                    };
                                    let p1 = unsafe {
                                        std::slice::from_raw_parts(
                                            stage_ptr.0.add(bi * es + po[1]),
                                            pls[1].used_bytes,
                                        )
                                    };
                                    let p2 = unsafe {
                                        std::slice::from_raw_parts(
                                            stage_ptr.0.add(bi * es + po[2]),
                                            pls[2].used_bytes,
                                        )
                                    };
                                    let freq_h = buckets[eid].len().min(u16::MAX as usize) as u16;
                                    let _ = c.insert_preloaded_expert_3_padded(
                                        &layers[li].experts.names,
                                        eid,
                                        [p0, p1, p2],
                                        [pls[0].slab_bytes, pls[1].slab_bytes, pls[2].slab_bytes],
                                        freq_h,
                                        true,
                                    )?;
                                    primed_any = true;
                                }
                            }
                        }
                        if let Some(tpm) = tpm { prime_ns += tpm.elapsed().as_nanos(); }

                        cur_slot ^= 1;
                    }
                    total_ssd_bytes += layer_ssd_bytes;
                    c.record_expert_bytes_read(layer_ssd_bytes);
                    if primed_any {
                        layers[li].experts.last_gens = [u64::MAX; 3];
                    }
                }

                if let Some(tm) = tm {
                    moe_io_ns += tm.elapsed().as_nanos();
                }
            }
            Ok(())
        });
        run_layers_res?;

        // Finalize: wait for final micro-batch, flush newly primed ExpertCache slabs into
        // Metal 4 residency set, compute last-token LM head, and release arena!
        let slabs = self.collect_slabs(c, false);
        let mut out_logits = if run_head && !emit_greedy {
            vec![0.0f32; self.cfg.vocab_size]
        } else {
            Vec::new()
        };
        let mut out_greedy_id = 0u32;
        let pf_take = guard.pf_ptr;
        guard.pf_ptr = ptr::null_mut(); // ownership transfers to `prefill_finish`
        let ok = unsafe {
            emlx_ds_v41_prefill_finish(
                handle,
                pf_take,
                &self.model_desc,
                slabs.as_ptr(),
                slabs.len(),
                run_head,
                emit_greedy,
                if run_head && !emit_greedy { out_logits.as_mut_ptr() } else { ptr::null_mut() },
                if run_head && emit_greedy { &mut out_greedy_id } else { ptr::null_mut() },
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error_buf));
        }

        if let Some(ref mut eng) = self.engram {
            eng.commit_tokens(tokens);
        }
        if capture_main_hidden {
            let tail_len = total_tokens.min(self.cfg.window_size);
            let tail_base = base_pos + (total_tokens - tail_len);
            self.seed_mtp_gpu_direct(c, tail_base, tail_len)?;
        }

        if prof {
            let tot = t_start.unwrap().elapsed().as_secs_f64();
            let gb = total_ssd_bytes as f64 / 1e9;
            let pread_tot_s = (pread_ns + ov_pread_ns) as f64 / 1e9;
            eprintln!(
                "[ds_prefill_sp] pos={base_pos} n={total_tokens} nax={use_nax_u3} tot={tot:.2}s ({:.1} tok/s) attn={:.2}s(eng_io={:.2}s ov_io={:.2}s) moe+io={:.2}s(wait={:.2}s pread={:.2}s sub={:.2}s prime={:.2}s) ssd={gb:.2}GB({:.2} GB/s) res_exp={total_res_exps} miss_exp={total_miss_exps}",
                total_tokens as f64 / tot.max(1e-6),
                attn_ns as f64 / 1e9,
                eng_io_ns as f64 / 1e9,
                ov_pread_ns as f64 / 1e9,
                moe_io_ns as f64 / 1e9,
                wait_slot_ns as f64 / 1e9,
                pread_ns as f64 / 1e9,
                submit_ns as f64 / 1e9,
                prime_ns as f64 / 1e9,
                gb / pread_tot_s.max(1e-6),
            );
        }

        Ok((out_logits, (run_head && emit_greedy).then_some(out_greedy_id)))
    }

    fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        self.flush_pending_mtp_sync(c)?;
        let mut pos = start_pos;
        let total = tokens.len();
        let mtp_on = self.mtp.as_ref().is_some_and(|m| m.active);
        let mut last_logits = Vec::new();
        let mut last_greedy = None;

        // Single-pass layer-by-layer double-buffered NAX 3-bit prefill for prompts >= 256 tokens!
        let sp_min: usize = {
            static SPM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *SPM.get_or_init(|| {
                std::env::var("EMLX_DS_SINGLE_PASS_MIN")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(256)
            })
        };
        let sp_disabled = std::env::var_os("EMLX_DS_NO_SINGLE_PASS").is_some();
        let all_u3_sp = !self.layers.is_empty()
            && self.layers.iter().all(|l| l.experts.expert_kind == 0)
            && c.expert_affine_file_layout(&self.layers[0].experts.names[0]).is_ok();
        let all_jangt_sp = !self.layers.is_empty()
            && self.cfg.dim.is_multiple_of(256)
            && self.cfg.moe_inter_dim.is_multiple_of(256)
            && self.layers.iter().all(|l| {
                l.experts.expert_kind == 5
                    && l.experts.jang_params[0].kind == 1
                    && l.experts.jang_params[1].kind == 1
                    && l.experts.jang_params[2].kind == 1
                    && l.experts.jang_su_bufs[0].is_some()
                    && l.experts.jang_su_bufs[2].is_some()
            });
        let can_single_pass = !sp_disabled
            && total >= sp_min
            && self.cfg.top_k <= 6
            && (all_u3_sp || all_jangt_sp);

        if can_single_pass {
            // Bound transient prefill arena (~120 KiB/tok + 1 GiB staging) to guarantee 0 B swap:
            // up to 32K tokens in 1 pass on 64+ GiB Macs when memory headroom allows, else 16K/8K!
            let host_bytes = crate::server::total_memory_bytes();
            let avail_bytes = crate::server::available_memory_bytes();
            let mega_chunk = if host_bytes >= (56 << 30)
                && (avail_bytes == 0 || avail_bytes >= (12 << 30))
            {
                40960usize
            } else if host_bytes >= (32 << 30) {
                16384usize
            } else {
                8192usize
            };
            for chunk in tokens.chunks(mega_chunk) {
                let chunk_end = pos + chunk.len();
                let is_last = chunk_end == start_pos + total;
                let need_cap = mtp_on && chunk_end + self.cfg.window_size > start_pos + total;
                let (logits, greedy) = self.prefill_single_pass(
                    c,
                    chunk,
                    pos,
                    is_last && (need_logits || emit_greedy),
                    is_last && emit_greedy,
                    need_cap,
                )?;
                if is_last {
                    last_logits = logits;
                    last_greedy = greedy;
                }
                pos = chunk_end;
            }
            return Ok((last_logits, last_greedy));
        }

        let per_exp_bytes: usize = self
            .layers
            .first()
            .map(|l| l.experts.expected_bytes.iter().map(|&b| b as usize).sum())
            .unwrap_or(0);
        let full_layer_bytes = per_exp_bytes.saturating_mul(self.cfg.n_routed_experts);
        let prefill_chunk = v41_prefill_chunk(
            c.expert_cache_budget(),
            full_layer_bytes,
            per_exp_bytes,
            self.cfg.top_k,
        );
        for chunk in tokens.chunks(prefill_chunk) {
            let chunk_end = pos + chunk.len();
            let is_last = chunk_end == start_pos + total;
            // Only capture main_hidden for chunks overlapping the tail `window_size` tokens!
            let need_cap = mtp_on && chunk_end + self.cfg.window_size > start_pos + total;
            let (logits, greedy, _) = self.run_span(
                c,
                chunk,
                pos,
                is_last && (need_logits || emit_greedy),
                is_last && emit_greedy,
                false,
                need_cap,
            )?;
            if let Some(ref mut eng) = self.engram {
                eng.commit_tokens(chunk);
            }
            if need_cap {
                self.seed_mtp_gpu_direct(c, pos, chunk.len())?;
            }
            if is_last {
                last_logits = logits;
                last_greedy = greedy.last().copied();
            }
            pos = chunk_end;
        }
        Ok((last_logits, last_greedy))
    }

    fn propose_mtp(
        &mut self,
        c: &Checkpoint,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        let Some(ref mtp) = self.mtp else { return Ok(Vec::new()) };
        if !mtp.active || max_drafts == 0 || mtp.committed_pos == 0 {
            self.flush_pending_mtp_sync(c)?;
            return Ok(Vec::new());
        }
        let block = self.cfg.dspark_block_size;
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let n_mtp = self.cfg.n_mtp_layers;
        let top_k = self.cfg.dspark_top_k;
        let committed_pos = mtp.committed_pos;
        let has_conf = !mtp.desc.confidence_w_buf.is_null();

        let max_verify = self.cfg.window_size.min(V41_MAX_VERIFY);
        let draft_cap = max_drafts.min(block).min(max_verify.saturating_sub(1));
        if draft_cap == 0 {
            self.flush_pending_mtp_sync(c)?;
            return Ok(Vec::new());
        }

        // Consume deferred post-verify rollback + GPU-direct seed so ALL THREE
        // (rollback + seed + 3-layer grouped MXFP4 MTP draft + Markov + ConfidenceHead)
        // execute in ONE single MTL4 CB with ONE single GPU wait!
        let pending = self.pending_mtp_sync.take();

        // Build draft streams for [anchor_token, noise, noise, noise, noise]
        let mut draft_ids = vec![self.cfg.dspark_noise_token_id; block];
        draft_ids[0] = anchor_token;
        self.build_streams(c, &draft_ids)?;

        let handle = c.gpu()?.handle_ptr();
        let mut status = vec![0u32; n_mtp];
        let mut moe_ids = vec![0u32; n_mtp * block * top_k];
        let mut out_drafts = vec![0u32; block];
        let mut out_confs = vec![0.0f32; block];
        let mut error_buf = [0u8; 2048];
        let mut start_layer = 0usize;
        let mut resume_moe = false;
        let draft_steps = draft_cap as u32;

        let prof_mtp = {
            static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *P.get_or_init(|| std::env::var_os("EMLX_DS_PROFILE").is_some())
        };
        let t_mtp0 = if prof_mtp { Some(std::time::Instant::now()) } else { None };
        let mut mtp_gpu_ns = 0u128;
        let mut mtp_io_ns = 0u128;
        let mut mtp_cbs = 0usize;
        let mut mtp_ml = 0usize;
        let mut mtp_ue = 0usize;

        loop {
            let mut all_mtp_res = true;
            {
                let mtp = self.mtp.as_mut().unwrap();
                for li in start_layer..n_mtp {
                    all_mtp_res &= mtp.layers[li].experts.sync_from_cache(c)?;
                }
            }
            let slabs = self.collect_slabs(c, true);
            let mtp = self.mtp.as_ref().unwrap();
            let mut stop_layer = 0u32;
            let (rb_m, rb_l, rb_sp, rb_k, rb_c, sd_bp, sd_c) =
                if start_layer == 0 && !resume_moe {
                    match pending {
                        Some(p) => (
                            &self.model_desc as *const DsV41ModelDesc,
                            self.layer_descs.as_ptr(),
                            p.rb_start_pos,
                            p.rb_keep,
                            p.rb_count,
                            p.seed_base_pos,
                            p.seed_count,
                        ),
                        None => (ptr::null(), ptr::null(), 0, 0, 0, 0, 0),
                    }
                } else {
                    (ptr::null(), ptr::null(), 0, 0, 0, 0, 0)
                };
            let tg = if prof_mtp { Some(std::time::Instant::now()) } else { None };
            let ok = unsafe {
                emlx_ds_v41_mtp_draft(
                    handle,
                    &mtp.desc,
                    mtp.layer_descs.as_ptr(),
                    start_layer as u32,
                    resume_moe,
                    all_mtp_res,
                    draft_steps,
                    committed_pos as u32,
                    anchor_token,
                    if start_layer == 0 && !resume_moe { self.streams_host.as_ptr() } else { ptr::null() },
                    rb_m,
                    rb_l,
                    rb_sp,
                    rb_k,
                    rb_c,
                    sd_bp,
                    sd_c,
                    slabs.as_ptr(),
                    slabs.len(),
                    &mut stop_layer,
                    status.as_mut_ptr(),
                    moe_ids.as_mut_ptr(),
                    out_drafts.as_mut_ptr(),
                    if has_conf { out_confs.as_mut_ptr() } else { ptr::null_mut() },
                    error_buf.as_mut_ptr().cast(),
                    error_buf.len(),
                )
            };
            if let Some(tg) = tg { mtp_gpu_ns += tg.elapsed().as_nanos(); mtp_cbs += 1; }
            if !ok {
                return Err(metal_error(&error_buf));
            }
            let done_end = if stop_layer == 0 { n_mtp } else { (stop_layer - 1) as usize };
            let touch_start = if resume_moe { start_layer + 1 } else { start_layer };
            {
                let mtp = self.mtp.as_ref().unwrap();
                for li in touch_start..done_end {
                    let slice = &moe_ids[li * block * top_k..(li + 1) * block * top_k];
                    mtp.layers[li].experts.touch(c, slice);
                }
            }
            if stop_layer == 0 {
                break;
            }
            let miss_l = (stop_layer - 1) as usize;
            let slice = &moe_ids[miss_l * block * top_k..(miss_l + 1) * block * top_k];
            let (uniq, hot) = unique_and_hot_experts(slice, self.cfg.dspark_n_routed_experts);
            let tio = if prof_mtp { Some(std::time::Instant::now()) } else { None };
            let pin_prefix = layer_pin_prefix(&self.mtp.as_ref().unwrap().layers[miss_l].experts.names[0]);
            let _pin_guard = ExpertPinGuard::new(c, &pin_prefix);
            self.mtp.as_mut().unwrap().layers[miss_l]
                .experts
                .ensure_loaded(c, &uniq, &hot, true)?;
            drop(_pin_guard);
            if let Some(tio) = tio {
                mtp_io_ns += tio.elapsed().as_nanos();
                mtp_ml += 1;
                mtp_ue += uniq.len();
            }
            start_layer = miss_l;
            resume_moe = true;
        }

        // Dynamic Horizon Clipping via trained `DSparkConfidenceHead`!
        // Stops drafting at the first low-confidence tail token (min 1 draft), eliminating
        // 65%-79% of wasted rejected-draft SSD reads while preserving ~3.3-3.5 tok/pass!
        let mut keep_drafts = draft_cap;
        if has_conf && draft_cap > 1 {
            let exp_budget = c.expert_cache_budget();
            let tau: f32 = {
                static CONF_TAU: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
                CONF_TAU
                    .get_or_init(|| {
                        std::env::var("EMLX_DS_CONF_TAU").ok().and_then(|s| s.parse().ok())
                    })
                    .unwrap_or_else(|| {
                        if exp_budget == 0 || exp_budget >= (220 << 30) {
                            0.0
                        } else if c.is_janght_deepseek_v41() {
                            // JANGHT1.4 has 3.3x smaller experts (~5.6 MiB) +
                            // resident ~6.6ms DSpark MTP: tau=0.45 hits peak TG!
                            0.45
                        } else {
                            0.72
                        }
                    })
            };
            if tau > 0.0 {
                keep_drafts = 1;
                for i in 1..draft_cap {
                    let prob = 1.0f32 / (1.0f32 + (-out_confs[i]).exp());
                    if prob >= tau {
                        keep_drafts = i + 1;
                    } else {
                        break;
                    }
                }
            }
        }
        if prof_mtp {
            let tot = t_mtp0.unwrap().elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[ds_mtp_prof] pos={committed_pos} cap={draft_cap} keep={keep_drafts} tot={tot:.1}ms gpu={:.1}ms(cbs={mtp_cbs}) io={:.1}ms(ml={mtp_ml},ue={mtp_ue})",
                mtp_gpu_ns as f64 / 1e6,
                mtp_io_ns as f64 / 1e6,
            );
        }

        let _ = (dim, hc);
        out_drafts.truncate(keep_drafts);
        Ok(out_drafts)
    }

    fn verify_greedy(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        self.flush_pending_mtp_sync(c)?;
        let max_verify = self.cfg.window_size.min(V41_MAX_VERIFY);
        if tokens.is_empty() || tokens.len() > max_verify {
            return Err(format!(
                "DeepSeek-V4.1 verify window {} exceeds max {max_verify} (window_size={}, V41_MAX_VERIFY={V41_MAX_VERIFY})",
                tokens.len(),
                self.cfg.window_size
            ));
        }
        let mtp_on = self.mtp.as_ref().is_some_and(|m| m.active);
        let (_, target_ids, _) = self.run_span(
            c,
            tokens,
            start_pos,
            true,
            true,
            true,
            mtp_on,
        )?;
        let accepted = target_ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        let emitted = target_ids[..keep].to_vec();

        // Commit ONLY the accepted `[0..keep]` tokens to Engram history!
        if let Some(ref mut eng) = self.engram {
            eng.commit_tokens(&tokens[..keep]);
        }

        if mtp_on {
            // Defer rollback + GPU-direct mtp_seed so the next `propose_mtp` fuses all three
            // into ONE single MTL4 CB (zero extra GPU waits, zero GPU->CPU->GPU memcpy!).
            if let Some(ref mut mtp) = self.mtp {
                mtp.committed_pos = start_pos + keep;
            }
            self.pending_mtp_sync.set(Some(PendingMtpSync {
                rb_start_pos: start_pos as u32,
                rb_keep: keep as u32,
                rb_count: tokens.len() as u32,
                seed_base_pos: start_pos as u32,
                seed_count: keep as u32,
            }));
        } else if keep < tokens.len() {
            let handle = c.gpu()?.handle_ptr();
            let mut error_buf = [0u8; 1024];
            let ok = unsafe {
                emlx_ds_v41_rollback(
                    handle,
                    &self.model_desc,
                    self.layer_descs.as_ptr(),
                    start_pos as u32,
                    keep as u32,
                    tokens.len() as u32,
                    error_buf.as_mut_ptr().cast(),
                    error_buf.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error_buf));
            }
        }
        Ok((emitted, 0))
    }

    fn mutable_state_bufs(&self) -> Vec<*mut c_void> {
        let mut bufs = Vec::new();
        for l in &self.layers {
            bufs.push(l.win_kv_buf.as_ptr());
            if let Some(ref b) = l.win_scales_buf { bufs.push(b.as_ptr()); }
            if let Some(ref b) = l.comp_state_buf { bufs.push(b.as_ptr()); }
        }
        if let Some(ref mtp) = self.mtp {
            for l in &mtp.layers {
                bufs.push(l.win_kv_buf.as_ptr());
                if let Some(ref b) = l.win_scales_buf { bufs.push(b.as_ptr()); }
            }
        }
        bufs
    }

    fn all_kv_bufs(&self) -> Vec<*mut c_void> {
        let mut bufs = self.mutable_state_bufs();
        for l in &self.layers {
            if let Some(ref b) = l.comp_kv_buf { bufs.push(b.as_ptr()); }
            if let Some(ref b) = l.comp_scales_buf { bufs.push(b.as_ptr()); }
            if let Some(ref b) = l.idx_k_buf { bufs.push(b.as_ptr()); }
        }
        bufs
    }

    fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<DeepSeekPromptSnap> {
        self.flush_pending_mtp_sync(c).ok()?;
        let gpu = c.gpu().ok()?;
        let bufs = self.mutable_state_bufs();
        let state_bufs = gpu.clone_buffers(&bufs)?;
        Some(DeepSeekPromptSnap {
            pos,
            state_bufs: Some(state_bufs),
            engram: self.engram.as_ref().map(EngramRuntime::snapshot),
            mtp_committed_pos: self.mtp.as_ref().map_or(0, |m| m.committed_pos),
        })
    }

    fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &DeepSeekPromptSnap) -> bool {
        self.pending_mtp_sync.set(None);
        let Ok(gpu) = c.gpu() else { return false };
        if let Some(ref sb) = snap.state_bufs {
            let bufs = self.mutable_state_bufs();
            if !gpu.restore_buffers(sb, &bufs) {
                return false;
            }
        }
        if let (Some(eng), Some(es)) = (&mut self.engram, &snap.engram) {
            eng.restore(es);
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.committed_pos = snap.mtp_committed_pos;
        }
        true
    }

    fn clone_live(&self, c: &Checkpoint) -> Option<Self> {
        self.flush_pending_mtp_sync(c).ok()?;
        let mut cloned = Self::new(c, self.cfg.clone(), self.max_seq).ok()?;
        let gpu = c.gpu().ok()?;
        let src = self.all_kv_bufs();
        let dst = cloned.all_kv_bufs();
        if src.len() != dst.len() {
            return None;
        }
        let snap = gpu.clone_buffers(&src)?;
        if !gpu.restore_buffers(&snap, &dst) {
            return None;
        }
        if let Some(ref eng) = self.engram {
            cloned.engram = Some(eng.clone_runtime(c, &self.cfg).ok()?);
        }
        if let (Some(src_m), Some(dst_m)) = (&self.mtp, &mut cloned.mtp) {
            dst_m.active = src_m.active;
            dst_m.committed_pos = src_m.committed_pos;
        }
        Some(cloned)
    }
}

// ============================================================================
// DeepSeek-V3 / V3.2 / V4 GPU Execution Engine (Absorbed-Latent MLA + MoE)
// ============================================================================

struct V3LayerState {
    _aux_buf: GpuBuf,
    _w_uk_buf: GpuBuf,
    _w_uv_buf: GpuBuf,
    ckv_cache_buf: GpuBuf,
    ckv_scales_buf: Option<GpuBuf>,
    kpe_cache_buf: GpuBuf,
    experts: Option<LayerExpertBinding>,
    _owned_projs: Vec<Packed>,
}

struct GpuDeepSeekV3 {
    cfg: DeepSeekV3Config,
    max_seq: usize,
    embed_id: usize,
    embed_name: String,
    _inv_freq_buf: GpuBuf,
    _final_norm_buf: GpuBuf,
    _owned_projs: Vec<Packed>,
    layers: Vec<V3LayerState>,
    layer_descs: Vec<DsV3LayerDesc>,
    model_desc: DsV3ModelDesc,
    x_host: Vec<f32>,
    status_host: Vec<u32>,
    moe_ids_host: Vec<u32>,
}

const V3_PREFILL_CHUNK: usize = 128;

/// Dequantize `kv_b_proj` (`[n_heads * (qk_nope + v_dim), kv_rank]`) and split into:
/// - `w_uk`: `[n_heads, kv_rank, qk_nope]` (transposed per head for `q_nope @ W_UK^T` absorption!)
/// - `w_uv`: `[n_heads, v_dim, kv_rank]` (for `o_latent @ W_UV^T` unabsorption!)
fn split_v3_kv_b_proj(
    c: &Checkpoint,
    base: &str,
    n_heads: usize,
    qk_nope: usize,
    v_dim: usize,
    kv_rank: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let total_rows = n_heads * (qk_nope + v_dim);
    let mut w_uk = vec![0.0f32; n_heads * kv_rank * qk_nope];
    let mut w_uv = vec![0.0f32; n_heads * v_dim * kv_rank];
    let mut row_buf = Vec::with_capacity(kv_rank);
    for h in 0..n_heads {
        let base_r = h * (qk_nope + v_dim);
        for d in 0..qk_nope {
            row_buf.clear();
            c.row_into(base, base_r + d, &mut row_buf)?;
            for r in 0..kv_rank {
                w_uk[(h * kv_rank + r) * qk_nope + d] = row_buf[r];
            }
        }
        for v in 0..v_dim {
            row_buf.clear();
            c.row_into(base, base_r + qk_nope + v, &mut row_buf)?;
            let dst = &mut w_uv[(h * v_dim + v) * kv_rank..(h * v_dim + v + 1) * kv_rank];
            dst.copy_from_slice(&row_buf[..kv_rank]);
        }
    }
    let _ = total_rows;
    Ok((w_uk, w_uv))
}

impl GpuDeepSeekV3 {
    fn new(c: &Checkpoint, cfg: DeepSeekV3Config, max_seq: usize) -> Result<Self, String> {
        let gpu = c.gpu()?;
        let handle = gpu.handle_ptr();
        let kv_mode = c.kv_cache();
        let kv_eb = kv_elem_bytes(kv_mode);
        let pfx = &cfg.prefix;

        let embed_name = format!("{pfx}embed_tokens");
        let embed_id = c
            .matrix_entry_id(&embed_name)
            .ok_or_else(|| format!("missing {embed_name}.weight"))?;
        let mut model_owned = Vec::new();
        let lm_head = load_proj(c, &cfg.head_name, &mut model_owned)?;

        let inv_f = compute_v41_inv_freq(
            cfg.qk_rope,
            cfg.original_seq_len,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let inv_freq_buf = GpuBuf::upload_f32(handle, &inv_f)?;
        let final_norm_buf = GpuBuf::upload_f32(handle, &c.values(&format!("{pfx}norm.weight"))?)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut layer_descs = Vec::with_capacity(cfg.n_layers);

        for li in 0..cfg.n_layers {
            let lp = format!("{pfx}layers.{li}");
            let is_moe = li >= cfg.first_k_dense_replace && cfg.n_routed_experts > 0;

            let mut aux = Vec::<f32>::new();
            let mut push_aux = |vals: &[f32]| -> u32 {
                let off = aux.len() as u32;
                aux.extend_from_slice(vals);
                off
            };
            let input_norm_off = push_aux(&c.values(&format!("{lp}.input_layernorm.weight"))?);
            let q_norm_off = if cfg.q_lora_rank > 0 {
                push_aux(&c.values(&format!("{lp}.self_attn.q_a_layernorm.weight"))?)
            } else {
                0
            };
            let kv_norm_off = push_aux(&c.values(&format!("{lp}.self_attn.kv_a_layernorm.weight"))?);
            let post_norm_off = push_aux(&c.values(&format!("{lp}.post_attention_layernorm.weight"))?);
            let (gate_bias_off, has_gate_bias) = if is_moe {
                let b_key = if c.has(&format!("{lp}.mlp.gate.e_score_correction_bias")) {
                    Some(format!("{lp}.mlp.gate.e_score_correction_bias"))
                } else if c.has(&format!("{lp}.mlp.gate.bias")) {
                    Some(format!("{lp}.mlp.gate.bias"))
                } else {
                    None
                };
                if let Some(bk) = b_key {
                    (push_aux(&c.values(&bk)?), 1u32)
                } else {
                    (0u32, 0u32)
                }
            } else {
                (0u32, 0u32)
            };
            let aux_buf = GpuBuf::upload_f32(handle, &aux)?;

            let mut owned_projs = Vec::new();
            let (q_a, q_b, has_q_lora) = if cfg.q_lora_rank > 0 {
                (
                    load_proj(c, &format!("{lp}.self_attn.q_a_proj"), &mut owned_projs)?,
                    load_proj(c, &format!("{lp}.self_attn.q_b_proj"), &mut owned_projs)?,
                    1u32,
                )
            } else {
                (
                    NativeProjection::zeroed(),
                    load_proj(c, &format!("{lp}.self_attn.q_proj"), &mut owned_projs)?,
                    0u32,
                )
            };
            let kv_a = load_proj(c, &format!("{lp}.self_attn.kv_a_proj_with_mqa"), &mut owned_projs)?;
            let o_proj = load_proj(c, &format!("{lp}.self_attn.o_proj"), &mut owned_projs)?;
            let (w_uk_vals, w_uv_vals) = split_v3_kv_b_proj(
                c,
                &format!("{lp}.self_attn.kv_b_proj"),
                cfg.n_heads,
                cfg.qk_nope,
                cfg.v_dim,
                cfg.kv_rank,
            )?;
            let w_uk_buf = GpuBuf::upload_f32(handle, &w_uk_vals)?;
            let w_uv_buf = GpuBuf::upload_f32(handle, &w_uv_vals)?;

            // Compressed-latent MLA KV cache: ONLY [max_seq, kv_rank] + [max_seq, qk_rope]!
            let ckv_cache_buf = GpuBuf::alloc(handle, max_seq * cfg.kv_rank * kv_eb, true)?;
            let ckv_scales_buf = if kv_mode == KvCacheMode::Int8 {
                Some(GpuBuf::alloc(handle, max_seq * 4, true)?)
            } else {
                None
            };
            let kpe_eb = if kv_mode == KvCacheMode::Fp32 { 4 } else { 2 };
            let kpe_cache_buf = GpuBuf::alloc(handle, max_seq * cfg.qk_rope * kpe_eb, true)?;

            let (dense_w1, dense_w3, dense_w2, gate, sh_w1, sh_w3, sh_w2, has_shared, experts) =
                if !is_moe {
                    (
                        load_proj(c, &format!("{lp}.mlp.gate_proj"), &mut owned_projs)?,
                        load_proj(c, &format!("{lp}.mlp.up_proj"), &mut owned_projs)?,
                        load_proj(c, &format!("{lp}.mlp.down_proj"), &mut owned_projs)?,
                        NativeProjection::zeroed(),
                        NativeProjection::zeroed(),
                        NativeProjection::zeroed(),
                        NativeProjection::zeroed(),
                        0u32,
                        None,
                    )
                } else {
                    let g = load_proj(c, &format!("{lp}.mlp.gate"), &mut owned_projs)?;
                    let has_sh = cfg.n_shared_experts > 0
                        && c.has_matrix(&format!("{lp}.mlp.shared_experts.gate_proj"));
                    let (sw1, sw3, sw2) = if has_sh {
                        (
                            load_proj(c, &format!("{lp}.mlp.shared_experts.gate_proj"), &mut owned_projs)?,
                            load_proj(c, &format!("{lp}.mlp.shared_experts.up_proj"), &mut owned_projs)?,
                            load_proj(c, &format!("{lp}.mlp.shared_experts.down_proj"), &mut owned_projs)?,
                        )
                    } else {
                        (NativeProjection::zeroed(), NativeProjection::zeroed(), NativeProjection::zeroed())
                    };
                    let exp_names = if c.has_matrix(&format!("{lp}.mlp.switch_mlp.gate_proj")) {
                        [
                            format!("{lp}.mlp.switch_mlp.gate_proj"),
                            format!("{lp}.mlp.switch_mlp.up_proj"),
                            format!("{lp}.mlp.switch_mlp.down_proj"),
                        ]
                    } else {
                        [
                            format!("{lp}.mlp.experts.gate_proj"),
                            format!("{lp}.mlp.experts.up_proj"),
                            format!("{lp}.mlp.experts.down_proj"),
                        ]
                    };
                    let binding = LayerExpertBinding::new(c, handle, exp_names, cfg.n_routed_experts)?;
                    (
                        NativeProjection::zeroed(),
                        NativeProjection::zeroed(),
                        NativeProjection::zeroed(),
                        g,
                        sw1,
                        sw3,
                        sw2,
                        has_sh as u32,
                        Some(binding),
                    )
                };

            let desc = DsV3LayerDesc {
                is_moe: is_moe as u32,
                expert_kind: experts.as_ref().map_or(0, |e| e.expert_kind),
                has_shared_expert: has_shared,
                has_q_lora,
                aux_buf: aux_buf.as_ptr(),
                input_norm_off,
                q_norm_off,
                kv_norm_off,
                post_norm_off,
                gate_bias_off,
                has_gate_bias,
                pad0: 0,
                pad1: 0,
                w_uk_buf: w_uk_buf.as_ptr(),
                w_uv_buf: w_uv_buf.as_ptr(),
                ckv_cache_buf: ckv_cache_buf.as_ptr(),
                ckv_scales_buf: ckv_scales_buf.as_ref().map_or(ptr::null_mut(), GpuBuf::as_ptr),
                kpe_cache_buf: kpe_cache_buf.as_ptr(),
                expert_table_buf: experts.as_ref().map_or(ptr::null_mut(), |e| e.table_buf.as_ptr()),
                q_a,
                q_b,
                kv_a,
                o_proj,
                dense_w1,
                dense_w3,
                dense_w2,
                gate,
                sh_w1,
                sh_w3,
                sh_w2,
            };
            layer_descs.push(desc);
            layers.push(V3LayerState {
                _aux_buf: aux_buf,
                _w_uk_buf: w_uk_buf,
                _w_uv_buf: w_uv_buf,
                ckv_cache_buf,
                ckv_scales_buf,
                kpe_cache_buf,
                experts,
                _owned_projs: owned_projs,
            });
        }

        let model_desc = DsV3ModelDesc {
            dim: cfg.dim as u32,
            n_heads: cfg.n_heads as u32,
            qk_nope: cfg.qk_nope as u32,
            qk_rope: cfg.qk_rope as u32,
            v_dim: cfg.v_dim as u32,
            kv_rank: cfg.kv_rank as u32,
            q_lora_rank: cfg.q_lora_rank as u32,
            dense_inter: cfg.dense_inter as u32,
            moe_inter: cfg.moe_inter as u32,
            n_experts: cfg.n_routed_experts as u32,
            top_k: cfg.top_k as u32,
            n_group: cfg.n_group as u32,
            topk_group: cfg.topk_group as u32,
            vocab: cfg.vocab_size as u32,
            score_func: cfg.score_func,
            norm_topk: cfg.norm_topk_prob as u32,
            kv_mode: kv_mode_code(kv_mode),
            n_layers: cfg.n_layers as u32,
            pad0: 0,
            pad1: 0,
            norm_eps: cfg.norm_eps,
            attn_scale: cfg.attn_scale,
            route_scale: cfg.route_scale,
            swiglu_limit: 0.0, // standard unclamped SwiGLU for DeepSeek-V3!
            inv_freq_buf: inv_freq_buf.as_ptr(),
            final_norm_buf: final_norm_buf.as_ptr(),
            lm_head,
        };

        Ok(Self {
            cfg,
            max_seq,
            embed_id,
            embed_name,
            _inv_freq_buf: inv_freq_buf,
            _final_norm_buf: final_norm_buf,
            _owned_projs: model_owned,
            layers,
            layer_descs,
            model_desc,
            x_host: Vec::new(),
            status_host: Vec::new(),
            moe_ids_host: Vec::new(),
        })
    }

    fn collect_slabs(&self, c: &Checkpoint) -> Vec<*mut c_void> {
        let mut slabs = c
            .slab_expert_cache()
            .map(|ro| ro.slab_handles().to_vec())
            .unwrap_or_default();
        for l in &self.layers {
            if let Some(ref e) = l.experts {
                if let Some(ref b) = e.resident_buf {
                    slabs.push(b.as_ptr());
                }
            }
        }
        slabs
    }

    fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let handle = c.gpu()?.handle_ptr();
        let n_layers = self.cfg.n_layers;
        let top_k = self.cfg.top_k;
        let mut pos = start_pos;
        let total = tokens.len();
        let mut out_logits = Vec::new();
        let mut out_greedy = None;

        for chunk in tokens.chunks(V3_PREFILL_CHUNK) {
            let count = chunk.len();
            let is_last = pos + count == start_pos + total;
            self.x_host.clear();
            self.x_host.reserve(count * self.cfg.dim);
            for &tok in chunk {
                c.row_into_by_id(self.embed_id, &self.embed_name, tok as usize, &mut self.x_host)?;
            }
            self.status_host.resize(n_layers, 0);
            self.moe_ids_host.resize(n_layers * count * top_k.max(1), 0);
            let mut logits = if is_last && need_logits && !emit_greedy {
                vec![0.0f32; self.cfg.vocab_size]
            } else {
                Vec::new()
            };
            let mut greedy = if is_last && emit_greedy {
                vec![0u32; count]
            } else {
                Vec::new()
            };

            let mut start_layer = 0usize;
            let mut resume_moe = false;
            let mut error_buf = [0u8; 2048];
            loop {
                for li in start_layer..n_layers {
                    if let Some(ref mut exp) = self.layers[li].experts {
                        let _ = exp.sync_from_cache(c)?;
                    }
                }
                let slabs = self.collect_slabs(c);
                let mut stop_layer = 0u32;
                let ok = unsafe {
                    emlx_ds_v3_forward(
                        handle,
                        &self.model_desc,
                        self.layer_descs.as_ptr(),
                        start_layer as u32,
                        resume_moe,
                        pos as u32,
                        count as u32,
                        if start_layer == 0 && !resume_moe { self.x_host.as_ptr() } else { ptr::null() },
                        slabs.as_ptr(),
                        slabs.len(),
                        is_last && (need_logits || emit_greedy),
                        is_last && emit_greedy,
                        &mut stop_layer,
                        self.status_host.as_mut_ptr(),
                        self.moe_ids_host.as_mut_ptr(),
                        if is_last && need_logits && !emit_greedy { logits.as_mut_ptr() } else { ptr::null_mut() },
                        if is_last && emit_greedy { greedy.as_mut_ptr() } else { ptr::null_mut() },
                        error_buf.as_mut_ptr().cast(),
                        error_buf.len(),
                    )
                };
                if !ok {
                    return Err(metal_error(&error_buf));
                }
                let done_end = if stop_layer == 0 { n_layers } else { (stop_layer - 1) as usize };
                let touch_start = if resume_moe { start_layer + 1 } else { start_layer };
                for li in touch_start..done_end {
                    if let Some(ref exp) = self.layers[li].experts {
                        let slice = &self.moe_ids_host[li * count * top_k..(li + 1) * count * top_k];
                        exp.touch(c, slice);
                    }
                }
                if stop_layer == 0 {
                    break;
                }
                let miss_l = (stop_layer - 1) as usize;
                let slice = &self.moe_ids_host[miss_l * count * top_k..(miss_l + 1) * count * top_k];
                let (uniq, hot) = unique_and_hot_experts(slice, self.cfg.n_routed_experts);
                if let Some(ref mut exp) = self.layers[miss_l].experts {
                    let pin_prefix = layer_pin_prefix(&exp.names[0]);
                    let _pin_guard = ExpertPinGuard::new(c, &pin_prefix);
                    exp.ensure_loaded(c, &uniq, &hot, true)?;
                }
                start_layer = miss_l;
                resume_moe = true;
            }
            if is_last {
                out_logits = logits;
                out_greedy = greedy.last().copied();
            }
            pos += count;
        }
        Ok((out_logits, out_greedy))
    }

    fn all_kv_bufs(&self) -> Vec<*mut c_void> {
        let mut bufs = Vec::new();
        for l in &self.layers {
            bufs.push(l.ckv_cache_buf.as_ptr());
            if let Some(ref b) = l.ckv_scales_buf { bufs.push(b.as_ptr()); }
            bufs.push(l.kpe_cache_buf.as_ptr());
        }
        bufs
    }

    fn clone_live(&self, c: &Checkpoint) -> Option<Self> {
        let cloned = Self::new(c, self.cfg.clone(), self.max_seq).ok()?;
        let gpu = c.gpu().ok()?;
        let src = self.all_kv_bufs();
        let dst = cloned.all_kv_bufs();
        let snap = gpu.clone_buffers(&src)?;
        if !gpu.restore_buffers(&snap, &dst) {
            return None;
        }
        Some(cloned)
    }
}

fn unique_and_hot_experts(ids: &[u32], n_experts: usize) -> (Vec<u32>, Vec<u32>) {
    let mut counts = vec![0u32; n_experts];
    for &id in ids {
        if (id as usize) < n_experts {
            counts[id as usize] += 1;
        }
    }
    let mut uniq = Vec::new();
    let mut hot = Vec::new();
    for (e, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
            uniq.push(e as u32);
            if cnt >= 2 {
                hot.push(e as u32);
            }
        }
    }
    (uniq, hot)
}

// ============================================================================
// Unified `DeepSeek` Decoder Wrapper (used by src/decoder.rs)
// ============================================================================

pub(crate) struct DeepSeekPromptSnap {
    pub(crate) pos: usize,
    state_bufs: Option<BufferSnapshot>,
    engram: Option<EngramSnap>,
    mtp_committed_pos: usize,
}

enum DeepSeekEngine {
    V41(Box<GpuDeepSeekV41>),
    V3(Box<GpuDeepSeekV3>),
}

pub(crate) struct DeepSeek {
    engine: DeepSeekEngine,
    vocab: usize,
    limit: usize,
    head_name: String,
}

impl DeepSeek {
    pub(crate) fn new(c: &Checkpoint, max_model_len: Option<usize>) -> Result<Self, String> {
        let t = c.text();
        let kind = t["model_type"].as_str().unwrap_or("");
        let is_v41 = matches!(kind, "deepseek_v41" | "deepseek_v41_text")
            || matches!(
                c.config_model_type(),
                Some("deepseek_v41" | "deepseek_v41_text")
            );
        if is_v41 {
            let cfg = DeepSeekV41Config::parse(c)?;
            let default_cap = 32768.min(cfg.max_position_embeddings);
            let max_seq = max_model_len.unwrap_or(default_cap).min(cfg.max_position_embeddings);
            let vocab = cfg.vocab_size;
            let head_name = format!("{}head", cfg.prefix);
            let gpu = GpuDeepSeekV41::new(c, cfg, max_seq)?;
            Ok(Self {
                engine: DeepSeekEngine::V41(Box::new(gpu)),
                vocab,
                limit: max_seq,
                head_name,
            })
        } else {
            let cfg = DeepSeekV3Config::parse(c)?;
            let default_cap = 32768.min(cfg.max_position_embeddings);
            let max_seq = max_model_len.unwrap_or(default_cap).min(cfg.max_position_embeddings);
            let vocab = cfg.vocab_size;
            let head_name = cfg.head_name.clone();
            let gpu = GpuDeepSeekV3::new(c, cfg, max_seq)?;
            Ok(Self {
                engine: DeepSeekEngine::V3(Box::new(gpu)),
                vocab,
                limit: max_seq,
                head_name,
            })
        }
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn head_base(&self) -> &str {
        &self.head_name
    }

    pub(crate) fn can_verify(&self) -> bool {
        matches!(self.engine, DeepSeekEngine::V41(_))
    }

    pub(crate) fn has_mtp(&self) -> bool {
        match &self.engine {
            DeepSeekEngine::V41(g) => g.mtp.is_some(),
            DeepSeekEngine::V3(_) => false,
        }
    }

    pub(crate) fn enable_mtp(&mut self) {
        if let DeepSeekEngine::V41(g) = &mut self.engine {
            if let Some(ref mut m) = g.mtp {
                m.active = true;
            }
        }
    }

    pub(crate) fn propose_mtp(
        &mut self,
        c: &Checkpoint,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        match &mut self.engine {
            DeepSeekEngine::V41(g) => g.propose_mtp(c, anchor_token, max_drafts),
            DeepSeekEngine::V3(_) => Ok(Vec::new()),
        }
    }

    pub(crate) fn verify_greedy(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        match &mut self.engine {
            DeepSeekEngine::V41(g) => g.verify_greedy(c, tokens, start_pos),
            DeepSeekEngine::V3(_) => Err("DeepSeek-V3 speculative verify unsupported".into()),
        }
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        match &mut self.engine {
            DeepSeekEngine::V41(g) => g.forward_tokens(c, tokens, start_pos, need_logits, emit_greedy),
            DeepSeekEngine::V3(g) => g.forward_tokens(c, tokens, start_pos, need_logits, emit_greedy),
        }
    }

    pub(crate) fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<DeepSeekPromptSnap> {
        match &self.engine {
            DeepSeekEngine::V41(g) => g.snapshot_prompt(c, pos),
            // DeepSeek-V3 KV cache is strictly append-only (linear positions), so position rewind is O(1) free!
            DeepSeekEngine::V3(_) => Some(DeepSeekPromptSnap {
                pos,
                state_bufs: None,
                engram: None,
                mtp_committed_pos: 0,
            }),
        }
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &DeepSeekPromptSnap) -> bool {
        match &mut self.engine {
            DeepSeekEngine::V41(g) => g.restore_prompt_snapshot(c, snap),
            DeepSeekEngine::V3(_) => true,
        }
    }

    pub(crate) fn clone_live(&self, c: &Checkpoint) -> Option<Self> {
        let engine = match &self.engine {
            DeepSeekEngine::V41(g) => DeepSeekEngine::V41(Box::new(g.clone_live(c)?)),
            DeepSeekEngine::V3(g) => DeepSeekEngine::V3(Box::new(g.clone_live(c)?)),
        };
        Some(Self {
            engine,
            vocab: self.vocab,
            limit: self.limit,
            head_name: self.head_name.clone(),
        })
    }
}

// ============================================================================
// Pure-CPU Reference Oracle for DeepSeek-V4.1 & DeepSeek-V3 (for tests/deepseek.rs!)
// ============================================================================

pub mod oracle {
    //! Reference pure-CPU F32 implementations of DeepSeek-V4.1 and DeepSeek-V3 forward passes
    //! used by `tests/deepseek.rs` to verify exact mathematical parity of all Metal kernels!
    use super::*;

    fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(&v, &wt)| v * inv * wt).collect()
    }

    fn apply_rope(v: &mut [f32], rope_dim: usize, pos: usize, inv_freq: &[f32], inverse: bool) {
        let hd = v.len();
        let off = hd - rope_dim;
        for i in 0..(rope_dim / 2) {
            let theta = (pos as f32) * inv_freq[i];
            let c = theta.cos();
            let s = if inverse { -theta.sin() } else { theta.sin() };
            let a = v[off + 2 * i];
            let b = v[off + 2 * i + 1];
            v[off + 2 * i] = a * c - b * s;
            v[off + 2 * i + 1] = a * s + b * c;
        }
    }

    fn clamped_swiglu(g: f32, u: f32, limit: f32) -> f32 {
        let gc = if limit > 0.0 { g.min(limit) } else { g };
        let uc = if limit > 0.0 { u.clamp(-limit, limit) } else { u };
        (gc / (1.0 + (-gc).exp())) * uc
    }

    fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            out[r] = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
        }
        out
    }

    fn hc_mixes(
        streams: &[f32],
        hc_mult: usize,
        dim: usize,
        fn_w: &[f32],
        base: &[f32],
        scale: &[f32],
        iters: usize,
        hc_eps: f32,
        norm_eps: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let total = hc_mult * dim;
        let ms: f32 = streams.iter().map(|&v| v * v).sum::<f32>() / (total as f32);
        let rsqrt = 1.0 / (ms + norm_eps).sqrt();
        let m_rows = (2 + hc_mult) * hc_mult;
        let raw = matvec_f32(fn_w, m_rows, total, streams);
        let mut pre = vec![0.0f32; hc_mult];
        let mut post = vec![0.0f32; hc_mult];
        let mut comb = vec![0.0f32; hc_mult * hc_mult];
        for i in 0..hc_mult {
            let p = raw[i] * rsqrt * scale[0] + base[i];
            pre[i] = 1.0 / (1.0 + (-p).exp()) + hc_eps;
            let q = raw[hc_mult + i] * rsqrt * scale[1] + base[hc_mult + i];
            post[i] = 2.0 / (1.0 + (-q).exp());
        }
        for r in 0..hc_mult {
            let mut rmax = f32::NEG_INFINITY;
            for c in 0..hc_mult {
                let v = raw[2 * hc_mult + r * hc_mult + c] * rsqrt * scale[2]
                    + base[2 * hc_mult + r * hc_mult + c];
                comb[r * hc_mult + c] = v;
                rmax = rmax.max(v);
            }
            let mut rsum = 0.0f32;
            for c in 0..hc_mult {
                let e = (comb[r * hc_mult + c] - rmax).exp();
                comb[r * hc_mult + c] = e;
                rsum += e;
            }
            for c in 0..hc_mult {
                comb[r * hc_mult + c] = comb[r * hc_mult + c] / rsum + hc_eps;
            }
        }
        // Step 0 col norm
        for c in 0..hc_mult {
            let s: f32 = (0..hc_mult).map(|r| comb[r * hc_mult + c]).sum();
            for r in 0..hc_mult {
                comb[r * hc_mult + c] /= s + hc_eps;
            }
        }
        for _ in 1..iters {
            for r in 0..hc_mult {
                let s: f32 = (0..hc_mult).map(|c| comb[r * hc_mult + c]).sum();
                for c in 0..hc_mult {
                    comb[r * hc_mult + c] /= s + hc_eps;
                }
            }
            for c in 0..hc_mult {
                let s: f32 = (0..hc_mult).map(|r| comb[r * hc_mult + c]).sum();
                for r in 0..hc_mult {
                    comb[r * hc_mult + c] /= s + hc_eps;
                }
            }
        }
        (pre, post, comb)
    }

    fn hc_pre(streams: &[f32], pre: &[f32], hc_mult: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; dim];
        for k in 0..hc_mult {
            let pk = pre[k];
            for d in 0..dim {
                out[d] += pk * streams[k * dim + d];
            }
        }
        out
    }

    fn hc_post(streams: &mut [f32], sub: &[f32], post: &[f32], comb: &[f32], hc_mult: usize, dim: usize) {
        let old = streams.to_vec();
        for k in 0..hc_mult {
            for d in 0..dim {
                let mut acc = post[k] * sub[d];
                for j in 0..hc_mult {
                    acc += comb[j * hc_mult + k] * old[j * dim + d];
                }
                streams[k * dim + d] = acc;
            }
        }
    }

    /// Reference DeepSeek-V4.1 CPU forward over a whole prompt `tokens` (returns final token logits!).
    /// Reads all weights directly from `Checkpoint` (dequantizing via `Checkpoint::linear`/`row`/`values`),
    /// giving an independent mathematical oracle for verifying our single-CB Metal 4.1 & 3.2 engines!
    pub fn forward_v41_cpu(c: &Checkpoint, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let cfg = DeepSeekV41Config::parse(c)?;
        let pfx = &cfg.prefix;
        let dim = cfg.dim;
        let hc = cfg.hc_mult;
        let nh = cfg.n_heads;
        let hd = cfg.head_dim;
        let rd = cfg.rope_dim;
        let group_in = (nh / cfg.o_groups) * hd;

        let base_inv = compute_v41_inv_freq(rd, 0, cfg.rope_theta, 1.0, cfg.beta_fast, cfg.beta_slow);
        let comp_inv = compute_v41_inv_freq(
            rd,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );

        let mut engram = EngramRuntime::new(c, &cfg)?;
        let mut win_kv: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];
        let mut comp_kv: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];
        let mut idx_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];
        let mut comp_buf_kv: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];
        let mut comp_buf_sc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];

        let mut last_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let emb = c.row(&format!("{pfx}embed"), tok as usize)?;
            let mut streams = Vec::with_capacity(hc * dim);
            for _ in 0..hc {
                streams.extend_from_slice(&emb);
            }
            let mut pre_mix = vec![0.0f32; hc];
            pre_mix[0] = 1.0;

            let engram_vecs = match &mut engram {
                Some(e) => {
                    let v = e.lookup_for_tokens(&[tok])?;
                    e.commit_tokens(&[tok]);
                    v
                }
                None => Vec::new(),
            };

            let mut active_kv_src: Option<usize> = None;
            let mut active_topk: Vec<usize> = Vec::new();
            let mut active_cand: Option<Vec<bool>> = None;

            for li in 0..cfg.n_layers {
                let lp = format!("{pfx}layers.{li}");
                let ratio = cfg.compress_ratios.get(li).copied().unwrap_or(0);
                let is_kv_src = ratio > 0 && cfg.kv_source_layers.contains(&li);
                let is_idx_src = ratio > 0 && cfg.index_source_layers.contains(&li);
                let is_cand_src = cfg.candidate_source_layer >= 0 && li == cfg.candidate_source_layer as usize;
                let uses_cand = cfg.candidate_source_layer >= 0 && li > cfg.candidate_source_layer as usize;
                let inv_f = if ratio > 0 { &comp_inv } else { &base_inv };

                // 1. Engram
                if let Some(ei) = cfg.engram_layer_ids.iter().position(|&id| id == li) {
                    let kv = c.linear(&format!("{lp}.engram.wkv"), &engram_vecs[ei])?;
                    let qw = c.values(&format!("{lp}.engram.q_weight"))?;
                    let kw = c.values(&format!("{lp}.engram.k_weight"))?;
                    let val = &kv[hc * dim..];
                    for k in 0..hc {
                        let hs = &streams[k * dim..(k + 1) * dim];
                        let ks = &kv[k * dim..(k + 1) * dim];
                        let h_ms: f32 = hs.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                        let k_ms: f32 = ks.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                        let rstd = 1.0 / (h_ms + cfg.norm_eps).sqrt() / (k_ms + cfg.norm_eps).sqrt();
                        let dot: f32 = (0..dim)
                            .map(|d| hs[d] * qw[k * dim + d] * kw[k * dim + d] * ks[d])
                            .sum::<f32>()
                            * rstd
                            * (dim as f32).powf(-0.5);
                        let sg = dot.abs().max(1e-6).sqrt().copysign(dot);
                        let gate = 1.0 / (1.0 + (-sg).exp());
                        for d in 0..dim {
                            streams[k * dim + d] += gate * val[d];
                        }
                    }
                }

                // 2. Attention HC mixes + pre-collapse + norm
                let hc_afn = c.values(&format!("{lp}.hc_attn_fn"))?;
                let hc_abase = c.values(&format!("{lp}.hc_attn_base"))?;
                let hc_ascale = c.values(&format!("{lp}.hc_attn_scale"))?;
                let (attn_pre, attn_post, attn_comb) = hc_mixes(
                    &streams, hc, dim, &hc_afn, &hc_abase, &hc_ascale,
                    cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.norm_eps,
                );
                let x_in = hc_pre(&streams, &pre_mix, hc, dim);
                let x_norm = rms_norm(&x_in, &c.values(&format!("{lp}.attn_norm.weight"))?, cfg.norm_eps);

                // 3. Q & Window KV
                let qr = rms_norm(
                    &c.linear(&format!("{lp}.attn.wq_a"), &x_norm)?,
                    &c.values(&format!("{lp}.attn.q_norm.weight"))?,
                    cfg.norm_eps,
                );
                let mut q = c.linear(&format!("{lp}.attn.wq_b"), &qr)?;
                for h in 0..nh {
                    apply_rope(&mut q[h * hd..(h + 1) * hd], rd, pos, inv_f, false);
                }
                let mut wkv = rms_norm(
                    &c.linear(&format!("{lp}.attn.wkv"), &x_norm)?,
                    &c.values(&format!("{lp}.attn.kv_norm.weight"))?,
                    cfg.norm_eps,
                );
                apply_rope(&mut wkv, rd, pos, inv_f, false);
                win_kv[li].push(wkv);

                // 4. Compressor + Indexer
                if is_kv_src {
                    active_kv_src = Some(li);
                    let ckv_raw = c.linear(&format!("{lp}.attn.compressor.wkv"), &x_norm)?;
                    let cnorm = c.values(&format!("{lp}.attn.compressor.norm.weight"))?;
                    let latent_opt = if ratio == 1 {
                        Some(rms_norm(&ckv_raw, &cnorm, cfg.norm_eps))
                    } else {
                        let csc_raw = c.linear(&format!("{lp}.attn.compressor.wgate"), &x_norm)?;
                        comp_buf_kv[li].push(ckv_raw);
                        comp_buf_sc[li].push(csc_raw);
                        if comp_buf_kv[li].len() == ratio {
                            let mut pooled = vec![0.0f32; hd];
                            for d in 0..hd {
                                let mx = (0..ratio)
                                    .map(|r| comp_buf_sc[li][r][d])
                                    .fold(f32::NEG_INFINITY, f32::max);
                                let mut den = 0.0f32;
                                let mut num = 0.0f32;
                                for r in 0..ratio {
                                    let w = (comp_buf_sc[li][r][d] - mx).exp();
                                    den += w;
                                    num += w * comp_buf_kv[li][r][d];
                                }
                                pooled[d] = num / den;
                            }
                            comp_buf_kv[li].clear();
                            comp_buf_sc[li].clear();
                            Some(rms_norm(&pooled, &cnorm, cfg.norm_eps))
                        } else {
                            None
                        }
                    };
                    if let Some(mut lat) = latent_opt {
                        let g_idx = comp_kv[li].len();
                        let g_pos = g_idx * ratio;
                        if is_idx_src {
                            let mut ik = rms_norm(
                                &c.linear(&format!("{lp}.attn.indexer.wk"), &lat)?,
                                &c.values(&format!("{lp}.attn.indexer.k_norm.weight"))?,
                                cfg.norm_eps,
                            );
                            apply_rope(&mut ik, rd, g_pos, inv_f, false);
                            idx_k[li].push(ik);
                        }
                        apply_rope(&mut lat, rd, g_pos, inv_f, false);
                        comp_kv[li].push(lat);
                    }
                }

                let clen = if ratio > 0 { (pos + 1) / ratio } else { 0 };
                if is_idx_src && ratio > 0 {
                    let src_l = active_kv_src.unwrap();
                    let need_idx = clen > cfg.index_topk
                        || (is_cand_src
                            && cfg.candidate_topk_blocks > 0
                            && cfg.candidate_block_size > 0
                            && clen > cfg.candidate_topk_blocks * cfg.candidate_block_size);
                    if !need_idx {
                        active_topk = (0..clen).collect();
                        if is_cand_src {
                            active_cand = Some(vec![true; clen]);
                        }
                    } else {
                        let mut iq = c.linear(&format!("{lp}.attn.indexer.wq_b"), &qr)?;
                        for h in 0..cfg.index_n_heads {
                            apply_rope(
                                &mut iq[h * cfg.index_head_dim..(h + 1) * cfg.index_head_dim],
                                rd, pos, inv_f, false,
                            );
                        }
                        let iw = c.linear(&format!("{lp}.attn.indexer.weights_proj"), &x_norm)?;
                        let w_scale = ((cfg.index_head_dim * cfg.index_n_heads) as f32).powf(-0.5);
                        let mut scores = vec![f32::NEG_INFINITY; clen];
                        for j in 0..clen {
                            if uses_cand && active_cand.as_ref().is_some_and(|m| !m.get(j).copied().unwrap_or(false)) {
                                continue;
                            }
                            let mut tot = 0.0f32;
                            for h in 0..cfg.index_n_heads {
                                let d: f32 = iq[h * cfg.index_head_dim..(h + 1) * cfg.index_head_dim]
                                    .iter()
                                    .zip(&idx_k[src_l][j])
                                    .map(|(&a, &b)| a * b)
                                    .sum();
                                tot += d.max(0.0) * iw[h] * w_scale;
                            }
                            scores[j] = tot;
                        }
                        if is_cand_src && cfg.candidate_topk_blocks > 0 && cfg.candidate_block_size > 0 {
                            let bs = cfg.candidate_block_size;
                            let nb = clen.div_ceil(bs);
                            let last_blk = (clen - 1) / bs;
                            let mut bsc: Vec<(usize, f32)> = (0..nb)
                                .map(|b| {
                                    if b == last_blk {
                                        (b, f32::INFINITY)
                                    } else {
                                        let m = scores[b * bs..(b * bs + bs).min(clen)]
                                            .iter()
                                            .copied()
                                            .fold(f32::NEG_INFINITY, f32::max);
                                        (b, m)
                                    }
                                })
                                .collect();
                            bsc.sort_by(|a, b| b.1.total_cmp(&a.1));
                            let mut mask = vec![false; clen];
                            for &(b, v) in bsc.iter().take(cfg.candidate_topk_blocks) {
                                if v > f32::NEG_INFINITY {
                                    for j in b * bs..(b * bs + bs).min(clen) {
                                        mask[j] = true;
                                    }
                                }
                            }
                            active_cand = Some(mask);
                        }
                        let mut pairs: Vec<(usize, f32)> = scores
                            .into_iter()
                            .enumerate()
                            .filter(|&(_, v)| v > f32::NEG_INFINITY)
                            .collect();
                        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                        active_topk = pairs.into_iter().take(cfg.index_topk.min(clen)).map(|(i, _)| i).collect();
                    }
                }

                // 5. Sparse attention over [window_kv, compressed_kv[active_topk]] + inverse RoPE!
                let sink = c.values(&format!("{lp}.attn.attn_sink"))?;
                let scale = (hd as f32).powf(-0.5);
                let win_start = (pos + 1).saturating_sub(cfg.window_size);
                let mut o = vec![0.0f32; nh * hd];
                for h in 0..nh {
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut m = sink[h];
                    let mut l = 1.0f32;
                    let mut acc = vec![0.0f32; hd];
                    let mut attend = |kv: &[f32]| {
                        let sc: f32 = qh.iter().zip(kv).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        let mn = m.max(sc);
                        let al = (m - mn).exp();
                        let w = (sc - mn).exp();
                        for d in 0..hd {
                            acc[d] = acc[d] * al + w * kv[d];
                        }
                        l = l * al + w;
                        m = mn;
                    };
                    for p in win_start..=pos {
                        attend(&win_kv[li][p]);
                    }
                    if ratio > 0 {
                        let src_l = active_kv_src.unwrap();
                        if clen <= cfg.index_topk {
                            for j in 0..clen {
                                attend(&comp_kv[src_l][j]);
                            }
                        } else {
                            for &j in &active_topk {
                                attend(&comp_kv[src_l][j]);
                            }
                        }
                    }
                    let oh = &mut o[h * hd..(h + 1) * hd];
                    for d in 0..hd {
                        oh[d] = acc[d] / l;
                    }
                    apply_rope(oh, rd, pos, inv_f, true);
                }

                // 6. Grouped wo_a -> wo_b -> HC post (supports dense BF16/F16/F32 AND native MXFP8!)
                let mut omid = vec![0.0f32; cfg.o_groups * cfg.o_lora_rank];
                let wo_a_base = format!("{lp}.attn.wo_a");
                for g in 0..cfg.o_groups {
                    let og = &o[g * group_in..(g + 1) * group_in];
                    for r in 0..cfg.o_lora_rank {
                        let row_idx = g * cfg.o_lora_rank + r;
                        let wrow = c.row(&wo_a_base, row_idx)?;
                        omid[row_idx] = og.iter().zip(&wrow).map(|(&a, &b)| a * b).sum();
                    }
                }
                let attn_out = c.linear(&format!("{lp}.attn.wo_b"), &omid)?;
                hc_post(&mut streams, &attn_out, &attn_post, &attn_comb, hc, dim);

                // 7. FFN HC mixes + pre-collapse (using attn_pre!) + norm
                let hc_ffn = c.values(&format!("{lp}.hc_ffn_fn"))?;
                let hc_fbase = c.values(&format!("{lp}.hc_ffn_base"))?;
                let hc_fscale = c.values(&format!("{lp}.hc_ffn_scale"))?;
                let (ffn_pre, ffn_post, ffn_comb) = hc_mixes(
                    &streams, hc, dim, &hc_ffn, &hc_fbase, &hc_fscale,
                    cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.norm_eps,
                );
                let fx_in = hc_pre(&streams, &attn_pre, hc, dim);
                let fx_norm = rms_norm(&fx_in, &c.values(&format!("{lp}.ffn_norm.weight"))?, cfg.norm_eps);

                // 8. Shared expert + MoE
                let mut ffn_out = if cfg.n_shared_experts > 0 && c.has_matrix(&format!("{lp}.ffn.shared_experts.w1")) {
                    let g = c.linear(&format!("{lp}.ffn.shared_experts.w1"), &fx_norm)?;
                    let u = c.linear(&format!("{lp}.ffn.shared_experts.w3"), &fx_norm)?;
                    let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| clamped_swiglu(a, b, cfg.swiglu_limit)).collect();
                    c.linear(&format!("{lp}.ffn.shared_experts.w2"), &h)?
                } else {
                    vec![0.0f32; dim]
                };

                let raw_scores = c.linear(&format!("{lp}.ffn.gate"), &fx_norm)?;
                let bias = if c.has(&format!("{lp}.ffn.gate.bias")) {
                    c.values(&format!("{lp}.ffn.gate.bias"))?
                } else {
                    vec![0.0f32; cfg.n_routed_experts]
                };
                let scores: Vec<f32> = match cfg.score_func {
                    0 => raw_scores
                        .iter()
                        .map(|&v| {
                            let sp = if v > 20.0 { v } else if v < -20.0 { v.exp() } else { (1.0 + v.exp()).ln() };
                            sp.sqrt()
                        })
                        .collect(),
                    1 => raw_scores.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
                    _ => {
                        let mx = raw_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let ex: Vec<f32> = raw_scores.iter().map(|&v| (v - mx).exp()).collect();
                        let s: f32 = ex.iter().sum();
                        ex.into_iter().map(|v| v / s).collect()
                    }
                };
                let mut order: Vec<(usize, f32)> = scores
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (i, s + bias[i]))
                    .collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let chosen: Vec<usize> = order.iter().take(cfg.top_k).map(|&(i, _)| i).collect();
                let mut wts: Vec<f32> = chosen.iter().map(|&i| scores[i]).collect();
                if cfg.norm_topk_prob {
                    let s: f32 = wts.iter().sum();
                    for w in &mut wts {
                        *w /= s + 1e-20;
                    }
                }
                for w in &mut wts {
                    *w *= cfg.route_scale;
                }
                let jang_l0 = c.jang_plane_layout(&format!("{lp}.ffn.experts.gate_proj"), dim)?;
                let jang_l1 = if jang_l0.is_some() {
                    c.jang_plane_layout(&format!("{lp}.ffn.experts.up_proj"), dim)?
                } else {
                    None
                };
                let jang_l2 = if jang_l0.is_some() {
                    c.jang_plane_layout(&format!("{lp}.ffn.experts.down_proj"), cfg.moe_inter_dim)?
                } else {
                    None
                };
                for (&eid, &wt) in chosen.iter().zip(&wts) {
                    let d = if let (Some(l0), Some(l1), Some(l2)) = (&jang_l0, &jang_l1, &jang_l2) {
                        let g = c.jang_expert_matvec_cpu(l0, eid, &fx_norm)?;
                        let u = c.jang_expert_matvec_cpu(l1, eid, &fx_norm)?;
                        let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| clamped_swiglu(a, b, cfg.swiglu_limit)).collect();
                        c.jang_expert_matvec_cpu(l2, eid, &h)?
                    } else {
                        let g = c.expert(&format!("{lp}.ffn.experts.w1"), eid, &fx_norm)?;
                        let u = c.expert(&format!("{lp}.ffn.experts.w3"), eid, &fx_norm)?;
                        let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| clamped_swiglu(a, b, cfg.swiglu_limit)).collect();
                        c.expert(&format!("{lp}.ffn.experts.w2"), eid, &h)?
                    };
                    for i in 0..dim {
                        ffn_out[i] += wt * d[i];
                    }
                }
                hc_post(&mut streams, &ffn_out, &ffn_post, &ffn_comb, hc, dim);
                pre_mix = ffn_pre;
            }

            if pos + 1 == tokens.len() {
                let x_fin = hc_pre(&streams, &pre_mix, hc, dim);
                let x_norm = rms_norm(&x_fin, &c.values(&format!("{pfx}norm.weight"))?, cfg.norm_eps);
                last_logits = c.linear(&format!("{pfx}head"), &x_norm)?;
            }
        }
        Ok(last_logits)
    }

    /// Reference DeepSeek-V3 CPU forward over `tokens` (returns final token logits!).
    pub fn forward_v3_cpu(c: &Checkpoint, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let cfg = DeepSeekV3Config::parse(c)?;
        let pfx = &cfg.prefix;
        let dim = cfg.dim;
        let nh = cfg.n_heads;
        let qk_dim = cfg.qk_nope + cfg.qk_rope;
        let inv_f = compute_v41_inv_freq(
            cfg.qk_rope,
            cfg.original_seq_len,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let mut ckv_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];
        let mut kpe_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.n_layers];
        let mut last_logits = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = c.row(&format!("{pfx}embed_tokens"), tok as usize)?;
            for li in 0..cfg.n_layers {
                let lp = format!("{pfx}layers.{li}");
                let x_norm = rms_norm(&x, &c.values(&format!("{lp}.input_layernorm.weight"))?, cfg.norm_eps);
                let q = if cfg.q_lora_rank > 0 {
                    let qr = rms_norm(
                        &c.linear(&format!("{lp}.self_attn.q_a_proj"), &x_norm)?,
                        &c.values(&format!("{lp}.self_attn.q_a_layernorm.weight"))?,
                        cfg.norm_eps,
                    );
                    c.linear(&format!("{lp}.self_attn.q_b_proj"), &qr)?
                } else {
                    c.linear(&format!("{lp}.self_attn.q_proj"), &x_norm)?
                };
                let kv_a = c.linear(&format!("{lp}.self_attn.kv_a_proj_with_mqa"), &x_norm)?;
                let c_kv = rms_norm(
                    &kv_a[..cfg.kv_rank],
                    &c.values(&format!("{lp}.self_attn.kv_a_layernorm.weight"))?,
                    cfg.norm_eps,
                );
                let mut k_pe = kv_a[cfg.kv_rank..cfg.kv_rank + cfg.qk_rope].to_vec();
                apply_rope(&mut k_pe, cfg.qk_rope, pos, &inv_f, false);
                ckv_hist[li].push(c_kv);
                kpe_hist[li].push(k_pe);

                let (w_uk, w_uv) = split_v3_kv_b_proj(
                    c, &format!("{lp}.self_attn.kv_b_proj"), nh, cfg.qk_nope, cfg.v_dim, cfg.kv_rank,
                )?;
                let mut o_all = vec![0.0f32; nh * cfg.v_dim];
                for h in 0..nh {
                    let q_nope = &q[h * qk_dim..h * qk_dim + cfg.qk_nope];
                    let mut q_pe = q[h * qk_dim + cfg.qk_nope..(h + 1) * qk_dim].to_vec();
                    apply_rope(&mut q_pe, cfg.qk_rope, pos, &inv_f, false);
                    // Uncompressed exact attention: k_nope[t] = W_UK[h]^T @ c_kv[t]
                    let mut scores = vec![0.0f32; pos + 1];
                    for t in 0..=pos {
                        let mut d_nope = 0.0f32;
                        for r in 0..cfg.kv_rank {
                            let mut qr = 0.0f32;
                            for d in 0..cfg.qk_nope {
                                qr += q_nope[d] * w_uk[(h * cfg.kv_rank + r) * cfg.qk_nope + d];
                            }
                            d_nope += qr * ckv_hist[li][t][r];
                        }
                        let d_pe: f32 = q_pe.iter().zip(&kpe_hist[li][t]).map(|(&a, &b)| a * b).sum();
                        scores[t] = (d_nope + d_pe) * cfg.attn_scale;
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let denom: f32 = ex.iter().sum();
                    let mut olat = vec![0.0f32; cfg.kv_rank];
                    for t in 0..=pos {
                        let w = ex[t] / denom;
                        for r in 0..cfg.kv_rank {
                            olat[r] += w * ckv_hist[li][t][r];
                        }
                    }
                    for v in 0..cfg.v_dim {
                        let row = &w_uv[(h * cfg.v_dim + v) * cfg.kv_rank..(h * cfg.v_dim + v + 1) * cfg.kv_rank];
                        o_all[h * cfg.v_dim + v] = olat.iter().zip(row).map(|(&a, &b)| a * b).sum();
                    }
                }
                let attn_out = c.linear(&format!("{lp}.self_attn.o_proj"), &o_all)?;
                for i in 0..dim {
                    x[i] += attn_out[i];
                }

                let fx = rms_norm(&x, &c.values(&format!("{lp}.post_attention_layernorm.weight"))?, cfg.norm_eps);
                let ffn_out = if li < cfg.first_k_dense_replace || cfg.n_routed_experts == 0 {
                    let g = c.linear(&format!("{lp}.mlp.gate_proj"), &fx)?;
                    let u = c.linear(&format!("{lp}.mlp.up_proj"), &fx)?;
                    let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| clamped_swiglu(a, b, 0.0)).collect();
                    c.linear(&format!("{lp}.mlp.down_proj"), &h)?
                } else {
                    let mut out = if cfg.n_shared_experts > 0 && c.has_matrix(&format!("{lp}.mlp.shared_experts.gate_proj")) {
                        let g = c.linear(&format!("{lp}.mlp.shared_experts.gate_proj"), &fx)?;
                        let u = c.linear(&format!("{lp}.mlp.shared_experts.up_proj"), &fx)?;
                        let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| clamped_swiglu(a, b, 0.0)).collect();
                        c.linear(&format!("{lp}.mlp.shared_experts.down_proj"), &h)?
                    } else {
                        vec![0.0f32; dim]
                    };
                    let raw_sc = c.linear(&format!("{lp}.mlp.gate"), &fx)?;
                    let bias = if c.has(&format!("{lp}.mlp.gate.e_score_correction_bias")) {
                        c.values(&format!("{lp}.mlp.gate.e_score_correction_bias"))?
                    } else {
                        vec![0.0f32; cfg.n_routed_experts]
                    };
                    let scores: Vec<f32> = if cfg.score_func == 1 {
                        raw_sc.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
                    } else {
                        let mx = raw_sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let ex: Vec<f32> = raw_sc.iter().map(|&v| (v - mx).exp()).collect();
                        let s: f32 = ex.iter().sum();
                        ex.into_iter().map(|v| v / s).collect()
                    };
                    let biased: Vec<f32> = scores.iter().zip(&bias).map(|(&s, &b)| s + b).collect();
                    let gsz = cfg.n_routed_experts / cfg.n_group.max(1);
                    let mut allowed = vec![true; cfg.n_routed_experts];
                    if cfg.n_group > 1 && cfg.topk_group < cfg.n_group {
                        let mut g_scores: Vec<(usize, f32)> = (0..cfg.n_group)
                            .map(|g| {
                                let mut vals: Vec<f32> = biased[g * gsz..(g + 1) * gsz].to_vec();
                                vals.sort_by(|a, b| b.total_cmp(a));
                                let sum = vals[0] + vals.get(1).copied().unwrap_or(0.0);
                                (g, sum)
                            })
                            .collect();
                        g_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        allowed.fill(false);
                        for &(g, _) in g_scores.iter().take(cfg.topk_group) {
                            for e in g * gsz..(g + 1) * gsz {
                                allowed[e] = true;
                            }
                        }
                    }
                    let mut order: Vec<(usize, f32)> = biased
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| allowed[i])
                        .map(|(i, &b)| (i, b))
                        .collect();
                    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let chosen: Vec<usize> = order.iter().take(cfg.top_k).map(|&(i, _)| i).collect();
                    let mut wts: Vec<f32> = chosen.iter().map(|&i| scores[i]).collect();
                    if cfg.norm_topk_prob {
                        let s: f32 = wts.iter().sum();
                        for w in &mut wts {
                            *w /= s + 1e-20;
                        }
                    }
                    for w in &mut wts {
                        *w *= cfg.route_scale;
                    }
                    let exp_pfx = if c.has_matrix(&format!("{lp}.mlp.switch_mlp.gate_proj")) {
                        format!("{lp}.mlp.switch_mlp")
                    } else {
                        format!("{lp}.mlp.experts")
                    };
                    for (&eid, &wt) in chosen.iter().zip(&wts) {
                        let g = c.expert(&format!("{exp_pfx}.gate_proj"), eid, &fx)?;
                        let u = c.expert(&format!("{exp_pfx}.up_proj"), eid, &fx)?;
                        let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| clamped_swiglu(a, b, 0.0)).collect();
                        let d = c.expert(&format!("{exp_pfx}.down_proj"), eid, &h)?;
                        for i in 0..dim {
                            out[i] += wt * d[i];
                        }
                    }
                    out
                };
                for i in 0..dim {
                    x[i] += ffn_out[i];
                }
            }
            if pos + 1 == tokens.len() {
                let xn = rms_norm(&x, &c.values(&format!("{pfx}norm.weight"))?, cfg.norm_eps);
                last_logits = c.linear(&cfg.head_name, &xn)?;
            }
        }
        Ok(last_logits)
    }
}

// ---------------------------------------------------------------------------
// Persistent SSD prefix cache (`IRXKV001`) state export / import.
// ---------------------------------------------------------------------------

/// Engine tags / layout version of the DeepSeek `IRXKV001` metadata.
const DS_SSD_V41: u8 = 1;
const DS_SSD_V3: u8 = 2;
const DS_SSD_VERSION: u8 = 1;
const DS_SSD_V41_VERSION: u8 = 2;

fn ssd_kv_tag(mode: KvCacheMode) -> u8 {
    match mode {
        KvCacheMode::Fp32 => 0,
        KvCacheMode::Fp16 => 1,
        KvCacheMode::Int8 => 2,
    }
}

/// Capture `plan[i] = (gpu buffer, leading bytes)` (`0` = whole buffer) into
/// CPU-visible Shared copies with one synchronous blit (SSD prefix cache).
pub(crate) fn ssd_snapshot(c: &Checkpoint, plan: &[(*mut c_void, usize)]) -> Option<crate::linear::SharedBuffers> {
    if plan.is_empty() {
        return Some(crate::linear::SharedBuffers::empty());
    }
    let (ptrs, lens): (Vec<*mut c_void>, Vec<usize>) = plan.iter().copied().unzip();
    c.gpu().ok()?.snapshot_shared(&ptrs, &lens)
}

/// Strictly validate staged buffers against the importer's plan (same order as
/// [`ssd_snapshot`]: whole sections must match the destination length exactly,
/// trimmed sections must hold exactly the planned leading bytes) and blit them.
pub(crate) fn ssd_restore(c: &Checkpoint, bufs: &crate::linear::SharedBuffers, plan: &[(*mut c_void, usize)]) -> bool {
    use crate::kv_store::PayloadSource;
    if bufs.len() != plan.len() {
        return false;
    }
    for (i, &(dst, want)) in plan.iter().enumerate() {
        if dst.is_null() {
            return false;
        }
        let have = PayloadSource::bytes(bufs, i).len();
        let cap = crate::linear::Linear::buffer_len(dst);
        let ok = if want == 0 { have == cap } else { have == want && want <= cap };
        if !ok {
            return false;
        }
    }
    let Ok(gpu) = c.gpu() else { return false };
    let dsts: Vec<*mut c_void> = plan.iter().map(|p| p.0).collect();
    gpu.restore_shared(bufs, &dsts)
}

/// Upper bound for a persisted growable KV capacity: twice the context limit,
/// rounded to a power of two (rejects malicious metadata before allocating).
pub(crate) fn ssd_cap_bound(limit: usize) -> usize {
    limit.max(1).saturating_mul(2).checked_next_power_of_two().unwrap_or(usize::MAX)
}

impl GpuDeepSeekV41 {
    /// Complete V4.1 state plan: whole small mutable rings (`mutable_state_bufs()`)
    /// plus compressed KV and indexer K buffers trimmed to the live `pos / ratio` groups
    /// (avoids exporting gigabytes of zero-padded `max_seq` tail at short/medium prompts).
    fn ssd_plan(&self, c: &Checkpoint, pos: usize) -> Option<Vec<(*mut c_void, usize)>> {
        let kv_mode = c.kv_cache();
        let kv_eb = kv_elem_bytes(kv_mode);
        let ik_eb = if kv_mode == KvCacheMode::Fp32 { 4usize } else { 2usize };
        let mut plan: Vec<(*mut c_void, usize)> = self
            .mutable_state_bufs()
            .into_iter()
            .map(|p| (p, 0usize))
            .collect();
        for (li, l) in self.layers.iter().enumerate() {
            let ratio = self.cfg.compress_ratios.get(li).copied().unwrap_or(0);
            if ratio == 0 {
                continue;
            }
            let n_groups = (pos / ratio).max(1);
            if let Some(ref b) = l.comp_kv_buf {
                let bytes = n_groups.checked_mul(self.cfg.head_dim)?.checked_mul(kv_eb)?;
                plan.push((b.as_ptr(), bytes));
            }
            if let Some(ref b) = l.comp_scales_buf {
                let bytes = n_groups.checked_mul(4)?;
                plan.push((b.as_ptr(), bytes));
            }
            if let Some(ref b) = l.idx_k_buf {
                let bytes = n_groups.checked_mul(self.cfg.index_head_dim)?.checked_mul(ik_eb)?;
                plan.push((b.as_ptr(), bytes));
            }
        }
        Some(plan)
    }

    /// Complete V4.1 state: every `ssd_plan()` buffer (window rings, compressor
    /// state, MTP rings, trimmed compressed KV + indexer K) plus Engram history
    /// and MTP `committed_pos`/`active`.
    fn export_state(&self, c: &Checkpoint, pos: usize) -> Option<(Vec<u8>, crate::linear::SharedBuffers)> {
        self.flush_pending_mtp_sync(c).ok()?;
        if pos == 0 || pos > self.max_seq {
            return None;
        }
        let plan = self.ssd_plan(c, pos)?;
        let mut w = crate::kv_store::MetaWriter::default();
        w.u8(DS_SSD_V41).u8(DS_SSD_V41_VERSION).u8(ssd_kv_tag(c.kv_cache())).usize(self.max_seq).usize(self.layers.len());
        w.usize(self.mtp.as_ref().map_or(0, |m| m.layers.len())).usize(plan.len());
        for &(p, len) in &plan {
            let want = if len == 0 { crate::linear::Linear::buffer_len(p) } else { len };
            w.usize(want);
        }
        match &self.engram {
            Some(e) => {
                w.bool(true).usize(e.history.len());
                for &h in &e.history {
                    w.u64(h as u64);
                }
            }
            None => {
                w.bool(false);
            }
        }
        match &self.mtp {
            Some(m) => {
                w.bool(true).bool(m.active).usize(m.committed_pos);
            }
            None => {
                w.bool(false);
            }
        }
        let bufs = ssd_snapshot(c, &plan)?;
        Some((w.0, bufs))
    }

    fn import_state(&mut self, c: &Checkpoint, pos: usize, meta: &[u8], bufs: &crate::linear::SharedBuffers) -> bool {
        if pos == 0 || pos > self.max_seq {
            return false;
        }
        let mut r = crate::kv_store::MetaReader::new(meta);
        let Some(plan) = self.ssd_plan(c, pos) else { return false };
        if bufs.len() != plan.len() {
            return false;
        }
        let n_mtp = self.mtp.as_ref().map_or(0, |m| m.layers.len());
        let header = (r.u8(), r.u8(), r.u8(), r.usize(), r.usize(), r.usize(), r.usize());
        if header
            != (
                Some(DS_SSD_V41),
                Some(DS_SSD_V41_VERSION),
                Some(ssd_kv_tag(c.kv_cache())),
                Some(self.max_seq),
                Some(self.layers.len()),
                Some(n_mtp),
                Some(plan.len()),
            )
        {
            return false;
        }
        for &(d, len) in &plan {
            let cap = crate::linear::Linear::buffer_len(d);
            let want = if len == 0 { cap } else { len };
            if want > cap || r.usize() != Some(want) {
                return false;
            }
        }
        let history = match (r.bool(), &self.engram) {
            (Some(true), Some(e)) => {
                let Some(n) = r.usize() else { return false };
                if n > e.max_ngram_size.saturating_sub(1) || n > pos {
                    return false;
                }
                let mut h = Vec::with_capacity(n);
                for _ in 0..n {
                    let Some(v) = r.u64() else { return false };
                    let cid = v as i64;
                    if cid != -1 && (cid < 0 || (cid as usize) >= e.compressed_vocab_size) {
                        return false;
                    }
                    h.push(cid);
                }
                Some(h)
            }
            (Some(false), None) => None,
            _ => return false,
        };
        let mtp_state = match (r.bool(), &self.mtp) {
            (Some(true), Some(m)) => {
                let (Some(active), Some(committed)) = (r.bool(), r.usize()) else { return false };
                // Reject importing an unseeded (non-MTP) snapshot into an MTP-enabled decoder,
                // or a corrupt inactive snapshot claiming committed MTP positions.
                if committed > pos || (m.active && !active) || (!active && committed != 0) {
                    return false;
                }
                Some((active, committed))
            }
            (Some(false), None) => None,
            _ => return false,
        };
        if !r.is_empty() {
            return false;
        }
        if !ssd_restore(c, bufs, &plan) {
            return false;
        }
        self.pending_mtp_sync.set(None);
        if let (Some(e), Some(h)) = (&mut self.engram, history) {
            e.restore(&EngramSnap { history: h });
        }
        if let (Some(m), Some((active, committed))) = (&mut self.mtp, mtp_state) {
            m.active = active;
            m.committed_pos = committed;
        }
        true
    }
}

impl GpuDeepSeekV3 {
    /// Per-token row bytes of the pos-major MLA caches: (`ckv`, `ckv_scales`, `kpe`).
    fn ssd_rows(&self, c: &Checkpoint) -> (usize, usize, usize) {
        let mode = c.kv_cache();
        let kpe_eb = if mode == KvCacheMode::Fp32 { 4 } else { 2 };
        (self.cfg.kv_rank * kv_elem_bytes(mode), 4, self.cfg.qk_rope * kpe_eb)
    }

    /// `[layer] ckv R(pos), ckv_scales? R(pos), kpe R(pos)` (layout `[max_seq, row]`,
    /// see `new`), i.e. exactly the `all_kv_bufs()` order trimmed to `pos` rows.
    fn ssd_plan(&self, c: &Checkpoint, pos: usize) -> Option<Vec<(*mut c_void, usize)>> {
        let (ckv_row, sc_row, kpe_row) = self.ssd_rows(c);
        let mut plan = Vec::with_capacity(self.layers.len() * 3);
        for l in &self.layers {
            plan.push((l.ckv_cache_buf.as_ptr(), pos.checked_mul(ckv_row)?));
            if let Some(ref b) = l.ckv_scales_buf {
                plan.push((b.as_ptr(), pos.checked_mul(sc_row)?));
            }
            plan.push((l.kpe_cache_buf.as_ptr(), pos.checked_mul(kpe_row)?));
        }
        Some(plan)
    }

    fn export_state(&self, c: &Checkpoint, pos: usize) -> Option<(Vec<u8>, crate::linear::SharedBuffers)> {
        if pos == 0 || pos > self.max_seq {
            return None;
        }
        let plan = self.ssd_plan(c, pos)?;
        let mut w = crate::kv_store::MetaWriter::default();
        w.u8(DS_SSD_V3).u8(DS_SSD_VERSION).u8(ssd_kv_tag(c.kv_cache())).usize(self.max_seq).usize(self.layers.len());
        w.usize(self.cfg.kv_rank).usize(self.cfg.qk_rope).usize(plan.len()).usize(pos);
        let bufs = ssd_snapshot(c, &plan)?;
        Some((w.0, bufs))
    }

    fn import_state(&mut self, c: &Checkpoint, pos: usize, meta: &[u8], bufs: &crate::linear::SharedBuffers) -> bool {
        if pos == 0 || pos > self.max_seq {
            return false;
        }
        let Some(plan) = self.ssd_plan(c, pos) else { return false };
        let mut r = crate::kv_store::MetaReader::new(meta);
        let got = (r.u8(), r.u8(), r.u8(), r.usize(), r.usize(), r.usize(), r.usize(), r.usize(), r.usize());
        let want = (
            Some(DS_SSD_V3),
            Some(DS_SSD_VERSION),
            Some(ssd_kv_tag(c.kv_cache())),
            Some(self.max_seq),
            Some(self.layers.len()),
            Some(self.cfg.kv_rank),
            Some(self.cfg.qk_rope),
            Some(plan.len()),
            Some(pos),
        );
        if got != want || !r.is_empty() {
            return false;
        }
        ssd_restore(c, bufs, &plan)
    }
}

impl DeepSeek {
    /// Export the complete decoder state at `pos` (same buffer set as `clone_live`;
    /// V3 MLA caches trimmed to the first `pos` rows) as CPU metadata plus
    /// CPU-visible buffer copies. `None` if unsupported/unclean.
    pub(crate) fn export_state(&mut self, c: &Checkpoint, pos: usize) -> Option<(Vec<u8>, crate::linear::SharedBuffers)> {
        if pos > self.limit {
            return None;
        }
        match &self.engine {
            DeepSeekEngine::V41(g) => g.export_state(c, pos),
            DeepSeekEngine::V3(g) => g.export_state(c, pos),
        }
    }

    /// Rebuild a fresh decoder's state at `pos` from `export_state` output.
    pub(crate) fn import_state(&mut self, c: &Checkpoint, pos: usize, meta: &[u8], bufs: &crate::linear::SharedBuffers) -> bool {
        if pos > self.limit {
            return false;
        }
        match &mut self.engine {
            DeepSeekEngine::V41(g) => g.import_state(c, pos, meta, bufs),
            DeepSeekEngine::V3(g) => g.import_state(c, pos, meta, bufs),
        }
    }
}
