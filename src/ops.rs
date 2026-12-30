#![allow(dead_code)]
//! Modular, hackable GPU primitives and single-command-buffer graph tape (`OpsTape`).
//!
//! New model architectures (such as Inkling-2 / Inkling-2-Mini) compose these shared
//! primitives directly in Rust instead of duplicating Metal GEMM, MoE, Attention, or
//! normalization boilerplate. Every `OpsTape::execute` call encodes the entire sequence
//! into a single Metal command buffer (1 GPU wait per step) and automatically dispatches
//! Metal 4.1 NAX on Apple10 GPUs or Metal 3.2 `simdgroup_matrix`/SIMD on M1-M4.

use crate::linear::{Linear, NativeProjection, Packed};
use std::ffi::{CStr, c_char, c_void};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBuf {
    pub buf: *mut c_void,
    pub off: u64,
}

impl OpsBuf {
    pub const NULL: Self = Self { buf: ptr::null_mut(), off: 0 };

    pub fn from_raw(buf: *mut c_void, off: u64) -> Self {
        Self { buf, off }
    }

    pub fn from_packed(p: &Packed, off: u64) -> Self {
        Self { buf: p.handle.as_ptr(), off }
    }

    pub const fn at(self, add_off: usize) -> Self {
        Self { buf: self.buf, off: self.off + add_off as u64 }
    }
}

/// Owned Metal buffer managed by the modular ops layer (`shared` for CPU+GPU access,
/// `private` for fast GPU-only scratch / KV cache / recurrent conv states).
pub(crate) struct OpsBuffer {
    handle: *mut c_void,
    bytes: usize,
    shared: bool,
}

impl OpsBuffer {
    pub fn new(gpu: &Linear, bytes: usize, shared: bool) -> Result<Self, String> {
        let sz = bytes.max(256);
        let handle = unsafe { emlx_ops_buf_new(gpu.handle_ptr(), sz, shared) };
        if handle.is_null() {
            return Err(format!("Metal ops buffer allocation failed ({sz} bytes, shared={shared})"));
        }
        Ok(Self { handle, bytes: sz, shared })
    }

    pub fn as_buf(&self) -> OpsBuf {
        OpsBuf { buf: self.handle, off: 0 }
    }

    pub fn at(&self, byte_off: usize) -> OpsBuf {
        OpsBuf { buf: self.handle, off: byte_off as u64 }
    }

    pub fn raw(&self) -> *mut c_void {
        self.handle
    }

    pub fn gpu_address(&self) -> u64 {
        unsafe { emlx_ops_buf_gpu_address(self.handle) }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn zero(&self, gpu: &Linear) {
        unsafe { emlx_ops_buf_zero(gpu.handle_ptr(), self.handle, self.bytes) };
    }

    pub fn zero_many(gpu: &Linear, bufs: &[&OpsBuffer]) {
        if bufs.is_empty() {
            return;
        }
        let ptrs: Vec<*mut c_void> = bufs.iter().map(|b| b.handle).collect();
        let sizes: Vec<usize> = bufs.iter().map(|b| b.bytes).collect();
        unsafe { emlx_ops_buf_zero_many(gpu.handle_ptr(), ptrs.as_ptr(), sizes.as_ptr(), bufs.len()) };
    }

    pub fn as_slice<T: Copy>(&self, len: usize) -> &[T] {
        assert!(self.shared, "OpsBuffer::as_slice requires shared buffer");
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        let ptr = unsafe { emlx_ops_buf_contents(self.handle) } as *const T;
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    pub fn as_mut_slice<T: Copy>(&mut self, len: usize) -> &mut [T] {
        assert!(self.shared, "OpsBuffer::as_mut_slice requires shared buffer");
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        let ptr = unsafe { emlx_ops_buf_contents(self.handle) } as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

impl Drop for OpsBuffer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { emlx_ops_buf_release(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsNormParams {
    pub count: u32,
    pub dim: u32,
    pub has_gamma: u32,
    pub has_resid: u32,
    pub eps: f32,
    pub norm_offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsL2ClipParams {
    pub count: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub has_scale: u32,
    pub base_pos: u32,
    pub threshold: f32,
    pub eps: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsConvParams {
    pub count: u32,
    pub channels: u32,
    pub n_heads: u32,
    pub has_resid: u32,
    pub inv_scale: f32,
    pub save_hist: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsAttnResParams {
    pub count: u32,
    pub dim: u32,
    pub n_blocks: u32,
    pub has_partial: u32,
    pub n_queries: u32,
    pub normalize_values: u32,
    pub pre_normalized: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsAttnParams {
    pub count: u32,
    pub base_pos: u32,
    pub nq: u32,
    pub nk: u32,
    pub head_dim: u32,
    pub kv_cap: u32,
    pub sliding: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub has_sink: u32,
    pub has_gate: u32,
    pub kv_int8: u32,
    pub scale: f32,
    pub splits: u32,
    pub k_clip_thresh: f32,
    pub v_norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsRouteParams {
    pub count: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub use_sigmoid: u32,
    pub has_bias: u32,
    pub route_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMoeParams {
    pub count: u32,
    pub top_k: u32,
    pub hidden: u32,
    pub inter: u32,
    pub fmt: u32,
    pub act_mode: u32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub n_experts: u32,
    pub fixed_buckets: u32,
    pub tile_m: u32,
    pub fuse_flags: u32,
    pub norm_eps: f32,
    pub conv_inv_scale: f32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsQrClipParams {
    pub count: u32,
    pub nq: u32,
    pub q_hd: u32,
    pub r_hd: u32,
    pub base_pos: u32,
    pub q_thresh: f32,
    pub r_thresh: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsLogitParams {
    pub vocab: u32,
    pub unpadded_vocab: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMixNormParams {
    pub count: u32,
    pub dim: u32,
    pub n_taps: u32,
    pub tap_stride_rows: u32,
    pub eps: f32,
    pub alphas: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsQkRopeParams {
    pub count: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub base_pos: u32,
    pub has_norm: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsConvHistParams {
    pub count: u32,
    pub channels: u32,
    pub mode: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsBatchHeadParams {
    pub count: u32,
    pub cols: u32,
    pub vocab: u32,
    pub unpadded_vocab: u32,
    pub write_f16: u32,
    pub softcap: f32,
    pub n_tiles: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsDsparkStepParams {
    pub step: u32,
    pub rank: u32,
    pub hidden: u32,
    pub unpadded_vocab: u32,
    pub n_tiles: u32,
    pub softcap: f32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsMoePlanePtr {
    pub gate_addr: u64,
    pub up_addr: u64,
    pub down_addr: u64,
    pub gate_scale2: f32,
    pub up_scale2: f32,
    pub down_scale2: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsMoeBucket {
    pub expert_id: u32,
    pub start: u32,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsTreeMeta {
    pub tree_mode: u32,
    pub parents: [i8; 16],
    pub depths: [u8; 16],
    pub anc_mask: [u16; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsConvRestoreItem {
    pub state_addr: u64,
    pub hist_addr: u64,
    pub ch4: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsTreeKvLayerItem {
    pub k_addr: u64,
    pub v_addr: u64,
    pub ks_addr: u64,
    pub vs_addr: u64,
    pub nk: u32,
    pub head_dim: u32,
    pub kv_cap: u32,
    pub sliding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBatchSeqItem {
    pub k_cache_addr: u64,
    pub v_cache_addr: u64,
    pub ks_addr: u64,
    pub vs_addr: u64,
    pub tok_off: u32,
    pub count: u32,
    pub base_pos: u32,
    pub kv_cap: u32,
    pub sliding: u32,
    pub det_base_blk: u32,
    pub det_splits: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBatchConvItem {
    pub state0_addr: u64,
    pub state1_addr: u64,
    pub hist0_addr: u64,
    pub hist1_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsTreeKvParams {
    pub base_pos: u32,
    pub keep: u32,
    pub nk: u32,
    pub head_dim: u32,
    pub kv_cap: u32,
    pub sliding: u32,
    pub kv_int8: u32,
    pub pad0: u32,
    pub path: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsQkRopeKvParams {
    pub count: u32,
    pub nq: u32,
    pub nk: u32,
    pub head_dim: u32,
    pub base_pos: u32,
    pub kv_cap: u32,
    pub sliding: u32,
    pub kv_int8: u32,
    pub q_norm_mode: u32,
    pub k_norm_mode: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub q_scale: f32,
    pub k_scale: f32,
    pub k_clip_thresh: f32,
    pub v_norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsPostPreNormXhParams {
    pub count: u32,
    pub dim: u32,
    pub flags: u32,
    pub tap_stride: u32,
    pub tap_offset: u32,
    pub post_eps: f32,
    pub pre_eps: f32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsLoraParams {
    pub count: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub rank: u32,
    pub scale: f32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMoeLoraAParams {
    pub count: u32,
    pub top_k: u32,
    pub in_dim: u32,
    pub rank: u32,
    pub flags: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMoeLoraW2Params {
    pub count: u32,
    pub top_k: u32,
    pub hidden: u32,
    pub rank: u32,
    pub shared_b: u32,
    pub pad0: u32,
    pub scale: f32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsMoeLoraW13Params {
    pub w1_rank: u32,
    pub w3_rank: u32,
    pub flags: u32,
    pub pad0: u32,
    pub w1_scale: f32,
    pub w3_scale: f32,
    pub pad1: u32,
    pub pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMoeRunLoraParams {
    pub moe: OpsMoeParams,
    pub lora: OpsMoeLoraW13Params,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union OpsParamsUnion {
    pub norm: OpsNormParams,
    pub l2clip: OpsL2ClipParams,
    pub qr_clip: OpsQrClipParams,
    pub conv: OpsConvParams,
    pub attn_res: OpsAttnResParams,
    pub attn: OpsAttnParams,
    pub route: OpsRouteParams,
    pub moe: OpsMoeParams,
    pub logit: OpsLogitParams,
    pub mix_norm: OpsMixNormParams,
    pub qk_rope: OpsQkRopeParams,
    pub conv_hist: OpsConvHistParams,
    pub batch_head: OpsBatchHeadParams,
    pub dspark: OpsDsparkStepParams,
    pub tree_kv: OpsTreeKvParams,
    pub lora: OpsLoraParams,
    pub moe_lora_a: OpsMoeLoraAParams,
    pub moe_lora_w2: OpsMoeLoraW2Params,
    pub moe_run_lora: OpsMoeRunLoraParams,
    pub qk_rope_kv: OpsQkRopeKvParams,
    pub post_pre: OpsPostPreNormXhParams,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsCmd {
    pub op: u32,
    pub flags: u32,
    pub count: u32,
    pub aux_u32: u32,
    pub bytes: u64,
    pub b: [OpsBuf; 12],
    pub proj: NativeProjection,
    pub p: OpsParamsUnion,
}

const OP_RMS_NORM: u32 = 0;
const OP_PREP_HALF_SUM: u32 = 1;
const OP_PROJECT: u32 = 2;
const OP_L2_CLIP_SCALE: u32 = 3;
const OP_SHORT_CONV: u32 = 4;
const OP_DYN_SHORT_CONV: u32 = 5;
const OP_ATTN_RESIDUAL: u32 = 6;
const OP_MESSAGE_PAIR_NORM: u32 = 7;
const OP_MESSAGE_GATE_APPLY: u32 = 8;
const OP_SIGMOID_GATE_MUL: u32 = 9;
const OP_KV_WRITE: u32 = 10;
const OP_ATTN_FLASH: u32 = 11;
const OP_MOE_ROUTE: u32 = 12;
const OP_MOE_RUN: u32 = 13;
const OP_COPY_BUF: u32 = 14;
const OP_LOGIT_SOFTCAP_GREEDY: u32 = 15;
const OP_MESSAGE_GATE_PROJ_APPLY: u32 = 16;
const OP_PROJECT_MULTI: u32 = 17;
const OP_LM_HEAD_GREEDY: u32 = 18;
const OP_QR_CLIP_SCALE: u32 = 19;
const OP_KV_CONV_WRITE: u32 = 20;
const OP_MSG_CTRL_DOWN_BATCH: u32 = 21;
const OP_MSG_GATE_BATCH: u32 = 22;
const OP_MIX_RMS_NORM: u32 = 23;
const OP_QK_NORM_ROPE: u32 = 24;
const OP_SWIGLU_MUL: u32 = 25;
const OP_ADD_RESID: u32 = 26;
const OP_CONV_HIST: u32 = 27;
const OP_LM_HEAD_BATCH: u32 = 28;
const OP_DSPARK_STEP: u32 = 29;
const OP_TREE_ACCEPT_KV: u32 = 30;
const OP_CONV_HIST_RESTORE_BATCH: u32 = 31;
const OP_TREE_ACCEPT_KV_BATCH: u32 = 32;
const OP_LORA_ADD: u32 = 33;
const OP_MOE_LORA_A: u32 = 34;
const OP_MOE_LORA_W2_ADD: u32 = 35;
const OP_MOE_RUN_LORA: u32 = 36;
const OP_QK_ROPE_KV_WRITE: u32 = 37;
const OP_POST_PRE_NORM_XH: u32 = 38;
const OP_SWIGLU_TO_XH: u32 = 39;
const OP_AFFINE4_SWIGLU: u32 = 40;
const OP_QK_ROPE_KV_BATCH: u32 = 41;
const OP_ATTN_FLASH_BATCH: u32 = 42;
const OP_QR_CLIP_BATCH: u32 = 43;
const OP_KV_CONV_WRITE_BATCH: u32 = 44;
const OP_SHORT_CONV_BATCH: u32 = 45;

unsafe extern "C" {
    fn emlx_ops_buf_new(handle: *mut c_void, bytes: usize, shared: bool) -> *mut c_void;
    fn emlx_ops_buf_contents(buf: *mut c_void) -> *mut c_void;
    fn emlx_ops_buf_gpu_address(buf: *mut c_void) -> u64;
    fn emlx_ops_has_native_nax(handle: *mut c_void) -> bool;
    fn emlx_ops_buf_zero(handle: *mut c_void, buf: *mut c_void, bytes: usize);
    fn emlx_ops_buf_zero_many(
        handle: *mut c_void,
        bufs: *const *mut c_void,
        bytes: *const usize,
        count: usize,
    );
    fn emlx_ops_buf_release(buf: *mut c_void);
    fn emlx_ops_execute(
        handle: *mut c_void,
        cmds: *const OpsCmd,
        cmd_count: usize,
        extra_projs: *const NativeProjection,
        extra_count: usize,
        extra_bufs: *const OpsBuf,
        extra_buf_count: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// Reusable single-command-buffer op tape builder.
#[derive(Default)]
pub(crate) struct OpsTape {
    cmds: Vec<OpsCmd>,
    extra_projs: Vec<NativeProjection>,
    extra_bufs: Vec<OpsBuf>,
}

impl OpsTape {
    pub fn clear(&mut self) {
        self.cmds.clear();
        self.extra_projs.clear();
        self.extra_bufs.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    pub fn has_native_nax(gpu: &Linear) -> bool {
        unsafe { emlx_ops_has_native_nax(gpu.handle_ptr()) }
    }

    fn blank(op: u32) -> OpsCmd {
        OpsCmd {
            op,
            flags: 0,
            count: 0,
            aux_u32: 0,
            bytes: 0,
            b: [OpsBuf::NULL; 12],
            proj: NativeProjection::zeroed(),
            p: OpsParamsUnion {
                logit: OpsLogitParams { vocab: 0, unpadded_vocab: 0, softcap: 0.0 },
            },
        }
    }

    pub fn rms_norm(
        &mut self,
        x: OpsBuf,
        resid: Option<OpsBuf>,
        gamma: Option<OpsBuf>,
        out: OpsBuf,
        count: usize,
        dim: usize,
        eps: f32,
        norm_offset: f32,
    ) {
        let mut c = Self::blank(OP_RMS_NORM);
        c.b[0] = x;
        c.b[1] = resid.unwrap_or(OpsBuf::NULL);
        c.b[2] = gamma.unwrap_or(OpsBuf::NULL);
        c.b[3] = out;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: u32::from(gamma.is_some()),
                has_resid: u32::from(resid.is_some()),
                eps,
                norm_offset,
            },
        };
        self.cmds.push(c);
    }

    pub fn prep_half_sum(&mut self, x: OpsBuf, x_h: OpsBuf, x_sum: OpsBuf, count: usize, cols: usize) {
        let mut c = Self::blank(OP_PREP_HALF_SUM);
        c.count = count as u32;
        c.aux_u32 = cols as u32;
        c.b[0] = x;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        self.cmds.push(c);
    }

    pub fn project(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out: OpsBuf,
        count: usize,
        use_nax: bool,
    ) {
        self.project_with_prepped_xh(proj, x_f32, x_h, x_sum, out, count, use_nax, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_with_prepped_xh(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out: OpsBuf,
        count: usize,
        use_nax: bool,
        xh_prepped: bool,
    ) {
        let mut c = Self::blank(OP_PROJECT);
        c.flags = u32::from(use_nax) | (u32::from(xh_prepped) << 2);
        c.count = count as u32;
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        c.b[3] = out;
        self.cmds.push(c);
    }

    /// BF16 decode projection with fused on-the-fly RMSNorm (`gamma` + `norm_sq` from producer).
    pub fn project_bf16_norm(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        gamma: OpsBuf,
        norm_sq: OpsBuf,
        out: OpsBuf,
        count: usize,
        eps: f32,
    ) {
        let mut c = Self::blank(OP_PROJECT);
        c.flags = 2;
        c.count = count as u32;
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[3] = out;
        c.b[4] = gamma;
        c.b[5] = norm_sq;
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: count as u32, dim: 0, has_gamma: 1, has_resid: 0, eps, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Fused multi-projection decode for 1..=8 Affine 4-bit g64 projections with per-projection
    /// `(proj, x, optional gamma, optional norm_sq, y)`, pre-normed `(x_h, x_sum)` scratch for
    /// small-batch reuse (`count = 2..=8`), and optional fused `short_conv` + `resid` + `copy` epilogue on proj 0!
    #[allow(clippy::too_many_arguments)]
    pub fn project_multi_fused(
        &mut self,
        items: &[(NativeProjection, OpsBuf, Option<OpsBuf>, Option<OpsBuf>, OpsBuf)],
        x_h: OpsBuf,
        x_sum: OpsBuf,
        count: usize,
        norm_eps: f32,
        conv: Option<(OpsBuf, OpsBuf, Option<OpsBuf>, Option<OpsBuf>, f32)>,
    ) {
        if items.is_empty() {
            return;
        }
        debug_assert!(items.len() <= 8);
        let pstart = self.extra_projs.len();
        let bstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_PROJECT_MULTI);
        c.flags = 2; // has_extra_bufs
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        c.bytes = bstart as u64;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        for &(proj, x, gamma, nsq, y) in items {
            self.extra_projs.push(proj);
            self.extra_bufs.push(x);
            self.extra_bufs.push(gamma.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(nsq.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(y);
        }
        let mut inv_sc = 0.0f32;
        if let Some((cw, cs, resid, copy_dst, sc)) = conv {
            c.flags |= 4;
            c.b[3] = cw;
            c.b[4] = cs;
            if let Some(r) = resid {
                c.flags |= 8;
                c.b[5] = r;
            }
            if let Some((r, cd)) = resid.or(None).zip(copy_dst) {
                let _ = (r, cd);
            }
            if let Some(cd) = copy_dst {
                c.flags |= 16;
                c.b[6] = cd;
            }
            inv_sc = sc;
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: count as u32, dim: 0, has_gamma: 0, has_resid: 0, eps: norm_eps, norm_offset: inv_sc },
        };
        self.cmds.push(c);
    }

    /// Fused `o_proj` + static k=4 `short_conv` + optional `resid` add + optional block boundary copy!
    #[allow(clippy::too_many_arguments)]
    pub fn project_affine4_conv(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out: OpsBuf,
        conv_w: OpsBuf,
        conv_state: OpsBuf,
        resid_for_add: Option<OpsBuf>,
        copy_src_and_dst: Option<(OpsBuf, OpsBuf)>,
        inv_scale: f32,
    ) {
        let pstart = self.extra_projs.len();
        let bstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_PROJECT_MULTI);
        c.flags = 2 | 4; // has_extra_bufs | has_conv
        c.count = 1;
        c.aux_u32 = ((pstart as u32) << 8) | 1;
        c.bytes = bstart as u64;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        self.extra_projs.push(proj);
        self.extra_bufs.push(x_f32);
        self.extra_bufs.push(OpsBuf::NULL);
        self.extra_bufs.push(OpsBuf::NULL);
        self.extra_bufs.push(out);
        c.b[3] = conv_w;
        c.b[4] = conv_state;
        if let Some(r) = resid_for_add {
            c.flags |= 8;
            c.b[5] = r;
        }
        if let Some((src, dst)) = copy_src_and_dst {
            c.flags |= 16;
            c.b[5] = src;
            c.b[6] = dst;
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: 1, dim: 0, has_gamma: 0, has_resid: 0, eps: 0.0, norm_offset: inv_scale },
        };
        self.cmds.push(c);
    }

    /// Fused Q + R per-head scale + L2-clip + optional global log-length scaling in ONE dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn qr_clip_scale(
        &mut self,
        q_buf: OpsBuf,
        q_scale: OpsBuf,
        r_buf: OpsBuf,
        r_scale: OpsBuf,
        count: usize,
        nq: usize,
        q_hd: usize,
        r_hd: usize,
        base_pos: usize,
        q_thresh: f32,
        r_thresh: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        self.qr_clip_scale_tree(
            q_buf, q_scale, r_buf, r_scale, None,
            count, nq, q_hd, r_hd, base_pos, q_thresh, r_thresh, log_floor, log_alpha,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qr_clip_scale_tree(
        &mut self,
        q_buf: OpsBuf,
        q_scale: OpsBuf,
        r_buf: OpsBuf,
        r_scale: OpsBuf,
        tree_meta: Option<OpsBuf>,
        count: usize,
        nq: usize,
        q_hd: usize,
        r_hd: usize,
        base_pos: usize,
        q_thresh: f32,
        r_thresh: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        let mut c = Self::blank(OP_QR_CLIP_SCALE);
        c.b[0] = q_buf;
        c.b[1] = q_scale;
        c.b[2] = r_buf;
        c.b[3] = r_scale;
        c.b[4] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            qr_clip: OpsQrClipParams {
                count: count as u32,
                nq: nq as u32,
                q_hd: q_hd as u32,
                r_hd: r_hd as u32,
                base_pos: base_pos as u32,
                q_thresh,
                r_thresh,
                log_floor,
                log_alpha,
            },
        };
        self.cmds.push(c);
    }

    /// Fused decode / verify (count = 1..=16, linear & tree) K/V static or dynamic k=4 ShortConv
    /// + optional conv_hist save + K L2-clip + V RMSNorm + KV cache write in ONE single kernel!
    #[allow(clippy::too_many_arguments)]
    pub fn kv_conv_write_tree(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        k_w: OpsBuf,
        v_w: OpsBuf,
        k_state: OpsBuf,
        v_state: OpsBuf,
        dyn_kw: Option<OpsBuf>,
        dyn_vw: Option<OpsBuf>,
        k_hist: Option<OpsBuf>,
        v_hist: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        mut params: OpsAttnParams,
    ) {
        let save_hist = k_hist.is_some() && v_hist.is_some();
        params.splits = u32::from(dyn_kw.is_some()) | (u32::from(save_hist) << 1);
        let mut c = Self::blank(OP_KV_CONV_WRITE);
        c.b[0] = k_in;
        c.b[1] = v_in;
        c.b[2] = k_cache;
        c.b[3] = v_cache;
        c.b[4] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[5] = v_scales.unwrap_or(OpsBuf::NULL);
        c.b[6] = k_w;
        c.b[7] = v_w;
        c.b[8] = k_state;
        c.b[9] = v_state;
        c.b[10] = dyn_kw.unwrap_or(OpsBuf::NULL);
        c.b[11] = dyn_vw.unwrap_or(OpsBuf::NULL);
        if save_hist || tree_meta.is_some() {
            c.flags = 1;
            c.bytes = self.extra_bufs.len() as u64;
            self.extra_bufs.push(k_hist.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(v_hist.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(tree_meta.unwrap_or(OpsBuf::NULL));
        }
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_conv_write(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        k_w: OpsBuf,
        v_w: OpsBuf,
        k_state: OpsBuf,
        v_state: OpsBuf,
        dyn_kw: Option<OpsBuf>,
        dyn_vw: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.kv_conv_write_tree(
            k_in, v_in, k_cache, v_cache, k_scales, v_scales, k_w, v_w, k_state, v_state,
            dyn_kw, dyn_vw, None, None, None, params,
        );
    }

    /// Multi-TG decode Block AttentionResidual with optional per-query outputs & fused RMSNorm!
    #[allow(clippy::too_many_arguments)]
    pub fn attn_residual_norm(
        &mut self,
        blocks: OpsBuf,
        partial: Option<OpsBuf>,
        queries: OpsBuf,
        outs: &[OpsBuf],
        gammas: Option<&[OpsBuf]>,
        count: usize,
        dim: usize,
        n_blocks: usize,
        normalize_values: bool,
        pre_normalized: bool,
        eps: f32,
        norm_eps: f32,
    ) {
        debug_assert!(!outs.is_empty() && outs.len() <= 4);
        let mut c = Self::blank(OP_ATTN_RESIDUAL);
        c.flags = 2; // per-query out buffers
        if gammas.is_some() {
            c.flags |= 1;
        }
        c.bytes = norm_eps.to_bits() as u64;
        c.b[0] = blocks;
        c.b[1] = partial.unwrap_or(OpsBuf::NULL);
        c.b[2] = queries;
        for (i, &ob) in outs.iter().enumerate() {
            c.b[3 + i] = ob;
        }
        if let Some(gs) = gammas {
            for (i, &gb) in gs.iter().enumerate() {
                c.b[7 + i] = gb;
            }
        }
        c.p = OpsParamsUnion {
            attn_res: OpsAttnResParams {
                count: count as u32,
                dim: dim as u32,
                n_blocks: n_blocks as u32,
                has_partial: u32::from(partial.is_some()),
                n_queries: outs.len() as u32,
                normalize_values: u32::from(normalize_values),
                pre_normalized: u32::from(pre_normalized),
                eps,
            },
        };
        self.cmds.push(c);
    }

    /// Batched single-pass MessagePairNorm + BF16 down_proj for 1..=3 controllers (count = 1..=8).
    pub fn msg_ctrl_down_batch(
        &mut self,
        items: &[(OpsBuf, OpsBuf, NativeProjection, OpsBuf, Option<OpsBuf>)],
        count: usize,
        hidden: usize,
        rank: usize,
        eps: f32,
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 3);
        let pstart = self.extra_projs.len();
        let mut c = Self::blank(OP_MSG_CTRL_DOWN_BATCH);
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        for (k, &(x, msg, down, hid, nsq)) in items.iter().enumerate() {
            c.b[k] = x;
            c.b[3 + k] = msg;
            c.b[6 + k] = hid;
            c.b[9 + k] = nsq.unwrap_or(OpsBuf::NULL);
            self.extra_projs.push(down);
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: rank as u32, dim: hidden as u32, has_gamma: 0, has_resid: 0, eps, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Batched MessageController forget+gain BF16 proj + gate apply + atomic norm_sq for 1..=3 controllers (count = 1..=8).
    pub fn msg_gate_batch(
        &mut self,
        items: &[(OpsBuf, OpsBuf, OpsBuf, NativeProjection, NativeProjection, OpsBuf, Option<OpsBuf>)],
        count: usize,
        hidden: usize,
        rank: usize,
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 3);
        let pstart = self.extra_projs.len();
        let bstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_MSG_GATE_BATCH);
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        c.bytes = bstart as u64;
        for (k, &(x, msg, hid, forget, gain, out, nsq)) in items.iter().enumerate() {
            c.b[k] = x;
            c.b[3 + k] = msg;
            c.b[6 + k] = hid;
            c.b[9 + k] = out;
            self.extra_projs.push(forget);
            self.extra_projs.push(gain);
            self.extra_bufs.push(nsq.unwrap_or(OpsBuf::NULL));
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: rank as u32, dim: hidden as u32, has_gamma: 0, has_resid: 0, eps: 0.0, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Fused decode MoE run with optional on-the-fly RMSNorm (`gamma` + `norm_sq`),
    /// optional fused sigmoid top-K router (`route_logits` + `bias` + `route_scale`), and
    /// optional fused static k=4 `mlp_sconv` + residual add epilogue!
    #[allow(clippy::too_many_arguments)]
    pub fn moe_run_decode_fused(
        &mut self,
        x: OpsBuf,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        out: OpsBuf,
        norm: Option<(OpsBuf, OpsBuf, f32)>,
        route: Option<(OpsBuf, Option<OpsBuf>, f32)>,
        conv: Option<(OpsBuf, OpsBuf, Option<OpsBuf>, f32)>,
        mut params: OpsMoeParams,
    ) {
        let mut c = Self::blank(OP_MOE_RUN);
        c.aux_u32 = 0;
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[6] = out;
        params.fuse_flags = 0;
        if let Some((gamma, nsq, eps)) = norm {
            params.fuse_flags |= 1;
            params.norm_eps = eps;
            c.b[5] = gamma;
            c.b[7] = nsq;
        }
        if let Some((rlogits, rbias, rscale)) = route {
            let bstart = self.extra_bufs.len();
            self.extra_bufs.push(rlogits);
            self.extra_bufs.push(rbias.unwrap_or(OpsBuf::NULL));
            c.bytes = bstart as u64;
            params.fuse_flags |= 8;
            if rbias.is_some() {
                params.fuse_flags |= 16;
            }
            params.pad0 = rscale.to_bits();
        }
        if let Some((cw, cs, resid, inv_sc)) = conv {
            params.fuse_flags |= 2;
            params.conv_inv_scale = inv_sc;
            c.b[8] = cw;
            c.b[9] = cs;
            if let Some(r) = resid {
                params.fuse_flags |= 4;
                c.b[10] = r;
            }
        }
        c.p = OpsParamsUnion { moe: params };
        self.cmds.push(c);
    }

    /// Fused multi-projection for 1..=6 projections sharing ONE input `x`.
    /// On decode (M <= 4, affine 4-bit g64), executes all projections in ONE Metal
    /// kernel launch staging `x` once into threadgroup half SRAM; on prefill, runs
    /// them concurrently with zero inter-projection barriers.
    pub fn project_multi(
        &mut self,
        items: &[(NativeProjection, OpsBuf)],
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        count: usize,
        use_nax: bool,
    ) {
        self.project_multi_prepped(items, x_f32, x_h, x_sum, count, use_nax, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_multi_prepped(
        &mut self,
        items: &[(NativeProjection, OpsBuf)],
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        count: usize,
        use_nax: bool,
        xh_prepped: bool,
    ) {
        if items.is_empty() {
            return;
        }
        if items.len() == 1 {
            self.project_with_prepped_xh(items[0].0, x_f32, x_h, x_sum, items[0].1, count, use_nax, xh_prepped);
            return;
        }
        for chunk in items.chunks(6) {
            let start = self.extra_projs.len();
            let mut c = Self::blank(OP_PROJECT_MULTI);
            c.flags = u32::from(use_nax) | (u32::from(xh_prepped) << 5);
            c.count = count as u32;
            c.aux_u32 = ((start as u32) << 8) | (chunk.len() as u32);
            c.b[0] = x_f32;
            c.b[1] = x_h;
            c.b[2] = x_sum;
            for (k, &(proj, out)) in chunk.iter().enumerate() {
                self.extra_projs.push(proj);
                c.b[3 + k] = out;
            }
            self.cmds.push(c);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn l2_clip_scale(
        &mut self,
        buf: OpsBuf,
        scale: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        threshold: f32,
        eps: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        self.l2_clip_scale_tree(
            buf, scale, None, count, n_heads, head_dim, base_pos, threshold, eps, log_floor, log_alpha,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn l2_clip_scale_tree(
        &mut self,
        buf: OpsBuf,
        scale: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        threshold: f32,
        eps: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        let mut c = Self::blank(OP_L2_CLIP_SCALE);
        c.b[0] = buf;
        c.b[1] = scale.unwrap_or(OpsBuf::NULL);
        c.b[2] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            l2clip: OpsL2ClipParams {
                count: count as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                has_scale: u32::from(scale.is_some()),
                base_pos: base_pos as u32,
                threshold,
                eps,
                log_floor,
                log_alpha,
            },
        };
        self.cmds.push(c);
    }

    pub fn short_conv(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        state: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        count: usize,
        channels: usize,
        inv_scale: f32,
    ) {
        self.short_conv_tree(x, weight, state, resid, out, None, None, count, channels, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn short_conv_with_hist(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        state: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        count: usize,
        channels: usize,
        inv_scale: f32,
    ) {
        self.short_conv_tree(x, weight, state, resid, out, hist, None, count, channels, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn short_conv_tree(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        state: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        channels: usize,
        inv_scale: f32,
    ) {
        let mut c = Self::blank(OP_SHORT_CONV);
        c.b[0] = x;
        c.b[1] = weight;
        c.b[2] = state;
        c.b[3] = resid.unwrap_or(OpsBuf::NULL);
        c.b[4] = out;
        c.b[5] = hist.unwrap_or(OpsBuf::NULL);
        c.b[6] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            conv: OpsConvParams {
                count: count as u32,
                channels: channels as u32,
                n_heads: 1,
                has_resid: u32::from(resid.is_some()),
                inv_scale,
                save_hist: u32::from(hist.is_some()),
            },
        };
        self.cmds.push(c);
    }

    pub fn dyn_short_conv(
        &mut self,
        x: OpsBuf,
        static_w: OpsBuf,
        dyn_w: OpsBuf,
        state: OpsBuf,
        out: OpsBuf,
        count: usize,
        channels: usize,
        n_heads: usize,
        inv_scale: f32,
    ) {
        self.dyn_short_conv_tree(x, static_w, dyn_w, state, out, None, None, count, channels, n_heads, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dyn_short_conv_with_hist(
        &mut self,
        x: OpsBuf,
        static_w: OpsBuf,
        dyn_w: OpsBuf,
        state: OpsBuf,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        count: usize,
        channels: usize,
        n_heads: usize,
        inv_scale: f32,
    ) {
        self.dyn_short_conv_tree(x, static_w, dyn_w, state, out, hist, None, count, channels, n_heads, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dyn_short_conv_tree(
        &mut self,
        x: OpsBuf,
        static_w: OpsBuf,
        dyn_w: OpsBuf,
        state: OpsBuf,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        channels: usize,
        n_heads: usize,
        inv_scale: f32,
    ) {
        let mut c = Self::blank(OP_DYN_SHORT_CONV);
        c.b[0] = x;
        c.b[1] = static_w;
        c.b[2] = dyn_w;
        c.b[3] = state;
        c.b[4] = out;
        c.b[5] = hist.unwrap_or(OpsBuf::NULL);
        c.b[6] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            conv: OpsConvParams {
                count: count as u32,
                channels: channels as u32,
                n_heads: n_heads as u32,
                has_resid: 0,
                inv_scale,
                save_hist: u32::from(hist.is_some()),
            },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_residual(
        &mut self,
        blocks: OpsBuf,
        partial: Option<OpsBuf>,
        queries: OpsBuf,
        out: OpsBuf,
        count: usize,
        dim: usize,
        n_blocks: usize,
        n_queries: usize,
        normalize_values: bool,
        pre_normalized: bool,
        eps: f32,
    ) {
        let mut c = Self::blank(OP_ATTN_RESIDUAL);
        c.b[0] = blocks;
        c.b[1] = partial.unwrap_or(OpsBuf::NULL);
        c.b[2] = queries;
        c.b[3] = out;
        c.p = OpsParamsUnion {
            attn_res: OpsAttnResParams {
                count: count as u32,
                dim: dim as u32,
                n_blocks: n_blocks as u32,
                has_partial: u32::from(partial.is_some()),
                n_queries: n_queries as u32,
                normalize_values: u32::from(normalize_values),
                pre_normalized: u32::from(pre_normalized),
                eps,
            },
        };
        self.cmds.push(c);
    }

    pub fn message_pair_norm(
        &mut self,
        x: OpsBuf,
        msg: OpsBuf,
        pair: OpsBuf,
        count: usize,
        dim: usize,
        eps: f32,
    ) {
        let mut c = Self::blank(OP_MESSAGE_PAIR_NORM);
        c.b[0] = x;
        c.b[1] = msg;
        c.b[2] = pair;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: 0,
                has_resid: 0,
                eps,
                norm_offset: 0.0,
            },
        };
        self.cmds.push(c);
    }

    pub fn message_gate_apply(
        &mut self,
        x: OpsBuf,
        msg: OpsBuf,
        forget: OpsBuf,
        gain: OpsBuf,
        out: OpsBuf,
        total_elems: usize,
    ) {
        let mut c = Self::blank(OP_MESSAGE_GATE_APPLY);
        c.count = total_elems as u32;
        c.b[0] = x;
        c.b[1] = msg;
        c.b[2] = forget;
        c.b[3] = gain;
        c.b[4] = out;
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_proj_apply(
        &mut self,
        x: OpsBuf,
        msg: OpsBuf,
        hid: OpsBuf,
        forget_w: OpsBuf,
        gain_w: OpsBuf,
        out: OpsBuf,
        count: usize,
        dim: usize,
        rank: usize,
    ) {
        let mut c = Self::blank(OP_MESSAGE_GATE_PROJ_APPLY);
        c.count = count as u32;
        c.aux_u32 = rank as u32;
        c.b[0] = x;
        c.b[1] = msg;
        c.b[2] = hid;
        c.b[3] = forget_w;
        c.b[4] = gain_w;
        c.b[5] = out;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: 0,
                has_resid: 0,
                eps: 0.0,
                norm_offset: 0.0,
            },
        };
        self.cmds.push(c);
    }

    pub fn sigmoid_gate_mul(&mut self, x: OpsBuf, gate: OpsBuf, total_elems: usize) {
        let mut c = Self::blank(OP_SIGMOID_GATE_MUL);
        c.count = total_elems as u32;
        c.b[0] = x;
        c.b[1] = gate;
        self.cmds.push(c);
    }

    pub fn kv_write(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        let mut c = Self::blank(OP_KV_WRITE);
        c.b[0] = k_in;
        c.b[1] = v_in;
        c.b[2] = k_cache;
        c.b[3] = v_cache;
        c.b[4] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[5] = v_scales.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.attn_flash_tree(
            q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj, sinks, gate,
            out, part_ml, part_o, None, params,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash_tree(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.attn_flash_tree_with_xh(
            q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj, sinks, gate,
            out, None, part_ml, part_o, tree_meta, params,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash_tree_with_xh(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        out_h: Option<OpsBuf>,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.attn_flash_tree_with_xh_xsum(
            q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj, sinks, gate,
            out, out_h, None, part_ml, part_o, tree_meta, params,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash_tree_with_xh_xsum(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        out_h: Option<OpsBuf>,
        out_xsum: Option<OpsBuf>,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        let mut c = Self::blank(OP_ATTN_FLASH);
        c.b[0] = q_buf;
        c.b[1] = k_cache;
        c.b[2] = v_cache;
        c.b[3] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[4] = v_scales.unwrap_or(OpsBuf::NULL);
        c.b[5] = rel_q.unwrap_or(OpsBuf::NULL);
        c.b[6] = rel_proj.unwrap_or(OpsBuf::NULL);
        c.b[7] = sinks.unwrap_or(OpsBuf::NULL);
        c.b[8] = gate.unwrap_or(OpsBuf::NULL);
        c.b[9] = out;
        c.b[10] = part_ml.unwrap_or(OpsBuf::NULL);
        c.b[11] = part_o.unwrap_or(OpsBuf::NULL);
        if tree_meta.is_some() || out_h.is_some() || out_xsum.is_some() {
            c.bytes = self.extra_bufs.len() as u64;
            if tree_meta.is_some() {
                c.flags |= 1;
            }
            if out_h.is_some() {
                c.flags |= 2;
            }
            if out_xsum.is_some() {
                c.flags |= 4;
            }
            self.extra_bufs.push(tree_meta.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(out_h.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(out_xsum.unwrap_or(OpsBuf::NULL));
        }
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    pub fn moe_route(
        &mut self,
        logits: OpsBuf,
        bias: Option<OpsBuf>,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        params: OpsRouteParams,
    ) {
        let mut c = Self::blank(OP_MOE_ROUTE);
        c.b[0] = logits;
        c.b[1] = bias.unwrap_or(OpsBuf::NULL);
        c.b[2] = top_ids;
        c.b[3] = top_wts;
        c.p = OpsParamsUnion { route: params };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_run(
        &mut self,
        x: OpsBuf,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        slot_out: Option<OpsBuf>,
        out: OpsBuf,
        sorted_slots: Option<OpsBuf>,
        buckets: Option<OpsBuf>,
        bucket_meta: Option<OpsBuf>,
        grid_buckets: usize,
        params: OpsMoeParams,
    ) {
        let mut c = Self::blank(OP_MOE_RUN);
        c.aux_u32 = grid_buckets as u32;
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[5] = slot_out.unwrap_or(OpsBuf::NULL);
        c.b[6] = out;
        c.b[7] = sorted_slots.unwrap_or(OpsBuf::NULL);
        c.b[8] = buckets.unwrap_or(OpsBuf::NULL);
        c.b[9] = bucket_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { moe: params };
        self.cmds.push(c);
    }

    /// Grouped small-batch MoE (`count = 1..=63`) with pre-converted FP16 `x_h`, optional fused
    /// deterministic RMSNorm (`gamma`), optional fused 1-TG sigmoid top-K router (`route_logits`,
    /// `router_bias`, `route_scale`), FP32 `slot_out` butterfly combine, and optional fused
    /// static k=4 `short_conv` + `resid` + `conv_hist` save + optional speculative `tree_meta`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_run_grouped_small(
        &mut self,
        x: OpsBuf,
        x_h: OpsBuf,
        norm: Option<(OpsBuf, f32)>,
        route: Option<(OpsBuf, Option<OpsBuf>, f32)>,
        conv: Option<(OpsBuf, OpsBuf, Option<OpsBuf>, Option<OpsBuf>, f32)>,
        tree_meta: Option<OpsBuf>,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        slot_out: OpsBuf,
        out: OpsBuf,
        sorted_slots: OpsBuf,
        buckets: OpsBuf,
        bucket_meta: Option<OpsBuf>,
        grid_buckets: usize,
        mut params: OpsMoeParams,
    ) {
        let mut c = Self::blank(OP_MOE_RUN);
        c.aux_u32 = grid_buckets as u32;
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[5] = slot_out;
        c.b[6] = out;
        c.b[7] = sorted_slots;
        c.b[8] = buckets;
        c.b[9] = bucket_meta.unwrap_or(OpsBuf::NULL);
        c.b[10] = x_h;
        if let Some((gamma, eps)) = norm {
            params.fuse_flags |= 1;
            params.norm_eps = eps;
            c.b[11] = gamma;
        }
        if conv.is_some() || route.is_some() {
            let bstart = self.extra_bufs.len();
            c.bytes = bstart as u64;
            if let Some((cw, cs, resid, hist, inv_sc)) = conv {
                self.extra_bufs.push(cw);
                self.extra_bufs.push(cs);
                self.extra_bufs.push(resid.unwrap_or(OpsBuf::NULL));
                self.extra_bufs.push(hist.unwrap_or(OpsBuf::NULL));
                self.extra_bufs.push(tree_meta.unwrap_or(OpsBuf::NULL));
                params.fuse_flags |= 2;
                params.conv_inv_scale = inv_sc;
                if resid.is_some() {
                    params.fuse_flags |= 4;
                }
                if hist.is_some() {
                    params.fuse_flags |= 256;
                }
                if tree_meta.is_some() {
                    params.fuse_flags |= 512;
                }
            } else {
                for _ in 0..5 {
                    self.extra_bufs.push(OpsBuf::NULL);
                }
            }
            if let Some((rlogits, rbias, rscale)) = route {
                self.extra_bufs.push(rlogits);
                self.extra_bufs.push(rbias.unwrap_or(OpsBuf::NULL));
                params.fuse_flags |= 8;
                if rbias.is_some() {
                    params.fuse_flags |= 16;
                }
                params.pad0 = rscale.to_bits();
            } else {
                self.extra_bufs.push(OpsBuf::NULL);
                self.extra_bufs.push(OpsBuf::NULL);
            }
        }
        c.p = OpsParamsUnion { moe: params };
        self.cmds.push(c);
    }

    pub fn copy_buf(&mut self, src: OpsBuf, dst: OpsBuf, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut c = Self::blank(OP_COPY_BUF);
        c.bytes = bytes as u64;
        c.b[0] = src;
        c.b[1] = dst;
        self.cmds.push(c);
    }

    pub fn logit_softcap_greedy(
        &mut self,
        logits: OpsBuf,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        vocab: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        let mut c = Self::blank(OP_LOGIT_SOFTCAP_GREEDY);
        c.b[0] = logits;
        c.b[1] = win_ids;
        c.b[2] = win_vals;
        c.p = OpsParamsUnion {
            logit: OpsLogitParams {
                vocab: vocab as u32,
                unpadded_vocab: unpadded_vocab as u32,
                softcap,
            },
        };
        self.cmds.push(c);
    }

    /// Fused LM head + optional softcap + tile argmax (avoids writing full logits
    /// when only the greedy token ID is needed; falls back seamlessly for non-affine4).
    pub fn lm_head_greedy(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        logits_fallback: OpsBuf,
        vocab: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        self.lm_head_greedy_prepped(
            proj, x_f32, None, None, win_ids, win_vals, logits_fallback, vocab, unpadded_vocab, softcap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_greedy_prepped(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: Option<OpsBuf>,
        x_sum: Option<OpsBuf>,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        logits_fallback: OpsBuf,
        vocab: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        let mut c = Self::blank(OP_LM_HEAD_GREEDY);
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[1] = win_ids;
        c.b[2] = win_vals;
        c.b[3] = logits_fallback;
        if let (Some(xh), Some(xs)) = (x_h, x_sum) {
            c.flags = 1;
            c.b[4] = xh;
            c.b[5] = xs;
        }
        c.p = OpsParamsUnion {
            logit: OpsLogitParams {
                vocab: vocab as u32,
                unpadded_vocab: unpadded_vocab as u32,
                softcap,
            },
        };
        self.cmds.push(c);
    }

    /// Weighted tap mixture + weighted RMSNorm over `[n_taps, tap_stride_rows, dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_rms_norm(
        &mut self,
        taps: OpsBuf,
        gamma: OpsBuf,
        out: OpsBuf,
        count: usize,
        dim: usize,
        n_taps: usize,
        tap_stride_rows: usize,
        alphas: [f32; 4],
        eps: f32,
    ) {
        let mut c = Self::blank(OP_MIX_RMS_NORM);
        c.b[0] = taps;
        c.b[1] = gamma;
        c.b[2] = out;
        c.p = OpsParamsUnion {
            mix_norm: OpsMixNormParams {
                count: count as u32,
                dim: dim as u32,
                n_taps: n_taps as u32,
                tap_stride_rows: tap_stride_rows as u32,
                eps,
                alphas,
            },
        };
        self.cmds.push(c);
    }

    /// In-place per-head RMSNorm + NeoX half-split RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &mut self,
        buf: OpsBuf,
        gamma: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) {
        self.qk_norm_rope_ext(
            buf, gamma, None, None, count, n_heads, head_dim, base_pos, eps, rope_theta,
        );
    }

    /// Extended in-place per-head RMSNorm (weighted via `gamma` or scaleless * `scaleless_scale`)
    /// + optional NeoX half-split RoPE (`rope_theta <= 0.0` skips RoPE for NoPE layers) +
    /// optional speculative `tree_meta` depth positioning.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_ext(
        &mut self,
        buf: OpsBuf,
        gamma: Option<OpsBuf>,
        scaleless_scale: Option<f32>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) {
        let mut c = Self::blank(OP_QK_NORM_ROPE);
        c.b[0] = buf;
        c.b[1] = gamma.unwrap_or(OpsBuf::NULL);
        c.b[2] = tree_meta.unwrap_or(OpsBuf::NULL);
        let (has_norm, pad0) = if gamma.is_some() {
            (1u32, 0u32)
        } else if let Some(sc) = scaleless_scale {
            (2u32, sc.to_bits())
        } else {
            (0u32, 0u32)
        };
        c.p = OpsParamsUnion {
            qk_rope: OpsQkRopeParams {
                count: count as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                base_pos: base_pos as u32,
                has_norm,
                eps,
                rope_theta,
                pad0,
            },
        };
        self.cmds.push(c);
    }

    /// Vectorized `silu(gate) * up` (`total_elems` must be a multiple of 4).
    pub fn swiglu_mul(&mut self, gate: OpsBuf, up: OpsBuf, out: OpsBuf, total_elems: usize) {
        let mut c = Self::blank(OP_SWIGLU_MUL);
        c.count = (total_elems >> 2) as u32;
        c.b[0] = gate;
        c.b[1] = up;
        c.b[2] = out;
        self.cmds.push(c);
    }

    /// Vectorized in-place residual add `dst += src` (`total_elems` must be a multiple of 4).
    pub fn add_resid(&mut self, dst: OpsBuf, src: OpsBuf, total_elems: usize) {
        let mut c = Self::blank(OP_ADD_RESID);
        c.count = (total_elems >> 2) as u32;
        c.b[0] = dst;
        c.b[1] = src;
        self.cmds.push(c);
    }

    /// Save (`mode=0`) or restore (`mode=1`) ShortConv / DynShortConv rolling `[3, channels]` history.
    pub fn conv_hist(
        &mut self,
        state: OpsBuf,
        x: Option<OpsBuf>,
        hist: OpsBuf,
        count: usize,
        channels: usize,
        restore: bool,
    ) {
        let mut c = Self::blank(OP_CONV_HIST);
        c.b[0] = state;
        c.b[1] = x.unwrap_or(OpsBuf::NULL);
        c.b[2] = hist;
        c.p = OpsParamsUnion {
            conv_hist: OpsConvHistParams {
                count: count as u32,
                channels: channels as u32,
                mode: u32::from(restore),
                pad0: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Restore ShortConv / DynShortConv rolling `[3, channels]` state from 3 arbitrary history rows
    /// `rows = [r0, r1, r2]` (used for speculative tree acceptance!).
    pub fn conv_hist_rows(
        &mut self,
        state: OpsBuf,
        hist: OpsBuf,
        channels: usize,
        rows: [u8; 3],
    ) {
        let mut c = Self::blank(OP_CONV_HIST);
        c.b[0] = state;
        c.b[2] = hist;
        let packed = u32::from(rows[0]) | (u32::from(rows[1]) << 8) | (u32::from(rows[2]) << 16);
        c.p = OpsParamsUnion {
            conv_hist: OpsConvHistParams {
                count: 3,
                channels: channels as u32,
                mode: 2,
                pad0: packed,
            },
        };
        self.cmds.push(c);
    }

    /// Single-dispatch batched ConvHist rollback across ALL conv states (192 dispatches -> 1!).
    pub fn conv_hist_restore_batch(
        &mut self,
        items_tbl: OpsBuf,
        n_items: usize,
        max_channels: usize,
        rows: [u8; 3],
        resident_bufs: &[OpsBuf],
    ) {
        let mut c = Self::blank(OP_CONV_HIST_RESTORE_BATCH);
        c.count = n_items as u32;
        c.b[0] = items_tbl;
        c.bytes = self.extra_bufs.len() as u64;
        c.aux_u32 = resident_bufs.len() as u32;
        self.extra_bufs.extend_from_slice(resident_bufs);
        let packed = u32::from(rows[0]) | (u32::from(rows[1]) << 8) | (u32::from(rows[2]) << 16);
        c.p = OpsParamsUnion {
            conv_hist: OpsConvHistParams {
                count: 3,
                channels: max_channels as u32,
                mode: 2,
                pad0: packed,
            },
        };
        self.cmds.push(c);
    }

    /// Single-dispatch batched tree KV compaction across ALL layers (48 dispatches -> 1!).
    pub fn tree_accept_kv_batch(
        &mut self,
        items_tbl: OpsBuf,
        n_layers: usize,
        max_nk: usize,
        mut params: OpsTreeKvParams,
        resident_bufs: &[OpsBuf],
    ) {
        params.nk = max_nk as u32;
        params.pad0 = n_layers as u32;
        let mut c = Self::blank(OP_TREE_ACCEPT_KV_BATCH);
        c.b[0] = items_tbl;
        c.bytes = self.extra_bufs.len() as u64;
        c.aux_u32 = resident_bufs.len() as u32;
        self.extra_bufs.extend_from_slice(resident_bufs);
        c.p = OpsParamsUnion { tree_kv: params };
        self.cmds.push(c);
    }

    /// Compact accepted speculative tree KV slots in-place: `slot(base_pos + path[j]) -> slot(base_pos + j)`.
    pub fn tree_accept_kv(
        &mut self,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        params: OpsTreeKvParams,
    ) {
        let mut c = Self::blank(OP_TREE_ACCEPT_KV);
        c.b[0] = k_cache;
        c.b[1] = v_cache;
        c.b[2] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[3] = v_scales.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { tree_kv: params };
        self.cmds.push(c);
    }

    /// Batched LM Head for M = 1..=8 tokens (reads 260 MB weights ONCE!):
    /// `write_f16 == false`: fused greedy argmax per token (`win_ids[M, tiles]`, `win_vals[M, tiles]`).
    /// `write_f16 == true`: writes FP16 `logits_f16[M, unpadded_vocab]` for DSpark Markov refinement.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_batch(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        win_ids: Option<OpsBuf>,
        win_vals: Option<OpsBuf>,
        logits_f16: Option<OpsBuf>,
        logits_fallback: OpsBuf,
        count: usize,
        cols: usize,
        vocab: usize,
        unpadded_vocab: usize,
        write_f16: bool,
        softcap: f32,
        n_tiles_stride: usize,
    ) {
        self.lm_head_batch_prepped(
            proj, x_f32, x_h, x_sum, false, win_ids, win_vals, logits_f16, logits_fallback,
            count, cols, vocab, unpadded_vocab, write_f16, softcap, n_tiles_stride,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_batch_prepped(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        xh_prepped: bool,
        win_ids: Option<OpsBuf>,
        win_vals: Option<OpsBuf>,
        logits_f16: Option<OpsBuf>,
        logits_fallback: OpsBuf,
        count: usize,
        cols: usize,
        vocab: usize,
        unpadded_vocab: usize,
        write_f16: bool,
        softcap: f32,
        n_tiles_stride: usize,
    ) {
        let mut c = Self::blank(OP_LM_HEAD_BATCH);
        c.flags = u32::from(xh_prepped);
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        c.b[3] = win_ids.unwrap_or(OpsBuf::NULL);
        c.b[4] = win_vals.unwrap_or(OpsBuf::NULL);
        c.b[5] = logits_f16.unwrap_or(OpsBuf::NULL);
        c.b[6] = logits_fallback;
        c.p = OpsParamsUnion {
            batch_head: OpsBatchHeadParams {
                count: count as u32,
                cols: cols as u32,
                vocab: vocab as u32,
                unpadded_vocab: unpadded_vocab as u32,
                write_f16: u32::from(write_f16),
                softcap,
                n_tiles: n_tiles_stride as u32,
                pad0: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Single-launch fused Q-norm+RoPE + K-norm+RoPE + FP16/INT8 KV write (tree-depth-aware).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_kv_write(
        &mut self,
        q_buf: OpsBuf,
        k_in: OpsBuf,
        v_in: OpsBuf,
        q_gamma: Option<OpsBuf>,
        k_gamma: Option<OpsBuf>,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        params: OpsQkRopeKvParams,
    ) {
        let mut c = Self::blank(OP_QK_ROPE_KV_WRITE);
        c.b[0] = q_buf;
        c.b[1] = k_in;
        c.b[2] = v_in;
        c.b[3] = q_gamma.unwrap_or(OpsBuf::NULL);
        c.b[4] = k_gamma.unwrap_or(OpsBuf::NULL);
        c.b[5] = k_cache;
        c.b[6] = v_cache;
        c.b[7] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[8] = v_scales.unwrap_or(OpsBuf::NULL);
        c.b[9] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { qk_rope_kv: params };
        self.cmds.push(c);
    }

    /// Multi-sequence zero-barrier batched Q-norm+RoPE + K-norm+RoPE + FP16/INT8 KV write.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_kv_write_batch(
        &mut self,
        q_buf: OpsBuf,
        k_in: OpsBuf,
        v_in: OpsBuf,
        q_gamma: Option<OpsBuf>,
        k_gamma: Option<OpsBuf>,
        seq_tbl: OpsBuf,
        n_seqs: usize,
        seq_kv_bufs: &[OpsBuf],
        params: OpsQkRopeKvParams,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.extend_from_slice(seq_kv_bufs);
        let mut c = Self::blank(OP_QK_ROPE_KV_BATCH);
        c.count = n_seqs as u32;
        c.bytes = bstart as u64;
        c.aux_u32 = seq_kv_bufs.len() as u32;
        c.b[0] = q_buf;
        c.b[1] = k_in;
        c.b[2] = v_in;
        c.b[3] = q_gamma.unwrap_or(OpsBuf::NULL);
        c.b[4] = k_gamma.unwrap_or(OpsBuf::NULL);
        c.b[5] = seq_tbl;
        c.p = OpsParamsUnion { qk_rope_kv: params };
        self.cmds.push(c);
    }

    /// Multi-sequence zero-barrier batched Split-K NAX + exact FP32 tail attention with optional
    /// direct `(out_h, out_xsum)` writeback for the following `o_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash_batch(
        &mut self,
        q_buf: OpsBuf,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        part_ml: OpsBuf,
        part_o: OpsBuf,
        out_h: Option<OpsBuf>,
        out_xsum: Option<OpsBuf>,
        seq_tbl: OpsBuf,
        n_seqs: usize,
        seq_kv_bufs: &[OpsBuf],
        params: OpsAttnParams,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.extend_from_slice(seq_kv_bufs);
        let mut c = Self::blank(OP_ATTN_FLASH_BATCH);
        c.count = n_seqs as u32;
        c.flags = u32::from(out_h.is_some()) | (u32::from(out_xsum.is_some()) << 1);
        c.bytes = bstart as u64;
        c.aux_u32 = seq_kv_bufs.len() as u32;
        c.b[0] = q_buf;
        c.b[1] = rel_q.unwrap_or(OpsBuf::NULL);
        c.b[2] = rel_proj.unwrap_or(OpsBuf::NULL);
        c.b[3] = sinks.unwrap_or(OpsBuf::NULL);
        c.b[4] = gate.unwrap_or(OpsBuf::NULL);
        c.b[5] = out;
        c.b[6] = part_ml;
        c.b[7] = part_o;
        c.b[8] = out_h.unwrap_or(OpsBuf::NULL);
        c.b[9] = out_xsum.unwrap_or(OpsBuf::NULL);
        c.b[10] = seq_tbl;
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    /// Multi-sequence zero-barrier batched Q+R L2-clip + log-scaling.
    #[allow(clippy::too_many_arguments)]
    pub fn qr_clip_scale_batch(
        &mut self,
        q: OpsBuf,
        q_scale: OpsBuf,
        r: OpsBuf,
        r_scale: OpsBuf,
        seq_tbl: OpsBuf,
        n_seqs: usize,
        total_tokens: usize,
        nq: usize,
        q_hd: usize,
        r_hd: usize,
        q_thresh: f32,
        r_thresh: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        let mut c = Self::blank(OP_QR_CLIP_BATCH);
        c.count = n_seqs as u32;
        c.b[0] = q;
        c.b[1] = q_scale;
        c.b[2] = r;
        c.b[3] = r_scale;
        c.b[4] = seq_tbl;
        c.p = OpsParamsUnion {
            qr_clip: OpsQrClipParams {
                count: total_tokens as u32,
                nq: nq as u32,
                q_hd: q_hd as u32,
                r_hd: r_hd as u32,
                base_pos: n_seqs as u32,
                q_thresh,
                r_thresh,
                log_floor,
                log_alpha,
            },
        };
        self.cmds.push(c);
    }

    /// Multi-sequence zero-barrier batched K/V static/dynamic ShortConv + L2-clip + V-norm + KV write.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_conv_write_batch(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_w: OpsBuf,
        v_w: OpsBuf,
        dyn_kw: Option<OpsBuf>,
        dyn_vw: Option<OpsBuf>,
        seq_tbl: OpsBuf,
        conv_tbl: OpsBuf,
        n_seqs: usize,
        resident_bufs: &[OpsBuf],
        save_hist: bool,
        mut params: OpsAttnParams,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.extend_from_slice(resident_bufs);
        params.base_pos = n_seqs as u32;
        params.splits = u32::from(dyn_kw.is_some()) | (u32::from(save_hist) << 1);
        let mut c = Self::blank(OP_KV_CONV_WRITE_BATCH);
        c.count = n_seqs as u32;
        c.bytes = bstart as u64;
        c.aux_u32 = resident_bufs.len() as u32;
        c.b[0] = k_in;
        c.b[1] = v_in;
        c.b[2] = k_w;
        c.b[3] = v_w;
        c.b[4] = dyn_kw.unwrap_or(OpsBuf::NULL);
        c.b[5] = dyn_vw.unwrap_or(OpsBuf::NULL);
        c.b[6] = seq_tbl;
        c.b[7] = conv_tbl;
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    /// Multi-sequence zero-barrier batched static k=4 ShortConvolution + optional residual + optional hist save.
    #[allow(clippy::too_many_arguments)]
    pub fn short_conv_batch(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        seq_tbl: OpsBuf,
        conv_tbl: OpsBuf,
        n_seqs: usize,
        resident_bufs: &[OpsBuf],
        total_tokens: usize,
        channels: usize,
        inv_scale: f32,
        save_hist: bool,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.extend_from_slice(resident_bufs);
        let mut c = Self::blank(OP_SHORT_CONV_BATCH);
        c.count = n_seqs as u32;
        c.bytes = bstart as u64;
        c.aux_u32 = resident_bufs.len() as u32;
        c.b[0] = x;
        c.b[1] = weight;
        c.b[2] = resid.unwrap_or(OpsBuf::NULL);
        c.b[3] = out;
        c.b[4] = seq_tbl;
        c.b[5] = conv_tbl;
        c.p = OpsParamsUnion {
            conv: OpsConvParams {
                count: total_tokens as u32,
                channels: channels as u32,
                n_heads: n_seqs as u32,
                has_resid: u32::from(resid.is_some()),
                inv_scale,
                save_hist: u32::from(save_hist),
            },
        };
        self.cmds.push(c);
    }

    /// Single-launch fused boundary: optional post-RMSNorm -> optional residual add ->
    /// optional interleaved tap capture -> optional pre-RMSNorm -> direct `x_h` + `x_sum` + optional `x_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_pre_norm_xh(
        &mut self,
        sub_in: Option<OpsBuf>,
        x_cur: OpsBuf,
        post_gamma: Option<OpsBuf>,
        pre_gamma: Option<OpsBuf>,
        x_h: Option<OpsBuf>,
        x_sum: Option<OpsBuf>,
        x_norm: Option<OpsBuf>,
        tap_dst: Option<OpsBuf>,
        params: OpsPostPreNormXhParams,
    ) {
        let mut c = Self::blank(OP_POST_PRE_NORM_XH);
        c.b[0] = sub_in.unwrap_or(OpsBuf::NULL);
        c.b[1] = x_cur;
        c.b[2] = post_gamma.unwrap_or(OpsBuf::NULL);
        c.b[3] = pre_gamma.unwrap_or(OpsBuf::NULL);
        c.b[4] = x_h.unwrap_or(OpsBuf::NULL);
        c.b[5] = x_sum.unwrap_or(OpsBuf::NULL);
        c.b[6] = x_norm.unwrap_or(OpsBuf::NULL);
        c.b[7] = tap_dst.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { post_pre: params };
        self.cmds.push(c);
    }

    /// Fused `silu(gate) * up` -> direct `out_h` + optional `out_xsum` + optional `out_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_to_xh(
        &mut self,
        gate: OpsBuf,
        up: OpsBuf,
        out_h: OpsBuf,
        out_xsum: Option<OpsBuf>,
        out_f32: Option<OpsBuf>,
        count: usize,
        dim: usize,
    ) {
        let mut c = Self::blank(OP_SWIGLU_TO_XH);
        c.count = count as u32;
        c.aux_u32 = dim as u32;
        c.flags = u32::from(out_f32.is_some()) | (u32::from(out_xsum.is_some()) << 1);
        c.b[0] = gate;
        c.b[1] = up;
        c.b[2] = out_h;
        c.b[3] = out_xsum.unwrap_or(OpsBuf::NULL);
        c.b[4] = out_f32.unwrap_or(OpsBuf::NULL);
        self.cmds.push(c);
    }

    /// Fused Gate + Up + SwiGLU -> direct `out_h` (1 NAX launch on Metal 4.1 4-bit, automatic
    /// seamless fallback on Metal 3.2 or non-4-bit checkpoints!).
    #[allow(clippy::too_many_arguments)]
    pub fn affine4_swiglu(
        &mut self,
        gate_proj: NativeProjection,
        up_proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out_h: OpsBuf,
        out_f32: Option<OpsBuf>,
        gate_tmp: Option<OpsBuf>,
        up_tmp: Option<OpsBuf>,
        out_xsum: Option<OpsBuf>,
        count: usize,
        use_nax: bool,
    ) {
        let start = self.extra_projs.len();
        self.extra_projs.push(gate_proj);
        self.extra_projs.push(up_proj);
        let mut c = Self::blank(OP_AFFINE4_SWIGLU);
        c.count = count as u32;
        c.aux_u32 = start as u32;
        c.flags = u32::from(use_nax) | (u32::from(out_f32.is_some()) << 2);
        c.b[0] = x_f32;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        c.b[3] = out_h;
        c.b[4] = out_f32.unwrap_or(OpsBuf::NULL);
        c.b[5] = gate_tmp.unwrap_or(OpsBuf::NULL);
        c.b[6] = up_tmp.unwrap_or(OpsBuf::NULL);
        c.b[7] = out_xsum.unwrap_or(OpsBuf::NULL);
        self.cmds.push(c);
    }

    /// One sequential DSpark `rnn_hidden` Markov step + folded INT8 head bias + GPU argmax -> `tok_seq[step+1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_step(
        &mut self,
        state_in: OpsBuf,
        tok_seq: OpsBuf,
        markov_w1: OpsBuf,
        draft_h: OpsBuf,
        f_rnn: OpsBuf,
        rnn_w: OpsBuf,
        rnn_b: OpsBuf,
        state_out: OpsBuf,
        latent_out: OpsBuf,
        base_logits_f16: OpsBuf,
        fold_w_i8: OpsBuf,
        fold_scale: OpsBuf,
        fold_bias: OpsBuf,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        step: usize,
        rank: usize,
        hidden: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.push(base_logits_f16);
        self.extra_bufs.push(fold_w_i8);
        self.extra_bufs.push(fold_scale);
        self.extra_bufs.push(fold_bias);
        self.extra_bufs.push(win_ids);
        self.extra_bufs.push(win_vals);
        let mut c = Self::blank(OP_DSPARK_STEP);
        c.bytes = bstart as u64;
        c.b[0] = state_in;
        c.b[1] = tok_seq;
        c.b[2] = markov_w1;
        c.b[3] = draft_h;
        c.b[4] = f_rnn;
        c.b[5] = rnn_w;
        c.b[6] = rnn_b;
        c.b[7] = state_out;
        c.b[8] = latent_out;
        c.p = OpsParamsUnion {
            dspark: OpsDsparkStepParams {
                step: step as u32,
                rank: rank as u32,
                hidden: hidden as u32,
                unpadded_vocab: unpadded_vocab as u32,
                n_tiles: ((unpadded_vocab + 511) / 512) as u32,
                softcap,
                pad0: 0,
                pad1: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Execute the recorded tape inside ONE Metal command buffer (1 GPU wait total).
    /// In-place dense BF16 LoRA update: `y += scale * ((x @ A^T) @ B^T)`.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_add(
        &mut self,
        x: OpsBuf,
        a_bf16: OpsBuf,
        b_bf16: OpsBuf,
        tmp: OpsBuf,
        y: OpsBuf,
        count: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
    ) {
        let mut c = Self::blank(OP_LORA_ADD);
        c.b[0] = x;
        c.b[1] = a_bf16;
        c.b[2] = b_bf16;
        c.b[3] = tmp;
        c.b[4] = y;
        c.p = OpsParamsUnion {
            lora: OpsLoraParams {
                count: count as u32,
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                rank: rank as u32,
                scale,
                pad0: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Stacked-MoE LoRA A projection (supports shared-A or per-expert A, f32 or f16 input).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_lora_a(
        &mut self,
        x_in: OpsBuf,
        top_ids: OpsBuf,
        a_bf16: OpsBuf,
        h_out: OpsBuf,
        count: usize,
        top_k: usize,
        in_dim: usize,
        rank: usize,
        shared_a: bool,
        per_slot_in: bool,
        in_f16: bool,
    ) {
        let mut c = Self::blank(OP_MOE_LORA_A);
        c.b[0] = x_in;
        c.b[1] = top_ids;
        c.b[2] = a_bf16;
        c.b[3] = h_out;
        let flags = u32::from(shared_a)
            | (u32::from(per_slot_in) << 1)
            | (u32::from(in_f16) << 2);
        c.p = OpsParamsUnion {
            moe_lora_a: OpsMoeLoraAParams {
                count: count as u32,
                top_k: top_k as u32,
                in_dim: in_dim as u32,
                rank: rank as u32,
                flags,
                pad0: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Stacked-MoE down-projection (W2) LoRA weighted combine add into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_lora_w2_add(
        &mut self,
        top_wts: OpsBuf,
        top_ids: OpsBuf,
        h2: OpsBuf,
        w2_b_bf16: OpsBuf,
        out: OpsBuf,
        count: usize,
        top_k: usize,
        hidden: usize,
        rank: usize,
        shared_b: bool,
        scale: f32,
    ) {
        let mut c = Self::blank(OP_MOE_LORA_W2_ADD);
        c.b[0] = top_wts;
        c.b[1] = top_ids;
        c.b[2] = h2;
        c.b[3] = w2_b_bf16;
        c.b[4] = out;
        c.p = OpsParamsUnion {
            moe_lora_w2: OpsMoeLoraW2Params {
                count: count as u32,
                top_k: top_k as u32,
                hidden: hidden as u32,
                rank: rank as u32,
                shared_b: u32::from(shared_b),
                pad0: 0,
                scale,
                pad1: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Routed MoE gate+up+activation with optional fused W1/W3 LoRA deltas + down combine.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_run_lora(
        &mut self,
        x: OpsBuf,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        out: OpsBuf,
        h1: Option<OpsBuf>,
        w1_b: Option<OpsBuf>,
        h3: Option<OpsBuf>,
        w3_b: Option<OpsBuf>,
        moe: OpsMoeParams,
        lora: OpsMoeLoraW13Params,
    ) {
        let mut c = Self::blank(OP_MOE_RUN_LORA);
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[5] = out;
        c.b[6] = h1.unwrap_or(OpsBuf::NULL);
        c.b[7] = w1_b.unwrap_or(OpsBuf::NULL);
        c.b[8] = h3.unwrap_or(OpsBuf::NULL);
        c.b[9] = w3_b.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            moe_run_lora: OpsMoeRunLoraParams { moe, lora },
        };
        self.cmds.push(c);
    }

    pub fn execute(&self, gpu: &Linear, slabs: &[*mut c_void]) -> Result<(), String> {
        if self.cmds.is_empty() {
            return Ok(());
        }
        let mut err = [0u8; 512];
        let ok = unsafe {
            emlx_ops_execute(
                gpu.handle_ptr(),
                self.cmds.as_ptr(),
                self.cmds.len(),
                if self.extra_projs.is_empty() { ptr::null() } else { self.extra_projs.as_ptr() },
                self.extra_projs.len(),
                if self.extra_bufs.is_empty() { ptr::null() } else { self.extra_bufs.as_ptr() },
                self.extra_bufs.len(),
                if slabs.is_empty() { ptr::null() } else { slabs.as_ptr() },
                slabs.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if ok {
            Ok(())
        } else {
            let end = err.iter().position(|&b| b == 0).unwrap_or(err.len());
            let msg = CStr::from_bytes_with_nul(&err[..=end.min(err.len() - 1)])
                .ok()
                .and_then(|s| s.to_str().ok())
                .unwrap_or("Metal ops execution failed");
            Err(msg.to_owned())
        }
    }
}

/// Partition `(token * top_k + slot)` assignments into contiguous buckets of at most 8 tokens
/// per expert so `ops_moe_grouped_*` reads each expert's weights once across up to 8 tokens.
pub(crate) fn build_moe_buckets(
    top_ids: &[u32],
    n_experts: usize,
    sorted_slots: &mut Vec<u32>,
    buckets: &mut Vec<OpsMoeBucket>,
) {
    sorted_slots.clear();
    buckets.clear();
    let total = top_ids.len();
    if total == 0 || n_experts == 0 {
        return;
    }
    let mut counts = vec![0u32; n_experts];
    for &eid in top_ids {
        let e = eid as usize;
        if e < n_experts {
            counts[e] += 1;
        }
    }
    let mut offsets = vec![0u32; n_experts];
    let mut acc = 0u32;
    for e in 0..n_experts {
        offsets[e] = acc;
        acc += counts[e];
    }
    sorted_slots.resize(acc as usize, 0);
    let mut curs = offsets.clone();
    for (slot, &eid) in top_ids.iter().enumerate() {
        let e = eid as usize;
        if e < n_experts {
            let pos = curs[e] as usize;
            sorted_slots[pos] = slot as u32;
            curs[e] += 1;
        }
    }
    for e in 0..n_experts {
        let mut rem = counts[e];
        let mut st = offsets[e];
        while rem > 0 {
            let take = rem.min(8);
            buckets.push(OpsMoeBucket {
                expert_id: e as u32,
                start: st,
                len: take,
                pad: 0,
            });
            st += take;
            rem -= take;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{QuantFormat, QuantMatrix};

    fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let u = (s as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn upload_f32(gpu: &Linear, data: &[f32]) -> OpsBuffer {
        let mut buf = OpsBuffer::new(gpu, data.len() * 4, true).expect("alloc");
        buf.as_mut_slice::<f32>(data.len()).copy_from_slice(data);
        buf
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn ops_norm_l2clip_convs_attnres_messages_parity() {
        let gpu = Linear::new().expect("Metal device");
        let count = 4usize;
        let dim = 64usize;

        // 1) RMSNorm with residual + gamma
        let x_data = det_vec(count * dim, 1, 1.5);
        let r_data = det_vec(count * dim, 2, 1.2);
        let g_data = det_vec(dim, 3, 0.8);
        let x_b = upload_f32(&gpu, &x_data);
        let r_b = upload_f32(&gpu, &r_data);
        let g_b = upload_f32(&gpu, &g_data);
        let o_b = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();

        let mut tape = OpsTape::default();
        tape.rms_norm(x_b.as_buf(), Some(r_b.as_buf()), Some(g_b.as_buf()), o_b.as_buf(), count, dim, 1e-6, 0.0);
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_r = r_data.clone();
        let mut ref_o = vec![0.0f32; count * dim];
        for t in 0..count {
            let mut sq = 0.0f32;
            for d in 0..dim {
                ref_r[t * dim + d] += x_data[t * dim + d];
                sq += ref_r[t * dim + d] * ref_r[t * dim + d];
            }
            let inv = (sq / dim as f32 + 1e-6).sqrt().recip();
            for d in 0..dim {
                ref_o[t * dim + d] = ref_r[t * dim + d] * inv * g_data[d];
            }
        }
        assert!(max_abs_diff(r_b.as_slice::<f32>(count * dim), &ref_r) < 1e-5);
        assert!(max_abs_diff(o_b.as_slice::<f32>(count * dim), &ref_o) < 1e-5);

        // 2) L2 clip + scale + global log scaling
        let n_heads = 4usize;
        let hd = 32usize;
        let q_data = det_vec(count * n_heads * hd, 4, 8.0);
        let s_data = det_vec(n_heads * hd, 5, 1.2);
        let q_b = upload_f32(&gpu, &q_data);
        let s_b = upload_f32(&gpu, &s_data);
        let base_pos = 10_000usize;
        let thresh = 10.0f32;
        let log_floor = 8192.0f32;
        let log_alpha = 0.1f32;

        tape.clear();
        tape.l2_clip_scale(
            q_b.as_buf(), Some(s_b.as_buf()), count, n_heads, hd,
            base_pos, thresh, 1e-6, log_floor, log_alpha,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_q = q_data.clone();
        for t in 0..count {
            let ratio = ((base_pos + t + 1) as f32) / log_floor;
            let lmul = if ratio > 1.0 { 1.0 + log_alpha * ratio.ln() } else { 1.0 };
            for h in 0..n_heads {
                let off = (t * n_heads + h) * hd;
                let mut sq = 0.0f32;
                for d in 0..hd {
                    let v = ref_q[off + d] * s_data[h * hd + d];
                    ref_q[off + d] = v;
                    sq += v * v;
                }
                let mult = (thresh / (sq.sqrt() + 1e-6)).min(1.0) * lmul;
                for d in 0..hd {
                    ref_q[off + d] *= mult;
                }
            }
        }
        assert!(max_abs_diff(q_b.as_slice::<f32>(q_data.len()), &ref_q) < 1e-4);

        // 3) Static ShortConv + Dynamic ShortConv (verifying exact tap order & rolling state!)
        let ch = 32usize;
        let cx = det_vec(count * ch, 6, 1.0);
        let cw = det_vec(ch * 4, 7, 0.5);
        let cres = det_vec(count * ch, 8, 0.7);
        let cst_init = det_vec(3 * ch, 9, 0.6);
        let cx_b = upload_f32(&gpu, &cx);
        let cw_b = upload_f32(&gpu, &cw);
        let cres_b = upload_f32(&gpu, &cres);
        let cst_b = upload_f32(&gpu, &cst_init);
        let cout_b = OpsBuffer::new(&gpu, count * ch * 4, true).unwrap();

        let inv_s5 = 5.0f32.sqrt().recip();
        tape.clear();
        tape.short_conv(
            cx_b.as_buf(), cw_b.as_buf(), cst_b.as_buf(), Some(cres_b.as_buf()),
            cout_b.as_buf(), count, ch, inv_s5,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_st = cst_init.clone();
        let mut ref_co = vec![0.0f32; count * ch];
        for c in 0..ch {
            let (mut s0, mut s1, mut s2) = (ref_st[c], ref_st[ch + c], ref_st[2 * ch + c]);
            for t in 0..count {
                let xt = cx[t * ch + c];
                let y = (cw[c * 4] * s0 + cw[c * 4 + 1] * s1 + cw[c * 4 + 2] * s2 + cw[c * 4 + 3] * xt + xt) * inv_s5 + cres[t * ch + c];
                ref_co[t * ch + c] = y;
                s0 = s1;
                s1 = s2;
                s2 = xt;
            }
            ref_st[c] = s0;
            ref_st[ch + c] = s1;
            ref_st[2 * ch + c] = s2;
        }
        assert!(max_abs_diff(cout_b.as_slice::<f32>(count * ch), &ref_co) < 1e-5);
        assert!(max_abs_diff(cst_b.as_slice::<f32>(3 * ch), &ref_st) < 1e-5);

        // Dynamic ShortConv: lag 0 -> x[t], lag 1 -> s2 (t-1), lag 2 -> s1 (t-2), lag 3 -> s0 (t-3), scale 1/3
        let dh = 4usize;
        let dsw = det_vec(4 * ch, 10, 0.4);
        let ddw = det_vec(count * dh * 4, 11, 0.3);
        let dst_b = upload_f32(&gpu, &cst_init);
        let dsw_b = upload_f32(&gpu, &dsw);
        let ddw_b = upload_f32(&gpu, &ddw);
        let dout_b = OpsBuffer::new(&gpu, count * ch * 4, true).unwrap();
        tape.clear();
        tape.dyn_short_conv(
            cx_b.as_buf(), dsw_b.as_buf(), ddw_b.as_buf(), dst_b.as_buf(),
            dout_b.as_buf(), count, ch, dh, 1.0 / 3.0,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_do = vec![0.0f32; count * ch];
        let mut ref_dst = cst_init.clone();
        for c in 0..ch {
            let h = c / (ch / dh);
            let (mut s0, mut s1, mut s2) = (ref_dst[c], ref_dst[ch + c], ref_dst[2 * ch + c]);
            for t in 0..count {
                let xt = cx[t * ch + c];
                let db = (t * dh + h) * 4;
                let y = (xt * (dsw[c] + ddw[db])
                    + s2 * (dsw[ch + c] + ddw[db + 1])
                    + s1 * (dsw[2 * ch + c] + ddw[db + 2])
                    + s0 * (dsw[3 * ch + c] + ddw[db + 3])
                    + xt) / 3.0;
                ref_do[t * ch + c] = y;
                s0 = s1;
                s1 = s2;
                s2 = xt;
            }
            ref_dst[c] = s0;
            ref_dst[ch + c] = s1;
            ref_dst[2 * ch + c] = s2;
        }
        assert!(max_abs_diff(dout_b.as_slice::<f32>(count * ch), &ref_do) < 1e-5);
        assert!(max_abs_diff(dst_b.as_slice::<f32>(3 * ch), &ref_dst) < 1e-5);

        // 4) Block AttentionResidual (n_blocks=3, has_partial=true, n_queries=3, normalize_values=true)
        let n_blocks = 3usize;
        let nq_res = 3usize;
        let blks_data = det_vec(n_blocks * count * dim, 12, 1.3);
        let part_data = det_vec(count * dim, 13, 1.1);
        let qr_data = det_vec(nq_res * dim, 14, 0.7);
        let blks_b = upload_f32(&gpu, &blks_data);
        let part_b = upload_f32(&gpu, &part_data);
        let qr_b = upload_f32(&gpu, &qr_data);
        let res_o = OpsBuffer::new(&gpu, nq_res * count * dim * 4, true).unwrap();

        tape.clear();
        tape.attn_residual(
            blks_b.as_buf(), Some(part_b.as_buf()), qr_b.as_buf(), res_o.as_buf(),
            count, dim, n_blocks, nq_res, true, false, 1e-6,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_ar = vec![0.0f32; nq_res * count * dim];
        let total_s = n_blocks + 1;
        let sc = (dim as f32).sqrt().recip();
        for t in 0..count {
            let mut states = Vec::with_capacity(total_s);
            for b in 0..n_blocks {
                let off = (b * count + t) * dim;
                states.push(&blks_data[off..off + dim]);
            }
            states.push(&part_data[t * dim..(t + 1) * dim]);
            let invs: Vec<f32> = states.iter().map(|st| {
                let sq: f32 = st.iter().map(|v| v * v).sum();
                (sq / dim as f32 + 1e-6).sqrt().recip()
            }).collect();
            for q in 0..nq_res {
                let qv = &qr_data[q * dim..(q + 1) * dim];
                let logits: Vec<f32> = (0..total_s).map(|s| {
                    let dot: f32 = qv.iter().zip(states[s].iter()).map(|(a, b)| a * b).sum();
                    dot * invs[s] * sc
                }).collect();
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let out_off = (q * count + t) * dim;
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for s in 0..total_s {
                        acc += (exps[s] / sum) * (states[s][d] * invs[s]);
                    }
                    ref_ar[out_off + d] = acc;
                }
            }
        }
        assert!(max_abs_diff(res_o.as_slice::<f32>(ref_ar.len()), &ref_ar) < 1e-5);

        // 5) Message pair norm + message gate apply
        let m_data = det_vec(count * dim, 15, 0.9);
        let f_data = det_vec(count * dim, 16, 0.5);
        let g2_data = det_vec(count * dim, 17, 0.5);
        let m_b = upload_f32(&gpu, &m_data);
        let f_b = upload_f32(&gpu, &f_data);
        let g2_b = upload_f32(&gpu, &g2_data);
        let pair_b = OpsBuffer::new(&gpu, count * 2 * dim * 4, true).unwrap();
        let mg_o = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();

        tape.clear();
        tape.message_pair_norm(x_b.as_buf(), m_b.as_buf(), pair_b.as_buf(), count, dim, 1e-6);
        tape.message_gate_apply(x_b.as_buf(), m_b.as_buf(), f_b.as_buf(), g2_b.as_buf(), mg_o.as_buf(), count * dim);
        tape.execute(&gpu, &[]).unwrap();

        let ref_mg: Vec<f32> = (0..count * dim)
            .map(|i| (1.0 - f_data[i].tanh()) * x_data[i] + g2_data[i].tanh() * m_data[i])
            .collect();
        assert!(max_abs_diff(mg_o.as_slice::<f32>(count * dim), &ref_mg) < 1e-5);
    }

    #[test]
    fn ops_attn_fp16_and_int8_split_decode_parity() {
        let gpu = Linear::new().expect("Metal device");
        let nq = 4usize;
        let nk = 2usize;
        let hd = 64usize;
        let d_rel = 16usize;
        let rel_extent = 64usize;
        let total_len = 160usize; // > 128 so split-K decode triggers!

        let q_all = det_vec(total_len * nq * hd, 21, 0.6);
        let k_all = det_vec(total_len * nk * hd, 22, 0.6);
        let v_all = det_vec(total_len * nk * hd, 23, 0.6);
        let rq_all = det_vec(total_len * nq * d_rel, 24, 0.4);
        let rel_proj = det_vec(d_rel * rel_extent, 25, 0.3);
        let sinks = det_vec(total_len * nq, 26, 0.5);
        let gates = det_vec(total_len * nq * hd, 27, 0.7);

        let k_b = upload_f32(&gpu, &k_all);
        let v_b = upload_f32(&gpu, &v_all);
        let q_last = upload_f32(&gpu, &q_all[(total_len - 1) * nq * hd..]);
        let rq_last = upload_f32(&gpu, &rq_all[(total_len - 1) * nq * d_rel..]);
        let rp_b = upload_f32(&gpu, &rel_proj);
        let sk_last = upload_f32(&gpu, &sinks[(total_len - 1) * nq..]);
        let gt_last = upload_f32(&gpu, &gates[(total_len - 1) * nq * hd..]);

        // CPU exact reference at position total_len - 1
        let qpos = total_len - 1;
        let scale = (hd as f32).sqrt().recip();
        let mut ref_out = vec![0.0f32; nq * hd];
        for h in 0..nq {
            let kh = h / (nq / nk);
            let qv = &q_all[(qpos * nq + h) * hd..((qpos * nq + h + 1) * hd)];
            let rqv = &rq_all[(qpos * nq + h) * d_rel..((qpos * nq + h + 1) * d_rel)];
            let sink_v = sinks[qpos * nq + h];
            let mut scores = Vec::with_capacity(total_len);
            let mut mx = sink_v;
            for kp in 0..total_len {
                let kv = &k_all[(kp * nk + kh) * hd..((kp * nk + kh + 1) * hd)];
                let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                let dist = qpos - kp;
                if dist < rel_extent {
                    for r in 0..d_rel {
                        s += rqv[r] * rel_proj[r * rel_extent + dist];
                    }
                }
                mx = mx.max(s);
                scores.push(s);
            }
            let mut denom = (sink_v - mx).exp();
            let mut acc = vec![0.0f32; hd];
            for (kp, &s) in scores.iter().enumerate() {
                let w = (s - mx).exp();
                denom += w;
                let vv = &v_all[(kp * nk + kh) * hd..((kp * nk + kh + 1) * hd)];
                for d in 0..hd {
                    acc[d] += w * vv[d];
                }
            }
            for d in 0..hd {
                let g = gates[(qpos * nq + h) * hd + d];
                let sig = 1.0 / (1.0 + (-g).exp());
                ref_out[h * hd + d] = (acc[d] / denom) * sig;
            }
        }

        // Test BOTH FP16 KV (single-pass & split-K) AND INT8 KV (split-K)!
        for &kv_int8 in &[0u32, 1u32] {
            let elem_bytes = if kv_int8 == 0 { 2usize } else { 1usize };
            let kc = OpsBuffer::new(&gpu, total_len * nk * hd * elem_bytes, false).unwrap();
            let vc = OpsBuffer::new(&gpu, total_len * nk * hd * elem_bytes, false).unwrap();
            let ks = OpsBuffer::new(&gpu, total_len * nk * 2, false).unwrap();
            let vs = OpsBuffer::new(&gpu, total_len * nk * 2, false).unwrap();
            let out_b = OpsBuffer::new(&gpu, nq * hd * 4, true).unwrap();
            let splits = 8u32;
            let pml = OpsBuffer::new(&gpu, (nq * splits as usize) * 8, false).unwrap();
            let po = OpsBuffer::new(&gpu, (nq * splits as usize * hd) * 4, false).unwrap();

            let mut tape = OpsTape::default();
            tape.kv_write(
                k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(),
                Some(ks.as_buf()), Some(vs.as_buf()),
                OpsAttnParams {
                    count: total_len as u32, base_pos: 0, nq: nq as u32, nk: nk as u32,
                    head_dim: hd as u32, kv_cap: total_len as u32, sliding: 0,
                    d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                    has_sink: 1, has_gate: 1, kv_int8, scale, splits,
                    k_clip_thresh: 0.0, v_norm_eps: 0.0,
                },
            );
            tape.attn_flash(
                q_last.as_buf(), kc.as_buf(), vc.as_buf(), Some(ks.as_buf()), Some(vs.as_buf()),
                Some(rq_last.as_buf()), Some(rp_b.as_buf()), Some(sk_last.as_buf()), Some(gt_last.as_buf()),
                out_b.as_buf(), Some(pml.as_buf()), Some(po.as_buf()),
                OpsAttnParams {
                    count: 1, base_pos: qpos as u32, nq: nq as u32, nk: nk as u32,
                    head_dim: hd as u32, kv_cap: total_len as u32, sliding: 0,
                    d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                    has_sink: 1, has_gate: 1, kv_int8, scale, splits,
                    k_clip_thresh: 0.0, v_norm_eps: 0.0,
                },
            );
            tape.execute(&gpu, &[]).unwrap();
            let diff = max_abs_diff(out_b.as_slice::<f32>(nq * hd), &ref_out);
            let tol = if kv_int8 == 0 { 2e-3 } else { 1.5e-2 };
            assert!(diff < tol, "kv_int8={kv_int8} diff={diff} exceeded tol={tol}");
        }
    }

    #[test]
    fn ops_moe_nvfp4_decode_and_grouped_parity() {
        let gpu = Linear::new().expect("Metal device");
        let n_experts = 6usize;
        let top_k = 2usize;
        let hidden = 128usize;
        let inter = 64usize; // non-multiple of 256 to exercise edge sizes too!
        let count = 5usize;

        let x_data = det_vec(count * hidden, 31, 0.8);
        let r_logits = det_vec(count * n_experts, 32, 1.5);
        let r_bias = det_vec(n_experts, 33, 0.3);

        // Quantize synthetic NVFP4 experts with nontrivial per-expert weight_scale_2
        let mut gate_bufs = Vec::new();
        let mut up_bufs = Vec::new();
        let mut down_bufs = Vec::new();
        let mut gate_deq = Vec::new();
        let mut up_deq = Vec::new();
        let mut down_deq = Vec::new();
        let mut planes_cpu = Vec::new();

        for e in 0..n_experts {
            let gw = det_vec(inter * hidden, 100 + e as u32 * 3, 0.5);
            let uw = det_vec(inter * hidden, 101 + e as u32 * 3, 0.5);
            let dw = det_vec(hidden * inter, 102 + e as u32 * 3, 0.5);
            let gq = QuantMatrix::from_f32(QuantFormat::NvFp4, inter, hidden, &gw).unwrap();
            let uq = QuantMatrix::from_f32(QuantFormat::NvFp4, inter, hidden, &uw).unwrap();
            let dq = QuantMatrix::from_f32(QuantFormat::NvFp4, hidden, inter, &dw).unwrap();
            let gs2 = 0.75 + 0.1 * e as f32;
            let us2 = 1.15 - 0.05 * e as f32;
            let ds2 = 0.9 + 0.08 * e as f32;

            gate_deq.push(gq.dequantize_f32().into_iter().map(|v| v * gs2).collect::<Vec<_>>());
            up_deq.push(uq.dequantize_f32().into_iter().map(|v| v * us2).collect::<Vec<_>>());
            down_deq.push(dq.dequantize_f32().into_iter().map(|v| v * ds2).collect::<Vec<_>>());

            let mut gb = OpsBuffer::new(&gpu, gq.as_bytes().len(), true).unwrap();
            gb.as_mut_slice::<u8>(gq.as_bytes().len()).copy_from_slice(gq.as_bytes());
            let mut ub = OpsBuffer::new(&gpu, uq.as_bytes().len(), true).unwrap();
            ub.as_mut_slice::<u8>(uq.as_bytes().len()).copy_from_slice(uq.as_bytes());
            let mut db = OpsBuffer::new(&gpu, dq.as_bytes().len(), true).unwrap();
            db.as_mut_slice::<u8>(dq.as_bytes().len()).copy_from_slice(dq.as_bytes());

            planes_cpu.push(OpsMoePlanePtr {
                gate_addr: gb.gpu_address(),
                up_addr: ub.gpu_address(),
                down_addr: db.gpu_address(),
                gate_scale2: gq.tensor_scale() * gs2,
                up_scale2: uq.tensor_scale() * us2,
                down_scale2: dq.tensor_scale() * ds2,
                pad: 0,
            });
            gate_bufs.push(gb);
            up_bufs.push(ub);
            down_bufs.push(db);
        }

        let mut slabs: Vec<*mut c_void> = Vec::new();
        for b in gate_bufs.iter().chain(up_bufs.iter()).chain(down_bufs.iter()) {
            slabs.push(b.raw());
        }

        let x_b = upload_f32(&gpu, &x_data);
        let rl_b = upload_f32(&gpu, &r_logits);
        let rb_b = upload_f32(&gpu, &r_bias);
        let ids_b = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
        let wts_b = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
        let mut pl_b = OpsBuffer::new(&gpu, planes_cpu.len() * std::mem::size_of::<OpsMoePlanePtr>(), true).unwrap();
        pl_b.as_mut_slice::<OpsMoePlanePtr>(planes_cpu.len()).copy_from_slice(&planes_cpu);
        let mid_b = OpsBuffer::new(&gpu, count * top_k * inter * 4, false).unwrap();
        let sout_b = OpsBuffer::new(&gpu, count * top_k * hidden * 4, false).unwrap();
        let out_dec = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
        let out_grp = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();

        let route_scale = 8.0f32;
        let gate_cap = 4.0f32;
        let up_cap = 25.0f32;
        let moe_p = OpsMoeParams {
            count: count as u32, top_k: top_k as u32, hidden: hidden as u32, inter: inter as u32,
            fmt: 0, act_mode: 1, gate_cap, up_cap,
            n_experts: n_experts as u32, fixed_buckets: 0, tile_m: 0,
            fuse_flags: 0, norm_eps: 0.0, conv_inv_scale: 0.0, pad0: 0, pad1: 0,
        };

        // 1) Route + ungrouped decode MoE path (uses ops_moe_down_combine_par)
        let mut tape = OpsTape::default();
        tape.moe_route(
            rl_b.as_buf(), Some(rb_b.as_buf()), ids_b.as_buf(), wts_b.as_buf(),
            OpsRouteParams { count: count as u32, n_experts: n_experts as u32, top_k: top_k as u32, use_sigmoid: 1, has_bias: 1, route_scale },
        );
        tape.moe_run(
            x_b.as_buf(), ids_b.as_buf(), wts_b.as_buf(), pl_b.as_buf(),
            mid_b.as_buf(), None, out_dec.as_buf(), None, None, None, 0, moe_p,
        );
        tape.execute(&gpu, &slabs).unwrap();

        // 2) Grouped bucketed prefill MoE path (host buckets)
        let top_ids = ids_b.as_slice::<u32>(count * top_k);
        let top_wts = wts_b.as_slice::<f32>(count * top_k);
        let mut sorted = Vec::new();
        let mut buckets = Vec::new();
        build_moe_buckets(top_ids, n_experts, &mut sorted, &mut buckets);
        let mut ss_b = OpsBuffer::new(&gpu, sorted.len() * 8, true).unwrap();
        ss_b.as_mut_slice::<u32>(sorted.len()).copy_from_slice(&sorted);
        let mut bk_b = OpsBuffer::new(&gpu, (count * top_k).max(buckets.len()) * std::mem::size_of::<OpsMoeBucket>(), true).unwrap();
        bk_b.as_mut_slice::<OpsMoeBucket>(buckets.len()).copy_from_slice(&buckets);

        let mut moe_p_host = moe_p;
        moe_p_host.fixed_buckets = buckets.len() as u32;
        tape.clear();
        tape.moe_run(
            x_b.as_buf(), ids_b.as_buf(), wts_b.as_buf(), pl_b.as_buf(),
            mid_b.as_buf(), Some(sout_b.as_buf()), out_grp.as_buf(),
            Some(ss_b.as_buf()), Some(bk_b.as_buf()), None, buckets.len(), moe_p_host,
        );
        tape.execute(&gpu, &slabs).unwrap();

        // 3) GPU-built buckets path (single-CB resident prefill)
        let out_gpu_grp = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
        let meta_b = OpsBuffer::new(&gpu, 16, false).unwrap();
        let max_bkts = (n_experts + (count * top_k) / 8 + 1).min(count * top_k);
        tape.clear();
        tape.moe_run(
            x_b.as_buf(), ids_b.as_buf(), wts_b.as_buf(), pl_b.as_buf(),
            mid_b.as_buf(), Some(sout_b.as_buf()), out_gpu_grp.as_buf(),
            Some(ss_b.as_buf()), Some(bk_b.as_buf()), Some(meta_b.as_buf()), max_bkts, moe_p,
        );
        tape.execute(&gpu, &slabs).unwrap();

        // CPU reference
        let mut ref_out = vec![0.0f32; count * hidden];
        for t in 0..count {
            let xt = &x_data[t * hidden..(t + 1) * hidden];
            for k in 0..top_k {
                let e = top_ids[t * top_k + k] as usize;
                let wt = top_wts[t * top_k + k];
                let mut mid = vec![0.0f32; inter];
                for r in 0..inter {
                    let g: f32 = gate_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                    let u: f32 = up_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                    let sg = 1.0 / (1.0 + (-g).exp());
                    mid[r] = ((g / gate_cap).tanh() * gate_cap * sg) * ((u / up_cap).tanh() * up_cap);
                }
                for r in 0..hidden {
                    let d: f32 = down_deq[e][r * inter..(r + 1) * inter].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                    ref_out[t * hidden + r] += d * wt;
                }
            }
        }
        let d_dec = max_abs_diff(out_dec.as_slice::<f32>(count * hidden), &ref_out);
        let d_grp = max_abs_diff(out_grp.as_slice::<f32>(count * hidden), &ref_out);
        let d_gpu = max_abs_diff(out_gpu_grp.as_slice::<f32>(count * hidden), &ref_out);
        let d_dec_grp = max_abs_diff(out_dec.as_slice::<f32>(count * hidden), out_grp.as_slice::<f32>(count * hidden));
        // Both decode and grouped MoE paths use FP16 mid/slot_out (~1e-3 relative precision).
        let scale_ref = ref_out.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(d_dec < 2e-3 * scale_ref, "d_dec={d_dec} scale={scale_ref}");
        assert!(d_grp < 2e-3 * scale_ref, "d_grp={d_grp} scale={scale_ref}");
        assert!(d_gpu < 2e-3 * scale_ref, "d_gpu={d_gpu} scale={scale_ref}");
        assert!(d_dec_grp < 2e-3 * scale_ref, "d_dec_grp={d_dec_grp} scale={scale_ref}");
        assert!(max_abs_diff(out_grp.as_slice::<f32>(count * hidden), out_gpu_grp.as_slice::<f32>(count * hidden)) < 1e-4);
    }

    #[test]
    fn ops_attn_flash_nax_fp16_int8_sliding_and_gqa3_parity() {
        let gpu = Linear::new().expect("Metal device");
        // Exercise both gqa=3 (hd=128, full causal, Inkling-2 global) and gqa=8 (hd=64, sliding=32)
        // with count=40 (>= 16 triggers Metal 4.1 ops_attn_flash_nax!), banded rel-bias, sinks & gate.
        let configs = [
            (6usize, 2usize, 128usize, 0usize, 16usize, 48usize, 40usize),
            (16usize, 2usize, 64usize, 32usize, 16usize, 32usize, 40usize),
        ];
        for &(nq, nk, hd, sliding, d_rel, rel_extent, count) in &configs {
            let prefix = 24usize;
            let total = prefix + count;
            let q_all = det_vec(total * nq * hd, 71 + hd as u32, 0.5);
            let k_all = det_vec(total * nk * hd, 72 + hd as u32, 0.5);
            let v_all = det_vec(total * nk * hd, 73 + hd as u32, 0.5);
            let rq_all = det_vec(total * nq * d_rel, 74 + hd as u32, 0.35);
            let rel_proj = det_vec(d_rel * rel_extent, 75 + hd as u32, 0.25);
            let sinks = det_vec(total * nq, 76 + hd as u32, 0.4);
            let gates = det_vec(total * nq * hd, 77 + hd as u32, 0.6);

            let scale = (hd as f32).sqrt().recip();
            let mut ref_out = vec![0.0f32; count * nq * hd];
            for t in 0..count {
                let qpos = prefix + t;
                let k_lo = if sliding > 0 && qpos + 1 > sliding { qpos + 1 - sliding } else { 0 };
                for h in 0..nq {
                    let kh = h / (nq / nk);
                    let qv = &q_all[(qpos * nq + h) * hd..(qpos * nq + h + 1) * hd];
                    let rqv = &rq_all[(qpos * nq + h) * d_rel..(qpos * nq + h + 1) * d_rel];
                    let sink_v = sinks[qpos * nq + h];
                    let mut scores = Vec::with_capacity(qpos + 1 - k_lo);
                    let mut mx = sink_v;
                    for kp in k_lo..=qpos {
                        let kv = &k_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                        let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        let dist = qpos - kp;
                        if dist < rel_extent {
                            for r in 0..d_rel {
                                s += rqv[r] * rel_proj[r * rel_extent + dist];
                            }
                        }
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut denom = (sink_v - mx).exp();
                    let mut acc = vec![0.0f32; hd];
                    for (j, &s) in scores.iter().enumerate() {
                        let kp = k_lo + j;
                        let w = (s - mx).exp();
                        denom += w;
                        let vv = &v_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += w * vv[d];
                        }
                    }
                    for d in 0..hd {
                        let g = gates[(qpos * nq + h) * hd + d];
                        let sig = 1.0 / (1.0 + (-g).exp());
                        ref_out[(t * nq + h) * hd + d] = (acc[d] / denom) * sig;
                    }
                }
            }

            let k_b = upload_f32(&gpu, &k_all);
            let v_b = upload_f32(&gpu, &v_all);
            let q_chunk = upload_f32(&gpu, &q_all[prefix * nq * hd..]);
            let rq_chunk = upload_f32(&gpu, &rq_all[prefix * nq * d_rel..]);
            let rp_b = upload_f32(&gpu, &rel_proj);
            let sk_chunk = upload_f32(&gpu, &sinks[prefix * nq..]);
            let gt_chunk = upload_f32(&gpu, &gates[prefix * nq * hd..]);
            let kv_cap = if sliding > 0 { sliding + count } else { total };

            for &kv_int8 in &[0u32, 1u32] {
                let eb = if kv_int8 == 0 { 2usize } else { 1usize };
                let kc = OpsBuffer::new(&gpu, kv_cap * nk * hd * eb, false).unwrap();
                let vc = OpsBuffer::new(&gpu, kv_cap * nk * hd * eb, false).unwrap();
                let ks = OpsBuffer::new(&gpu, kv_cap * nk * 2, false).unwrap();
                let vs = OpsBuffer::new(&gpu, kv_cap * nk * 2, false).unwrap();
                let out_b = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();

                let mut tape = OpsTape::default();
                tape.kv_write(
                    k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(),
                    Some(ks.as_buf()), Some(vs.as_buf()),
                    OpsAttnParams {
                        count: total as u32, base_pos: 0, nq: nq as u32, nk: nk as u32,
                        head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                        d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                        has_sink: 1, has_gate: 1, kv_int8, scale, splits: 1,
                        k_clip_thresh: 0.0, v_norm_eps: 0.0,
                    },
                );
                tape.attn_flash(
                    q_chunk.as_buf(), kc.as_buf(), vc.as_buf(), Some(ks.as_buf()), Some(vs.as_buf()),
                    Some(rq_chunk.as_buf()), Some(rp_b.as_buf()), Some(sk_chunk.as_buf()), Some(gt_chunk.as_buf()),
                    out_b.as_buf(), None, None,
                    OpsAttnParams {
                        count: count as u32, base_pos: prefix as u32, nq: nq as u32, nk: nk as u32,
                        head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                        d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                        has_sink: 1, has_gate: 1, kv_int8, scale, splits: 1,
                        k_clip_thresh: 0.0, v_norm_eps: 0.0,
                    },
                );
                tape.execute(&gpu, &[]).unwrap();
                let diff = max_abs_diff(out_b.as_slice::<f32>(ref_out.len()), &ref_out);
                let tol = if kv_int8 == 0 { 3e-3 } else { 2e-2 };
                assert!(
                    diff < tol,
                    "ops_attn_flash_nax (nq={nq} nk={nk} hd={hd} sl={sliding} int8={kv_int8}) diff={diff} > {tol}"
                );
            }
        }
    }

    #[test]
    fn ops_affine4_multi_decode_greedy_head_and_bf16_k4_parity() {
        use crate::linear::Affine;
        use safetensors::Dtype;
        let gpu = Linear::new().expect("Metal device");
        let cols = 768usize; // non-512 multiple (768 = 12 * 64 = 3 * 256), matches Inkling-2's 2304 pattern!
        let ng = cols / 64;
        let x_data = det_vec(cols, 91, 0.7);
        let x_b = upload_f32(&gpu, &x_data);

        // Build 6 distinct Affine 4-bit g64 projections (varying row counts including narrow 16 & 63)
        let row_counts = [128usize, 63, 96, 16, 64, 48];
        let mut packed_bufs = Vec::new();
        let mut projs = Vec::new();
        let mut y_bufs = Vec::new();
        let mut refs = Vec::new();

        for (pi, &rows) in row_counts.iter().enumerate() {
            let mut w_u32 = vec![0u32; rows * (cols / 8)];
            let mut sc_bf16 = vec![0u16; rows * ng];
            let mut bi_bf16 = vec![0u16; rows * ng];
            let mut ref_y = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for g in 0..ng {
                    let sc = 0.05 + 0.01 * (((r + g + pi * 7) % 11) as f32);
                    let bi = -0.35 + 0.03 * (((r * 3 + g + pi) % 9) as f32);
                    let sc_u16 = (sc.to_bits() >> 16) as u16;
                    let bi_u16 = (bi.to_bits() >> 16) as u16;
                    sc_bf16[r * ng + g] = sc_u16;
                    bi_bf16[r * ng + g] = bi_u16;
                    let sc_f = f32::from_bits((sc_u16 as u32) << 16);
                    let bi_f = f32::from_bits((bi_u16 as u32) << 16);
                    for wi in 0..8 {
                        let mut word = 0u32;
                        for k in 0..8 {
                            let nib = ((r * 13 + g * 7 + wi * 5 + k * 3 + pi * 17) & 15) as u32;
                            word |= nib << (k * 4);
                            let val = (nib as f32) * sc_f + bi_f;
                            acc += val * x_data[g * 64 + wi * 8 + k];
                        }
                        w_u32[r * (cols / 8) + g * 8 + wi] = word;
                    }
                }
                ref_y[r] = acc;
            }
            let w_bytes: Vec<u8> = w_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let s_bytes: Vec<u8> = sc_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = bi_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let aff = Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &s_bytes, biases: &b_bytes };
            let total_b = w_bytes.len() + s_bytes.len() + b_bytes.len() + 512;
            let pk = gpu.pack(cols, &w_bytes, Some(aff), total_b).unwrap();
            let mat = crate::checkpoint::Matrix {
                dtype: Dtype::U32,
                rows,
                width: cols,
                data: &w_bytes,
                affine: Some(aff),
                native_quant: None,
                fractional_q4: None,
                packed: Some(&pk),
                quant: None,
            };
            projs.push(NativeProjection::matrix(&mat).unwrap());
            packed_bufs.push(pk);
            y_bufs.push(OpsBuffer::new(&gpu, rows * 4, true).unwrap());
            refs.push(ref_y);
        }

        // 1) Fused project_multi (6 projections in 1 kernel launch)
        let items: Vec<(NativeProjection, OpsBuf)> = projs
            .iter()
            .zip(y_bufs.iter())
            .map(|(&p, y)| (p, y.as_buf()))
            .collect();
        let mut tape = OpsTape::default();
        tape.project_multi(&items, x_b.as_buf(), OpsBuf::NULL, OpsBuf::NULL, 1, false);
        tape.execute(&gpu, &[]).unwrap();
        for (pi, &rows) in row_counts.iter().enumerate() {
            let got = y_bufs[pi].as_slice::<f32>(rows);
            let diff = max_abs_diff(got, &refs[pi]);
            assert!(diff < 2e-2, "project_multi[{pi}] diff={diff}");
        }

        // 2) Fused lm_head_greedy (on proj 0, 128 rows, unpadded=120, softcap=30.0)
        let unpadded = 120usize;
        let softcap = 30.0f32;
        let n_tiles = (unpadded + 511) / 512;
        let wids = OpsBuffer::new(&gpu, n_tiles * 4, true).unwrap();
        let wvals = OpsBuffer::new(&gpu, n_tiles * 4, true).unwrap();
        let lg_fb = OpsBuffer::new(&gpu, row_counts[0] * 4, true).unwrap();
        tape.clear();
        tape.lm_head_greedy(
            projs[0], x_b.as_buf(), wids.as_buf(), wvals.as_buf(), lg_fb.as_buf(),
            row_counts[0], unpadded, softcap,
        );
        tape.execute(&gpu, &[]).unwrap();
        let (exp_i, exp_v) = refs[0][..unpadded]
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, (v / softcap).tanh() * softcap))
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
                if v > bv || (v == bv && i < bi) { (i, v) } else { (bi, bv) }
            });
        assert_eq!(wids.as_slice::<u32>(1)[0], exp_i);
        assert!((wvals.as_slice::<f32>(1)[0] - exp_v).abs() < 2e-2);

        // 3) High-occupancy ops_dense_bf16_decode_k4 (rows=64, cols=768 BF16)
        let drows = 64usize;
        let dw_f32 = det_vec(drows * cols, 99, 0.5);
        let dw_bf16: Vec<u16> = dw_f32.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let dw_bytes: Vec<u8> = dw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dpk = gpu.pack(cols, &dw_bytes, None, dw_bytes.len() + 256).unwrap();
        let dmat = crate::checkpoint::Matrix {
            dtype: Dtype::BF16,
            rows: drows,
            width: cols,
            data: &dw_bytes,
            affine: None,
            native_quant: None,
            fractional_q4: None,
            packed: Some(&dpk),
            quant: None,
        };
        let dproj = NativeProjection::matrix(&dmat).unwrap();
        let dy_b = OpsBuffer::new(&gpu, drows * 4, true).unwrap();
        tape.clear();
        tape.project(dproj, x_b.as_buf(), OpsBuf::NULL, OpsBuf::NULL, dy_b.as_buf(), 1, false);
        tape.execute(&gpu, &[]).unwrap();
        let mut ref_dy = vec![0.0f32; drows];
        for r in 0..drows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                let w = f32::from_bits((dw_bf16[r * cols + c] as u32) << 16);
                acc += w * x_data[c];
            }
            ref_dy[r] = acc;
        }
        let ddiff = max_abs_diff(dy_b.as_slice::<f32>(drows), &ref_dy);
        assert!(ddiff < 2e-3, "dense_bf16_decode_k4 diff={ddiff}");
    }

    #[test]
    fn ops_attn_split_nax_serial_vs_tree_exact_parity() {
        let gpu = Linear::new().expect("Metal device");
        // Exact Inkling-2-Mini geometry: nq=24, nk=8, hd=128, d_rel=16, rel_t=true (has_sink=5),
        // testing BOTH n_splits==1 (base_pos=46, matches short_code_128!) AND n_splits>1 (base_pos=3827, matches long_4k_hi!)
        // AND branching 15-node tree (q_tiles=2!) vs serial count=1!
        let nq = 24usize;
        let nk = 8usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let count = 15usize;
        let scale = (hd as f32).sqrt().recip();

        // Branching 15-node tree (matches real DFlash2 tree with depths 0..5 and forks!)
        let parents: [i8; 16] = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 10, -1];
        let mut depths = [0u8; 16];
        let mut anc_mask = [0u16; 16];
        for i in 0..count {
            let mut cur = i as i32;
            let mut d = 0u8;
            let mut m = 0u16;
            while cur >= 0 {
                m |= 1u16 << (cur as u32);
                let p = parents[cur as usize];
                if p >= 0 {
                    d += 1;
                }
                cur = p as i32;
            }
            depths[i] = d;
            anc_mask[i] = m;
        }
        let mut tm_buf = OpsBuffer::new(&gpu, std::mem::size_of::<OpsTreeMeta>(), true).unwrap();
        tm_buf.as_mut_slice::<OpsTreeMeta>(1)[0] = OpsTreeMeta {
            tree_mode: 1,
            parents,
            depths,
            anc_mask,
        };

        for &base_pos in &[46usize, 60, 78, 124, 252, 1020, 1036, 3826, 3835, 4092] {
            let total = base_pos + count;
            let q_new = det_vec(count * nq * hd, 101 + base_pos as u32, 3.0);
            let k_all = det_vec(total * nk * hd, 102 + base_pos as u32, 3.0);
            let v_all = det_vec(total * nk * hd, 103 + base_pos as u32, 1.5);
            let rq_new = det_vec(count * nq * d_rel, 104 + base_pos as u32, 2.0);
            let rp = det_vec(rel_extent * d_rel, 105 + base_pos as u32, 1.0);
            let mut sk_new = det_vec(count * nq, 106 + base_pos as u32, 2.0);
            // Exercise large dominant attention sinks (like Inkling-2-Mini +12.0 sinks across n_splits=1 vs 2!)
            for (idx, s) in sk_new.iter_mut().enumerate() {
                if (idx & 1) == 0 {
                    *s += 12.0;
                }
            }
            let gt_new = det_vec(count * nq * hd, 107 + base_pos as u32, 1.0);

            let k_b = upload_f32(&gpu, &k_all);
            let v_b = upload_f32(&gpu, &v_all);
            let rp_b = upload_f32(&gpu, &rp);
            let q_b = upload_f32(&gpu, &q_new);
            let rq_b = upload_f32(&gpu, &rq_new);
            let sk_b = upload_f32(&gpu, &sk_new);
            let gt_b = upload_f32(&gpu, &gt_new);

            for &(sliding, kv_int8) in &[(0usize, 0u32), (1024usize, 0u32), (0usize, 1u32), (1024usize, 1u32)] {
                let kv_cap = if sliding > 0 { 4096usize } else { total + 16 };
                let eb = if kv_int8 == 0 { 2usize } else { 1usize };
                let kc = OpsBuffer::new(&gpu, kv_cap * nk * hd * eb, false).unwrap();
                let vc = OpsBuffer::new(&gpu, kv_cap * nk * hd * eb, false).unwrap();
                let ks = OpsBuffer::new(&gpu, kv_cap * nk * 2, false).unwrap();
                let vs = OpsBuffer::new(&gpu, kv_cap * nk * 2, false).unwrap();
                let pml = OpsBuffer::new(&gpu, 16 * nq * 32 * 8, false).unwrap();
                let po = OpsBuffer::new(&gpu, 16 * nq * 32 * hd * 4, false).unwrap();

                // 1) Tree execution (15 nodes in ONE call; write KV in <=2048 chunks like real prefill so ring buffer never races!)
                let mut tape = OpsTape::default();
                let mut written = 0usize;
                while written < total {
                    let chunk = (total - written).min(2048);
                    tape.kv_write(
                        k_b.at(written * nk * hd * 4), v_b.at(written * nk * hd * 4),
                        kc.as_buf(), vc.as_buf(),
                        Some(ks.as_buf()), Some(vs.as_buf()),
                        OpsAttnParams {
                            count: chunk as u32, base_pos: written as u32, nq: nq as u32, nk: nk as u32,
                            head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                            d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                            has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                            k_clip_thresh: 0.0, v_norm_eps: 0.0,
                        },
                    );
                    written += chunk;
                }
                let out_tree = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();
                tape.attn_flash_tree(
                    q_b.as_buf(), kc.as_buf(), vc.as_buf(),
                    Some(ks.as_buf()), Some(vs.as_buf()),
                    Some(rq_b.as_buf()), Some(rp_b.as_buf()),
                    Some(sk_b.as_buf()), Some(gt_b.as_buf()),
                    out_tree.as_buf(), Some(pml.as_buf()), Some(po.as_buf()),
                    Some(tm_buf.as_buf()),
                    OpsAttnParams {
                        count: count as u32, base_pos: base_pos as u32, nq: nq as u32, nk: nk as u32,
                        head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                        d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                        has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                        k_clip_thresh: 0.0, v_norm_eps: 0.0,
                    },
                );
                tape.execute(&gpu, &[]).unwrap();
                let got_tree = out_tree.as_slice::<f32>(count * nq * hd).to_vec();

                // 2) Verify EVERY branch path serially with count=1 (writing each path's exact KV!)
                let paths: [&[usize]; 4] = [&[0, 1, 3, 6, 10, 14], &[0, 1, 3, 7, 12], &[0, 1, 4, 8, 13], &[0, 2, 5, 9]];
                let out1 = OpsBuffer::new(&gpu, nq * hd * 4, true).unwrap();
                let mut max_d = 0.0f32;
                let mut worst = (0usize, 0usize);
                for path in paths {
                    for (step, &node) in path.iter().enumerate() {
                        tape.clear();
                        tape.kv_write(
                            k_b.at((base_pos + node) * nk * hd * 4),
                            v_b.at((base_pos + node) * nk * hd * 4),
                            kc.as_buf(), vc.as_buf(),
                            Some(ks.as_buf()), Some(vs.as_buf()),
                            OpsAttnParams {
                                count: 1, base_pos: (base_pos + step) as u32, nq: nq as u32, nk: nk as u32,
                                head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                                d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                                has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                                k_clip_thresh: 0.0, v_norm_eps: 0.0,
                            },
                        );
                        tape.attn_flash(
                            q_b.at(node * nq * hd * 4), kc.as_buf(), vc.as_buf(),
                            Some(ks.as_buf()), Some(vs.as_buf()),
                            Some(rq_b.at(node * nq * d_rel * 4)), Some(rp_b.as_buf()),
                            Some(sk_b.at(node * nq * 4)), Some(gt_b.at(node * nq * hd * 4)),
                            out1.as_buf(), Some(pml.as_buf()), Some(po.as_buf()),
                            OpsAttnParams {
                                count: 1, base_pos: (base_pos + step) as u32, nq: nq as u32, nk: nk as u32,
                                head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                                d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                                has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                                k_clip_thresh: 0.0, v_norm_eps: 0.0,
                            },
                        );
                        tape.execute(&gpu, &[]).unwrap();
                        let d = max_abs_diff(
                            out1.as_slice::<f32>(nq * hd),
                            &got_tree[node * nq * hd..(node + 1) * nq * hd],
                        );
                        if d > max_d {
                            max_d = d;
                            worst = (node, step);
                        }
                    }
                }
                eprintln!("tree split_nax pos={base_pos} sl={sliding} int8={kv_int8} max_diff={max_d:.3e} worst={worst:?}");
                assert!(
                    max_d == 0.0,
                    "tree split_nax mismatch pos={base_pos} sl={sliding} int8={kv_int8} worst={worst:?} diff={max_d:.3e}"
                );
            }
        }
    }

    #[test]
    fn moe_nax16_f32_parity_and_accuracy() {
        let gpu = Linear::new().expect("Metal device");
        let count = 16usize;
        let n_experts = 16usize;
        let top_k = 8usize;
        let hidden = 2304usize;
        let inter = 1152usize;
        let x_data = det_vec(count * hidden, 301, 1.5);
        let r_logits = det_vec(count * n_experts, 302, 2.0);
        let r_bias = det_vec(n_experts, 303, 0.5);

        for &(fmt, w_scale) in &[(0u32, 0.05f32), (1u32, 0.05f32), (1u32, 0.002f32)] {
            let qfmt = if fmt == 0 { QuantFormat::NvFp4 } else { QuantFormat::MxFp8 };
            let mut gate_bufs = Vec::new();
            let mut up_bufs = Vec::new();
            let mut down_bufs = Vec::new();
            let mut gate_deq = Vec::new();
            let mut up_deq = Vec::new();
            let mut down_deq = Vec::new();
            let mut planes_cpu = Vec::new();
            for e in 0..n_experts {
                let gw = det_vec(inter * hidden, 400 + e as u32 * 3, w_scale);
                let uw = det_vec(inter * hidden, 401 + e as u32 * 3, w_scale);
                let dw = det_vec(hidden * inter, 402 + e as u32 * 3, w_scale);
                let gq = QuantMatrix::from_f32(qfmt, inter, hidden, &gw).unwrap();
                let uq = QuantMatrix::from_f32(qfmt, inter, hidden, &uw).unwrap();
                let dq = QuantMatrix::from_f32(qfmt, hidden, inter, &dw).unwrap();
                let gs2 = 0.8f32 + 0.03 * e as f32;
                let us2 = 0.9f32 + 0.02 * e as f32;
                let ds2 = 0.7f32 + 0.04 * e as f32;
                gate_deq.push(gq.dequantize_f32().into_iter().map(|v| v * gs2).collect::<Vec<_>>());
                up_deq.push(uq.dequantize_f32().into_iter().map(|v| v * us2).collect::<Vec<_>>());
                down_deq.push(dq.dequantize_f32().into_iter().map(|v| v * ds2).collect::<Vec<_>>());
                let mut gb = OpsBuffer::new(&gpu, gq.as_bytes().len(), true).unwrap();
                gb.as_mut_slice::<u8>(gq.as_bytes().len()).copy_from_slice(gq.as_bytes());
                let mut ub = OpsBuffer::new(&gpu, uq.as_bytes().len(), true).unwrap();
                ub.as_mut_slice::<u8>(uq.as_bytes().len()).copy_from_slice(uq.as_bytes());
                let mut db = OpsBuffer::new(&gpu, dq.as_bytes().len(), true).unwrap();
                db.as_mut_slice::<u8>(dq.as_bytes().len()).copy_from_slice(dq.as_bytes());
                planes_cpu.push(OpsMoePlanePtr {
                    gate_addr: gb.gpu_address(),
                    up_addr: ub.gpu_address(),
                    down_addr: db.gpu_address(),
                    gate_scale2: gq.tensor_scale() * gs2,
                    up_scale2: uq.tensor_scale() * us2,
                    down_scale2: dq.tensor_scale() * ds2,
                    pad: 0,
                });
                gate_bufs.push(gb);
                up_bufs.push(ub);
                down_bufs.push(db);
            }
            let mut slabs: Vec<*mut c_void> = Vec::new();
            for b in gate_bufs.iter().chain(up_bufs.iter()).chain(down_bufs.iter()) {
                slabs.push(b.raw());
            }

            let x_b = upload_f32(&gpu, &x_data);
            let rl_b = upload_f32(&gpu, &r_logits);
            let rb_b = upload_f32(&gpu, &r_bias);
            let mut pl_b = OpsBuffer::new(&gpu, planes_cpu.len() * std::mem::size_of::<OpsMoePlanePtr>(), true).unwrap();
            pl_b.as_mut_slice::<OpsMoePlanePtr>(planes_cpu.len()).copy_from_slice(&planes_cpu);

            let ids_ref = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let wts_ref = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let ids_fus = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let wts_fus = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let xh_b = OpsBuffer::new(&gpu, count * hidden * 2, false).unwrap();
            let mid_b = OpsBuffer::new(&gpu, count * top_k * inter * 2, false).unwrap();
            let sout_b = OpsBuffer::new(&gpu, count * top_k * hidden * 4, false).unwrap();
            let ss_b = OpsBuffer::new(&gpu, count * top_k * 8, true).unwrap();
            let bk_b = OpsBuffer::new(&gpu, count * top_k * std::mem::size_of::<OpsMoeBucket>(), true).unwrap();
            let meta_b = OpsBuffer::new(&gpu, 16, true).unwrap();
            let out16 = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
            let out1 = OpsBuffer::new(&gpu, hidden * 4, true).unwrap();

            let route_scale = 8.0f32;
            let gate_cap = 4.0f32;
            let up_cap = 25.0f32;
            let moe_p = OpsMoeParams {
                count: count as u32, top_k: top_k as u32, hidden: hidden as u32, inter: inter as u32,
                fmt, act_mode: 1, gate_cap, up_cap,
                n_experts: n_experts as u32, fixed_buckets: 0, tile_m: 0,
                fuse_flags: 0, norm_eps: 0.0, conv_inv_scale: 0.0, pad0: 0, pad1: 0,
            };

            // Reference routing
            let mut tape = OpsTape::default();
            tape.moe_route(
                rl_b.as_buf(), Some(rb_b.as_buf()), ids_ref.as_buf(), wts_ref.as_buf(),
                OpsRouteParams { count: count as u32, n_experts: n_experts as u32, top_k: top_k as u32, use_sigmoid: 1, has_bias: 1, route_scale },
            );
            tape.execute(&gpu, &[]).unwrap();

            // Batch count=16 with fused route_128_buckets + nax16_f32
            tape.clear();
            tape.moe_run_grouped_small(
                x_b.as_buf(), xh_b.as_buf(), None,
                Some((rl_b.as_buf(), Some(rb_b.as_buf()), route_scale)),
                None, None,
                ids_fus.as_buf(), wts_fus.as_buf(), pl_b.as_buf(),
                mid_b.as_buf(), sout_b.as_buf(), out16.as_buf(),
                ss_b.as_buf(), bk_b.as_buf(), Some(meta_b.as_buf()),
                (count * top_k).min(n_experts), moe_p,
            );
            tape.execute(&gpu, &slabs).unwrap();

            assert_eq!(ids_ref.as_slice::<u32>(count * top_k), ids_fus.as_slice::<u32>(count * top_k), "fmt={fmt} fused route top_ids mismatch");
            let wts_diff = max_abs_diff(wts_ref.as_slice::<f32>(count * top_k), wts_fus.as_slice::<f32>(count * top_k));
            assert_eq!(wts_diff, 0.0, "fmt={fmt} fused route top_wts diff={wts_diff:.3e}");

            let got16 = out16.as_slice::<f32>(count * hidden).to_vec();
            let top_ids = ids_fus.as_slice::<u32>(count * top_k);
            let top_wts = wts_fus.as_slice::<f32>(count * top_k);

            // CPU reference
            let mut ref_out = vec![0.0f32; count * hidden];
            for t in 0..count {
                let xt = &x_data[t * hidden..(t + 1) * hidden];
                for k in 0..top_k {
                    let e = top_ids[t * top_k + k] as usize;
                    let wt = top_wts[t * top_k + k];
                    let mut mid = vec![0.0f32; inter];
                    for r in 0..inter {
                        let g: f32 = gate_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let u: f32 = up_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let sg = 1.0 / (1.0 + (-g).exp());
                        mid[r] = ((g / gate_cap).tanh() * gate_cap * sg) * ((u / up_cap).tanh() * up_cap);
                    }
                    for r in 0..hidden {
                        let d: f32 = down_deq[e][r * inter..(r + 1) * inter].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                        ref_out[t * hidden + r] += d * wt;
                    }
                }
            }
            let cpu_diff = max_abs_diff(&got16, &ref_out);
            let ref_max = ref_out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            // Compare against old SIMT decode path too
            let out_simt = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
            tape.clear();
            tape.moe_run(
                x_b.as_buf(), ids_ref.as_buf(), wts_ref.as_buf(), pl_b.as_buf(),
                mid_b.as_buf(), None, out_simt.as_buf(), None, None, None, 0, moe_p,
            );
            tape.execute(&gpu, &slabs).unwrap();
            let simt_vs_cpu = max_abs_diff(out_simt.as_slice::<f32>(count * hidden), &ref_out);
            let nax_vs_simt = max_abs_diff(&got16, out_simt.as_slice::<f32>(count * hidden));

            // Serial count=1 parity against count=16 (using moe_run_decode_fused just like real ordinary decode!)
            let mut max_c1_diff = 0.0f32;
            for t in 0..count {
                let mut mp1 = moe_p;
                mp1.count = 1;
                tape.clear();
                tape.moe_run_decode_fused(
                    x_b.at(t * hidden * 4),
                    ids_fus.as_buf(), wts_fus.as_buf(), pl_b.as_buf(),
                    mid_b.as_buf(), out1.as_buf(),
                    None,
                    Some((rl_b.at(t * n_experts * 4), Some(rb_b.as_buf()), route_scale)),
                    None,
                    mp1,
                );
                tape.execute(&gpu, &slabs).unwrap();
                let d = max_abs_diff(out1.as_slice::<f32>(hidden), &got16[t * hidden..(t + 1) * hidden]);
                max_c1_diff = max_c1_diff.max(d);
            }
            eprintln!("moe_nax16_f32 fmt={fmt} w_scale={w_scale} ref_max={ref_max:.4} cpu_diff={cpu_diff:.3e} simt_vs_cpu={simt_vs_cpu:.3e} nax_vs_simt={nax_vs_simt:.3e} c1_vs_c16={max_c1_diff:.3e}");
            assert!(cpu_diff < ref_max * 5e-3 + 1e-3, "fmt={fmt} w_scale={w_scale} cpu_diff={cpu_diff:.3e} ref_max={ref_max:.4}");
            assert_eq!(max_c1_diff, 0.0, "fmt={fmt} count=1 vs count=16 not bit-exact: {max_c1_diff:.3e}");
        }
    }

    #[test]
    fn ops_attn_flash_bidir_count16_matches_cpu_oracle() {
        let gpu = Linear::new().expect("Metal device");
        let (nq, nk, hd, count) = (4usize, 2usize, 128usize, 20usize);
        let q_all = det_vec(count * nq * hd, 301, 0.4);
        let k_all = det_vec(count * nk * hd, 302, 0.4);
        let v_all = det_vec(count * nk * hd, 303, 0.4);
        let scale = (hd as f32).sqrt().recip();

        // Full bidirectional CPU oracle: every query attends to ALL keys 0..count (including future keys!).
        let mut ref_out = vec![0.0f32; count * nq * hd];
        for t in 0..count {
            for h in 0..nq {
                let kh = h / (nq / nk);
                let qv = &q_all[(t * nq + h) * hd..(t * nq + h + 1) * hd];
                let mut scores = Vec::with_capacity(count);
                let mut mx = f32::NEG_INFINITY;
                for kp in 0..count {
                    let kv = &k_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                    let s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for (kp, &s) in scores.iter().enumerate() {
                    let w = (s - mx).exp();
                    denom += w;
                    let vv = &v_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                    for d in 0..hd {
                        acc[d] += w * vv[d];
                    }
                }
                for d in 0..hd {
                    ref_out[(t * nq + h) * hd + d] = acc[d] / denom;
                }
            }
        }

        let q_b = upload_f32(&gpu, &q_all);
        let k_b = upload_f32(&gpu, &k_all);
        let v_b = upload_f32(&gpu, &v_all);
        let kc = OpsBuffer::new(&gpu, count * nk * hd * 2, false).unwrap();
        let vc = OpsBuffer::new(&gpu, count * nk * hd * 2, false).unwrap();
        let out_b = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();

        let p = OpsAttnParams {
            count: count as u32,
            base_pos: 0,
            nq: nq as u32,
            nk: nk as u32,
            head_dim: hd as u32,
            kv_cap: count as u32,
            sliding: 0,
            d_rel: 0,
            rel_extent: 0,
            has_sink: 2, // bit 1 = bidirectional attention (must NOT take causal NAX path)
            has_gate: 0,
            kv_int8: 0,
            scale,
            splits: 1,
            k_clip_thresh: 0.0,
            v_norm_eps: 0.0,
        };
        let mut tape = OpsTape::default();
        tape.kv_write(k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, p);
        tape.attn_flash(q_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, None, None, None, None, out_b.as_buf(), None, None, p);
        tape.execute(&gpu, &[]).unwrap();

        let diff = max_abs_diff(out_b.as_slice::<f32>(ref_out.len()), &ref_out);
        assert!(diff < 2e-3, "bidir attn_flash count>=16 diverged from CPU oracle: diff={diff}");
    }

    #[test]
    fn ops_attn_split_batch_hd64_rel_extent_boundary_matches_cpu_oracle() {
        let gpu = Linear::new().expect("Metal device");
        // Prefix split 0 covers [0, 64), base_pos=124, count=8 -> max_qpos=131 >= 64+64=128 while min_qpos=124 < 128!
        let (nq, nk, hd, d_rel, rel_extent) = (4usize, 2usize, 64usize, 16usize, 64usize);
        let (base_pos, count) = (124usize, 8usize);
        let total = base_pos + count;
        let q_all = det_vec(count * nq * hd, 311, 0.3);
        let k_all = det_vec(total * nk * hd, 312, 0.3);
        let v_all = det_vec(total * nk * hd, 313, 0.3);
        let rq_all = det_vec(count * nq * d_rel, 314, 0.8);
        let rel_proj = det_vec(d_rel * rel_extent, 315, 0.8);
        let scale = (hd as f32).sqrt().recip();

        let mut ref_out = vec![0.0f32; count * nq * hd];
        for t in 0..count {
            let qpos = base_pos + t;
            for h in 0..nq {
                let kh = h / (nq / nk);
                let qv = &q_all[(t * nq + h) * hd..(t * nq + h + 1) * hd];
                let rqv = &rq_all[(t * nq + h) * d_rel..(t * nq + h + 1) * d_rel];
                let mut scores = Vec::with_capacity(qpos + 1);
                let mut mx = f32::NEG_INFINITY;
                for kp in 0..=qpos {
                    let kv = &k_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                    let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    let dist = qpos - kp;
                    if dist < rel_extent {
                        for r in 0..d_rel {
                            s += rqv[r] * rel_proj[r * rel_extent + dist];
                        }
                    }
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for (kp, &s) in scores.iter().enumerate() {
                    let w = (s - mx).exp();
                    denom += w;
                    let vv = &v_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                    for d in 0..hd {
                        acc[d] += w * vv[d];
                    }
                }
                for d in 0..hd {
                    ref_out[(t * nq + h) * hd + d] = acc[d] / denom;
                }
            }
        }

        let q_b = upload_f32(&gpu, &q_all);
        let k_b = upload_f32(&gpu, &k_all);
        let v_b = upload_f32(&gpu, &v_all);
        let rq_b = upload_f32(&gpu, &rq_all);
        let rp_b = upload_f32(&gpu, &rel_proj);
        let kc = OpsBuffer::new(&gpu, total * nk * hd * 2, false).unwrap();
        let vc = OpsBuffer::new(&gpu, total * nk * hd * 2, false).unwrap();
        let part_ml = OpsBuffer::new(&gpu, count * nq * 16 * 8, false).unwrap();
        let part_o = OpsBuffer::new(&gpu, count * nq * 16 * hd * 4, false).unwrap();
        let out_b = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();

        let p_kv = OpsAttnParams {
            count: total as u32, base_pos: 0, nq: nq as u32, nk: nk as u32,
            head_dim: hd as u32, kv_cap: total as u32, sliding: 0,
            d_rel: d_rel as u32, rel_extent: rel_extent as u32,
            has_sink: 0, has_gate: 0, kv_int8: 0, scale, splits: 1,
            k_clip_thresh: 0.0, v_norm_eps: 0.0,
        };
        let p_attn = OpsAttnParams { count: count as u32, base_pos: base_pos as u32, ..p_kv };
        let mut tape = OpsTape::default();
        tape.kv_write(k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, p_kv);
        tape.attn_flash(
            q_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None,
            Some(rq_b.as_buf()), Some(rp_b.as_buf()), None, None,
            out_b.as_buf(), Some(part_ml.as_buf()), Some(part_o.as_buf()), p_attn,
        );
        tape.execute(&gpu, &[]).unwrap();

        let diff = max_abs_diff(out_b.as_slice::<f32>(ref_out.len()), &ref_out);
        assert!(diff < 2e-3, "hd=64 split_batch rel_extent boundary mismatch: diff={diff}");
    }

    #[test]
    fn ops_attn_split_nax_small_rel_extent_matches_cpu_oracle() {
        let gpu = Linear::new().expect("Metal device");
        // hd=128, d_rel=16, rel_extent=4 (< 16!), rel_t=true (has_sink=4) exercises section-2 tg_rp guard.
        let (nq, nk, hd, d_rel, rel_extent) = (6usize, 2usize, 128usize, 16usize, 4usize);
        let (base_pos, count) = (16usize, 8usize);
        let total = base_pos + count;
        let q_all = det_vec(count * nq * hd, 321, 0.3);
        let k_all = det_vec(total * nk * hd, 322, 0.3);
        let v_all = det_vec(total * nk * hd, 323, 0.3);
        let rq_all = det_vec(count * nq * d_rel, 324, 0.7);
        // rel_t layout: [rel_extent, d_rel] = 4 * 16 = 64 floats (tight buffer!)
        let rel_proj_t = det_vec(rel_extent * d_rel, 325, 0.7);
        let scale = (hd as f32).sqrt().recip();

        let mut ref_out = vec![0.0f32; count * nq * hd];
        for t in 0..count {
            let qpos = base_pos + t;
            for h in 0..nq {
                let kh = h / (nq / nk);
                let qv = &q_all[(t * nq + h) * hd..(t * nq + h + 1) * hd];
                let rqv = &rq_all[(t * nq + h) * d_rel..(t * nq + h + 1) * d_rel];
                let mut scores = Vec::with_capacity(qpos + 1);
                let mut mx = f32::NEG_INFINITY;
                for kp in 0..=qpos {
                    let kv = &k_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                    let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    let dist = qpos - kp;
                    if dist < rel_extent {
                        for r in 0..d_rel {
                            s += rqv[r] * rel_proj_t[dist * d_rel + r];
                        }
                    }
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for (kp, &s) in scores.iter().enumerate() {
                    let w = (s - mx).exp();
                    denom += w;
                    let vv = &v_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                    for d in 0..hd {
                        acc[d] += w * vv[d];
                    }
                }
                for d in 0..hd {
                    ref_out[(t * nq + h) * hd + d] = acc[d] / denom;
                }
            }
        }

        let q_b = upload_f32(&gpu, &q_all);
        let k_b = upload_f32(&gpu, &k_all);
        let v_b = upload_f32(&gpu, &v_all);
        let rq_b = upload_f32(&gpu, &rq_all);
        let rp_b = upload_f32(&gpu, &rel_proj_t);
        let kc = OpsBuffer::new(&gpu, total * nk * hd * 2, false).unwrap();
        let vc = OpsBuffer::new(&gpu, total * nk * hd * 2, false).unwrap();
        let part_ml = OpsBuffer::new(&gpu, count * nq * 16 * 8, false).unwrap();
        let part_o = OpsBuffer::new(&gpu, count * nq * 16 * hd * 4, false).unwrap();
        let out_b = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();

        let p_kv = OpsAttnParams {
            count: total as u32, base_pos: 0, nq: nq as u32, nk: nk as u32,
            head_dim: hd as u32, kv_cap: total as u32, sliding: 0,
            d_rel: d_rel as u32, rel_extent: rel_extent as u32,
            has_sink: 4, has_gate: 0, kv_int8: 0, scale, splits: 1,
            k_clip_thresh: 0.0, v_norm_eps: 0.0,
        };
        let p_attn = OpsAttnParams { count: count as u32, base_pos: base_pos as u32, ..p_kv };
        let mut tape = OpsTape::default();
        tape.kv_write(k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, p_kv);
        tape.attn_flash(
            q_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None,
            Some(rq_b.as_buf()), Some(rp_b.as_buf()), None, None,
            out_b.as_buf(), Some(part_ml.as_buf()), Some(part_o.as_buf()), p_attn,
        );
        tape.execute(&gpu, &[]).unwrap();

        let diff = max_abs_diff(out_b.as_slice::<f32>(ref_out.len()), &ref_out);
        assert!(diff < 2e-3, "split_nax small rel_extent (<16) mismatch: diff={diff}");
    }

    #[test]
    fn ops_dspark_fold_argmax_rank_gt_256_matches_cpu_oracle() {
        let gpu = Linear::new().expect("Metal device");
        // rank = 384 (> 256, <= 512): threads 0..255 must loop to load lat_tg[256..384]!
        let (rank, hidden, vocab) = (384usize, 16usize, 64usize);
        let cols = 2 * rank + 2 * hidden;
        let state_in = OpsBuffer::new(&gpu, rank * 4, true).unwrap();
        let mut tok_seq = OpsBuffer::new(&gpu, 8, true).unwrap();
        tok_seq.as_mut_slice::<u32>(2).copy_from_slice(&[0u32, 0u32]);
        let markov_w1 = OpsBuffer::new(&gpu, vocab * rank * 2, true).unwrap();
        let draft_h = OpsBuffer::new(&gpu, hidden * 4, true).unwrap();
        let f_rnn = OpsBuffer::new(&gpu, hidden * 4, true).unwrap();
        let rnn_w = OpsBuffer::new(&gpu, 3 * rank * cols * 2, true).unwrap();
        // Zero weights + positive bias on o_raw[256..384] -> latent_out[0..256]=0, latent_out[256..384]=tanh(2.0)>0.96!
        let mut rnn_b = vec![0.0f32; 3 * rank];
        for r in 256..rank {
            rnn_b[2 * rank + r] = 2.0;
        }
        let rnn_b_buf = upload_f32(&gpu, &rnn_b);
        let state_out = OpsBuffer::new(&gpu, rank * 4, true).unwrap();
        let latent_out = OpsBuffer::new(&gpu, rank * 4, true).unwrap();
        let base_logits = OpsBuffer::new(&gpu, vocab * 2, true).unwrap();
        let mut fold_w = OpsBuffer::new(&gpu, vocab * rank, true).unwrap();
        {
            let fw = fold_w.as_mut_slice::<i8>(vocab * rank);
            fw.fill(0);
            // Make ONLY token 42 have positive weights in indices 256..384!
            for r in 256..rank {
                fw[42 * rank + r] = 10;
                fw[7 * rank + r] = -10;
            }
        }
        let fold_scale = upload_f32(&gpu, &vec![0.1f32; vocab]);
        let fold_bias = upload_f32(&gpu, &vec![0.0f32; vocab]);
        let win_ids = OpsBuffer::new(&gpu, 4, true).unwrap();
        let win_vals = OpsBuffer::new(&gpu, 4, true).unwrap();

        let mut tape = OpsTape::default();
        tape.dspark_step(
            state_in.as_buf(), tok_seq.as_buf(), markov_w1.as_buf(), draft_h.as_buf(),
            f_rnn.as_buf(), rnn_w.as_buf(), rnn_b_buf.as_buf(), state_out.as_buf(),
            latent_out.as_buf(), base_logits.as_buf(), fold_w.as_buf(),
            fold_scale.as_buf(), fold_bias.as_buf(), win_ids.as_buf(), win_vals.as_buf(),
            0, rank, hidden, vocab, 0.0,
        );
        tape.execute(&gpu, &[]).unwrap();
        assert_eq!(tok_seq.as_slice::<u32>(2)[1], 42, "rank=384 (>256) latent upper half was not loaded into lat_tg");
    }

    #[test]
    fn ops_logit_softcap_greedy_handles_very_negative_logits_and_partial_tile() {
        let gpu = Linear::new().expect("Metal device");
        let vocab = 300usize; // partial 512-element tile
        let mut logits = vec![-2.0e30f32; vocab];
        logits[299] = -1.5e30f32;
        let lg_b = upload_f32(&gpu, &logits);
        let win_ids = OpsBuffer::new(&gpu, 4, true).unwrap();
        let win_vals = OpsBuffer::new(&gpu, 4, true).unwrap();

        let mut tape = OpsTape::default();
        tape.logit_softcap_greedy(lg_b.as_buf(), win_ids.as_buf(), win_vals.as_buf(), vocab, vocab, 0.0);
        tape.execute(&gpu, &[]).unwrap();

        assert_eq!(win_ids.as_slice::<u32>(1)[0], 299);
        assert_eq!(win_vals.as_slice::<f32>(1)[0], -1.5e30f32);
    }

    #[test]
    fn ops_attn_residual_large_count_and_deep_blocks_match_cpu_oracle() {
        let gpu = Linear::new().expect("Metal device");
        for &(count, n_blocks, has_partial, dim, nq) in &[
            (24usize, 5usize, true, 64usize, 3usize),  // count > 16, S = 6 (> 5 so attn_residual_reg skipped!)
            (4usize, 23usize, true, 64usize, 2usize),  // S = 24 (> 20!)
        ] {
            let s_total = n_blocks + usize::from(has_partial);
            let blocks = det_vec(n_blocks * count * dim, 331 + s_total as u32, 0.5);
            let partial = det_vec(count * dim, 332 + s_total as u32, 0.5);
            let queries = det_vec(nq * dim, 333 + s_total as u32, 0.4);
            let gammas: Vec<Vec<f32>> = (0..nq).map(|q| det_vec(dim, 340 + q as u32, 0.8)).collect();
            let eps = 1e-6f32;
            let norm_eps = 1e-5f32;

            // CPU oracle: AttnResidual + per-query RMSNorm
            let mut ref_outs = vec![vec![0.0f32; count * dim]; nq];
            let scale = (dim as f32).sqrt().recip();
            for t in 0..count {
                let mut inv_s = vec![0.0f32; s_total];
                for s in 0..s_total {
                    let src = if s < n_blocks {
                        &blocks[(s * count + t) * dim..(s * count + t + 1) * dim]
                    } else {
                        &partial[t * dim..(t + 1) * dim]
                    };
                    let sq: f32 = src.iter().map(|v| v * v).sum();
                    inv_s[s] = (sq / dim as f32 + eps).sqrt().recip();
                }
                for q in 0..nq {
                    let qv = &queries[q * dim..(q + 1) * dim];
                    let mut logits = vec![0.0f32; s_total];
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..s_total {
                        let src = if s < n_blocks {
                            &blocks[(s * count + t) * dim..(s * count + t + 1) * dim]
                        } else {
                            &partial[t * dim..(t + 1) * dim]
                        };
                        let d: f32 = qv.iter().zip(src.iter()).map(|(a, b)| a * b).sum();
                        logits[s] = d * inv_s[s] * scale;
                        mx = mx.max(logits[s]);
                    }
                    let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    let mut acc = vec![0.0f32; dim];
                    for s in 0..s_total {
                        let w = exps[s] / denom;
                        let src = if s < n_blocks {
                            &blocks[(s * count + t) * dim..(s * count + t + 1) * dim]
                        } else {
                            &partial[t * dim..(t + 1) * dim]
                        };
                        for d in 0..dim {
                            acc[d] += w * src[d];
                        }
                    }
                    let osq: f32 = acc.iter().map(|v| v * v).sum();
                    let oinv = (osq / dim as f32 + norm_eps).sqrt().recip();
                    for d in 0..dim {
                        ref_outs[q][t * dim + d] = acc[d] * oinv * gammas[q][d];
                    }
                }
            }

            let blk_b = upload_f32(&gpu, &blocks);
            let part_b = upload_f32(&gpu, &partial);
            let q_b = upload_f32(&gpu, &queries);
            let g_bufs: Vec<OpsBuffer> = gammas.iter().map(|g| upload_f32(&gpu, g)).collect();
            let o_bufs: Vec<OpsBuffer> = (0..nq).map(|_| OpsBuffer::new(&gpu, count * dim * 4, true).unwrap()).collect();
            let o_refs: Vec<OpsBuf> = o_bufs.iter().map(OpsBuffer::as_buf).collect();
            let g_refs: Vec<OpsBuf> = g_bufs.iter().map(OpsBuffer::as_buf).collect();

            let mut tape = OpsTape::default();
            tape.attn_residual_norm(
                blk_b.as_buf(), Some(part_b.as_buf()), q_b.as_buf(),
                &o_refs, Some(&g_refs), count, dim, n_blocks, false, false, eps, norm_eps,
            );
            tape.execute(&gpu, &[]).unwrap();

            for q in 0..nq {
                let diff = max_abs_diff(o_bufs[q].as_slice::<f32>(count * dim), &ref_outs[q]);
                assert!(diff < 2e-5, "attn_residual_norm count={count} S={s_total} q={q} diff={diff}");
            }
        }
    }

    #[test]
    fn ops_execute_error_recovers_cleanly_on_metal4() {
        let gpu = Linear::new().expect("Metal device");
        // 1) Force an early error inside emlx_ops_execute (CopyBuf with NULL buffer).
        let mut bad_tape = OpsTape::default();
        bad_tape.copy_buf(OpsBuf::NULL, OpsBuf::NULL, 64);
        assert!(bad_tape.execute(&gpu, &[]).is_err());

        // 2) Force OpsAttnResidual invalid S=0 and S=65 rejection, verifying clean error + recovery.
        let dummy = OpsBuffer::new(&gpu, 256, true).unwrap();
        let mut bad_ar0 = OpsTape::default();
        bad_ar0.attn_residual(dummy.as_buf(), None, dummy.as_buf(), dummy.as_buf(), 1, 64, 0, 1, false, false, 1e-6);
        assert!(bad_ar0.execute(&gpu, &[]).is_err());

        let mut bad_ar65 = OpsTape::default();
        bad_ar65.attn_residual(dummy.as_buf(), Some(dummy.as_buf()), dummy.as_buf(), dummy.as_buf(), 1, 64, 64, 1, false, false, 1e-6);
        assert!(bad_ar65.execute(&gpu, &[]).is_err());

        // 3) Force OpsProjectMulti fallback with fused RMSNorm (count=20 > 16 disables fused decode path).
        let x20 = OpsBuffer::new(&gpu, 20 * 64 * 4, true).unwrap();
        let y20 = OpsBuffer::new(&gpu, 20 * 64 * 4, true).unwrap();
        let g64 = OpsBuffer::new(&gpu, 64 * 4, true).unwrap();
        let xh = OpsBuffer::new(&gpu, 20 * 64 * 2, false).unwrap();
        let xs = OpsBuffer::new(&gpu, 20 * 4, false).unwrap();
        let dummy_proj: NativeProjection = unsafe { std::mem::zeroed() };
        let mut bad_pm = OpsTape::default();
        bad_pm.project_multi_fused(
            &[(dummy_proj, x20.as_buf(), Some(g64.as_buf()), None, y20.as_buf())],
            xh.as_buf(), xs.as_buf(), 20, 1e-6, None,
        );
        assert!(bad_pm.execute(&gpu, &[]).is_err());

        // 4) Immediately execute a valid tape on the SAME Linear handle: MTL4 command buffer
        //    must have been cleanly ended on every prior error exit!
        let a = upload_f32(&gpu, &[1.0, 2.0, 3.0, 4.0]);
        let b = upload_f32(&gpu, &[10.0, 20.0, 30.0, 40.0]);
        let mut good_tape = OpsTape::default();
        good_tape.add_resid(a.as_buf(), b.as_buf(), 4);
        good_tape.execute(&gpu, &[]).unwrap();
        assert_eq!(a.as_slice::<f32>(4), &[11.0, 22.0, 33.0, 44.0]);

        // 5) Private buffer clone + zero + copy roundtrip exercises clone_buffers_raw (tracked) & zero_many.
        let priv_src = OpsBuffer::new(&gpu, 16, false).unwrap();
        let priv_dst = OpsBuffer::new(&gpu, 16, false).unwrap();
        let out_sh = OpsBuffer::new(&gpu, 16, true).unwrap();
        let mut t2 = OpsTape::default();
        t2.copy_buf(a.as_buf(), priv_src.as_buf(), 16);
        t2.execute(&gpu, &[]).unwrap();
        let cloned = gpu.clone_buffers_raw(&[priv_src.raw()]).unwrap();
        let cloned_buf = OpsBuf::from_raw(cloned[0], 0);
        let mut t3 = OpsTape::default();
        t3.copy_buf(cloned_buf, out_sh.as_buf(), 16);
        t3.execute(&gpu, &[]).unwrap();
        assert_eq!(out_sh.as_slice::<f32>(4), &[11.0, 22.0, 33.0, 44.0]);
        OpsBuffer::zero_many(&gpu, &[&priv_src, &priv_dst]);
        let mut t4 = OpsTape::default();
        t4.copy_buf(priv_src.as_buf(), out_sh.as_buf(), 16);
        t4.execute(&gpu, &[]).unwrap();
        assert_eq!(out_sh.as_slice::<f32>(4), &[0.0, 0.0, 0.0, 0.0]);
        // Release cloned raw Metal buffer handle.
        unsafe { emlx_ops_buf_release(cloned[0]); }
    }

    #[test]
    fn ops_attn_flash_tree_above_78k_context_uses_split_batch_within_128_splits() {
        let gpu = Linear::new().expect("Metal device");
        // base_pos = 80_000 (> 78_848 where old 1024-key schedule hit det_splits = 130 > 128!).
        let (nq, nk, hd, base_pos, count) = (2usize, 1usize, 64usize, 80_000usize, 4usize);
        let total = base_pos + count;
        let scale = (hd as f32).sqrt().recip();

        let kc = OpsBuffer::new(&gpu, total * nk * hd * 2, false).unwrap();
        let vc = OpsBuffer::new(&gpu, total * nk * hd * 2, false).unwrap();
        kc.zero(&gpu);
        vc.zero(&gpu);

        // Tree with root=0, branch A: 1 (child of 0), branch B: 2 (child of 0), 3 (child of 2).
        // Nodes 1 and 2 are siblings at depth 1 (ancestors: 1->{0,1}, 2->{0,2}, 3->{0,2,3}).
        let mut tm = OpsTreeMeta {
            tree_mode: 1,
            depths: [0; 16],
            parents: [0; 16],
            anc_mask: [0; 16],
        };
        tm.depths[0] = 0; tm.parents[0] = 0; tm.anc_mask[0] = 0b0001;
        tm.depths[1] = 1; tm.parents[1] = 0; tm.anc_mask[1] = 0b0011;
        tm.depths[2] = 1; tm.parents[2] = 0; tm.anc_mask[2] = 0b0101;
        tm.depths[3] = 2; tm.parents[3] = 2; tm.anc_mask[3] = 0b1101;
        let mut tm_b = OpsBuffer::new(&gpu, std::mem::size_of::<OpsTreeMeta>(), true).unwrap();
        tm_b.as_mut_slice::<OpsTreeMeta>(1)[0] = tm;

        // Put distinct strong signals on tree nodes 0..3 so exp(score) >> 80_000 zero prefix keys.
        let mut q_host = vec![0.0f32; count * nq * hd];
        let mut k_new = vec![0.0f32; count * nk * hd];
        let mut v_new = vec![0.0f32; count * nk * hd];
        for t in 0..count {
            for h in 0..nq {
                q_host[(t * nq + h) * hd + 0] = 16.0; // score = 16*16/8 = 32 -> exp(32) >> 80_000
            }
            k_new[t * hd + 0] = if t == 1 { 16.0 } else { 0.5 };
            v_new[t * hd + 0] = (t + 1) as f32 * 10.0;
        }
        let q_b = upload_f32(&gpu, &q_host);
        let k_b = upload_f32(&gpu, &k_new);
        let v_b = upload_f32(&gpu, &v_new);
        let part_ml = OpsBuffer::new(&gpu, count * nq * 128 * 8, false).unwrap();
        let part_o = OpsBuffer::new(&gpu, count * nq * 128 * hd * 4, false).unwrap();
        let out_b = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();

        let p = OpsAttnParams {
            count: count as u32,
            base_pos: base_pos as u32,
            nq: nq as u32,
            nk: nk as u32,
            head_dim: hd as u32,
            kv_cap: total as u32,
            sliding: 0,
            d_rel: 0,
            rel_extent: 0,
            has_sink: 0,
            has_gate: 0,
            kv_int8: 0,
            scale,
            splits: 1,
            k_clip_thresh: 0.0,
            v_norm_eps: 0.0,
        };
        let mut tape = OpsTape::default();
        tape.kv_write(k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, p);
        tape.attn_flash_tree(
            q_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, None, None, None, None,
            out_b.as_buf(), Some(part_ml.as_buf()), Some(part_o.as_buf()), Some(tm_b.as_buf()), p,
        );
        tape.execute(&gpu, &[]).unwrap();

        // Node 1 has strong K[1]=8.0 (V[1]=20.0); sibling node 2 MUST NOT attend to node 1!
        let got = out_b.as_slice::<f32>(count * nq * hd);
        let node1_v0 = got[(1 * nq) * hd];
        let node2_v0 = got[(2 * nq) * hd];
        assert!(node1_v0 > 5.0, "node 1 should attend to its own strong key, got {node1_v0}");
        assert!(node2_v0 < 1.0, "sibling node 2 must not attend to node 1 (tree mask broken above 78K!), got {node2_v0}");

        // Omitting part_ml in tree mode must return an error instead of silently ignoring tree_meta.
        let mut err_tape = OpsTape::default();
        err_tape.attn_flash_tree(
            q_b.as_buf(), kc.as_buf(), vc.as_buf(), None, None, None, None, None, None,
            out_b.as_buf(), None, None, Some(tm_b.as_buf()), p,
        );
        assert!(err_tape.execute(&gpu, &[]).is_err());
    }

    #[test]
    fn ops_w4a8_and_swiglu_concurrent_tape_zero_hazard() {
        use crate::linear::Affine;
        use safetensors::Dtype;
        let gpu = Linear::new().expect("Metal device");
        // Exercise concurrent OpsTape hazard tracking across back-to-back Affine 4-bit g64:
        //   - Split-K HYB NAX (`count = 16` BM=16, `count = 30` BM=32, `cols = 4096`) sharing `linear->quant_scratch`
        //   - W4A8 (`count = 36, cols = 4096`) sharing `linear->quant_scratch` across disjoint buffers
        //   - `project_multi` and `affine4_swiglu` writing `x_h`/`x_sum` while prior ops read/share them.
        let (rows, cols) = (256usize, 4096usize);
        let ng = cols / 64;
        let make_u4_proj = |seed: u64| -> (crate::linear::Packed, NativeProjection) {
            let mut w = vec![0u8; rows * (cols / 2)];
            let mut s = vec![0u16; rows * ng];
            let mut b = vec![0u16; rows * ng];
            let mut st = seed;
            let mut nxt = || -> u64 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                st
            };
            for r in 0..rows {
                for g in 0..ng {
                    let sc = 0.01 + ((nxt() >> 48) as f32 / 65536.0) * 0.03;
                    let bi = -7.5 * sc + (((nxt() >> 48) as f32 / 65536.0) - 0.5) * 0.02;
                    s[r * ng + g] = half::f16::from_f32(sc).to_bits();
                    b[r * ng + g] = half::f16::from_f32(bi).to_bits();
                }
                for byte in &mut w[r * (cols / 2)..(r + 1) * (cols / 2)] {
                    *byte = (nxt() >> 56) as u8;
                }
            }
            let s_bytes: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let aff = Affine { bits: 4, group: 64, dtype: Dtype::F16, scales: &s_bytes, biases: &b_bytes };
            let total_b = w.len() + s_bytes.len() + b_bytes.len() + 512;
            let packed = gpu.pack(cols, &w, Some(aff), total_b).unwrap();
            let mat = crate::checkpoint::Matrix {
                dtype: Dtype::U32,
                rows,
                width: cols,
                data: &w,
                affine: Some(aff),
                native_quant: None,
                fractional_q4: None,
                packed: Some(&packed),
                quant: None,
            };
            let proj = NativeProjection::matrix(&mat).unwrap();
            (packed, proj)
        };

        let (_pk0, p0) = make_u4_proj(101);
        let (_pk1, p1) = make_u4_proj(202);
        let (_pk2, p2) = make_u4_proj(303);
        let (_pk3, p3) = make_u4_proj(404);

        for count in [16usize, 30usize, 36usize] {
            let x_a: Vec<f32> = (0..count * cols)
                .map(|i| ((i as f32 * 0.031).sin() + 0.3 * (i as f32 * 0.017).cos()) * 0.7)
                .collect();
            let x_b: Vec<f32> = (0..count * cols)
                .map(|i| ((i as f32 * 0.047).cos() - 0.4 * (i as f32 * 0.011).sin()) * 0.8)
                .collect();
            let xa_buf = upload_f32(&gpu, &x_a);
            let xb_buf = upload_f32(&gpu, &x_b);
            let xh_a = OpsBuffer::new(&gpu, count * cols * 2, true).unwrap();
            let xs_a = OpsBuffer::new(&gpu, count * ng * 4, true).unwrap();
            let xh_b = OpsBuffer::new(&gpu, count * cols * 2, true).unwrap();
            let xs_b = OpsBuffer::new(&gpu, count * ng * 4, true).unwrap();

            // 1) Independent serial reference (each op in its own command buffer -> 0 concurrency).
            let r_y0 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let r_y1 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let r_m0 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let r_m1 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let r_swh = OpsBuffer::new(&gpu, count * rows * 2, true).unwrap();
            let r_swf = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let gtmp = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let utmp = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            {
                let mut t = OpsTape::default();
                t.prep_half_sum(xa_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(), count, cols);
                t.project(p0, xa_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(), r_y0.as_buf(), count, true);
                t.execute(&gpu, &[]).unwrap();
            }
            {
                let mut t = OpsTape::default();
                t.prep_half_sum(xb_buf.as_buf(), xh_b.as_buf(), xs_b.as_buf(), count, cols);
                t.project(p1, xb_buf.as_buf(), xh_b.as_buf(), xs_b.as_buf(), r_y1.as_buf(), count, true);
                t.execute(&gpu, &[]).unwrap();
            }
            {
                let mut t = OpsTape::default();
                t.project_multi_prepped(
                    &[(p0, r_m0.as_buf()), (p1, r_m1.as_buf())],
                    xa_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(),
                    count, true, false,
                );
                t.execute(&gpu, &[]).unwrap();
            }
            {
                let mut t = OpsTape::default();
                // Unprepped affine4_swiglu writes xh_a/xs_a internally before reading!
                t.affine4_swiglu(
                    p2, p3, xb_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(),
                    r_swh.as_buf(), Some(r_swf.as_buf()), Some(gtmp.as_buf()), Some(utmp.as_buf()),
                    None, count, true,
                );
                t.execute(&gpu, &[]).unwrap();
            }

            // 2) Single concurrent OpsTape executing all 4 ops back-to-back:
            //    - `p0` (xa) and `p1` (xb) have disjoint inputs/outputs but share `linear->quant_scratch`!
            //    - `project_multi_prepped` (xa, prepped) reads `xh_a/xs_a`
            //    - `affine4_swiglu` (xb, unprepped) immediately overwrites `xh_a/xs_a` (WAR hazard if untracked!)
            let c_y0 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let c_y1 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let c_m0 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let c_m1 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let c_swh = OpsBuffer::new(&gpu, count * rows * 2, true).unwrap();
            let c_swf = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            xh_a.zero(&gpu);
            xs_a.zero(&gpu);
            xh_b.zero(&gpu);
            xs_b.zero(&gpu);
            let mut conc = OpsTape::default();
            conc.prep_half_sum(xa_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(), count, cols);
            conc.prep_half_sum(xb_buf.as_buf(), xh_b.as_buf(), xs_b.as_buf(), count, cols);
            conc.project(p0, xa_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(), c_y0.as_buf(), count, true);
            conc.project(p1, xb_buf.as_buf(), xh_b.as_buf(), xs_b.as_buf(), c_y1.as_buf(), count, true);
            conc.project_multi_prepped(
                &[(p0, c_m0.as_buf()), (p1, c_m1.as_buf())],
                xa_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(),
                count, true, true,
            );
            conc.affine4_swiglu(
                p2, p3, xb_buf.as_buf(), xh_a.as_buf(), xs_a.as_buf(),
                c_swh.as_buf(), Some(c_swf.as_buf()), Some(gtmp.as_buf()), Some(utmp.as_buf()),
                None, count, true,
            );
            conc.execute(&gpu, &[]).unwrap();

            let check_eq = |name: &str, got: &[f32], exp: &[f32]| {
                let md = got.iter().zip(exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(md <= 1e-4, "count={count} {name} concurrent hazard mismatch: max_abs_diff={md}");
            };
            check_eq("y0", c_y0.as_slice::<f32>(count * rows), r_y0.as_slice::<f32>(count * rows));
            check_eq("y1", c_y1.as_slice::<f32>(count * rows), r_y1.as_slice::<f32>(count * rows));
            check_eq("m0", c_m0.as_slice::<f32>(count * rows), r_m0.as_slice::<f32>(count * rows));
            check_eq("m1", c_m1.as_slice::<f32>(count * rows), r_m1.as_slice::<f32>(count * rows));
            check_eq("swf", c_swf.as_slice::<f32>(count * rows), r_swf.as_slice::<f32>(count * rows));
        }
    }

    #[test]
    fn ops_affine4_swiglu_null_xsum_and_fallback_multi_hazards() {
        use crate::linear::Affine;
        use safetensors::Dtype;
        let gpu = Linear::new().expect("Metal device");
        let (rows, cols) = (128usize, 4096usize);
        let ng = cols / 64;
        let make_u4_proj = |seed: u64, fmt_dtype: Dtype| -> (crate::linear::Packed, NativeProjection) {
            let mut w = vec![0u8; rows * (cols / 2)];
            let mut s = vec![0u16; rows * ng];
            let mut b = vec![0u16; rows * ng];
            let mut st = seed;
            let mut nxt = || -> u64 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                st
            };
            for r in 0..rows {
                for g in 0..ng {
                    let sc = 0.015 + ((nxt() >> 48) as f32 / 65536.0) * 0.025;
                    let bi = -7.5 * sc + (((nxt() >> 48) as f32 / 65536.0) - 0.5) * 0.01;
                    let enc = |v: f32| match fmt_dtype {
                        Dtype::F16 => half::f16::from_f32(v).to_bits(),
                        Dtype::BF16 => half::bf16::from_f32(v).to_bits(),
                        _ => unreachable!(),
                    };
                    s[r * ng + g] = enc(sc);
                    b[r * ng + g] = enc(bi);
                }
                for byte in &mut w[r * (cols / 2)..(r + 1) * (cols / 2)] {
                    *byte = (nxt() >> 56) as u8;
                }
            }
            let s_bytes: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let aff = Affine { bits: 4, group: 64, dtype: fmt_dtype, scales: &s_bytes, biases: &b_bytes };
            let total_b = w.len() + s_bytes.len() + b_bytes.len() + 512;
            let packed = gpu.pack(cols, &w, Some(aff), total_b).unwrap();
            let mat = crate::checkpoint::Matrix {
                dtype: Dtype::U32,
                rows,
                width: cols,
                data: &w,
                affine: Some(aff),
                native_quant: None,
                fractional_q4: None,
                packed: Some(&packed),
                quant: None,
            };
            let proj = NativeProjection::matrix(&mat).unwrap();
            (packed, proj)
        };

        // p_f16 and p_bf16 have distinct affine scale dtypes -> forces OpsProjectMulti fallback loop!
        let (_pk0, p_g) = make_u4_proj(515, Dtype::F16);
        let (_pk1, p_u) = make_u4_proj(616, Dtype::F16);
        let (_pk2, p_bf16) = make_u4_proj(717, Dtype::BF16);

        for count in [1usize, 8usize, 24usize, 36usize] {
            let x: Vec<f32> = (0..count * cols)
                .map(|i| ((i as f32 * 0.023).sin() - 0.25 * (i as f32 * 0.013).cos()) * 0.6)
                .collect();
            let xf = upload_f32(&gpu, &x);
            let xh_ref = OpsBuffer::new(&gpu, count * cols * 2, true).unwrap();
            let xs_ref = OpsBuffer::new(&gpu, count * ng * 4, true).unwrap();
            let xh_null = OpsBuffer::new(&gpu, count * cols * 2, true).unwrap();
            let r_swh = OpsBuffer::new(&gpu, count * rows * 2, true).unwrap();
            let r_swf = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let n_swh = OpsBuffer::new(&gpu, count * rows * 2, true).unwrap();
            let n_swf = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let gtmp = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let utmp = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();

            // 1) Reference affine4_swiglu with non-null x_sum vs regression test with OpsBuf::NULL x_sum.
            {
                let mut t = OpsTape::default();
                t.affine4_swiglu(
                    p_g, p_u, xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(),
                    r_swh.as_buf(), Some(r_swf.as_buf()), Some(gtmp.as_buf()), Some(utmp.as_buf()),
                    None, count, true,
                );
                t.execute(&gpu, &[]).unwrap();
            }
            {
                let mut t = OpsTape::default();
                t.affine4_swiglu(
                    p_g, p_u, xf.as_buf(), xh_null.as_buf(), OpsBuf::NULL,
                    n_swh.as_buf(), Some(n_swf.as_buf()), Some(gtmp.as_buf()), Some(utmp.as_buf()),
                    None, count, true,
                );
                t.execute(&gpu, &[]).unwrap();
            }
            let md_sw = r_swf.as_slice::<f32>(count * rows)
                .iter()
                .zip(n_swf.as_slice::<f32>(count * rows))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(md_sw <= 1e-4, "count={count} affine4_swiglu with NULL x_sum corrupted x_h: max_diff={md_sw}");

            // 2) Mixed-format OpsProjectMulti fallback loop (p_g F16 + p_bf16 BF16) touching quant_scratch + x_h.
            let r_y0 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let r_y1 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let c_y0 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let c_y1 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            {
                let mut t = OpsTape::default();
                t.prep_half_sum(xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), count, cols);
                t.project(p_g, xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), r_y0.as_buf(), count, true);
                t.execute(&gpu, &[]).unwrap();
            }
            {
                let mut t = OpsTape::default();
                t.prep_half_sum(xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), count, cols);
                t.project(p_bf16, xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), r_y1.as_buf(), count, true);
                t.execute(&gpu, &[]).unwrap();
            }
            {
                xh_ref.zero(&gpu);
                xs_ref.zero(&gpu);
                let mut t = OpsTape::default();
                if count > 16 {
                    t.prep_half_sum(xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), count, cols);
                }
                t.project_multi(
                    &[(p_g, c_y0.as_buf()), (p_bf16, c_y1.as_buf())],
                    xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(),
                    count, true,
                );
                t.execute(&gpu, &[]).unwrap();
            }
            for (tag, got, exp) in [
                ("fb_y0", c_y0.as_slice::<f32>(count * rows), r_y0.as_slice::<f32>(count * rows)),
                ("fb_y1", c_y1.as_slice::<f32>(count * rows), r_y1.as_slice::<f32>(count * rows)),
            ] {
                let md = got.iter().zip(exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(md <= 1e-4, "count={count} {tag} project_multi fallback hazard mismatch: max_diff={md}");
            }

            // 3) OpsOpLmHeadBatch with xh_prepped=true but NOT actually prepped -> runtime bh_prepped=false
            //    must still barrier against preceding ops touching xh_ref/xs_ref!
            if count <= 8 {
                let n_tiles = (rows + 511) / 512;
                let r_ids = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
                let r_vals = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
                let c_ids = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
                let c_vals = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
                let fb_lg = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
                {
                    let mut t = OpsTape::default();
                    t.lm_head_batch(
                        p_g, xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(),
                        Some(r_ids.as_buf()), Some(r_vals.as_buf()), None, fb_lg.as_buf(),
                        count, cols, rows, rows, false, 0.0, n_tiles,
                    );
                    t.execute(&gpu, &[]).unwrap();
                }
                {
                    let mut t = OpsTape::default();
                    // Preceding op reads xh_ref/xs_ref, then lm_head_batch_prepped(..., xh_prepped=true)
                    // runs with runtime bh_prepped=false and writes xh_ref/xs_ref (WAR hazard if untracked!).
                    t.prep_half_sum(xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), count, cols);
                    t.project(p_u, xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), c_y0.as_buf(), count, true);
                    t.lm_head_batch_prepped(
                        p_g, xf.as_buf(), xh_ref.as_buf(), xs_ref.as_buf(), true,
                        Some(c_ids.as_buf()), Some(c_vals.as_buf()), None, fb_lg.as_buf(),
                        count, cols, rows, rows, false, 0.0, n_tiles,
                    );
                    t.execute(&gpu, &[]).unwrap();
                }
                assert_eq!(c_ids.as_slice::<u32>(count * n_tiles), r_ids.as_slice::<u32>(count * n_tiles));
                let md_v = c_vals.as_slice::<f32>(count * n_tiles)
                    .iter()
                    .zip(r_vals.as_slice::<f32>(count * n_tiles))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(md_v <= 1e-4, "count={count} lm_head_batch WAR mismatch: max_diff={md_v}");
            }
        }
    }
}
