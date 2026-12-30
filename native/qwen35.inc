// Part of linear.m: GPU-resident single-command-buffer Qwen3.5 (dense + optional Prism Hadamard)
// forward pass with Metal 4.1 NAX batched prefill for 2-bit group-128 affine weights.

typedef struct {
    __unsafe_unretained EmlxLinear *linear;
    id<MTLComputePipelineState> add_rms_norm;
    id<MTLComputePipelineState> add_norm_hadamard_512;
    id<MTLComputePipelineState> add_norm_hadamard_1024;
    id<MTLComputePipelineState> add_norm_hadamard_2048;
    id<MTLComputePipelineState> add_norm_hadamard_512_h;
    id<MTLComputePipelineState> add_norm_hadamard_1024_h;
    id<MTLComputePipelineState> add_norm_hadamard_2048_h;
    id<MTLComputePipelineState> add_residual;
    id<MTLComputePipelineState> swiglu_vec;
    id<MTLComputePipelineState> hadamard_512;
    id<MTLComputePipelineState> hadamard_1024;
    id<MTLComputePipelineState> hadamard_2048;
    id<MTLComputePipelineState> hadamard_512_h;
    id<MTLComputePipelineState> hadamard_1024_h;
    id<MTLComputePipelineState> hadamard_2048_h;
    id<MTLComputePipelineState> f32_to_half;
    id<MTLComputePipelineState> f32_to_half_sum;
    id<MTLComputePipelineState> greedy_tiles;
    id<MTLComputePipelineState> prefill_delta_conv;
    id<MTLComputePipelineState> prefill_delta_prepare;
    id<MTLComputePipelineState> prefill_delta_update;
    id<MTLComputePipelineState> prefill_delta_wy_prep;
    id<MTLComputePipelineState> prefill_delta_wy_recur;
    id<MTLComputePipelineState> prefill_delta_gate;
    id<MTLComputePipelineState> prefill_gqa_prepare;
    id<MTLComputePipelineState> prefill_gqa_prepare_mrope;
    id<MTLComputePipelineState> prefill_gqa_flash_nax;
    id<MTLComputePipelineState> q2_quads[4];
    id<MTLComputePipelineState> q2_quads_h[4];
    id<MTLComputePipelineState> q2_swiglu[4];
    id<MTLComputePipelineState> q2_swiglu_h[4];
    id<MTLComputePipelineState> dense_k4[8];
    id<MTLComputePipelineState> q2_nax;
    id<MTLComputePipelineState> q2_nax_128;
    id<MTLComputePipelineState> q2_swiglu_nax;
    id<MTLComputePipelineState> q2_swiglu_nax_128;
    id<MTLComputePipelineState> q2_regb_16x32;
    id<MTLComputePipelineState> q2_swiglu_regb_16x32;
    id<MTLComputePipelineState> prefill_u4_nax;
    id<MTLComputePipelineState> prefill_q8_nax;
} Q35Pipelines;

@interface EmlxQ35Arena : NSObject {
@public
    size_t cap_m;
    size_t hidden;
    size_t inter;
    size_t max_qkv;
    size_t max_z;
    size_t max_kv;
    size_t max_heads;
    size_t gqa_o;
    id<MTLBuffer> x_stage;     // M * hidden * 4 (shared: host upload / optional hidden readback)
    id<MTLBuffer> x_buf;       // M * hidden * 4 (private: fast GPU residual stream!)
    id<MTLBuffer> h_buf;       // M * hidden * 4 (private)
    id<MTLBuffer> h_rot;       // M * hidden * 4 (private)
    id<MTLBuffer> x_h;         // M * max(hidden, max_z, inter) * 2 (private)
    id<MTLBuffer> x_sum;       // M * (max(hidden, max_z, inter) / 64) * 4 (private, for u4/q8 prefill)
    id<MTLBuffer> qkv;         // M * max_qkv * 4 (private)
    id<MTLBuffer> k_buf;       // M * max_kv * 4 (private)
    id<MTLBuffer> v_buf;       // M * max_kv * 4 (private)
    id<MTLBuffer> z_or_out;    // M * max_z * 4 (private)
    id<MTLBuffer> z_rot;       // M * max_z * 4 (private)
    id<MTLBuffer> a_buf;       // M * max_heads * 4 (private)
    id<MTLBuffer> b_buf;       // M * max_heads * 4 (private)
    id<MTLBuffer> mlp_g;       // M * inter * 4 (private)
    id<MTLBuffer> mlp_u;       // min(M, 16) * inter * 4 (private; unused during NAX prefill!)
    id<MTLBuffer> attn_out;    // M * hidden * 4 (private)
    id<MTLBuffer> gqa_q_h;     // ceil(M/64)*64 * nq * head_dim * 2 (private, for NAX FlashAttn)
    id<MTLBuffer> gqa_partials;// min(M,16) * nq * 64 * (head_dim + 4) * 4 (private, for Split-K GQA decode!)
    id<MTLBuffer> wy_u, wy_w, wy_q, wy_k, wy_m, wy_scales; // lazy private scratch for WY NAX GatedDeltaNet prefill
    id<MTLBuffer> logits;      // 8 * vocab * 4 (private)
    id<MTLBuffer> winners;     // 8 * vocab_tiles * 8 (shared)
    id<MTLBuffer> stop_zero;   // 256 (shared, always 0)
    id<MTLBuffer> invalid_buf; // 256 (shared)
    id<MTLBuffer> mrope_buf;   // M * 3 * 4 (shared, lazy)
    size_t vocab_cap;
}
@end
@implementation EmlxQ35Arena
- (void)dealloc {
    id<MTLBuffer> all[] = {
        x_stage, x_buf, h_buf, h_rot, x_h, x_sum, qkv, k_buf, v_buf, z_or_out, z_rot,
        a_buf, b_buf, mlp_g, mlp_u, attn_out, gqa_q_h, gqa_partials,
        wy_u, wy_w, wy_q, wy_k, wy_m, wy_scales,
        logits, winners, stop_zero, invalid_buf, mrope_buf
    };
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); ++i) {
        if (all[i]) mtl4_untrack_buffer(all[i]);
    }
}
@end

@interface EmlxQ35State : NSObject {
@public
    Q35Pipelines p;
    EmlxQ35Arena *arena;
}
@end
@implementation EmlxQ35State
- (void)dealloc {
    arena = nil;
}
@end

typedef struct {
    uint32_t width, count, w_off, sign_off;
    uint32_t flags, pad;
    float eps, offset;
} Q35NormShape;

typedef struct {
    uint32_t width, count, sign_off, pad;
} Q35HadamardShape;

typedef struct {
    uint32_t cols, rows, count, fmt;
} Q35ProjShape;

typedef struct {
    uint32_t span, first, separate, record, qk_read, qk_write;
} Q35AttnWindow;

typedef struct {
    uint32_t is_linear; // 1 = GatedDeltaNet, 0 = Full GQA
    uint32_t pad0;
    void *aux_buf;      // [input_norm, post_norm, attn_weights...]
    void **state_buf;   // private Metal buffer (Delta state or GQA KV cache)
    uint32_t *qk_slot;  // ping-pong slot (0 or 1) for Delta Q/K conv history
    uint32_t input_norm_off;
    uint32_t post_norm_off;
    uint32_t attn_weights_off;
    uint32_t pad1;
    // Attention projections (packed Metal buffers):
    // Linear: p0=in_proj_qkv, p1=in_proj_z, p2=in_proj_b, p3=in_proj_a, p4=out_proj
    // Full:   p0=q_proj,      p1=k_proj,    p2=v_proj,    p3=o_proj
    Projection p0, p1, p2, p3, p4;
    // Dense SwiGLU MLP projections:
    Projection gate_proj, up_proj, down_proj;
} Q35LayerDesc;

typedef struct {
    uint32_t hidden, inter, vocab;
    uint32_t nq, nk, head_dim, rotary;
    uint32_t linear_nk, linear_nv, linear_dk, linear_dv, conv_kernel, linear_sigmoid_gate;
    uint32_t base_pos, kv_gate;
    float eps, norm_offset, rope_theta;
    // Optional Prism Hadamard sign table (signs_buf == NULL disables Hadamard):
    void *signs_buf;
    uint32_t hadamard_block;
    uint32_t sign_off_hidden;
    uint32_t sign_off_attn; // nq * head_dim == linear_nv * linear_dv
    uint32_t sign_off_inter;
    // Final norm & optional greedy lm_head:
    void *final_norm_buf;
    uint32_t final_norm_off;
    uint32_t do_greedy;
    int32_t rope_delta;
    const uint32_t *mrope_pos;
    uint64_t mrope_axis_lo;
    uint64_t mrope_axis_hi;
    Projection lm_head;
} Q35RunConfig;

static EmlxQ35State *q35_ensure_pipelines(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->q35) return (EmlxQ35State *)linear->q35;
    id<MTLDevice> device = linear->queue.device;
    id<MTLLibrary> lib = linear->library;
    EmlxQ35State *st = [EmlxQ35State new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize Qwen3.5 Metal pipelines");
        return nil;
    }
    st->p.linear = linear;
    NSError *err = nil;
    NSString *plainNames[] = {
        @"q35_add_rms_norm",
        @"q35_add_norm_hadamard_512", @"q35_add_norm_hadamard_1024", @"q35_add_norm_hadamard_2048",
        @"q35_add_norm_hadamard_512_h", @"q35_add_norm_hadamard_1024_h", @"q35_add_norm_hadamard_2048_h",
        @"q35_add_residual", @"q35_swiglu_vec",
        @"q35_hadamard_512", @"q35_hadamard_1024", @"q35_hadamard_2048",
        @"q35_hadamard_512_h", @"q35_hadamard_1024_h", @"q35_hadamard_2048_h",
        @"prefill_f32_to_half_bulk", @"prefill_f32_to_half_sum", @"m5_greedy_tiles",
        @"prefill_delta_conv", @"prefill_delta_prepare", @"prefill_delta_update",
        @"prefill_delta_gate", @"prefill_gqa_prepare", @"prefill_gqa_prepare_mrope"
    };
    id<MTLComputePipelineState> __strong *plainDst[] = {
        &st->p.add_rms_norm,
        &st->p.add_norm_hadamard_512, &st->p.add_norm_hadamard_1024, &st->p.add_norm_hadamard_2048,
        &st->p.add_norm_hadamard_512_h, &st->p.add_norm_hadamard_1024_h, &st->p.add_norm_hadamard_2048_h,
        &st->p.add_residual, &st->p.swiglu_vec,
        &st->p.hadamard_512, &st->p.hadamard_1024, &st->p.hadamard_2048,
        &st->p.hadamard_512_h, &st->p.hadamard_1024_h, &st->p.hadamard_2048_h,
        &st->p.f32_to_half, &st->p.f32_to_half_sum, &st->p.greedy_tiles,
        &st->p.prefill_delta_conv, &st->p.prefill_delta_prepare, &st->p.prefill_delta_update,
        &st->p.prefill_delta_gate, &st->p.prefill_gqa_prepare, &st->p.prefill_gqa_prepare_mrope
    };
    for (size_t i = 0; i < sizeof(plainNames) / sizeof(*plainNames); ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:plainNames[i]];
        if (!fn) {
            report(error, capacity, [NSString stringWithFormat:@"Missing Qwen3.5 kernel %@", plainNames[i]]);
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            report(error, capacity, err.localizedDescription ?: @"Qwen3.5 pipeline creation failed");
            return nil;
        }
        *plainDst[i] = pso;
    }
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t val = t + 1u;
        MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
        [vals setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> f1 = [lib newFunctionWithName:@"q35_q2_g128_quads" constantValues:vals error:&err];
        id<MTLFunction> f1h = [lib newFunctionWithName:@"q35_q2_g128_quads_h" constantValues:vals error:&err];
        id<MTLFunction> f2 = [lib newFunctionWithName:@"q35_q2_g128_swiglu" constantValues:vals error:&err];
        id<MTLFunction> f2h = [lib newFunctionWithName:@"q35_q2_g128_swiglu_h" constantValues:vals error:&err];
        if (!f1 || !f1h || !f2 || !f2h) {
            report(error, capacity, err.localizedDescription ?: @"Missing Qwen3.5 2-bit kernel");
            return nil;
        }
        st->p.q2_quads[t] = [device newComputePipelineStateWithFunction:f1 error:&err];
        st->p.q2_quads_h[t] = [device newComputePipelineStateWithFunction:f1h error:&err];
        st->p.q2_swiglu[t] = [device newComputePipelineStateWithFunction:f2 error:&err];
        st->p.q2_swiglu_h[t] = [device newComputePipelineStateWithFunction:f2h error:&err];
        if (!st->p.q2_quads[t] || !st->p.q2_quads_h[t] || !st->p.q2_swiglu[t] || !st->p.q2_swiglu_h[t]) {
            report(error, capacity, err.localizedDescription ?: @"Qwen3.5 2-bit pipeline failed");
            return nil;
        }
    }
    for (uint32_t t = 0; t < 8; ++t) {
        uint32_t val = t + 1u;
        MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
        [vals setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fd = [lib newFunctionWithName:@"q35_dense_k4" constantValues:vals error:&err];
        if (!fd) {
            report(error, capacity, err.localizedDescription ?: @"Missing Qwen3.5 dense k4 kernel");
            return nil;
        }
        st->p.dense_k4[t] = [device newComputePipelineStateWithFunction:fd error:&err];
        if (!st->p.dense_k4[t]) {
            report(error, capacity, err.localizedDescription ?: @"Qwen3.5 dense k4 pipeline failed");
            return nil;
        }
    }
    // Hardware Metal 4.0/4.1 MPP or Metal 3 simdgroup_matrix batched prefill pipelines.
    {
        id<MTLLibrary> fast = linear->nax_library ?: lib;
        id<MTLFunction> fnNax = [fast newFunctionWithName:@"q35_q2_g128_nax"];
        if (fnNax) {
            st->p.q2_nax = [device newComputePipelineStateWithFunction:fnNax error:nil];
        }
        id<MTLFunction> fnSwiNax = [fast newFunctionWithName:@"q35_q2_g128_swiglu_nax"];
        if (fnSwiNax) {
            st->p.q2_swiglu_nax = [device newComputePipelineStateWithFunction:fnSwiNax error:nil];
        }
        if (linear->nax_library != nil) {
            id<MTLFunction> fnNax128 = [linear->nax_library newFunctionWithName:@"q35_q2_g128_nax_128"];
            if (fnNax128) {
                st->p.q2_nax_128 = [device newComputePipelineStateWithFunction:fnNax128 error:nil];
            }
            id<MTLFunction> fnSwiNax128 = [linear->nax_library newFunctionWithName:@"q35_q2_g128_swiglu_nax_128"];
            if (fnSwiNax128) {
                st->p.q2_swiglu_nax_128 = [device newComputePipelineStateWithFunction:fnSwiNax128 error:nil];
            }
            id<MTLFunction> fnRegB = [linear->nax_library newFunctionWithName:@"q35_q2_g128_regb_16x32"];
            if (fnRegB) {
                st->p.q2_regb_16x32 = [device newComputePipelineStateWithFunction:fnRegB error:nil];
            }
            id<MTLFunction> fnSwiRegB = [linear->nax_library newFunctionWithName:@"q35_q2_g128_swiglu_regb_16x32"];
            if (fnSwiRegB) {
                st->p.q2_swiglu_regb_16x32 = [device newComputePipelineStateWithFunction:fnSwiRegB error:nil];
            }
        }
        id<MTLFunction> fnFlash = [fast newFunctionWithName:@"prefill_gqa_flash_nax"];
        if (fnFlash) {
            st->p.prefill_gqa_flash_nax = [device newComputePipelineStateWithFunction:fnFlash error:nil];
        }
        id<MTLFunction> fnWyPrep = [fast newFunctionWithName:@"prefill_delta_wy_prep"];
        if (fnWyPrep) {
            st->p.prefill_delta_wy_prep = [device newComputePipelineStateWithFunction:fnWyPrep error:nil];
        }
        id<MTLFunction> fnWyRecur = [fast newFunctionWithName:@"prefill_delta_wy_recur"];
        if (fnWyRecur) {
            st->p.prefill_delta_wy_recur = [device newComputePipelineStateWithFunction:fnWyRecur error:nil];
        }
        id<MTLFunction> fnU4Nax = [fast newFunctionWithName:@"prefill_u4_nax"];
        if (fnU4Nax) {
            st->p.prefill_u4_nax = [device newComputePipelineStateWithFunction:fnU4Nax error:nil];
        }
        id<MTLFunction> fnQ8Nax = [fast newFunctionWithName:@"prefill_q8_nax"];
        if (fnQ8Nax) {
            st->p.prefill_q8_nax = [device newComputePipelineStateWithFunction:fnQ8Nax error:nil];
        }
    }
    linear->q35 = st;
    return st;
}

static bool q35_ensure_arena(EmlxLinear *linear, EmlxQ35State *st, const Q35RunConfig *cfg,
                             size_t count, char *error, size_t capacity) {
    size_t need_m = count <= 16 ? 16 : MIN(MAX(count, (size_t)64), (size_t)512);
    size_t hidden = cfg->hidden;
    size_t inter = cfg->inter;
    size_t gdn_ch = (size_t)2 * cfg->linear_nk * cfg->linear_dk + (size_t)cfg->linear_nv * cfg->linear_dv;
    size_t gqa_q = (size_t)2 * cfg->nq * cfg->head_dim;
    size_t max_qkv = MAX(gdn_ch, gqa_q);
    size_t max_z = MAX((size_t)cfg->linear_nv * cfg->linear_dv, (size_t)cfg->nq * cfg->head_dim);
    size_t max_kv = (size_t)cfg->nk * cfg->head_dim;
    size_t max_heads = MAX((size_t)cfg->linear_nv, (size_t)cfg->nq);
    size_t gqa_o = (size_t)cfg->nq * cfg->head_dim;
    size_t max_half_cols = MAX(MAX(hidden, max_z), inter);
    size_t vocab = cfg->vocab;
    size_t vocab_tiles = (vocab + 511u) / 512u;

    EmlxQ35Arena *a = st->arena;
    if (a && a->cap_m >= need_m && a->hidden == hidden && a->inter == inter &&
        a->max_qkv >= max_qkv && a->max_z >= max_z && a->max_kv >= max_kv &&
        a->max_heads >= max_heads && a->gqa_o >= gqa_o && a->vocab_cap >= vocab) {
        return true;
    }
    id<MTLDevice> dev = linear->queue.device;
    MTLResourceOptions priv = MTLResourceStorageModePrivate;
    MTLResourceOptions shrd = MTLResourceStorageModeShared;
    EmlxQ35Arena *na = [EmlxQ35Arena new];
    na->cap_m = need_m;
    na->hidden = hidden;
    na->inter = inter;
    na->max_qkv = max_qkv;
    na->max_z = max_z;
    na->max_kv = max_kv;
    na->max_heads = max_heads;
    na->gqa_o = gqa_o;
    na->vocab_cap = vocab;

    na->x_stage     = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:shrd];
    na->x_buf       = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    na->h_buf       = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    na->h_rot       = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    na->x_h         = [dev newBufferWithLength:need_m * max_half_cols * sizeof(uint16_t) options:priv];
    na->x_sum       = [dev newBufferWithLength:MAX((size_t)256u, need_m * ((max_half_cols + 63u) / 64u) * sizeof(float)) options:priv];
    na->qkv         = [dev newBufferWithLength:need_m * max_qkv * sizeof(float) options:priv];
    na->k_buf       = [dev newBufferWithLength:need_m * max_kv * sizeof(float) options:priv];
    na->v_buf       = [dev newBufferWithLength:need_m * max_kv * sizeof(float) options:priv];
    na->z_or_out    = [dev newBufferWithLength:need_m * max_z * sizeof(float) options:priv];
    na->z_rot       = [dev newBufferWithLength:need_m * max_z * sizeof(float) options:priv];
    na->a_buf       = [dev newBufferWithLength:need_m * max_heads * sizeof(float) options:priv];
    na->b_buf       = [dev newBufferWithLength:need_m * max_heads * sizeof(float) options:priv];
    na->mlp_g       = [dev newBufferWithLength:need_m * inter * sizeof(float) options:priv];
    na->mlp_u       = [dev newBufferWithLength:need_m * inter * sizeof(float) options:priv];
    na->attn_out    = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    size_t qh_rows  = ((need_m + 63u) / 64u) * 64u;
    na->gqa_q_h     = [dev newBufferWithLength:qh_rows * cfg->nq * cfg->head_dim * sizeof(uint16_t) options:priv];
    size_t part_m   = MIN(need_m, (size_t)16u);
    size_t part_sz  = MAX((size_t)256u, part_m * (size_t)cfg->nq * 64u * (size_t)(cfg->head_dim + 4u) * sizeof(float));
    na->gqa_partials = [dev newBufferWithLength:part_sz options:priv];
    na->logits      = [dev newBufferWithLength:8u * vocab * sizeof(float) options:priv];
    na->winners     = [dev newBufferWithLength:8u * vocab_tiles * 2u * sizeof(uint32_t) options:shrd];
    na->stop_zero   = [dev newBufferWithLength:256 options:shrd];
    na->invalid_buf = [dev newBufferWithLength:256 options:shrd];
    if (!na->x_stage || !na->x_buf || !na->h_buf || !na->h_rot || !na->x_h || !na->x_sum || !na->qkv || !na->k_buf ||
        !na->v_buf || !na->z_or_out || !na->z_rot || !na->a_buf || !na->b_buf ||
        !na->mlp_g || !na->mlp_u || !na->attn_out || !na->gqa_q_h || !na->gqa_partials ||
        !na->logits || !na->winners ||
        !na->stop_zero || !na->invalid_buf) {
        report(error, capacity, @"Could not allocate Qwen3.5 Metal workspace buffers");
        return false;
    }
    memset(na->stop_zero.contents, 0, 256);
    st->arena = na;
    return true;
}

static inline void q35_barrier(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buf) {
    (void)buf;
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline void q35_barrier2(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> a, id<MTLBuffer> b) {
    (void)a;
    (void)b;
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline void q35_barrier3(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c) {
    (void)a;
    (void)b;
    (void)c;
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline void q35_barrier_all(id<MTLComputeCommandEncoder> encoder, EmlxQ35Arena *a) {
    (void)a;
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void q35_encode_hadamard(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> src, id<MTLBuffer> signs, id<MTLBuffer> dst,
                                uint32_t width, uint32_t count, uint32_t block, uint32_t sign_off,
                                bool out_half) {
    Q35HadamardShape hs = {width, count, sign_off, 0u};
    id<MTLComputePipelineState> pso = out_half
        ? ((block == 512u) ? p->hadamard_512_h : (block == 2048u) ? p->hadamard_2048_h : p->hadamard_1024_h)
        : ((block == 512u) ? p->hadamard_512   : (block == 2048u) ? p->hadamard_2048   : p->hadamard_1024);
    [enc setComputePipelineState:pso];
    [enc setBytes:&hs length:sizeof(hs) atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBuffer:signs offset:0 atIndex:2];
    [enc setBuffer:dst offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(width / block, count, 1)
        threadsPerThreadgroup:MTLSizeMake(block / 4u, 1, 1)];
}

static bool q35_encode_q2_swiglu_nax(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                     const Projection *gate, const Projection *up,
                                     id<MTLBuffer> x_h_buf, id<MTLBuffer> y_buf, size_t count) {
    id<MTLBuffer> wbg = nil, wbu = nil;
    size_t wg_off = 0, sg_off = 0, bg_off = 0;
    size_t wu_off = 0, su_off = 0, bu_off = 0;
    if (!m5_bind_proj_direct(gate, &wbg, &wg_off, &sg_off, &bg_off) ||
        !m5_bind_proj_direct(up, &wbu, &wu_off, &su_off, &bu_off)) return false;
    Q35ProjShape ps = {gate->layout.cols, (uint32_t)gate->rows, (uint32_t)count, gate->layout.format};
    if (count <= 16u && p->q2_swiglu_regb_16x32) {
        [enc setComputePipelineState:p->q2_swiglu_regb_16x32];
        [enc setBuffer:x_h_buf offset:0 atIndex:0];
        [enc setBuffer:wbg offset:wg_off atIndex:1];
        [enc setBuffer:wbg offset:sg_off atIndex:2];
        [enc setBuffer:wbg offset:bg_off atIndex:3];
        [enc setBuffer:wbu offset:wu_off atIndex:4];
        [enc setBuffer:wbu offset:su_off atIndex:5];
        [enc setBuffer:wbu offset:bu_off atIndex:6];
        [enc setBuffer:y_buf offset:0 atIndex:7];
        [enc setBytes:&ps length:sizeof(ps) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((gate->rows + 31u) / 32u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
    if (count > 64u && p->q2_swiglu_nax_128) {
        [enc setComputePipelineState:p->q2_swiglu_nax_128];
        [enc setBuffer:x_h_buf offset:0 atIndex:0];
        [enc setBuffer:wbg offset:wg_off atIndex:1];
        [enc setBuffer:wbg offset:sg_off atIndex:2];
        [enc setBuffer:wbg offset:bg_off atIndex:3];
        [enc setBuffer:wbu offset:wu_off atIndex:4];
        [enc setBuffer:wbu offset:su_off atIndex:5];
        [enc setBuffer:wbu offset:bu_off atIndex:6];
        [enc setBuffer:y_buf offset:0 atIndex:7];
        [enc setBytes:&ps length:sizeof(ps) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((gate->rows + 63u) / 64u, (count + 127u) / 128u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
    [enc setComputePipelineState:p->q2_swiglu_nax];
    [enc setBuffer:x_h_buf offset:0 atIndex:0];
    [enc setBuffer:wbg offset:wg_off atIndex:1];
    [enc setBuffer:wbg offset:sg_off atIndex:2];
    [enc setBuffer:wbg offset:bg_off atIndex:3];
    [enc setBuffer:wbu offset:wu_off atIndex:4];
    [enc setBuffer:wbu offset:su_off atIndex:5];
    [enc setBuffer:wbu offset:bu_off atIndex:6];
    [enc setBuffer:y_buf offset:0 atIndex:7];
    [enc setBytes:&ps length:sizeof(ps) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((gate->rows + 63u) / 64u, (count + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

static void q35_encode_add_norm(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> x_buf, size_t x_off,
                                id<MTLBuffer> resid_buf, size_t resid_off,
                                id<MTLBuffer> aux_buf, uint32_t w_off,
                                id<MTLBuffer> signs_buf, uint32_t sign_off,
                                id<MTLBuffer> h_out, id<MTLBuffer> h_rot,
                                id<MTLBuffer> invalid_buf,
                                uint32_t width, uint32_t count, uint32_t block,
                                bool do_add, bool fused_hadamard_1,
                                bool out_half, bool skip_h_out,
                                float eps, float offset) {
    Q35NormShape ns = {width, count, w_off, sign_off,
                       (do_add ? 1u : 0u) | (fused_hadamard_1 ? 2u : 0u) | (skip_h_out ? 4u : 0u),
                       0u, eps, offset};
    if (fused_hadamard_1) {
        id<MTLComputePipelineState> pso = out_half
            ? ((block == 512u) ? p->add_norm_hadamard_512_h
               : (block == 2048u) ? p->add_norm_hadamard_2048_h
               : p->add_norm_hadamard_1024_h)
            : ((block == 512u) ? p->add_norm_hadamard_512
               : (block == 2048u) ? p->add_norm_hadamard_2048
               : p->add_norm_hadamard_1024);
        [enc setComputePipelineState:pso];
        [enc setBytes:&ns length:sizeof(ns) atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:resid_buf offset:resid_off atIndex:2];
        [enc setBuffer:aux_buf offset:0 atIndex:3];
        [enc setBuffer:signs_buf offset:0 atIndex:4];
        [enc setBuffer:h_out offset:0 atIndex:5];
        [enc setBuffer:h_rot offset:0 atIndex:6];
        [enc setBuffer:invalid_buf offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(block / 4u, 1, 1)];
    } else {
        [enc setComputePipelineState:p->add_rms_norm];
        [enc setBytes:&ns length:sizeof(ns) atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:resid_buf offset:resid_off atIndex:2];
        [enc setBuffer:aux_buf offset:0 atIndex:3];
        [enc setBuffer:h_out offset:0 atIndex:4];
        [enc setBuffer:invalid_buf offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static inline bool q35_proj_is_q2_g128(const Projection *job) {
    return (job->layout.quant_fmt == 0u && job->layout.bits == 2u &&
            job->layout.group == 128u && (job->layout.cols % 128u) == 0u);
}

static inline bool q35_proj_uses_half_nax(const Q35Pipelines *p, const Projection *job, bool use_nax) {
    if (!use_nax) return false;
    Layout s = job->layout;
    if (s.quant_fmt != 0u) return true;
    if (s.bits == 2u && s.group == 128u) return (p->q2_nax != nil && (s.cols % 128u) == 0u);
    if (s.bits == 4u && s.group == 64u && s.format == 2u && (s.cols % 256u) == 0u) return (p->prefill_u4_nax != nil);
    if (s.bits == 8u && s.group == 64u && s.format == 2u && (s.cols % 256u) == 0u) return (p->prefill_q8_nax != nil);
    return false;
}

static inline void q35_untrack_new_memories(id<MTLBuffer> __strong *memories,
                                            const Q35LayerDesc *layers,
                                            size_t layer_count) {
    for (size_t l = 0; l < layer_count; ++l) {
        id<MTLBuffer> old = (__bridge id<MTLBuffer>)*layers[l].state_buf;
        if (memories[l] && memories[l] != old) {
            mtl4_untrack_buffer(memories[l]);
        }
    }
}

static inline void q35_abort_encoder(id<MTLComputeCommandEncoder> encoder,
                                     bool use_mtl4, id m4_obj,
                                     id<MTLBuffer> __strong *memories,
                                     const Q35LayerDesc *layers,
                                     size_t layer_count) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            EmlxMtl4State *m4 = (EmlxMtl4State *)m4_obj;
            if (m4) {
                if (m4->enc_adapter && m4->enc_adapter->enc4) {
                    [m4->enc_adapter endEncoding];
                } else if (encoder) {
                    [encoder endEncoding];
                }
                [m4->cb[0] endCommandBuffer];
                q35_untrack_new_memories(memories, layers, layer_count);
                return;
            }
        }
    }
#else
    (void)use_mtl4;
    (void)m4_obj;
#endif
    if (encoder) [encoder endEncoding];
    q35_untrack_new_memories(memories, layers, layer_count);
}

static bool q35_encode_q2(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                          const Projection *job, id<MTLBuffer> x_buf, size_t x_off,
                          id<MTLBuffer> x_h_buf, id<MTLBuffer> x_sum_buf, bool use_nax,
                          bool x_h_ready_q2,
                          id<MTLBuffer> y_buf, size_t y_off, size_t count) {
    if (job->layout.quant_fmt != 0u) {
        if (!job->packed || !p->linear) return false;
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        uint32_t x_f16 = (use_nax && x_h_buf) ? 1u : 0u;
        id<MTLBuffer> xb = x_f16 ? x_h_buf : x_buf;
        size_t xo = x_f16 ? 0u : x_off;
        size_t need = quant_work_bytes_needed((uint32_t)count, (uint32_t)job->rows, job->layout.cols);
        id<MTLBuffer> work = quant_ensure_scratch(p->linear, need);
        return encode_quant_matmul(p->linear, enc, qfmt, x_f16, 0u,
                                   xb, xo, wb, job->packed_offset,
                                   y_buf, y_off,
                                   job->layout.cols, (uint32_t)job->rows, (uint32_t)count,
                                   job->layout.tensor_scale,
                                   work, 0, work ? work.length : 0, 0u);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    Layout s = job->layout;
    if (s.bits == 0u) {
        if (s.cols % 512u == 0u) {
            Q35ProjShape ps = {s.cols, (uint32_t)job->rows, (uint32_t)count, s.format};
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:wb offset:w_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&ps length:sizeof(ps) atIndex:3];
            for (size_t done = 0; done < count;) {
                size_t left = count - done;
                size_t tile = MIN(left, (size_t)8);
                size_t groups = left / tile;
                if (done) {
                    [enc setBufferOffset:x_off + done * s.cols * sizeof(float) atIndex:0];
                    [enc setBufferOffset:y_off + done * job->rows * sizeof(float) atIndex:2];
                }
                [enc setComputePipelineState:p->dense_k4[tile - 1]];
                [enc dispatchThreadgroups:MTLSizeMake(job->rows, groups, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                done += groups * tile;
            }
            return true;
        }
        if (!p->linear) return false;
        s.lane_tile = (uint32_t)job->rows;
        [enc setComputePipelineState:p->linear->pipelines[Dense]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&s length:sizeof(s) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(job->rows, count, 1)
            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        return true;
    }
    // General MLX affine weights (4-bit/8-bit/3-bit/6-bit, BF16/F16/F32 scales) inside the single CB!
    if (s.bits != 2u || s.group != 128u) {
        if (!p->linear) return false;
        bool u4_lanes = (s.bits == 4u && s.group == 64u && s.format == 2u && (s.cols % 256u) == 0u);
        bool u8_fast  = (s.bits == 8u && s.group == 64u && s.format == 2u && (s.cols % 256u) == 0u);
        bool u3_fast  = (s.bits == 3u && s.group == 64u && s.format == 2u && (s.cols % 256u) == 0u);
        if (use_nax && x_h_buf && x_sum_buf && (u4_lanes || u8_fast)) {
            id<MTLComputePipelineState> nax_pso = u4_lanes ? p->prefill_u4_nax : p->prefill_q8_nax;
            if (nax_pso) {
                PrefillGemmParams gp = {(uint32_t)count, (uint32_t)job->rows, s.cols, s.format};
                [enc setComputePipelineState:nax_pso];
                [enc setBuffer:x_h_buf offset:0 atIndex:0];
                [enc setBuffer:x_sum_buf offset:0 atIndex:1];
                [enc setBuffer:wb offset:w_off atIndex:2];
                [enc setBuffer:wb offset:s_off atIndex:3];
                [enc setBuffer:wb offset:b_off atIndex:4];
                [enc setBuffer:y_buf offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
        }
        s.lane_tile = (uint32_t)job->rows;
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&s length:sizeof(s) atIndex:3];
        [enc setBuffer:wb offset:s_off atIndex:4];
        [enc setBuffer:wb offset:b_off atIndex:5];
        if (!u4_lanes && !u8_fast && !u3_fast) {
            id<MTLComputePipelineState> pso = p->linear->pipelines[Affine];
            [enc setComputePipelineState:pso];
            size_t threads = (job->rows > 512 && pso.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
            [enc dispatchThreads:MTLSizeMake(job->rows * SimdWidth, count, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            return true;
        }
        for (size_t done = 0; done < count;) {
            size_t left = count - done;
            size_t tile = MIN(left, (size_t)8);
            size_t groups = left / tile;
            size_t row_div = 1;
            id<MTLComputePipelineState> pso = nil;
            if (u4_lanes) {
                bool pairs = (job->rows >= 1024 && (job->rows % 2u) == 0u);
                bool quads = (pairs && tile >= 2 && job->rows > 32768 && (job->rows % 4u) == 0u);
                pso = p->linear->pipelines[quads ? (AffineQuads + (tile - 1))
                                                 : ((pairs ? AffinePairs : AffineLanes) + (tile - 1))];
                row_div = quads ? 4 : (pairs ? 2 : 1);
            } else if (u8_fast) {
                bool bpairs = (job->rows >= 512 && (job->rows % 2u) == 0u);
                pso = p->linear->pipelines[(bpairs ? AffineBytePairs : AffineByte) + (tile - 1)];
                row_div = bpairs ? 2 : 1;
            } else {
                bool q3pairs = (job->rows >= 256 && (job->rows % 2u) == 0u);
                pso = p->linear->pipelines[(q3pairs ? Affine3BitPairs : Affine3Bit) + (tile - 1)];
                row_div = q3pairs ? 2 : 1;
            }
            [enc setComputePipelineState:pso];
            if (done) {
                [enc setBufferOffset:x_off + done * s.cols * sizeof(float) atIndex:0];
                [enc setBufferOffset:y_off + done * job->rows * sizeof(float) atIndex:2];
            }
            size_t threads = (job->rows > 512 && pso.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
            [enc dispatchThreads:MTLSizeMake((job->rows / row_div) * SimdWidth, groups, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            done += groups * tile;
        }
        return true;
    }
    Q35ProjShape ps = {job->layout.cols, (uint32_t)job->rows, (uint32_t)count, job->layout.format};
    if (use_nax && x_h_buf && (job->layout.cols % 128u) == 0u) {
        if (count <= 16u && p->q2_regb_16x32) {
            [enc setComputePipelineState:p->q2_regb_16x32];
            [enc setBuffer:x_h_buf offset:0 atIndex:0];
            [enc setBuffer:wb offset:w_off atIndex:1];
            [enc setBuffer:wb offset:s_off atIndex:2];
            [enc setBuffer:wb offset:b_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&ps length:sizeof(ps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((job->rows + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        if (count > 64u && p->q2_nax_128) {
            [enc setComputePipelineState:p->q2_nax_128];
            [enc setBuffer:x_h_buf offset:0 atIndex:0];
            [enc setBuffer:wb offset:w_off atIndex:1];
            [enc setBuffer:wb offset:s_off atIndex:2];
            [enc setBuffer:wb offset:b_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&ps length:sizeof(ps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        if (p->q2_nax) {
            [enc setComputePipelineState:p->q2_nax];
            [enc setBuffer:x_h_buf offset:0 atIndex:0];
            [enc setBuffer:wb offset:w_off atIndex:1];
            [enc setBuffer:wb offset:s_off atIndex:2];
            [enc setBuffer:wb offset:b_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&ps length:sizeof(ps) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
    }
    bool use_h_in = (x_h_ready_q2 && x_h_buf != nil);
    size_t x_elem_sz = use_h_in ? sizeof(uint16_t) : sizeof(float);
    [enc setBuffer:(use_h_in ? x_h_buf : x_buf) offset:(use_h_in ? 0u : x_off) atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:wb offset:s_off atIndex:2];
    [enc setBuffer:wb offset:b_off atIndex:3];
    [enc setBuffer:y_buf offset:y_off atIndex:4];
    [enc setBytes:&ps length:sizeof(ps) atIndex:5];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)4);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:(use_h_in ? 0u : x_off) + done * job->layout.cols * x_elem_sz atIndex:0];
            [enc setBufferOffset:y_off + done * job->rows * sizeof(float) atIndex:4];
        }
        id<MTLComputePipelineState> pso = use_h_in ? p->q2_quads_h[tile - 1] : p->q2_quads[tile - 1];
        [enc setComputePipelineState:pso];
        size_t threads = pso.maxTotalThreadsPerThreadgroup >= 256 ? 256
                       : pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [enc dispatchThreads:MTLSizeMake((size_t)(job->rows / 4) * SimdWidth, groups, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        done += groups * tile;
    }
    return true;
}

static bool q35_encode_q2_swiglu(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                 const Projection *gate, const Projection *up,
                                 id<MTLBuffer> x_buf, bool x_is_half, id<MTLBuffer> y_buf, size_t count) {
    id<MTLBuffer> wbg = nil, wbu = nil;
    size_t wg_off = 0, sg_off = 0, bg_off = 0;
    size_t wu_off = 0, su_off = 0, bu_off = 0;
    if (!m5_bind_proj_direct(gate, &wbg, &wg_off, &sg_off, &bg_off) ||
        !m5_bind_proj_direct(up, &wbu, &wu_off, &su_off, &bu_off)) return false;
    Q35ProjShape ps = {gate->layout.cols, (uint32_t)gate->rows, (uint32_t)count, gate->layout.format};
    size_t x_elem_sz = x_is_half ? sizeof(uint16_t) : sizeof(float);
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:wbg offset:wg_off atIndex:1];
    [enc setBuffer:wbg offset:sg_off atIndex:2];
    [enc setBuffer:wbg offset:bg_off atIndex:3];
    [enc setBuffer:wbu offset:wu_off atIndex:4];
    [enc setBuffer:wbu offset:su_off atIndex:5];
    [enc setBuffer:wbu offset:bu_off atIndex:6];
    [enc setBuffer:y_buf offset:0 atIndex:7];
    [enc setBytes:&ps length:sizeof(ps) atIndex:8];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)4);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:done * gate->layout.cols * x_elem_sz atIndex:0];
            [enc setBufferOffset:done * gate->rows * sizeof(float) atIndex:7];
        }
        id<MTLComputePipelineState> pso = x_is_half ? p->q2_swiglu_h[tile - 1] : p->q2_swiglu[tile - 1];
        [enc setComputePipelineState:pso];
        size_t threads = pso.maxTotalThreadsPerThreadgroup >= 256 ? 256
                       : pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [enc dispatchThreads:MTLSizeMake((size_t)(gate->rows / 2) * SimdWidth, groups, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        done += groups * tile;
    }
    return true;
}

static bool q35_encode_dense(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                             const Projection *job, id<MTLBuffer> x_buf, id<MTLBuffer> y_buf,
                             size_t count) {
    if (job->layout.quant_fmt != 0u || job->layout.bits != 0u || (job->layout.cols % 512u) != 0u) {
        return q35_encode_q2(p, enc, job, x_buf, 0, nil, nil, false, false, y_buf, 0, count);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    Q35ProjShape ps = {job->layout.cols, (uint32_t)job->rows, (uint32_t)count, job->layout.format};
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:y_buf offset:0 atIndex:2];
    [enc setBytes:&ps length:sizeof(ps) atIndex:3];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)8);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:done * job->layout.cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:done * job->rows * sizeof(float) atIndex:2];
        }
        [enc setComputePipelineState:p->dense_k4[tile - 1]];
        [enc dispatchThreadgroups:MTLSizeMake(job->rows, groups, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        done += groups * tile;
    }
    return true;
}

static void q35_cast_half_sum(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> src, id<MTLBuffer> dst_h, id<MTLBuffer> dst_sum,
                              uint32_t count, uint32_t cols) {
    if (dst_sum && p->f32_to_half_sum && (cols % 64u) == 0u) {
        PrefillCastParams cp = {count, cols, 0u, 0u, 0.0f};
        [enc setComputePipelineState:p->f32_to_half_sum];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst_h offset:0 atIndex:1];
        [enc setBuffer:dst_sum offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cols / 64u, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    uint32_t n4 = (uint32_t)(((size_t)count * cols) >> 2);
    [enc setComputePipelineState:p->f32_to_half];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst_h offset:0 atIndex:1];
    [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
}

static void q35_untrack_new_memories_batch(id<MTLBuffer> __strong (*memories)[128],
                                           void ***batch_states,
                                           size_t n_seqs,
                                           size_t layer_count) {
    for (size_t r = 0; r < n_seqs; ++r) {
        for (size_t l = 0; l < layer_count; ++l) {
            void **slot = batch_states[r * layer_count + l];
            id<MTLBuffer> old = slot ? (__bridge id<MTLBuffer>)*slot : nil;
            if (memories[r][l] && memories[r][l] != old) {
                mtl4_untrack_buffer(memories[r][l]);
            }
        }
    }
}

static bool q35_ensure_wy_scratch(EmlxLinear *linear, EmlxQ35Arena *a,
                                  uint32_t heads, uint32_t count) {
    id<MTLDevice> dev = linear->queue.device;
    uint32_t num_chunks = (count + 63u) / 64u;
    size_t padded_rows = (size_t)heads * (size_t)num_chunks * 64u;
    size_t total_chunks = (size_t)heads * (size_t)num_chunks;
    MTLResourceOptions priv = MTLResourceStorageModePrivate;
    a->wy_u = prefill_alloc(dev, a->wy_u, padded_rows * 128u * sizeof(uint16_t), priv);
    a->wy_w = prefill_alloc(dev, a->wy_w, padded_rows * 128u * sizeof(uint16_t), priv);
    a->wy_q = prefill_alloc(dev, a->wy_q, padded_rows * 128u * sizeof(uint16_t), priv);
    a->wy_k = prefill_alloc(dev, a->wy_k, padded_rows * 128u * sizeof(uint16_t), priv);
    a->wy_m = prefill_alloc(dev, a->wy_m, total_chunks * 4096u * sizeof(uint16_t), priv);
    a->wy_scales = prefill_alloc(dev, a->wy_scales, total_chunks * 4u * sizeof(float), priv);
    return a->wy_u && a->wy_w && a->wy_q && a->wy_k && a->wy_m && a->wy_scales;
}

static bool emlx_qwen35_forward_impl(void *handle,
                                     const Q35RunConfig *cfg,
                                     const Q35LayerDesc *layers,
                                     size_t layer_count,
                                     void ***batch_states,
                                     uint32_t **batch_qk_slots,
                                     const uint32_t *batch_pos,
                                     const int32_t *batch_rope_delta,
                                     size_t n_seqs,
                                     const float *x_in,
                                     size_t count,
                                     float *last_hidden_out,
                                     uint32_t *greedy_token_out,
                                     char *error,
                                     size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxQ35State *st = q35_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        if (!count || count > 512 || !layer_count || layer_count > 128 || !n_seqs || n_seqs > 8 ||
            (n_seqs > 1 && count != n_seqs)) {
            report(error, capacity, @"Invalid Qwen3.5 dispatch bounds");
            return false;
        }
        if (!q35_ensure_arena(linear, st, cfg, count, error, capacity)) return false;

        const Q35Pipelines *p = &st->p;
        EmlxQ35Arena *a = st->arena;
        size_t hidden = cfg->hidden;
        size_t inter = cfg->inter;
        size_t gdn_ch = (size_t)2 * cfg->linear_nk * cfg->linear_dk + (size_t)cfg->linear_nv * cfg->linear_dv;
        size_t gdn_v = (size_t)cfg->linear_nv * cfg->linear_dv;
        size_t gqa_q = (size_t)2 * cfg->nq * cfg->head_dim;
        size_t gqa_kv = (size_t)cfg->nk * cfg->head_dim;
        size_t gqa_o = (size_t)cfg->nq * cfg->head_dim;
        bool use_prism = (cfg->signs_buf != NULL);
        id<MTLBuffer> signsBuf = use_prism ? (__bridge id<MTLBuffer>)cfg->signs_buf : nil;
        bool use_nax = (n_seqs == 1 && p->q2_nax != nil && count >= 16);
        bool use_regb = (p->q2_regb_16x32 != nil && count >= 4 && count <= 16);
        bool use_proj_nax = use_nax || use_regb;
        size_t x_bytes = count * hidden * sizeof(float);

        bool want_wy = (use_nax && count >= 16 && cfg->linear_dk == 128u && cfg->linear_dv == 128u &&
                        p->prefill_delta_wy_prep != nil && p->prefill_delta_wy_recur != nil);
        if (want_wy) {
            const char *wy_env = getenv("EMLX_DELTA_WY");
            if (wy_env && wy_env[0] == '0') want_wy = false;
            if (want_wy && !q35_ensure_wy_scratch(linear, a, cfg->linear_nv, (uint32_t)count)) {
                want_wy = false;
            }
        }

        memcpy(a->x_stage.contents, x_in, x_bytes);
        *(uint32_t *)a->invalid_buf.contents = 0u;
        bool has_mrope = (n_seqs == 1 && cfg->mrope_pos != NULL);
        MropeParams mp = {cfg->mrope_axis_lo, cfg->mrope_axis_hi};
        if (has_mrope) {
            size_t mbytes = count * 3u * sizeof(uint32_t);
            if (!a->mrope_buf || a->mrope_buf.length < mbytes) {
                if (a->mrope_buf) mtl4_untrack_buffer(a->mrope_buf);
                a->mrope_buf = [linear->queue.device newBufferWithLength:MAX(mbytes, (size_t)256u)
                                                                options:MTLResourceStorageModeShared];
                if (!a->mrope_buf) {
                    report(error, capacity, @"Out of GPU memory allocating Qwen3.5 MRoPE buffer");
                    return false;
                }
            }
            memcpy(a->mrope_buf.contents, cfg->mrope_pos, mbytes);
        }

        id<MTLBuffer> memories[8][128] = {{nil}};
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (m4) use_mtl4 = true;
        }
#endif
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) {
            report(error, capacity, @"Could not create Qwen3.5 command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = nil;
        size_t span_per_seq = (n_seqs == 1) ? count : 1u;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 Qwen3.5 encoder");
                    return false;
                }
                (void)mtl4_ensure_resident(m4, a->x_stage);
                (void)mtl4_ensure_resident(m4, a->x_buf);
                [enc4 copyFromBuffer:a->x_stage sourceOffset:0 toBuffer:a->x_buf destinationOffset:0 size:x_bytes];
                bool did_blit = true;
                for (size_t r = 0; r < n_seqs; ++r) {
                    uint32_t rpos = batch_pos[r];
                    int32_t rdelta = batch_rope_delta[r];
                    for (size_t l = 0; l < layer_count; ++l) {
                        id<MTLBuffer> old = (__bridge id<MTLBuffer>)*batch_states[r * layer_count + l];
                        AttentionShape as = layers[l].is_linear
                            ? (AttentionShape){cfg->linear_nk, cfg->linear_nv, cfg->linear_dk, cfg->linear_dv,
                                               cfg->conv_kernel, cfg->linear_sigmoid_gate, 0u, 0u,
                                               cfg->eps, 1.0f, 0.0f, 0}
                            : (AttentionShape){cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                               0u, cfg->kv_gate, cfg->rotary,
                                               (uint32_t)(rpos + span_per_seq - 1u),
                                               cfg->eps, cfg->rope_theta, cfg->norm_offset, rdelta};
                        memories[r][l] = attention_memory_mtl4(linear, m4, enc4, &did_blit, old, as);
                        if (!memories[r][l]) {
                            [m4->cb[0] endCommandBuffer];
                            q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                            report(error, capacity, @"Could not allocate Qwen3.5 private attention state");
                            return false;
                        }
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) {
                report(error, capacity, @"Could not create Qwen3.5 blit encoder");
                return false;
            }
            [blit copyFromBuffer:a->x_stage sourceOffset:0 toBuffer:a->x_buf destinationOffset:0 size:x_bytes];
            for (size_t r = 0; r < n_seqs; ++r) {
                uint32_t rpos = batch_pos[r];
                int32_t rdelta = batch_rope_delta[r];
                for (size_t l = 0; l < layer_count; ++l) {
                    id<MTLBuffer> old = (__bridge id<MTLBuffer>)*batch_states[r * layer_count + l];
                    AttentionShape as = layers[l].is_linear
                        ? (AttentionShape){cfg->linear_nk, cfg->linear_nv, cfg->linear_dk, cfg->linear_dv,
                                           cfg->conv_kernel, cfg->linear_sigmoid_gate, 0u, 0u,
                                           cfg->eps, 1.0f, 0.0f, 0}
                        : (AttentionShape){cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                           0u, cfg->kv_gate, cfg->rotary,
                                           (uint32_t)(rpos + span_per_seq - 1u),
                                           cfg->eps, cfg->rope_theta, cfg->norm_offset, rdelta};
                    memories[r][l] = attention_memory_batched(linear, command, &blit, old, as);
                    if (!memories[r][l]) {
                        if (blit) [blit endEncoding];
                        report(error, capacity, @"Could not allocate Qwen3.5 private attention state");
                        return false;
                    }
                }
            }
            [blit endEncoding];
            encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!encoder) {
                report(error, capacity, @"Could not create Qwen3.5 compute encoder");
                return false;
            }
        }

        uint32_t next_qk_slots[8][128] = {{0}};
        for (size_t l = 0; l < layer_count; ++l) {
            const Q35LayerDesc *L = &layers[l];
            id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)L->aux_buf;

            // 1. Fused (if l > 0: x += prev_mlp_out) + RMSNorm(x, input_layernorm) (+ Hadamard -> x_h for count <= 8!)
            bool in_all_q2 = L->is_linear
                ? (q35_proj_is_q2_g128(&L->p0) && q35_proj_is_q2_g128(&L->p1))
                : (q35_proj_is_q2_g128(&L->p0) && q35_proj_is_q2_g128(&L->p1) && q35_proj_is_q2_g128(&L->p2));
            bool in_fused_h = (use_prism && count <= 8u);
            bool in_fused_half = (in_fused_h && in_all_q2);
            q35_encode_add_norm(p, encoder, a->x_buf, 0, a->attn_out, 0, auxBuf, L->input_norm_off,
                                signsBuf, cfg->sign_off_hidden, a->h_buf,
                                in_fused_half ? a->x_h : a->h_rot, a->invalid_buf,
                                (uint32_t)hidden, (uint32_t)count, cfg->hadamard_block,
                                l > 0, in_fused_h, in_fused_half, (in_fused_h && !L->is_linear),
                                cfg->eps, cfg->norm_offset);
            id<MTLBuffer> proj_in = a->h_buf;
            bool in_xh_ready = in_fused_half;
            bool in_all_half = L->is_linear
                ? (q35_proj_uses_half_nax(p, &L->p0, use_proj_nax) && q35_proj_uses_half_nax(p, &L->p1, use_proj_nax))
                : (q35_proj_uses_half_nax(p, &L->p0, use_proj_nax) && q35_proj_uses_half_nax(p, &L->p1, use_proj_nax) &&
                   q35_proj_uses_half_nax(p, &L->p2, use_proj_nax));
            if (in_fused_h) {
                if (!in_fused_half) proj_in = a->h_rot;
                if (l > 0) {
                    q35_barrier3(encoder, a->x_buf, a->h_buf, in_fused_half ? a->x_h : a->h_rot);
                } else {
                    q35_barrier2(encoder, a->h_buf, in_fused_half ? a->x_h : a->h_rot);
                }
                if (use_proj_nax && !in_fused_half) {
                    q35_cast_half_sum(p, encoder, proj_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)hidden);
                    q35_barrier2(encoder, a->x_h, a->x_sum);
                }
            } else {
                if (l > 0) {
                    q35_barrier2(encoder, a->x_buf, a->h_buf);
                } else {
                    q35_barrier(encoder, a->h_buf);
                }
                if (use_prism && ((use_proj_nax && in_all_half) || (!use_proj_nax && in_all_q2))) {
                    q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->x_h,
                                        (uint32_t)hidden, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_hidden, true);
                    in_xh_ready = true;
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->h_rot,
                                            (uint32_t)hidden, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_hidden, false);
                        proj_in = a->h_rot;
                        q35_barrier(encoder, a->h_rot);
                    }
                    if (use_proj_nax) {
                        q35_cast_half_sum(p, encoder, proj_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)hidden);
                        in_xh_ready = true;
                        q35_barrier2(encoder, a->x_h, a->x_sum);
                    }
                }
            }

            if (L->is_linear) {
                // 2a. GatedDeltaNet projections concurrently!
                if (!q35_encode_q2(p, encoder, &L->p0, proj_in, 0, a->x_h, a->x_sum, use_proj_nax, in_xh_ready, a->qkv, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->p1, proj_in, 0, a->x_h, a->x_sum, use_proj_nax, in_xh_ready, a->z_or_out, 0, count) ||
                    !q35_encode_dense(p, encoder, &L->p2, a->h_buf, a->b_buf, count) ||
                    !q35_encode_dense(p, encoder, &L->p3, a->h_buf, a->a_buf, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 linear_attn projections must be packed");
                    return false;
                }
                q35_barrier_all(encoder, a);

                // 2b. GatedDeltaNet recurrence (fused DeltaAllHead1 per seq, or WY NAX prefill!)
                AttentionShape as = {cfg->linear_nk, cfg->linear_nv, cfg->linear_dk, cfg->linear_dv,
                                     cfg->conv_kernel, cfg->linear_sigmoid_gate, 0u, 0u,
                                     cfg->eps, 1.0f, 0.0f, 0};
                if (span_per_seq == 1 && cfg->conv_kernel == 4 && cfg->linear_dk == 128 && cfg->linear_dv == 128 &&
                    linear->pipelines[DeltaAllHead1].maxTotalThreadsPerThreadgroup >= 512) {
                    [encoder setComputePipelineState:linear->pipelines[DeltaAllHead1]];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                    [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:11];
                    [encoder setBuffer:a->stop_zero offset:0 atIndex:13];
                    for (size_t r = 0; r < n_seqs; ++r) {
                        uint32_t *qkp = batch_qk_slots[r * layer_count + l];
                        uint32_t cur_qk = qkp ? *qkp : 0u;
                        uint32_t qk_next = cur_qk ^ 1u;
                        Q35AttnWindow win = {1u, 0u, 0u, 0u, cur_qk, qk_next};
                        [encoder setBuffer:memories[r][l] offset:0 atIndex:1];
                        [encoder setBuffer:a->qkv offset:r * gdn_ch * sizeof(float) atIndex:3];
                        [encoder setBuffer:a->z_or_out offset:r * gdn_v * sizeof(float) atIndex:4];
                        [encoder setBuffer:a->b_buf offset:r * cfg->linear_nv * sizeof(float) atIndex:5];
                        [encoder setBuffer:a->a_buf offset:r * cfg->linear_nv * sizeof(float) atIndex:6];
                        [encoder setBuffer:a->z_rot offset:r * gdn_v * sizeof(float) atIndex:7];
                        [encoder setBytes:&win length:sizeof(win) atIndex:10];
                        [encoder setBuffer:memories[r][l] offset:0 atIndex:12];
                        [encoder dispatchThreadgroups:MTLSizeMake(cfg->linear_nv, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        next_qk_slots[r][l] = qk_next;
                    }
                    q35_barrier2(encoder, memories[0][l], a->z_rot);
                } else {
                    for (size_t r = 0; r < n_seqs; ++r) {
                        uint32_t *qkp = batch_qk_slots[r * layer_count + l];
                        uint32_t cur_qk = qkp ? *qkp : 0u;
                        uint32_t channels = (uint32_t)gdn_ch;
                        uint32_t win3[4] = {(uint32_t)span_per_seq, cur_qk, cur_qk, 0u};
                        [encoder setComputePipelineState:p->prefill_delta_conv];
                        [encoder setBytes:&as length:sizeof(as) atIndex:0];
                        [encoder setBuffer:memories[r][l] offset:0 atIndex:1];
                        [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                        [encoder setBuffer:a->qkv offset:r * gdn_ch * sizeof(float) atIndex:3];
                        [encoder setBytes:win3 length:sizeof(win3) atIndex:4];
                        [encoder setBuffer:a->invalid_buf offset:0 atIndex:5];
                        [encoder dispatchThreads:MTLSizeMake(channels, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)channels), 1, 1)];
                        next_qk_slots[r][l] = cur_qk;
                    }
                    q35_barrier2(encoder, memories[0][l], a->qkv);

                    [encoder setComputePipelineState:p->prefill_delta_prepare];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:1];
                    [encoder setBuffer:a->qkv offset:0 atIndex:2];
                    [encoder setBuffer:a->b_buf offset:0 atIndex:3];
                    [encoder setBuffer:a->a_buf offset:0 atIndex:4];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake((size_t)2 * cfg->linear_nk + cfg->linear_nv, count, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier_all(encoder, a);

                    if (want_wy && n_seqs == 1) {
                        uint32_t m_u32 = (uint32_t)count;
                        uint32_t num_chunks = (m_u32 + 63u) / 64u;
                        [encoder setComputePipelineState:p->prefill_delta_wy_prep];
                        [encoder setBytes:&as length:sizeof(as) atIndex:0];
                        [encoder setBuffer:a->qkv offset:0 atIndex:1];
                        [encoder setBuffer:a->b_buf offset:0 atIndex:2];
                        [encoder setBuffer:a->a_buf offset:0 atIndex:3];
                        [encoder setBytes:&m_u32 length:sizeof(m_u32) atIndex:4];
                        [encoder setBuffer:a->wy_u offset:0 atIndex:5];
                        [encoder setBuffer:a->wy_w offset:0 atIndex:6];
                        [encoder setBuffer:a->wy_q offset:0 atIndex:7];
                        [encoder setBuffer:a->wy_k offset:0 atIndex:8];
                        [encoder setBuffer:a->wy_m offset:0 atIndex:9];
                        [encoder setBuffer:a->wy_scales offset:0 atIndex:10];
                        [encoder dispatchThreadgroups:MTLSizeMake(num_chunks, cfg->linear_nv, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        q35_barrier_all(encoder, a);

                        [encoder setComputePipelineState:p->prefill_delta_wy_recur];
                        [encoder setBytes:&as length:sizeof(as) atIndex:0];
                        [encoder setBuffer:memories[0][l] offset:0 atIndex:1];
                        [encoder setBuffer:a->qkv offset:0 atIndex:2];
                        [encoder setBytes:&m_u32 length:sizeof(m_u32) atIndex:3];
                        [encoder setBuffer:a->wy_u offset:0 atIndex:4];
                        [encoder setBuffer:a->wy_w offset:0 atIndex:5];
                        [encoder setBuffer:a->wy_q offset:0 atIndex:6];
                        [encoder setBuffer:a->wy_k offset:0 atIndex:7];
                        [encoder setBuffer:a->wy_m offset:0 atIndex:8];
                        [encoder setBuffer:a->wy_scales offset:0 atIndex:9];
                        [encoder dispatchThreadgroups:MTLSizeMake(4, cfg->linear_nv, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        q35_barrier2(encoder, memories[0][l], a->qkv);
                    } else {
                        uint32_t span_u32 = (uint32_t)span_per_seq;
                        size_t upd_groups = (cfg->linear_dk == 128u && (cfg->linear_dv & 3u) == 0u)
                            ? ((size_t)cfg->linear_nv * (cfg->linear_dv / 4u))
                            : ((size_t)cfg->linear_nv * cfg->linear_dv);
                        [encoder setComputePipelineState:p->prefill_delta_update];
                        [encoder setBytes:&as length:sizeof(as) atIndex:0];
                        [encoder setBytes:&span_u32 length:sizeof(span_u32) atIndex:5];
                        for (size_t r = 0; r < n_seqs; ++r) {
                            [encoder setBuffer:memories[r][l] offset:0 atIndex:1];
                            [encoder setBuffer:a->qkv offset:r * gdn_ch * sizeof(float) atIndex:2];
                            [encoder setBuffer:a->b_buf offset:r * cfg->linear_nv * sizeof(float) atIndex:3];
                            [encoder setBuffer:a->a_buf offset:r * cfg->linear_nv * sizeof(float) atIndex:4];
                            [encoder dispatchThreadgroups:MTLSizeMake(upd_groups, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                        }
                        q35_barrier2(encoder, memories[0][l], a->qkv);
                    }

                    [encoder setComputePipelineState:p->prefill_delta_gate];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:1];
                    [encoder setBuffer:a->qkv offset:0 atIndex:2];
                    [encoder setBuffer:a->z_or_out offset:0 atIndex:3];
                    [encoder setBuffer:a->z_rot offset:0 atIndex:4];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->linear_nv, count, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier(encoder, a->z_rot);
                }

                // 2c. Optional Prism Hadamard (fused -> half for both NAX & 2-bit GEMV!) -> out_proj
                id<MTLBuffer> out_in = a->z_rot;
                bool out_xh_ready = false;
                bool out_half = q35_proj_uses_half_nax(p, &L->p4, use_proj_nax) || q35_proj_is_q2_g128(&L->p4);
                if (use_prism && out_half) {
                    q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->x_h,
                                        (uint32_t)gdn_v, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_attn, true);
                    out_xh_ready = true;
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->z_or_out,
                                            (uint32_t)gdn_v, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_attn, false);
                        out_in = a->z_or_out;
                        q35_barrier(encoder, a->z_or_out);
                    }
                    if (use_proj_nax) {
                        q35_cast_half_sum(p, encoder, out_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)gdn_v);
                        out_xh_ready = true;
                        q35_barrier2(encoder, a->x_h, a->x_sum);
                    }
                }
                if (!q35_encode_q2(p, encoder, &L->p4, out_in, 0, a->x_h, a->x_sum, use_proj_nax, out_xh_ready, a->attn_out, 0, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 linear_attn.out_proj must be packed");
                    return false;
                }
            } else {
                // 2a. Full GQA q_proj, k_proj, v_proj concurrently!
                if (!q35_encode_q2(p, encoder, &L->p0, proj_in, 0, a->x_h, a->x_sum, use_proj_nax, in_xh_ready, a->qkv, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->p1, proj_in, 0, a->x_h, a->x_sum, use_proj_nax, in_xh_ready, a->k_buf, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->p2, proj_in, 0, a->x_h, a->x_sum, use_proj_nax, in_xh_ready, a->v_buf, 0, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 self_attn q/k/v_proj must be packed");
                    return false;
                }
                q35_barrier_all(encoder, a);

                // 2b. GQA prepare + NAX FlashAttention (prefill) or Split-K / FlashAttention (decode)
                if (n_seqs == 1 && use_nax && cfg->kv_gate == 2u && p->prefill_gqa_flash_nax &&
                    cfg->head_dim % 64u == 0u && cfg->head_dim <= 256u) {
                    uint32_t q_grp = 1u;
                    size_t padded_rows = ((count + 63u) / 64u) * 64u;
                    PrefillGqaParams gp = {
                        cfg->nk, cfg->nq, cfg->head_dim, (uint32_t)count, batch_pos[0],
                        2u, cfg->rotary, q_grp, cfg->eps, cfg->rope_theta, cfg->norm_offset, batch_rope_delta[0]
                    };
                    [encoder setComputePipelineState:has_mrope ? p->prefill_gqa_prepare_mrope : p->prefill_gqa_prepare];
                    [encoder setBytes:&gp length:sizeof(gp) atIndex:0];
                    [encoder setBuffer:memories[0][l] offset:0 atIndex:1];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBuffer:a->k_buf offset:0 atIndex:4];
                    [encoder setBuffer:a->v_buf offset:0 atIndex:5];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:6];
                    [encoder setBuffer:memories[0][l] offset:0 atIndex:7];
                    [encoder setBuffer:a->gqa_q_h offset:0 atIndex:8];
                    if (has_mrope) {
                        [encoder setBuffer:a->mrope_buf offset:0 atIndex:9];
                        [encoder setBytes:&mp length:sizeof(mp) atIndex:10];
                    }
                    [encoder dispatchThreadgroups:MTLSizeMake((size_t)cfg->nq + cfg->nk, padded_rows, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier2(encoder, memories[0][l], a->gqa_q_h);

                    [encoder setComputePipelineState:p->prefill_gqa_flash_nax];
                    [encoder setBytes:&gp length:sizeof(gp) atIndex:0];
                    [encoder setBuffer:memories[0][l] offset:0 atIndex:1];
                    [encoder setBuffer:a->gqa_q_h offset:0 atIndex:2];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBuffer:a->z_rot offset:0 atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->nq, (count + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    q35_barrier(encoder, a->z_rot);
                } else {
                    [encoder setComputePipelineState:linear->pipelines[has_mrope ? GqaPrepareMrope : GqaPrepare]];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                    [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:11];
                    for (size_t r = 0; r < n_seqs; ++r) {
                        size_t seq_t0 = r * span_per_seq;
                        for (size_t t0 = 0; t0 < span_per_seq; t0 += 16u) {
                            size_t span = MIN((size_t)16u, span_per_seq - t0);
                            AttentionShape as = {cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                                 0u, cfg->kv_gate, cfg->rotary,
                                                 (uint32_t)(batch_pos[r] + t0),
                                                 cfg->eps, cfg->rope_theta, cfg->norm_offset, batch_rope_delta[r]};
                            Q35AttnWindow win = {(uint32_t)span, 0u, 0u, 0u, 0u, 0u};
                            [encoder setBytes:&as length:sizeof(as) atIndex:0];
                            [encoder setBuffer:memories[r][l] offset:0 atIndex:1];
                            [encoder setBuffer:a->qkv offset:(seq_t0 + t0) * gqa_q * sizeof(float) atIndex:3];
                            [encoder setBuffer:a->k_buf offset:(seq_t0 + t0) * gqa_kv * sizeof(float) atIndex:4];
                            [encoder setBuffer:a->v_buf offset:(seq_t0 + t0) * gqa_kv * sizeof(float) atIndex:5];
                            [encoder setBytes:&win length:sizeof(win) atIndex:10];
                            if (has_mrope) {
                                [encoder setBuffer:a->mrope_buf offset:t0 * 3u * sizeof(uint32_t) atIndex:12];
                                [encoder setBytes:&mp length:sizeof(mp) atIndex:13];
                            }
                            [encoder dispatchThreadgroups:MTLSizeMake((size_t)cfg->nq + cfg->nk, span, 1)
                                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                        }
                    }
                    q35_barrier2(encoder, memories[0][l], a->qkv);

                    uint32_t max_seq_len = 0u;
                    for (size_t r = 0; r < n_seqs; ++r) {
                        uint32_t sl = batch_pos[r] + (uint32_t)span_per_seq;
                        if (sl > max_seq_len) max_seq_len = sl;
                    }
                    bool can_split = (count <= 16u && a->gqa_partials != nil &&
                                      (cfg->kv_gate == 2u || cfg->kv_gate == 3u) &&
                                      (cfg->head_dim % 4u) == 0u && cfg->nk > 0u &&
                                      (cfg->nq % cfg->nk) == 0u && (cfg->nq / cfg->nk) <= 8u &&
                                      max_seq_len >= 256u &&
                                      linear->pipelines[GqaFlashSplitH1].maxTotalThreadsPerThreadgroup >= (size_t)(cfg->nq / cfg->nk) * SimdWidth &&
                                      linear->pipelines[GqaFlashReduce].maxTotalThreadsPerThreadgroup >= 256);
                    if (can_split) {
                        uint32_t splits = (max_seq_len >= 8192u && count <= 4u) ? 64u
                                        : (max_seq_len >= 1024u && count <= 8u) ? 32u : 16u;
                        unsigned split_k = (cfg->kv_gate == 2u) ? GqaFlashSplitH1 : GqaFlashSplit;
                        size_t part_tok_bytes = (size_t)cfg->nq * splits * (size_t)(cfg->head_dim + 4u) * sizeof(float);
                        [encoder setComputePipelineState:linear->pipelines[split_k]];
                        [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                        for (size_t r = 0; r < n_seqs; ++r) {
                            size_t seq_t0 = r * span_per_seq;
                            AttentionShape as = {cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                                 0u, cfg->kv_gate, cfg->rotary,
                                                 batch_pos[r],
                                                 cfg->eps, cfg->rope_theta, cfg->norm_offset, batch_rope_delta[r]};
                            Q35AttnWindow win = {(uint32_t)span_per_seq, 0u, 0u, 0u, 0u, splits};
                            [encoder setBytes:&as length:sizeof(as) atIndex:0];
                            [encoder setBuffer:memories[r][l] offset:0 atIndex:1];
                            [encoder setBuffer:a->qkv offset:seq_t0 * gqa_q * sizeof(float) atIndex:3];
                            [encoder setBuffer:a->gqa_partials offset:seq_t0 * part_tok_bytes atIndex:8];
                            [encoder setBytes:&win length:sizeof(win) atIndex:10];
                            [encoder dispatchThreadgroups:MTLSizeMake(cfg->nk, splits, span_per_seq)
                                    threadsPerThreadgroup:MTLSizeMake((size_t)(cfg->nq / cfg->nk) * SimdWidth, 1, 1)];
                        }
                        q35_barrier(encoder, a->gqa_partials);

                        uint32_t write_h = 0u;
                        [encoder setComputePipelineState:linear->pipelines[GqaFlashReduce]];
                        [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                        [encoder setBuffer:a->stop_zero offset:0 atIndex:11];
                        [encoder setBuffer:a->stop_zero offset:0 atIndex:12];
                        [encoder setBytes:&write_h length:sizeof(write_h) atIndex:13];
                        for (size_t r = 0; r < n_seqs; ++r) {
                            size_t seq_t0 = r * span_per_seq;
                            AttentionShape as = {cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                                 0u, cfg->kv_gate, cfg->rotary,
                                                 batch_pos[r],
                                                 cfg->eps, cfg->rope_theta, cfg->norm_offset, batch_rope_delta[r]};
                            Q35AttnWindow win = {(uint32_t)span_per_seq, 0u, 0u, 0u, 0u, splits};
                            [encoder setBytes:&as length:sizeof(as) atIndex:0];
                            [encoder setBuffer:a->qkv offset:seq_t0 * gqa_q * sizeof(float) atIndex:3];
                            [encoder setBuffer:a->z_rot offset:seq_t0 * gqa_o * sizeof(float) atIndex:7];
                            [encoder setBuffer:a->gqa_partials offset:seq_t0 * part_tok_bytes atIndex:8];
                            [encoder setBytes:&win length:sizeof(win) atIndex:10];
                            [encoder dispatchThreadgroups:MTLSizeMake(cfg->nq, span_per_seq, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        q35_barrier(encoder, a->z_rot);
                    } else {
                        [encoder setComputePipelineState:linear->pipelines[GqaFlash]];
                        [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                        for (size_t r = 0; r < n_seqs; ++r) {
                            size_t seq_t0 = r * span_per_seq;
                            AttentionShape as = {cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                                 0u, cfg->kv_gate, cfg->rotary,
                                                 batch_pos[r],
                                                 cfg->eps, cfg->rope_theta, cfg->norm_offset, batch_rope_delta[r]};
                            [encoder setBytes:&as length:sizeof(as) atIndex:0];
                            [encoder setBuffer:memories[r][l] offset:0 atIndex:1];
                            [encoder setBuffer:a->qkv offset:seq_t0 * gqa_q * sizeof(float) atIndex:3];
                            [encoder setBuffer:a->z_rot offset:seq_t0 * gqa_o * sizeof(float) atIndex:7];
                            [encoder dispatchThreadgroups:MTLSizeMake(cfg->nq, span_per_seq, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        q35_barrier(encoder, a->z_rot);
                    }
                }

                // 2c. Optional Prism Hadamard (fused -> half for both NAX & 2-bit GEMV!) -> o_proj
                id<MTLBuffer> out_in = a->z_rot;
                bool o_xh_ready = false;
                bool o_half = q35_proj_uses_half_nax(p, &L->p3, use_proj_nax) || q35_proj_is_q2_g128(&L->p3);
                if (use_prism && o_half) {
                    q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->x_h,
                                        (uint32_t)gqa_o, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_attn, true);
                    o_xh_ready = true;
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->z_or_out,
                                            (uint32_t)gqa_o, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_attn, false);
                        out_in = a->z_or_out;
                        q35_barrier(encoder, a->z_or_out);
                    }
                    if (use_proj_nax) {
                        q35_cast_half_sum(p, encoder, out_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)gqa_o);
                        o_xh_ready = true;
                        q35_barrier2(encoder, a->x_h, a->x_sum);
                    }
                }
                if (!q35_encode_q2(p, encoder, &L->p3, out_in, 0, a->x_h, a->x_sum, use_proj_nax, o_xh_ready, a->attn_out, 0, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 self_attn.o_proj must be packed");
                    return false;
                }
            }
            q35_barrier(encoder, a->attn_out);

            // 3+4. Fused (x += attn_out) + RMSNorm(x, post_attention_layernorm) (+ Hadamard -> x_h for count <= 8!)
            bool q2_mlp = q35_proj_is_q2_g128(&L->gate_proj) && q35_proj_is_q2_g128(&L->up_proj);
            bool mlp_fused_h = (use_prism && count <= 8u);
            bool mlp_fused_half = (mlp_fused_h && q2_mlp);
            q35_encode_add_norm(p, encoder, a->x_buf, 0, a->attn_out, 0, auxBuf, L->post_norm_off,
                                signsBuf, cfg->sign_off_hidden, a->h_buf,
                                mlp_fused_half ? a->x_h : a->h_rot, a->invalid_buf,
                                (uint32_t)hidden, (uint32_t)count, cfg->hadamard_block,
                                true, mlp_fused_h, mlp_fused_half, mlp_fused_h,
                                cfg->eps, cfg->norm_offset);
            id<MTLBuffer> mlp_in = a->h_buf;
            bool mlp_xh_ready = mlp_fused_half;
            bool mlp_all_half = q35_proj_uses_half_nax(p, &L->gate_proj, use_proj_nax) &&
                                q35_proj_uses_half_nax(p, &L->up_proj, use_proj_nax);
            if (mlp_fused_h) {
                if (!mlp_fused_half) mlp_in = a->h_rot;
                q35_barrier2(encoder, a->x_buf, mlp_fused_half ? a->x_h : a->h_rot);
                if (use_proj_nax && !mlp_fused_half) {
                    q35_cast_half_sum(p, encoder, mlp_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)hidden);
                    mlp_xh_ready = true;
                    q35_barrier2(encoder, a->x_h, a->x_sum);
                }
            } else {
                q35_barrier2(encoder, a->x_buf, a->h_buf);
                if (use_prism && ((use_proj_nax && mlp_all_half) || (!use_proj_nax && q2_mlp))) {
                    q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->x_h,
                                        (uint32_t)hidden, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_hidden, true);
                    mlp_xh_ready = true;
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->h_rot,
                                            (uint32_t)hidden, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_hidden, false);
                        mlp_in = a->h_rot;
                        q35_barrier(encoder, a->h_rot);
                    }
                    if (use_proj_nax) {
                        q35_cast_half_sum(p, encoder, mlp_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)hidden);
                        mlp_xh_ready = true;
                        q35_barrier2(encoder, a->x_h, a->x_sum);
                    }
                }
            }

            // 5. Dense SwiGLU MLP: fused NAX gate+up+SiLU (prefill & cc>=4) or fused SIMT gate+up+SiLU (decode)
            if (use_proj_nax && (p->q2_swiglu_nax || (count <= 16u && p->q2_swiglu_regb_16x32)) && q2_mlp) {
                if (!q35_encode_q2_swiglu_nax(p, encoder, &L->gate_proj, &L->up_proj, a->x_h, a->mlp_g, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 mlp gate/up must be packed");
                    return false;
                }
                q35_barrier(encoder, a->mlp_g);
            } else if (use_proj_nax || !q2_mlp) {
                if (!q35_encode_q2(p, encoder, &L->gate_proj, mlp_in, 0, a->x_h, a->x_sum, use_proj_nax, mlp_xh_ready, a->mlp_g, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->up_proj, mlp_in, 0, a->x_h, a->x_sum, use_proj_nax, mlp_xh_ready, a->mlp_u, 0, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 mlp gate/up must be packed");
                    return false;
                }
                q35_barrier2(encoder, a->mlp_g, a->mlp_u);
                uint32_t n4 = (uint32_t)((count * inter) >> 2);
                [encoder setComputePipelineState:p->swiglu_vec];
                [encoder setBuffer:a->mlp_g offset:0 atIndex:0];
                [encoder setBuffer:a->mlp_u offset:0 atIndex:1];
                [encoder setBytes:&n4 length:sizeof(n4) atIndex:2];
                [encoder dispatchThreads:MTLSizeMake(n4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
                q35_barrier(encoder, a->mlp_g);
            } else {
                if (!q35_encode_q2_swiglu(p, encoder, &L->gate_proj, &L->up_proj,
                                          mlp_xh_ready ? a->x_h : mlp_in, mlp_xh_ready, a->mlp_g, count)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 mlp gate/up must be packed");
                    return false;
                }
                q35_barrier(encoder, a->mlp_g);
            }

            id<MTLBuffer> down_in = a->mlp_g;
            bool down_xh_ready = false;
            bool down_half = q35_proj_uses_half_nax(p, &L->down_proj, use_proj_nax) || q35_proj_is_q2_g128(&L->down_proj);
            if (use_prism && down_half) {
                q35_encode_hadamard(p, encoder, a->mlp_g, signsBuf, a->x_h,
                                    (uint32_t)inter, (uint32_t)count,
                                    cfg->hadamard_block, cfg->sign_off_inter, true);
                down_xh_ready = true;
                q35_barrier(encoder, a->x_h);
            } else {
                if (use_prism) {
                    q35_encode_hadamard(p, encoder, a->mlp_g, signsBuf, a->mlp_u,
                                        (uint32_t)inter, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_inter, false);
                    down_in = a->mlp_u;
                    q35_barrier(encoder, a->mlp_u);
                }
                if (use_proj_nax) {
                    q35_cast_half_sum(p, encoder, down_in, a->x_h, a->x_sum, (uint32_t)count, (uint32_t)inter);
                    down_xh_ready = true;
                    q35_barrier2(encoder, a->x_h, a->x_sum);
                }
            }
            if (!q35_encode_q2(p, encoder, &L->down_proj, down_in, 0, a->x_h, a->x_sum, use_proj_nax, down_xh_ready, a->attn_out, 0, count)) {
                [encoder endEncoding];
                if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                    if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                }
                q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                report(error, capacity, @"Qwen3.5 mlp.down_proj must be packed");
                return false;
            }
            q35_barrier(encoder, a->attn_out);
            // Residual add (x += mlp_out) is fused into the next layer's input_layernorm (or final norm)!
        }

        // Fused (x += last_mlp_out) + Final RMSNorm (+ Hadamard -> x_h for greedy lm_head!)
        size_t vocab_tiles = (cfg->vocab + 511u) / 512u;
        size_t emit_rows = (n_seqs == 1) ? 1u : n_seqs;
        if (last_hidden_out || cfg->do_greedy) {
            id<MTLBuffer> fnBuf = (__bridge id<MTLBuffer>)cfg->final_norm_buf;
            size_t last_off = (n_seqs == 1) ? ((count - 1u) * hidden * sizeof(float)) : 0u;
            id<MTLBuffer> norm_dst = last_hidden_out ? a->x_stage : a->h_buf;
            bool head_q2 = q35_proj_is_q2_g128(&cfg->lm_head);
            bool final_fused_h = (cfg->do_greedy && use_prism && emit_rows <= 8u);
            bool final_fused_half = (final_fused_h && head_q2);
            q35_encode_add_norm(p, encoder, a->x_buf, last_off, a->attn_out, last_off,
                                fnBuf, cfg->final_norm_off, signsBuf, cfg->sign_off_hidden,
                                norm_dst, final_fused_half ? a->x_h : a->h_rot, a->invalid_buf,
                                (uint32_t)hidden, (uint32_t)emit_rows, cfg->hadamard_block,
                                true, final_fused_h, final_fused_half, (final_fused_h && !last_hidden_out),
                                cfg->eps, cfg->norm_offset);
            if (cfg->do_greedy) {
                bool head_regb = (emit_rows >= 4u && emit_rows <= 16u &&
                                  p->q2_regb_16x32 != nil &&
                                  q35_proj_uses_half_nax(p, &cfg->lm_head, true) && head_q2);
                id<MTLBuffer> head_in = final_fused_h ? a->h_rot : norm_dst;
                bool head_xh_ready = final_fused_half;
                q35_barrier(encoder, final_fused_half ? a->x_h : head_in);
                if (head_regb && !head_xh_ready) {
                    q35_cast_half_sum(p, encoder, head_in, a->x_h, nil, (uint32_t)emit_rows, (uint32_t)hidden);
                    head_xh_ready = true;
                    q35_barrier(encoder, a->x_h);
                }
                if (!q35_encode_q2(p, encoder, &cfg->lm_head, head_in, 0,
                                   head_xh_ready ? a->x_h : nil, nil, head_regb, head_xh_ready,
                                   a->logits, 0, emit_rows)) {
                    [encoder endEncoding];
                    if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                        if (@available(macOS 26.0, *)) [m4->cb[0] endCommandBuffer];
#endif
                    }
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Qwen3.5 lm_head must be packed");
                    return false;
                }
                q35_barrier(encoder, a->logits);
                uint32_t vocab_u32 = cfg->vocab;
                [encoder setComputePipelineState:p->greedy_tiles];
                [encoder setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
                [encoder setBuffer:a->stop_zero offset:0 atIndex:3];
                for (size_t r = 0; r < emit_rows; ++r) {
                    [encoder setBuffer:a->logits offset:r * (size_t)cfg->vocab * sizeof(float) atIndex:0];
                    [encoder setBuffer:a->winners offset:r * vocab_tiles * 2u * sizeof(uint32_t) atIndex:1];
                    [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                }
            }
        }

        [encoder endEncoding];
        bool wait_ok = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    [m4->cb[0] endCommandBuffer];
                    q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
                    report(error, capacity, @"Metal 4 uniform buffer overflow in Qwen3.5");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                wait_ok = mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        } else
#endif
        {
            wait_ok = complete(linear, command, error, capacity);
        }
        if (!wait_ok) {
            q35_untrack_new_memories_batch(memories, batch_states, n_seqs, layer_count);
            return false;
        }

        for (size_t r = 0; r < n_seqs; ++r) {
            for (size_t l = 0; l < layer_count; ++l) {
                void **slot = batch_states[r * layer_count + l];
                id<MTLBuffer> old = (__bridge id<MTLBuffer>)*slot;
                if (memories[r][l] != old) {
                    if (old) {
                        mtl4_untrack_buffer(old);
                        CFRelease(*slot);
                    }
                    *slot = (__bridge_retained void *)memories[r][l];
                }
                if (layers[l].is_linear && batch_qk_slots[r * layer_count + l]) {
                    *batch_qk_slots[r * layer_count + l] = next_qk_slots[r][l];
                }
            }
        }

        uint32_t inv_bits = *(const uint32_t *)a->invalid_buf.contents;
        if (inv_bits != 0u) {
            report(error, capacity, @"non-finite value in Qwen3.5 GPU pass");
            return false;
        }
        if (last_hidden_out) {
            memcpy(last_hidden_out, a->x_stage.contents, emit_rows * hidden * sizeof(float));
        }
        if (cfg->do_greedy && greedy_token_out) {
            typedef struct { uint32_t score, id; } Winner;
            const Winner *winners_base = (const Winner *)a->winners.contents;
            for (size_t r = 0; r < emit_rows; ++r) {
                const Winner *winners = winners_base + r * vocab_tiles;
                Winner best = {0u, cfg->vocab};
                for (size_t j = 0; j < vocab_tiles; ++j) {
                    Winner w = winners[j];
                    if (w.score > best.score) best = w;
                }
                if (best.score == UINT32_MAX || best.id >= cfg->vocab) {
                    report(error, capacity, @"non-finite Qwen3.5 lm_head logit");
                    return false;
                }
                greedy_token_out[r] = best.id;
            }
        }
        return true;
    }
}

bool emlx_qwen35_forward(void *handle,
                         const Q35RunConfig *cfg,
                         const Q35LayerDesc *layers,
                         size_t layer_count,
                         const float *x_in,
                         size_t count,
                         float *last_hidden_out,
                         uint32_t *greedy_token_out,
                         char *error,
                         size_t capacity) {
    if (!layer_count || layer_count > 128) {
        report(error, capacity, @"Invalid Qwen3.5 layer count");
        return false;
    }
    void **states[128];
    uint32_t *qk_slots[128];
    for (size_t l = 0; l < layer_count; ++l) {
        states[l] = layers[l].state_buf;
        qk_slots[l] = layers[l].qk_slot;
    }
    uint32_t pos0 = cfg->base_pos;
    int32_t rd0 = cfg->rope_delta;
    return emlx_qwen35_forward_impl(handle, cfg, layers, layer_count,
                                    states, qk_slots, &pos0, &rd0, 1u,
                                    x_in, count, last_hidden_out, greedy_token_out,
                                    error, capacity);
}

bool emlx_qwen35_forward_batch(void *handle,
                               const Q35RunConfig *cfg,
                               const Q35LayerDesc *layers,
                               size_t layer_count,
                               void ***batch_states,
                               uint32_t **batch_qk_slots,
                               const uint32_t *batch_pos,
                               const int32_t *batch_rope_delta,
                               size_t n_seqs,
                               const float *x_in,
                               float *last_hidden_out,
                               uint32_t *greedy_tokens_out,
                               char *error,
                               size_t capacity) {
    return emlx_qwen35_forward_impl(handle, cfg, layers, layer_count,
                                    batch_states, batch_qk_slots, batch_pos, batch_rope_delta, n_seqs,
                                    x_in, n_seqs, last_hidden_out, greedy_tokens_out,
                                    error, capacity);
}
