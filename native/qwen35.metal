// Modular GPU-resident dense Qwen3.5 / Prism-Hadamard Metal 4.1 kernels.
// Included after mistral5.metal; reuses AttentionShape, AttentionWindow,
// delta_all_head_1, delta_conv_prepare, delta_update_gate, gqa_prepare,
// gqa_flash, m5_dot_q2_16, m5_greedy_tiles, and unpack_bf16_1.

struct Q35NormShape {
    uint width, count, w_off, sign_off;
    uint flags, pad; // flags bit 0: add resid to x; bit 1: hadamard -> h_rot
    float eps, offset;
};

struct Q35HadamardShape {
    uint width, count, sign_off, pad;
};

struct Q35ProjShape {
    uint cols, rows, count, fmt; // fmt: 0=F32 dense, 1=F16 params, 2=BF16 params
};

inline float q35_unpack_param(ushort u, uint fmt) {
    return (fmt == 1u) ? float(as_type<half>(u)) : unpack_bf16_1(u);
}

// Fused optional residual add (x += resid) + RMSNorm (h = rms_norm(x, w + offset)).
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void q35_add_rms_norm(constant Q35NormShape &s [[buffer(0)]],
                             device float *x [[buffer(1)]],
                             device const float *resid [[buffer(2)]],
                             device const float *aux [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device atomic_uint *invalid [[buffer(5)]],
                             uint token [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (token >= s.count) return;
    threadgroup float partials[8], inv;
    uint w4 = s.width >> 2;
    ulong row_off4 = ulong(token) * w4;
    device float4 *x4 = reinterpret_cast<device float4 *>(x) + row_off4;
    device const float4 *r4 = reinterpret_cast<device const float4 *>(resid) + row_off4;
    device const float4 *w4_ptr = reinterpret_cast<device const float4 *>(aux + s.w_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out) + row_off4;
    bool do_add = (s.flags & 1u) != 0u;

    float sum_sq = 0.0f;
    for (uint i = tid; i < w4; i += 256u) {
        float4 v = x4[i];
        if (do_add) {
            v += r4[i];
            x4[i] = v;
        }
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    float off = s.offset;
    bool bad = false;
    for (uint i = tid; i < w4; i += 256u) {
        float4 y = x4[i] * iv * (w4_ptr[i] + float4(off));
        bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
        o4[i] = y;
    }
    if (simd_any(bad) && lane == 0u) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Single-token fused (x += resid) + RMSNorm -> h_out + Prism Hadamard -> h_rot in ONE launch!
// Eliminates 256 kernel launches & 256 full-GPU barriers per decode token across 64 layers.
template <uint BLOCK, bool OUT_HALF>
inline void q35_add_norm_hadamard_1_impl(constant Q35NormShape &s,
                                         device float *x,
                                         device const float *resid,
                                         device const float *aux,
                                         device const float *signs,
                                         device float *h_out,
                                         device float *h_rot,
                                         device half *h_rot_h,
                                         device atomic_uint *invalid,
                                         threadgroup float4 *tg,
                                         threadgroup float *partials,
                                         threadgroup float &inv,
                                         uint token, uint tid, uint lane, uint sg) {
    if (token >= s.count) return;
    constexpr uint T = BLOCK >> 2;
    constexpr uint NSG = BLOCK >> 7;
    uint w4 = s.width >> 2;
    ulong row_off4 = ulong(token) * w4;
    device float4 *x4 = reinterpret_cast<device float4 *>(x) + row_off4;
    device const float4 *r4 = reinterpret_cast<device const float4 *>(resid) + row_off4;
    device const float4 *w4_ptr = reinterpret_cast<device const float4 *>(aux + s.w_off);
    device const float4 *sgn4 = reinterpret_cast<device const float4 *>(signs + s.sign_off);
    device float4 *ho4 = reinterpret_cast<device float4 *>(h_out) + row_off4;
    device float4 *hr4 = reinterpret_cast<device float4 *>(h_rot) + row_off4;
    device half4 *hrh4 = reinterpret_cast<device half4 *>(h_rot_h) + row_off4;
    bool do_add = (s.flags & 1u) != 0u;
    bool write_h_out = (s.flags & 4u) == 0u;

    float sum_sq = 0.0f;
    for (uint i = tid; i < w4; i += T) {
        float4 v = x4[i];
        if (do_add) {
            v += r4[i];
            x4[i] = v;
        }
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < NSG ? partials[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    float off = s.offset;
    float hscale = rsqrt(float(BLOCK));
    bool bad = false;
    uint nblk = s.width / BLOCK;
    for (uint blk = 0u; blk < nblk; ++blk) {
        uint off4 = blk * T + tid;
        float4 h = x4[off4] * iv * (w4_ptr[off4] + float4(off));
        bad |= !isfinite(h.x) || !isfinite(h.y) || !isfinite(h.z) || !isfinite(h.w);
        if (write_h_out) ho4[off4] = h;
        float4 v = h * sgn4[off4];
        float a0 = v.x + v.y, a1 = v.x - v.y;
        float a2 = v.z + v.w, a3 = v.z - v.w;
        v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma clang loop unroll(full)
        for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
            float4 p = simd_shuffle_xor(v, ushort(mask));
            v = ((lane & mask) != 0u) ? (p - v) : (v + p);
        }
        #pragma clang loop unroll(full)
        for (uint sg_mask = 1u; sg_mask < NSG; sg_mask <<= 1u) {
            tg[tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 p = tg[(sg ^ sg_mask) * 32u + lane];
            v = ((sg & sg_mask) != 0u) ? (p - v) : (v + p);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float4 out = v * hscale;
        if constexpr (OUT_HALF) {
            hrh4[off4] = half4(clamp(out, float4(-65504.0f), float4(65504.0f)));
        } else {
            hr4[off4] = out;
        }
    }
    if (simd_any(bad) && lane == 0u) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void q35_add_norm_hadamard_512(constant Q35NormShape &s [[buffer(0)]],
                                      device float *x [[buffer(1)]],
                                      device const float *resid [[buffer(2)]],
                                      device const float *aux [[buffer(3)]],
                                      device const float *signs [[buffer(4)]],
                                      device float *h_out [[buffer(5)]],
                                      device float *h_rot [[buffer(6)]],
                                      device atomic_uint *invalid [[buffer(7)]],
                                      uint token [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<512, false>(s, x, resid, aux, signs, h_out, h_rot, nullptr, invalid, tg, partials, inv, token, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_1024(constant Q35NormShape &s [[buffer(0)]],
                                       device float *x [[buffer(1)]],
                                       device const float *resid [[buffer(2)]],
                                       device const float *aux [[buffer(3)]],
                                       device const float *signs [[buffer(4)]],
                                       device float *h_out [[buffer(5)]],
                                       device float *h_rot [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint token [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<1024, false>(s, x, resid, aux, signs, h_out, h_rot, nullptr, invalid, tg, partials, inv, token, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_2048(constant Q35NormShape &s [[buffer(0)]],
                                       device float *x [[buffer(1)]],
                                       device const float *resid [[buffer(2)]],
                                       device const float *aux [[buffer(3)]],
                                       device const float *signs [[buffer(4)]],
                                       device float *h_out [[buffer(5)]],
                                       device float *h_rot [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint token [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<2048, false>(s, x, resid, aux, signs, h_out, h_rot, nullptr, invalid, tg, partials, inv, token, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_512_h(constant Q35NormShape &s [[buffer(0)]],
                                        device float *x [[buffer(1)]],
                                        device const float *resid [[buffer(2)]],
                                        device const float *aux [[buffer(3)]],
                                        device const float *signs [[buffer(4)]],
                                        device float *h_out [[buffer(5)]],
                                        device half *h_rot_h [[buffer(6)]],
                                        device atomic_uint *invalid [[buffer(7)]],
                                        uint token [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<512, true>(s, x, resid, aux, signs, h_out, nullptr, h_rot_h, invalid, tg, partials, inv, token, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_1024_h(constant Q35NormShape &s [[buffer(0)]],
                                         device float *x [[buffer(1)]],
                                         device const float *resid [[buffer(2)]],
                                         device const float *aux [[buffer(3)]],
                                         device const float *signs [[buffer(4)]],
                                         device float *h_out [[buffer(5)]],
                                         device half *h_rot_h [[buffer(6)]],
                                         device atomic_uint *invalid [[buffer(7)]],
                                         uint token [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<1024, true>(s, x, resid, aux, signs, h_out, nullptr, h_rot_h, invalid, tg, partials, inv, token, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_2048_h(constant Q35NormShape &s [[buffer(0)]],
                                         device float *x [[buffer(1)]],
                                         device const float *resid [[buffer(2)]],
                                         device const float *aux [[buffer(3)]],
                                         device const float *signs [[buffer(4)]],
                                         device float *h_out [[buffer(5)]],
                                         device half *h_rot_h [[buffer(6)]],
                                         device atomic_uint *invalid [[buffer(7)]],
                                         uint token [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<2048, true>(s, x, resid, aux, signs, h_out, nullptr, h_rot_h, invalid, tg, partials, inv, token, tid, lane, sg);
}

// Vectorized residual add: x[i] += y[i] (float4).
kernel void q35_add_residual(device float4 *x [[buffer(0)]],
                             device const float4 *y [[buffer(1)]],
                             constant uint &n4 [[buffer(2)]],
                             device atomic_uint *invalid [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    float4 v = x[i] + y[i];
    if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
        atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    }
    x[i] = v;
}

// Vectorized SwiGLU activation in-place: gate[i] = silu(gate[i]) * up[i] (for NAX prefill).
kernel void q35_swiglu_vec(device float4 *gate [[buffer(0)]],
                           device const float4 *up [[buffer(1)]],
                           constant uint &n4 [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    float4 g = gate[i];
    float4 u = up[i];
    float4 s = float4(g.x * logistic(g.x), g.y * logistic(g.y),
                      g.z * logistic(g.z), g.w * logistic(g.w));
    gate[i] = s * u;
}

// Signed normalized Sylvester Walsh-Hadamard transform (forward) on GPU!
// Matches src/prism.rs::signed_hadamard bit-for-bit in <1.5 us:
//   - Strides 1, 2 in registers (0 barriers)
//   - Strides 4, 8, 16, 32, 64 via simd_shuffle_xor (0 barriers)
//   - Strides 128..BLOCK/2 via TG SRAM (only log2(BLOCK/128) barriers!)
template <uint BLOCK, bool OUT_HALF>
inline void q35_hadamard_impl(constant Q35HadamardShape &s,
                              device const float *src,
                              device const float *signs,
                              device float *dst_f,
                              device half *dst_h,
                              threadgroup float4 *tg,
                              uint2 gid, uint tid, uint lane, uint sg) {
    uint b4 = BLOCK >> 2;
    uint w4 = s.width >> 2;
    uint tok = gid.y;
    uint blk = gid.x;
    if (tok >= s.count) return;
    uint off4 = blk * b4 + tid;
    device const float4 *src4 = reinterpret_cast<device const float4 *>(src) + ulong(tok) * w4;
    device const float4 *sgn4 = reinterpret_cast<device const float4 *>(signs + s.sign_off);

    float4 v = src4[off4] * sgn4[off4];
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float4 p = simd_shuffle_xor(v, ushort(mask));
        v = ((lane & mask) != 0u) ? (p - v) : (v + p);
    }
    constexpr uint NSG = BLOCK >> 7;
    #pragma clang loop unroll(full)
    for (uint sg_mask = 1u; sg_mask < NSG; sg_mask <<= 1u) {
        tg[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 p = tg[(sg ^ sg_mask) * 32u + lane];
        v = ((sg & sg_mask) != 0u) ? (p - v) : (v + p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 out = v * rsqrt(float(BLOCK));
    if (OUT_HALF) {
        device half4 *dh4 = reinterpret_cast<device half4 *>(dst_h) + ulong(tok) * w4;
        dh4[off4] = half4(clamp(out, float4(-65504.0f), float4(65504.0f)));
    } else {
        device float4 *df4 = reinterpret_cast<device float4 *>(dst_f) + ulong(tok) * w4;
        df4[off4] = out;
    }
}

kernel void q35_hadamard_512(constant Q35HadamardShape &s [[buffer(0)]],
                             device const float *src [[buffer(1)]],
                             device const float *signs [[buffer(2)]],
                             device float *dst [[buffer(3)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    q35_hadamard_impl<512, false>(s, src, signs, dst, nullptr, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_1024(constant Q35HadamardShape &s [[buffer(0)]],
                              device const float *src [[buffer(1)]],
                              device const float *signs [[buffer(2)]],
                              device float *dst [[buffer(3)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    q35_hadamard_impl<1024, false>(s, src, signs, dst, nullptr, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_2048(constant Q35HadamardShape &s [[buffer(0)]],
                              device const float *src [[buffer(1)]],
                              device const float *signs [[buffer(2)]],
                              device float *dst [[buffer(3)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    q35_hadamard_impl<2048, false>(s, src, signs, dst, nullptr, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_512_h(constant Q35HadamardShape &s [[buffer(0)]],
                               device const float *src [[buffer(1)]],
                               device const float *signs [[buffer(2)]],
                               device half *dst_h [[buffer(3)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    q35_hadamard_impl<512, true>(s, src, signs, nullptr, dst_h, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_1024_h(constant Q35HadamardShape &s [[buffer(0)]],
                                device const float *src [[buffer(1)]],
                                device const float *signs [[buffer(2)]],
                                device half *dst_h [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    q35_hadamard_impl<1024, true>(s, src, signs, nullptr, dst_h, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_2048_h(constant Q35HadamardShape &s [[buffer(0)]],
                                device const float *src [[buffer(1)]],
                                device const float *signs [[buffer(2)]],
                                device half *dst_h [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    q35_hadamard_impl<2048, true>(s, src, signs, nullptr, dst_h, tg, gid, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// Coalesced 2-bit Group-128 Affine GEMV/GEMM (F16 or BF16 scales/biases)
// 1 SIMD computes 4 rows x N tokens (N = 1..4), stepping 1024 weights/iter.
// Each lane reads uint2 (32 weights) entirely inside ONE group of 128!
// ---------------------------------------------------------------------------

inline half4 q35_u2_4_raw(uint pk4) {
    ushort4 q = ushort4(pk4 & 3u, (pk4 >> 2) & 3u, (pk4 >> 4) & 3u, (pk4 >> 6) & 3u) | ushort4(0x6400u);
    return as_type<half4>(q) - half4(1024.0h);
}

inline half4 q35_u2_4_to_h4(uint pk4, half sc, half bi) {
    return fma(q35_u2_4_raw(pk4), sc, bi);
}

inline float q35_dot_q2_16_h(uint pk, half4 a, half4 b, half4 c, half4 d) {
    half s0 = dot(q35_u2_4_raw(pk), a);
    half s1 = dot(q35_u2_4_raw(pk >> 8), b);
    half s2 = dot(q35_u2_4_raw(pk >> 16), c);
    half s3 = dot(q35_u2_4_raw(pk >> 24), d);
    return float(s0 + s1) + float(s2 + s3);
}

template <uint N, typename XElem>
inline void q35_q2_g128_quads_run(device const XElem *x, device const uint *w,
                                  device const ushort *scales, device const ushort *biases,
                                  device float *y, constant Q35ProjShape &s, uint row, uint lane) {
    uint cols4 = s.cols >> 2;
    ulong w64_stride = s.cols >> 5;
    ulong p_stride = s.cols >> 7;
    auto w64 = reinterpret_cast<device const uint2 *>(w);
    auto w0 = w64 + ulong(row) * w64_stride;
    auto w1 = w0 + w64_stride;
    auto w2 = w1 + w64_stride;
    auto w3 = w2 + w64_stride;
    auto sr0 = scales + ulong(row) * p_stride;
    auto br0 = biases + ulong(row) * p_stride;
    uint lg = lane >> 2;
    bool is_f16 = (s.fmt == 1u);

    float sum[N][4] = {};
    for (uint col = 0u; col < s.cols; col += 1024u) {
        uint wi = (col >> 5) + lane;
        uint gi = (col >> 7) + lg;
        uint2 p0 = w0[wi], p1 = w1[wi], p2 = w2[wi], p3 = w3[wi];
        float sc0 = is_f16 ? float(as_type<half>(sr0[gi])) : unpack_bf16_1(sr0[gi]);
        float bi0 = is_f16 ? float(as_type<half>(br0[gi])) : unpack_bf16_1(br0[gi]);
        float sc1 = is_f16 ? float(as_type<half>(sr0[p_stride + gi])) : unpack_bf16_1(sr0[p_stride + gi]);
        float bi1 = is_f16 ? float(as_type<half>(br0[p_stride + gi])) : unpack_bf16_1(br0[p_stride + gi]);
        float sc2 = is_f16 ? float(as_type<half>(sr0[2u * p_stride + gi])) : unpack_bf16_1(sr0[2u * p_stride + gi]);
        float bi2 = is_f16 ? float(as_type<half>(br0[2u * p_stride + gi])) : unpack_bf16_1(br0[2u * p_stride + gi]);
        float sc3 = is_f16 ? float(as_type<half>(sr0[3u * p_stride + gi])) : unpack_bf16_1(sr0[3u * p_stride + gi]);
        float bi3 = is_f16 ? float(as_type<half>(br0[3u * p_stride + gi])) : unpack_bf16_1(br0[3u * p_stride + gi]);

        uint xoff4 = (col >> 2) + lane * 8u;
        if constexpr (N == 1u) {
            device const XElem *xm = x + xoff4;
            half4 h0 = half4(xm[0]), h1 = half4(xm[1]), h2 = half4(xm[2]), h3 = half4(xm[3]);
            half4 h4 = half4(xm[4]), h5 = half4(xm[5]), h6 = half4(xm[6]), h7 = half4(xm[7]);
            half4 hs = (h0 + h1) + (h2 + h3) + (h4 + h5) + (h6 + h7);
            float sx = float(hs.x + hs.y) + float(hs.z + hs.w);
            float d0 = q35_dot_q2_16_h(p0.x, h0, h1, h2, h3) + q35_dot_q2_16_h(p0.y, h4, h5, h6, h7);
            float d1 = q35_dot_q2_16_h(p1.x, h0, h1, h2, h3) + q35_dot_q2_16_h(p1.y, h4, h5, h6, h7);
            float d2 = q35_dot_q2_16_h(p2.x, h0, h1, h2, h3) + q35_dot_q2_16_h(p2.y, h4, h5, h6, h7);
            float d3 = q35_dot_q2_16_h(p3.x, h0, h1, h2, h3) + q35_dot_q2_16_h(p3.y, h4, h5, h6, h7);
            sum[0][0] = fma(d0, sc0, fma(sx, bi0, sum[0][0]));
            sum[0][1] = fma(d1, sc1, fma(sx, bi1, sum[0][1]));
            sum[0][2] = fma(d2, sc2, fma(sx, bi2, sum[0][2]));
            sum[0][3] = fma(d3, sc3, fma(sx, bi3, sum[0][3]));
        } else {
            // Stream 16 weights at a time (half the register pressure vs unpacking all 32 per row).
            half4 w0[4] = { q35_u2_4_raw(p0.x), q35_u2_4_raw(p0.x >> 8), q35_u2_4_raw(p0.x >> 16), q35_u2_4_raw(p0.x >> 24) };
            half4 w1[4] = { q35_u2_4_raw(p1.x), q35_u2_4_raw(p1.x >> 8), q35_u2_4_raw(p1.x >> 16), q35_u2_4_raw(p1.x >> 24) };
            half4 w2[4] = { q35_u2_4_raw(p2.x), q35_u2_4_raw(p2.x >> 8), q35_u2_4_raw(p2.x >> 16), q35_u2_4_raw(p2.x >> 24) };
            half4 w3[4] = { q35_u2_4_raw(p3.x), q35_u2_4_raw(p3.x >> 8), q35_u2_4_raw(p3.x >> 16), q35_u2_4_raw(p3.x >> 24) };
            half d0a[N], d1a[N], d2a[N], d3a[N];
            float sx[N];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                device const XElem *xm = x + ulong(m) * cols4 + xoff4;
                half4 h0 = half4(xm[0]), h1 = half4(xm[1]), h2 = half4(xm[2]), h3 = half4(xm[3]);
                half4 hs = (h0 + h1) + (h2 + h3);
                sx[m] = float(hs.x + hs.y) + float(hs.z + hs.w);
                d0a[m] = dot(w0[0], h0) + dot(w0[1], h1) + dot(w0[2], h2) + dot(w0[3], h3);
                d1a[m] = dot(w1[0], h0) + dot(w1[1], h1) + dot(w1[2], h2) + dot(w1[3], h3);
                d2a[m] = dot(w2[0], h0) + dot(w2[1], h1) + dot(w2[2], h2) + dot(w2[3], h3);
                d3a[m] = dot(w3[0], h0) + dot(w3[1], h1) + dot(w3[2], h2) + dot(w3[3], h3);
            }
            w0[0] = q35_u2_4_raw(p0.y); w0[1] = q35_u2_4_raw(p0.y >> 8); w0[2] = q35_u2_4_raw(p0.y >> 16); w0[3] = q35_u2_4_raw(p0.y >> 24);
            w1[0] = q35_u2_4_raw(p1.y); w1[1] = q35_u2_4_raw(p1.y >> 8); w1[2] = q35_u2_4_raw(p1.y >> 16); w1[3] = q35_u2_4_raw(p1.y >> 24);
            w2[0] = q35_u2_4_raw(p2.y); w2[1] = q35_u2_4_raw(p2.y >> 8); w2[2] = q35_u2_4_raw(p2.y >> 16); w2[3] = q35_u2_4_raw(p2.y >> 24);
            w3[0] = q35_u2_4_raw(p3.y); w3[1] = q35_u2_4_raw(p3.y >> 8); w3[2] = q35_u2_4_raw(p3.y >> 16); w3[3] = q35_u2_4_raw(p3.y >> 24);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                device const XElem *xm = x + ulong(m) * cols4 + xoff4 + 4u;
                half4 h4 = half4(xm[0]), h5 = half4(xm[1]), h6 = half4(xm[2]), h7 = half4(xm[3]);
                half4 hs = (h4 + h5) + (h6 + h7);
                float sx_tot = sx[m] + float(hs.x + hs.y) + float(hs.z + hs.w);
                half d0b = dot(w0[0], h4) + dot(w0[1], h5) + dot(w0[2], h6) + dot(w0[3], h7);
                half d1b = dot(w1[0], h4) + dot(w1[1], h5) + dot(w1[2], h6) + dot(w1[3], h7);
                half d2b = dot(w2[0], h4) + dot(w2[1], h5) + dot(w2[2], h6) + dot(w2[3], h7);
                half d3b = dot(w3[0], h4) + dot(w3[1], h5) + dot(w3[2], h6) + dot(w3[3], h7);
                sum[m][0] = fma(float(d0a[m]) + float(d0b), sc0, fma(sx_tot, bi0, sum[m][0]));
                sum[m][1] = fma(float(d1a[m]) + float(d1b), sc1, fma(sx_tot, bi1, sum[m][1]));
                sum[m][2] = fma(float(d2a[m]) + float(d2b), sc2, fma(sx_tot, bi2, sum[m][2]));
                sum[m][3] = fma(float(d3a[m]) + float(d3b), sc3, fma(sx_tot, bi3, sum[m][3]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        sum[m][0] = simd_sum(sum[m][0]);
        sum[m][1] = simd_sum(sum[m][1]);
        sum[m][2] = simd_sum(sum[m][2]);
        sum[m][3] = simd_sum(sum[m][3]);
    }
    if (lane == 0u) {
        for (uint m = 0; m < N; ++m) {
            device float *dst = y + ulong(m) * s.rows + row;
            dst[0] = sum[m][0];
            dst[1] = sum[m][1];
            dst[2] = sum[m][2];
            dst[3] = sum[m][3];
        }
    }
}

kernel void q35_q2_g128_quads(device const float *x [[buffer(0)]],
                              device const uint *w [[buffer(1)]],
                              device const ushort *scales [[buffer(2)]],
                              device const ushort *biases [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              constant Q35ProjShape &s [[buffer(5)]],
                              uint3 pos [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    auto x4 = reinterpret_cast<device const float4 *>(x + ulong(first) * s.cols);
    y += ulong(first) * s.rows;
    if (PairTile == 4) q35_q2_g128_quads_run<4, float4>(x4, w, scales, biases, y, s, row, lane);
    else if (PairTile == 3) q35_q2_g128_quads_run<3, float4>(x4, w, scales, biases, y, s, row, lane);
    else if (PairTile == 2) q35_q2_g128_quads_run<2, float4>(x4, w, scales, biases, y, s, row, lane);
    else q35_q2_g128_quads_run<1, float4>(x4, w, scales, biases, y, s, row, lane);
}

kernel void q35_q2_g128_quads_h(device const half *x_h [[buffer(0)]],
                                device const uint *w [[buffer(1)]],
                                device const ushort *scales [[buffer(2)]],
                                device const ushort *biases [[buffer(3)]],
                                device float *y [[buffer(4)]],
                                constant Q35ProjShape &s [[buffer(5)]],
                                uint3 pos [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    auto x4 = reinterpret_cast<device const half4 *>(x_h + ulong(first) * s.cols);
    y += ulong(first) * s.rows;
    if (PairTile == 4) q35_q2_g128_quads_run<4, half4>(x4, w, scales, biases, y, s, row, lane);
    else if (PairTile == 3) q35_q2_g128_quads_run<3, half4>(x4, w, scales, biases, y, s, row, lane);
    else if (PairTile == 2) q35_q2_g128_quads_run<2, half4>(x4, w, scales, biases, y, s, row, lane);
    else q35_q2_g128_quads_run<1, half4>(x4, w, scales, biases, y, s, row, lane);
}

// Fused 2-bit g128 Gate + Up + SiLU*Up (1 SIMD computes 2 rows of gate & up together!).
template <uint N, typename XElem>
inline void q35_q2_g128_swiglu_run(device const XElem *x,
                                   device const uint *wg, device const ushort *sg, device const ushort *bg,
                                   device const uint *wu, device const ushort *su, device const ushort *bu,
                                   device float *y, constant Q35ProjShape &s, uint row, uint lane) {
    uint cols4 = s.cols >> 2;
    ulong w64_stride = s.cols >> 5;
    ulong p_stride = s.cols >> 7;
    auto wg64 = reinterpret_cast<device const uint2 *>(wg) + ulong(row) * w64_stride;
    auto wu64 = reinterpret_cast<device const uint2 *>(wu) + ulong(row) * w64_stride;
    auto sg0 = sg + ulong(row) * p_stride, bg0 = bg + ulong(row) * p_stride;
    auto su0 = su + ulong(row) * p_stride, bu0 = bu + ulong(row) * p_stride;
    uint lg = lane >> 2;
    bool is_f16 = (s.fmt == 1u);

    float gsum[N][2] = {};
    float usum[N][2] = {};
    for (uint col = 0u; col < s.cols; col += 1024u) {
        uint wi = (col >> 5) + lane;
        uint gi = (col >> 7) + lg;
        uint2 pg0 = wg64[wi], pg1 = wg64[w64_stride + wi];
        uint2 pu0 = wu64[wi], pu1 = wu64[w64_stride + wi];
        float gsc0 = is_f16 ? float(as_type<half>(sg0[gi])) : unpack_bf16_1(sg0[gi]);
        float gbi0 = is_f16 ? float(as_type<half>(bg0[gi])) : unpack_bf16_1(bg0[gi]);
        float gsc1 = is_f16 ? float(as_type<half>(sg0[p_stride + gi])) : unpack_bf16_1(sg0[p_stride + gi]);
        float gbi1 = is_f16 ? float(as_type<half>(bg0[p_stride + gi])) : unpack_bf16_1(bg0[p_stride + gi]);
        float usc0 = is_f16 ? float(as_type<half>(su0[gi])) : unpack_bf16_1(su0[gi]);
        float ubi0 = is_f16 ? float(as_type<half>(bu0[gi])) : unpack_bf16_1(bu0[gi]);
        float usc1 = is_f16 ? float(as_type<half>(su0[p_stride + gi])) : unpack_bf16_1(su0[p_stride + gi]);
        float ubi1 = is_f16 ? float(as_type<half>(bu0[p_stride + gi])) : unpack_bf16_1(bu0[p_stride + gi]);

        uint xoff4 = (col >> 2) + lane * 8u;
        if constexpr (N == 1u) {
            device const XElem *xm = x + xoff4;
            half4 h0 = half4(xm[0]), h1 = half4(xm[1]), h2 = half4(xm[2]), h3 = half4(xm[3]);
            half4 h4 = half4(xm[4]), h5 = half4(xm[5]), h6 = half4(xm[6]), h7 = half4(xm[7]);
            half4 hs = (h0 + h1) + (h2 + h3) + (h4 + h5) + (h6 + h7);
            float sx = float(hs.x + hs.y) + float(hs.z + hs.w);
            float dg0 = q35_dot_q2_16_h(pg0.x, h0, h1, h2, h3) + q35_dot_q2_16_h(pg0.y, h4, h5, h6, h7);
            float dg1 = q35_dot_q2_16_h(pg1.x, h0, h1, h2, h3) + q35_dot_q2_16_h(pg1.y, h4, h5, h6, h7);
            float du0 = q35_dot_q2_16_h(pu0.x, h0, h1, h2, h3) + q35_dot_q2_16_h(pu0.y, h4, h5, h6, h7);
            float du1 = q35_dot_q2_16_h(pu1.x, h0, h1, h2, h3) + q35_dot_q2_16_h(pu1.y, h4, h5, h6, h7);
            gsum[0][0] = fma(dg0, gsc0, fma(sx, gbi0, gsum[0][0]));
            gsum[0][1] = fma(dg1, gsc1, fma(sx, gbi1, gsum[0][1]));
            usum[0][0] = fma(du0, usc0, fma(sx, ubi0, usum[0][0]));
            usum[0][1] = fma(du1, usc1, fma(sx, ubi1, usum[0][1]));
        } else {
            half4 wg0[4] = { q35_u2_4_raw(pg0.x), q35_u2_4_raw(pg0.x >> 8), q35_u2_4_raw(pg0.x >> 16), q35_u2_4_raw(pg0.x >> 24) };
            half4 wg1[4] = { q35_u2_4_raw(pg1.x), q35_u2_4_raw(pg1.x >> 8), q35_u2_4_raw(pg1.x >> 16), q35_u2_4_raw(pg1.x >> 24) };
            half4 wu0[4] = { q35_u2_4_raw(pu0.x), q35_u2_4_raw(pu0.x >> 8), q35_u2_4_raw(pu0.x >> 16), q35_u2_4_raw(pu0.x >> 24) };
            half4 wu1[4] = { q35_u2_4_raw(pu1.x), q35_u2_4_raw(pu1.x >> 8), q35_u2_4_raw(pu1.x >> 16), q35_u2_4_raw(pu1.x >> 24) };
            half dg0a[N], dg1a[N], du0a[N], du1a[N];
            float sx[N];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                device const XElem *xm = x + ulong(m) * cols4 + xoff4;
                half4 h0 = half4(xm[0]), h1 = half4(xm[1]), h2 = half4(xm[2]), h3 = half4(xm[3]);
                half4 hs = (h0 + h1) + (h2 + h3);
                sx[m] = float(hs.x + hs.y) + float(hs.z + hs.w);
                dg0a[m] = dot(wg0[0], h0) + dot(wg0[1], h1) + dot(wg0[2], h2) + dot(wg0[3], h3);
                dg1a[m] = dot(wg1[0], h0) + dot(wg1[1], h1) + dot(wg1[2], h2) + dot(wg1[3], h3);
                du0a[m] = dot(wu0[0], h0) + dot(wu0[1], h1) + dot(wu0[2], h2) + dot(wu0[3], h3);
                du1a[m] = dot(wu1[0], h0) + dot(wu1[1], h1) + dot(wu1[2], h2) + dot(wu1[3], h3);
            }
            wg0[0] = q35_u2_4_raw(pg0.y); wg0[1] = q35_u2_4_raw(pg0.y >> 8); wg0[2] = q35_u2_4_raw(pg0.y >> 16); wg0[3] = q35_u2_4_raw(pg0.y >> 24);
            wg1[0] = q35_u2_4_raw(pg1.y); wg1[1] = q35_u2_4_raw(pg1.y >> 8); wg1[2] = q35_u2_4_raw(pg1.y >> 16); wg1[3] = q35_u2_4_raw(pg1.y >> 24);
            wu0[0] = q35_u2_4_raw(pu0.y); wu0[1] = q35_u2_4_raw(pu0.y >> 8); wu0[2] = q35_u2_4_raw(pu0.y >> 16); wu0[3] = q35_u2_4_raw(pu0.y >> 24);
            wu1[0] = q35_u2_4_raw(pu1.y); wu1[1] = q35_u2_4_raw(pu1.y >> 8); wu1[2] = q35_u2_4_raw(pu1.y >> 16); wu1[3] = q35_u2_4_raw(pu1.y >> 24);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                device const XElem *xm = x + ulong(m) * cols4 + xoff4 + 4u;
                half4 h4 = half4(xm[0]), h5 = half4(xm[1]), h6 = half4(xm[2]), h7 = half4(xm[3]);
                half4 hs = (h4 + h5) + (h6 + h7);
                float sx_tot = sx[m] + float(hs.x + hs.y) + float(hs.z + hs.w);
                half dg0b = dot(wg0[0], h4) + dot(wg0[1], h5) + dot(wg0[2], h6) + dot(wg0[3], h7);
                half dg1b = dot(wg1[0], h4) + dot(wg1[1], h5) + dot(wg1[2], h6) + dot(wg1[3], h7);
                half du0b = dot(wu0[0], h4) + dot(wu0[1], h5) + dot(wu0[2], h6) + dot(wu0[3], h7);
                half du1b = dot(wu1[0], h4) + dot(wu1[1], h5) + dot(wu1[2], h6) + dot(wu1[3], h7);
                gsum[m][0] = fma(float(dg0a[m]) + float(dg0b), gsc0, fma(sx_tot, gbi0, gsum[m][0]));
                gsum[m][1] = fma(float(dg1a[m]) + float(dg1b), gsc1, fma(sx_tot, gbi1, gsum[m][1]));
                usum[m][0] = fma(float(du0a[m]) + float(du0b), usc0, fma(sx_tot, ubi0, usum[m][0]));
                usum[m][1] = fma(float(du1a[m]) + float(du1b), usc1, fma(sx_tot, ubi1, usum[m][1]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float g0 = simd_sum(gsum[m][0]);
        float g1 = simd_sum(gsum[m][1]);
        float u0 = simd_sum(usum[m][0]);
        float u1 = simd_sum(usum[m][1]);
        if (lane == 0u) {
            device float *dst = y + ulong(m) * s.rows + row;
            dst[0] = (g0 * logistic(g0)) * u0;
            dst[1] = (g1 * logistic(g1)) * u1;
        }
    }
}

kernel void q35_q2_g128_swiglu(device const float *x [[buffer(0)]],
                               device const uint *wg [[buffer(1)]],
                               device const ushort *sg [[buffer(2)]],
                               device const ushort *bg [[buffer(3)]],
                               device const uint *wu [[buffer(4)]],
                               device const ushort *su [[buffer(5)]],
                               device const ushort *bu [[buffer(6)]],
                               device float *y [[buffer(7)]],
                               constant Q35ProjShape &s [[buffer(8)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32u) * 2u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    auto x4 = reinterpret_cast<device const float4 *>(x + ulong(first) * s.cols);
    y += ulong(first) * s.rows;
    if (PairTile == 4) q35_q2_g128_swiglu_run<4, float4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else if (PairTile == 3) q35_q2_g128_swiglu_run<3, float4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else if (PairTile == 2) q35_q2_g128_swiglu_run<2, float4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else q35_q2_g128_swiglu_run<1, float4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
}

kernel void q35_q2_g128_swiglu_h(device const half *x_h [[buffer(0)]],
                                 device const uint *wg [[buffer(1)]],
                                 device const ushort *sg [[buffer(2)]],
                                 device const ushort *bg [[buffer(3)]],
                                 device const uint *wu [[buffer(4)]],
                                 device const ushort *su [[buffer(5)]],
                                 device const ushort *bu [[buffer(6)]],
                                 device float *y [[buffer(7)]],
                                 constant Q35ProjShape &s [[buffer(8)]],
                                 uint3 pos [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32u) * 2u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    auto x4 = reinterpret_cast<device const half4 *>(x_h + ulong(first) * s.cols);
    y += ulong(first) * s.rows;
    if (PairTile == 4) q35_q2_g128_swiglu_run<4, half4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else if (PairTile == 3) q35_q2_g128_swiglu_run<3, half4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else if (PairTile == 2) q35_q2_g128_swiglu_run<2, half4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else q35_q2_g128_swiglu_run<1, half4>(x4, wg, sg, bg, wu, su, bu, y, s, row, lane);
}

// Fast 4-SIMD-per-row dense F32/F16/BF16 GEMV for narrow projections (in_proj_a, in_proj_b [48, 5120]).
template <uint N>
inline void q35_dense_k4_run(device const float *x, device const uchar *w,
                             device float *y, constant Q35ProjShape &s, uint row,
                             uint lane, uint sg, threadgroup float (*partials)[8]) {
    uint chunk4 = s.cols >> 4; // cols % 512 == 0 -> chunk4 % 32 == 0
    uint start4 = sg * chunk4;
    uint cols4 = s.cols >> 2;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N] = {};
    if (s.fmt == 0u) {
        auto w4 = reinterpret_cast<device const float4 *>(w) + ulong(row) * cols4;
        for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
            float4 wv = w4[c4];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    } else if (s.fmt == 1u) {
        auto w4 = reinterpret_cast<device const half4 *>(w) + ulong(row) * cols4;
        for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
            float4 wv = float4(w4[c4]);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    } else {
        auto w4 = reinterpret_cast<device const ushort4 *>(w) + ulong(row) * cols4;
        for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
            ushort4 bv = w4[c4];
#if __METAL_VERSION__ >= 310
            float4 wv = float4(as_type<bfloat4>(bv));
#else
            float4 wv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                               unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0u) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < N) {
        y[ulong(lane) * s.rows + row] = (partials[0][lane] + partials[1][lane])
                                      + (partials[2][lane] + partials[3][lane]);
    }
}

kernel void q35_dense_k4(device const float *x [[buffer(0)]],
                         device const uchar *w [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant Q35ProjShape &s [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint row = group.x;
    if (row >= s.rows) return;
    uint first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) q35_dense_k4_run<8>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 7) q35_dense_k4_run<7>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 6) q35_dense_k4_run<6>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 5) q35_dense_k4_run<5>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 4) q35_dense_k4_run<4>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 3) q35_dense_k4_run<3>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 2) q35_dense_k4_run<2>(x, w, y, s, row, lane, sg, partials);
    else q35_dense_k4_run<1>(x, w, y, s, row, lane, sg, partials);
}

#if __METAL_VERSION__ >= 310
// Double-buffered 64x64 2-bit group-128 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 1 uint word (16 2-bit weights!) + 1 scale/bias!
inline void q35_unpack_u2_word_to_tg(uint pk, half sc, half bi, threadgroup half *dst) {
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(dst);
    dst4[0] = q35_u2_4_to_h4(pk, sc, bi);
    dst4[1] = q35_u2_4_to_h4(pk >> 8, sc, bi);
    dst4[2] = q35_u2_4_to_h4(pk >> 16, sc, bi);
    dst4[3] = q35_u2_4_to_h4(pk >> 24, sc, bi);
}

inline void q35_load_u2_g128_tile(device const uint *w_u2,
                                  device const ushort *scales,
                                  device const ushort *biases,
                                  threadgroup half *W_tg,
                                  int n0, int k, uint N, uint K, uint fmt, uint tid) {
    uint G = K >> 7;
    uint g = uint(k) >> 7;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 1 uint word)
    uint w_col = (uint(k) >> 4) + chunk;
    uint w_stride = K >> 4;
    bool is_f16 = (fmt == 1u);
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = is_f16 ? as_type<half>(scales[sb_idx]) : half(as_type<bfloat>(scales[sb_idx]));
        half bi = is_f16 ? as_type<half>(biases[sb_idx]) : half(as_type<bfloat>(biases[sb_idx]));
        uint pk = w_u2[ulong(row_g) * w_stride + w_col];
        q35_unpack_u2_word_to_tg(pk, sc, bi, W_tg + r_local * 64u + chunk * 16u);
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX 2-bit g128 GEMM!
// Steps K by 128 (full group): loads scales/biases ONCE per 128 cols & prefetches pk_b into registers!
template <int BM, int NSG>
inline void q35_q2_g128_nax_impl(device half *x_h,
                                 device const uint *w_u2,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 device float *y,
                                 constant Q35ProjShape &p,
                                 threadgroup half (*W_tg)[64 * 64],
                                 uint2 tgid, uint tid) {
    constexpr int BN = 64, BK = 64;
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint G = p.cols >> 7;
    uint w_stride = p.cols >> 4;
    bool is_f16 = (p.fmt == 1u);

    if constexpr (NSG == 8) {
        uint r_local = tid >> 2; // 0..63
        uint chunk   = tid & 3u;
        uint row_g   = min(uint(n0) + r_local, p.rows - 1u);
        ulong sb0    = ulong(row_g) * G;
        half sc = is_f16 ? as_type<half>(scales[sb0]) : half(as_type<bfloat>(scales[sb0]));
        half bi = is_f16 ? as_type<half>(biases[sb0]) : half(as_type<bfloat>(biases[sb0]));
        uint pk_a = w_u2[ulong(row_g) * w_stride + chunk];
        uint pk_b = w_u2[ulong(row_g) * w_stride + 4u + chunk];
        q35_unpack_u2_word_to_tg(pk_a, sc, bi, W_tg[0] + r_local * 64u + chunk * 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < K; k += 128) {
            auto tAk0 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk0, tW0, acc);
            q35_unpack_u2_word_to_tg(pk_b, sc, bi, W_tg[1] + r_local * 64u + chunk * 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tAk1 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k + 64, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk1, tW1, acc);
            int next_k = k + 128;
            if (next_k < K) {
                ulong sb_idx = ulong(row_g) * G + (uint(next_k) >> 7);
                sc = is_f16 ? as_type<half>(scales[sb_idx]) : half(as_type<bfloat>(scales[sb_idx]));
                bi = is_f16 ? as_type<half>(biases[sb_idx]) : half(as_type<bfloat>(biases[sb_idx]));
                uint w_col = uint(next_k) >> 4;
                pk_a = w_u2[ulong(row_g) * w_stride + w_col + chunk];
                pk_b = w_u2[ulong(row_g) * w_stride + w_col + 4u + chunk];
                q35_unpack_u2_word_to_tg(pk_a, sc, bi, W_tg[0] + r_local * 64u + chunk * 16u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint r_base = tid >> 2; // 0..31
        uint chunk  = tid & 3u;
        uint row0 = min(uint(n0) + r_base, p.rows - 1u);
        uint row1 = min(uint(n0) + r_base + 32u, p.rows - 1u);
        half sc0 = is_f16 ? as_type<half>(scales[ulong(row0) * G]) : half(as_type<bfloat>(scales[ulong(row0) * G]));
        half bi0 = is_f16 ? as_type<half>(biases[ulong(row0) * G]) : half(as_type<bfloat>(biases[ulong(row0) * G]));
        half sc1 = is_f16 ? as_type<half>(scales[ulong(row1) * G]) : half(as_type<bfloat>(scales[ulong(row1) * G]));
        half bi1 = is_f16 ? as_type<half>(biases[ulong(row1) * G]) : half(as_type<bfloat>(biases[ulong(row1) * G]));
        uint pk0a = w_u2[ulong(row0) * w_stride + chunk], pk0b = w_u2[ulong(row0) * w_stride + 4u + chunk];
        uint pk1a = w_u2[ulong(row1) * w_stride + chunk], pk1b = w_u2[ulong(row1) * w_stride + 4u + chunk];
        q35_unpack_u2_word_to_tg(pk0a, sc0, bi0, W_tg[0] + r_base * 64u + chunk * 16u);
        q35_unpack_u2_word_to_tg(pk1a, sc1, bi1, W_tg[0] + (r_base + 32u) * 64u + chunk * 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < K; k += 128) {
            auto tAk0 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk0, tW0, acc);
            q35_unpack_u2_word_to_tg(pk0b, sc0, bi0, W_tg[1] + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(pk1b, sc1, bi1, W_tg[1] + (r_base + 32u) * 64u + chunk * 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tAk1 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k + 64, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk1, tW1, acc);
            int next_k = k + 128;
            if (next_k < K) {
                uint g = uint(next_k) >> 7;
                sc0 = is_f16 ? as_type<half>(scales[ulong(row0) * G + g]) : half(as_type<bfloat>(scales[ulong(row0) * G + g]));
                bi0 = is_f16 ? as_type<half>(biases[ulong(row0) * G + g]) : half(as_type<bfloat>(biases[ulong(row0) * G + g]));
                sc1 = is_f16 ? as_type<half>(scales[ulong(row1) * G + g]) : half(as_type<bfloat>(scales[ulong(row1) * G + g]));
                bi1 = is_f16 ? as_type<half>(biases[ulong(row1) * G + g]) : half(as_type<bfloat>(biases[ulong(row1) * G + g]));
                uint w_col = uint(next_k) >> 4;
                pk0a = w_u2[ulong(row0) * w_stride + w_col + chunk]; pk0b = w_u2[ulong(row0) * w_stride + w_col + 4u + chunk];
                pk1a = w_u2[ulong(row1) * w_stride + w_col + chunk]; pk1b = w_u2[ulong(row1) * w_stride + w_col + 4u + chunk];
                q35_unpack_u2_word_to_tg(pk0a, sc0, bi0, W_tg[0] + r_base * 64u + chunk * 16u);
                q35_unpack_u2_word_to_tg(pk1a, sc1, bi1, W_tg[0] + (r_base + 32u) * 64u + chunk * 16u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

kernel void q35_q2_g128_nax(device half *x_h [[buffer(0)]],
                            device const uint *w_u2 [[buffer(1)]],
                            device const ushort *scales [[buffer(2)]],
                            device const ushort *biases [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant Q35ProjShape &p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    q35_q2_g128_nax_impl<64, 4>(x_h, w_u2, scales, biases, y, p, W_tg, tgid, tid);
}

kernel void q35_q2_g128_nax_128(device half *x_h [[buffer(0)]],
                                device const uint *w_u2 [[buffer(1)]],
                                device const ushort *scales [[buffer(2)]],
                                device const ushort *biases [[buffer(3)]],
                                device float *y [[buffer(4)]],
                                constant Q35ProjShape &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    q35_q2_g128_nax_impl<128, 8>(x_h, w_u2, scales, biases, y, p, W_tg, tgid, tid);
}

// Hardware Metal 4.1 Fused 2-bit g128 Gate + Up + SiLU*Up NAX GEMM!
// Steps K by 128 (full group): loads gate/up scales+biases ONCE per 128 cols!
template <int BM, int NSG>
inline void q35_q2_g128_swiglu_nax_impl(device half *x_h,
                                        device const uint *wg,
                                        device const ushort *sg,
                                        device const ushort *bg,
                                        device const uint *wu,
                                        device const ushort *su,
                                        device const ushort *bu,
                                        device float *y,
                                        constant Q35ProjShape &p,
                                        threadgroup half *W_g,
                                        threadgroup half *W_u,
                                        uint2 tgid, uint tid) {
    constexpr int BN = 64, BK = 64;
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tWg = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_g, extents<int, BK, BN>());
    auto tWu = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_u, extents<int, BK, BN>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWg), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    uint G = p.cols >> 7;
    uint w_stride = p.cols >> 4;
    bool is_f16 = (p.fmt == 1u);

    if constexpr (NSG == 8) {
        bool is_u = (tid >= 128u);
        uint ltid = is_u ? (tid - 128u) : tid;
        uint r_base = ltid >> 2;
        uint chunk  = ltid & 3u;
        uint row0 = min(uint(n0) + r_base, p.rows - 1u);
        uint row1 = min(uint(n0) + r_base + 32u, p.rows - 1u);
        device const uint *wp   = is_u ? wu : wg;
        device const ushort *sp = is_u ? su : sg;
        device const ushort *bp = is_u ? bu : bg;
        threadgroup half *W_dst = is_u ? W_u : W_g;

        for (int k = 0; k < K; k += 128) {
            uint g = uint(k) >> 7;
            uint w_col = uint(k) >> 4;
            half sc0 = is_f16 ? as_type<half>(sp[ulong(row0) * G + g]) : half(as_type<bfloat>(sp[ulong(row0) * G + g]));
            half bi0 = is_f16 ? as_type<half>(bp[ulong(row0) * G + g]) : half(as_type<bfloat>(bp[ulong(row0) * G + g]));
            half sc1 = is_f16 ? as_type<half>(sp[ulong(row1) * G + g]) : half(as_type<bfloat>(sp[ulong(row1) * G + g]));
            half bi1 = is_f16 ? as_type<half>(bp[ulong(row1) * G + g]) : half(as_type<bfloat>(bp[ulong(row1) * G + g]));
            uint pk0a = wp[ulong(row0) * w_stride + w_col + chunk];
            uint pk0b = wp[ulong(row0) * w_stride + w_col + 4u + chunk];
            uint pk1a = wp[ulong(row1) * w_stride + w_col + chunk];
            uint pk1b = wp[ulong(row1) * w_stride + w_col + 4u + chunk];
            q35_unpack_u2_word_to_tg(pk0a, sc0, bi0, W_dst + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(pk1a, sc1, bi1, W_dst + (r_base + 32u) * 64u + chunk * 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAk0 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk0, tWg, acc_g);
            op.run(tAk0, tWu, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            q35_unpack_u2_word_to_tg(pk0b, sc0, bi0, W_dst + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(pk1b, sc1, bi1, W_dst + (r_base + 32u) * 64u + chunk * 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAk1 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k + 64, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk1, tWg, acc_g);
            op.run(tAk1, tWu, acc_u);
            if (k + 128 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint r_base = tid >> 2;
        uint chunk  = tid & 3u;
        uint row0 = min(uint(n0) + r_base, p.rows - 1u);
        uint row1 = min(uint(n0) + r_base + 32u, p.rows - 1u);
        for (int k = 0; k < K; k += 128) {
            uint g = uint(k) >> 7;
            uint w_col = uint(k) >> 4;
            half gsc0 = is_f16 ? as_type<half>(sg[ulong(row0) * G + g]) : half(as_type<bfloat>(sg[ulong(row0) * G + g]));
            half gbi0 = is_f16 ? as_type<half>(bg[ulong(row0) * G + g]) : half(as_type<bfloat>(bg[ulong(row0) * G + g]));
            half gsc1 = is_f16 ? as_type<half>(sg[ulong(row1) * G + g]) : half(as_type<bfloat>(sg[ulong(row1) * G + g]));
            half gbi1 = is_f16 ? as_type<half>(bg[ulong(row1) * G + g]) : half(as_type<bfloat>(bg[ulong(row1) * G + g]));
            half usc0 = is_f16 ? as_type<half>(su[ulong(row0) * G + g]) : half(as_type<bfloat>(su[ulong(row0) * G + g]));
            half ubi0 = is_f16 ? as_type<half>(bu[ulong(row0) * G + g]) : half(as_type<bfloat>(bu[ulong(row0) * G + g]));
            half usc1 = is_f16 ? as_type<half>(su[ulong(row1) * G + g]) : half(as_type<bfloat>(su[ulong(row1) * G + g]));
            half ubi1 = is_f16 ? as_type<half>(bu[ulong(row1) * G + g]) : half(as_type<bfloat>(bu[ulong(row1) * G + g]));
            uint g0a = wg[ulong(row0) * w_stride + w_col + chunk], g0b = wg[ulong(row0) * w_stride + w_col + 4u + chunk];
            uint g1a = wg[ulong(row1) * w_stride + w_col + chunk], g1b = wg[ulong(row1) * w_stride + w_col + 4u + chunk];
            uint u0a = wu[ulong(row0) * w_stride + w_col + chunk], u0b = wu[ulong(row0) * w_stride + w_col + 4u + chunk];
            uint u1a = wu[ulong(row1) * w_stride + w_col + chunk], u1b = wu[ulong(row1) * w_stride + w_col + 4u + chunk];

            q35_unpack_u2_word_to_tg(g0a, gsc0, gbi0, W_g + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(g1a, gsc1, gbi1, W_g + (r_base + 32u) * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(u0a, usc0, ubi0, W_u + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(u1a, usc1, ubi1, W_u + (r_base + 32u) * 64u + chunk * 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAk0 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk0, tWg, acc_g);
            op.run(tAk0, tWu, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            q35_unpack_u2_word_to_tg(g0b, gsc0, gbi0, W_g + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(g1b, gsc1, gbi1, W_g + (r_base + 32u) * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(u0b, usc0, ubi0, W_u + r_base * 64u + chunk * 16u);
            q35_unpack_u2_word_to_tg(u1b, usc1, ubi1, W_u + (r_base + 32u) * 64u + chunk * 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAk1 = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k + 64, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tAk1, tWg, acc_g);
            op.run(tAk1, tWu, acc_u);
            if (k + 128 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = acc_g[i];
            acc_g[i] = (gv * logistic(gv)) * acc_u[i];
        }
    }
    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc_g.store(tY);
}

kernel void q35_q2_g128_swiglu_nax(device half *x_h [[buffer(0)]],
                                   device const uint *wg [[buffer(1)]],
                                   device const ushort *sg [[buffer(2)]],
                                   device const ushort *bg [[buffer(3)]],
                                   device const uint *wu [[buffer(4)]],
                                   device const ushort *su [[buffer(5)]],
                                   device const ushort *bu [[buffer(6)]],
                                   device float *y [[buffer(7)]],
                                   constant Q35ProjShape &p [[buffer(8)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_g[64 * 64];
    threadgroup half W_u[64 * 64];
    q35_q2_g128_swiglu_nax_impl<64, 4>(x_h, wg, sg, bg, wu, su, bu, y, p, W_g, W_u, tgid, tid);
}

kernel void q35_q2_g128_swiglu_nax_128(device half *x_h [[buffer(0)]],
                                       device const uint *wg [[buffer(1)]],
                                       device const ushort *sg [[buffer(2)]],
                                       device const ushort *bg [[buffer(3)]],
                                       device const uint *wu [[buffer(4)]],
                                       device const ushort *su [[buffer(5)]],
                                       device const ushort *bu [[buffer(6)]],
                                       device float *y [[buffer(7)]],
                                       constant Q35ProjShape &p [[buffer(8)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_g[64 * 64];
    threadgroup half W_u[64 * 64];
    q35_q2_g128_swiglu_nax_impl<128, 8>(x_h, wg, sg, bg, wu, su, bu, y, p, W_g, W_u, tgid, tid);
}

// Zero-W_tg In-Register NAX 2-bit g128 GEMM (BM=16, BN=32, BK=64, NSG=8, 8 KB 2-phase epilogue,
// 0 barriers in K-loop, 128-element group-shared scales/biases, 256B contiguous per row)!
kernel void q35_q2_g128_regb_16x32(device half *x_h [[buffer(0)]],
                                   device const uint *w_u2 [[buffer(1)]],
                                   device const ushort *scales [[buffer(2)]],
                                   device const ushort *biases [[buffer(3)]],
                                   device float *y [[buffer(4)]],
                                   constant Q35ProjShape &p [[buffer(5)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[4 * 16 * 32]; // 8 KB epilogue SRAM -> only 2 phases (3 barriers)!
    uint n0 = tgid * 32u;
    if (n0 >= p.rows || p.count == 0u || p.count > 16u) return;
    int n_rem = min(32, int(p.rows) - int(n0));
    int m_len = int(p.count);
    int K = int(p.cols);
    bool is_f16 = (p.fmt == 1u);

    constexpr int BN = 32, BK = 64, NSG = 8;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto regB = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tA0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint rg[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        rg[r] = min(n0 + uint(regB.get_multidimensional_index(uint16_t(r * 4u))[1]), p.rows - 1u);
    }
    uint k_off0 = uint(regB.get_multidimensional_index(uint16_t(0))[0]);
    uint G = p.cols >> 7;
    ulong rb_u8 = ulong(p.cols >> 2);
    device const uchar *W8 = reinterpret_cast<device const uchar *>(w_u2);

    for (uint k0 = sg * 128u; k0 < p.cols; k0 += uint(NSG) * 128u) {
        uint g = k0 >> 7;
        half sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            ulong sb_idx = ulong(rg[r]) * G + g;
            sc[r] = is_f16 ? as_type<half>(scales[sb_idx]) : half(as_type<bfloat>(scales[sb_idx]));
            bi[r] = is_f16 ? as_type<half>(biases[sb_idx]) : half(as_type<bfloat>(biases[sb_idx]));
        }
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint ks = k0 + sub * 64u;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                uint k_u8 = (ks + k_off0 + b * 16u) >> 2;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    uchar pk = W8[ulong(rg[r]) * rb_u8 + k_u8];
                    half4 v = q35_u2_4_to_h4(uint(pk), sc[r], bi[r]);
                    uint16_t base_i = uint16_t(b * 16u + r * 4u);
                    regB[base_i + 0] = v.x;
                    regB[base_i + 1] = v.y;
                    regB[base_i + 2] = v.z;
                    regB[base_i + 3] = v.w;
                }
            }
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ks, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            op.run(tA, regB, acc);
        }
    }

    constexpr uint SLOT = 16u * 32u;
    uint lane = tid & 31u;
    float pv0 = 0.0f, pv1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint ph = 0u; ph < 2u; ++ph) {
        uint sg_lo = ph * 4u;
        if (sg >= sg_lo && sg < sg_lo + 4u) {
            auto tC = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>(
                smem + (sg - sg_lo) * SLOT, extents<int, 32, 16>());
            acc.store(tC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(lane) < n_rem) {
            if (int(sg) < m_len) {
                uint off = sg * 32u + lane;
                pv0 += (smem[off] + smem[SLOT + off]) + (smem[2u * SLOT + off] + smem[3u * SLOT + off]);
            }
            if (int(sg + 8u) < m_len) {
                uint off = (sg + 8u) * 32u + lane;
                pv1 += (smem[off] + smem[SLOT + off]) + (smem[2u * SLOT + off] + smem[3u * SLOT + off]);
            }
        }
        if (ph == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (int(lane) < n_rem) {
        if (int(sg) < m_len)      y[ulong(sg) * p.rows + n0 + lane] = pv0;
        if (int(sg + 8u) < m_len) y[ulong(sg + 8u) * p.rows + n0 + lane] = pv1;
    }
}

// Zero-W_tg In-Register NAX Fused 2-bit g128 SwiGLU (BM=16, BN=32, BK=64, NSG=8, 8 KB 2-phase epilogue).
kernel void q35_q2_g128_swiglu_regb_16x32(device half *x_h [[buffer(0)]],
                                          device const uint *wg [[buffer(1)]],
                                          device const ushort *sg_p [[buffer(2)]],
                                          device const ushort *bg_p [[buffer(3)]],
                                          device const uint *wu [[buffer(4)]],
                                          device const ushort *su_p [[buffer(5)]],
                                          device const ushort *bu_p [[buffer(6)]],
                                          device float *y [[buffer(7)]],
                                          constant Q35ProjShape &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[4 * 16 * 32];
    uint n0 = tgid * 32u;
    if (n0 >= p.rows || p.count == 0u || p.count > 16u) return;
    int n_rem = min(32, int(p.rows) - int(n0));
    int m_len = int(p.count);
    int K = int(p.cols);
    bool is_f16 = (p.fmt == 1u);

    constexpr int BN = 32, BK = 64, NSG = 8;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto regB = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tA0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tA0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    uint rg[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        rg[r] = min(n0 + uint(regB.get_multidimensional_index(uint16_t(r * 4u))[1]), p.rows - 1u);
    }
    uint k_off0 = uint(regB.get_multidimensional_index(uint16_t(0))[0]);
    uint G = p.cols >> 7;
    ulong rb_u8 = ulong(p.cols >> 2);
    device const uchar *Wg8 = reinterpret_cast<device const uchar *>(wg);
    device const uchar *Wu8 = reinterpret_cast<device const uchar *>(wu);

    for (uint k0 = sg * 128u; k0 < p.cols; k0 += uint(NSG) * 128u) {
        uint g = k0 >> 7;
        half gsc[4], gbi[4], usc[4], ubi[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            ulong sb_idx = ulong(rg[r]) * G + g;
            gsc[r] = is_f16 ? as_type<half>(sg_p[sb_idx]) : half(as_type<bfloat>(sg_p[sb_idx]));
            gbi[r] = is_f16 ? as_type<half>(bg_p[sb_idx]) : half(as_type<bfloat>(bg_p[sb_idx]));
            usc[r] = is_f16 ? as_type<half>(su_p[sb_idx]) : half(as_type<bfloat>(su_p[sb_idx]));
            ubi[r] = is_f16 ? as_type<half>(bu_p[sb_idx]) : half(as_type<bfloat>(bu_p[sb_idx]));
        }
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint ks = k0 + sub * 64u;
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ks, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                uint k_u8 = (ks + k_off0 + b * 16u) >> 2;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    uchar pk = Wg8[ulong(rg[r]) * rb_u8 + k_u8];
                    half4 v = q35_u2_4_to_h4(uint(pk), gsc[r], gbi[r]);
                    uint16_t base_i = uint16_t(b * 16u + r * 4u);
                    regB[base_i + 0] = v.x;
                    regB[base_i + 1] = v.y;
                    regB[base_i + 2] = v.z;
                    regB[base_i + 3] = v.w;
                }
            }
            op.run(tA, regB, acc_g);
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                uint k_u8 = (ks + k_off0 + b * 16u) >> 2;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    uchar pk = Wu8[ulong(rg[r]) * rb_u8 + k_u8];
                    half4 v = q35_u2_4_to_h4(uint(pk), usc[r], ubi[r]);
                    uint16_t base_i = uint16_t(b * 16u + r * 4u);
                    regB[base_i + 0] = v.x;
                    regB[base_i + 1] = v.y;
                    regB[base_i + 2] = v.z;
                    regB[base_i + 3] = v.w;
                }
            }
            op.run(tA, regB, acc_u);
        }
    }

    constexpr uint SLOT = 16u * 32u;
    uint lane = tid & 31u;
    float gv0 = 0.0f, gv1 = 0.0f, uv0 = 0.0f, uv1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint ph = 0u; ph < 2u; ++ph) {
        uint sg_lo = ph * 4u;
        if (sg >= sg_lo && sg < sg_lo + 4u) {
            auto tC = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>(
                smem + (sg - sg_lo) * SLOT, extents<int, 32, 16>());
            acc_g.store(tC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(lane) < n_rem) {
            if (int(sg) < m_len) {
                uint off = sg * 32u + lane;
                gv0 += (smem[off] + smem[SLOT + off]) + (smem[2u * SLOT + off] + smem[3u * SLOT + off]);
            }
            if (int(sg + 8u) < m_len) {
                uint off = (sg + 8u) * 32u + lane;
                gv1 += (smem[off] + smem[SLOT + off]) + (smem[2u * SLOT + off] + smem[3u * SLOT + off]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint ph = 0u; ph < 2u; ++ph) {
        uint sg_lo = ph * 4u;
        if (sg >= sg_lo && sg < sg_lo + 4u) {
            auto tC = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>(
                smem + (sg - sg_lo) * SLOT, extents<int, 32, 16>());
            acc_u.store(tC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(lane) < n_rem) {
            if (int(sg) < m_len) {
                uint off = sg * 32u + lane;
                uv0 += (smem[off] + smem[SLOT + off]) + (smem[2u * SLOT + off] + smem[3u * SLOT + off]);
            }
            if (int(sg + 8u) < m_len) {
                uint off = (sg + 8u) * 32u + lane;
                uv1 += (smem[off] + smem[SLOT + off]) + (smem[2u * SLOT + off] + smem[3u * SLOT + off]);
            }
        }
        if (ph == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (int(lane) < n_rem) {
        if (int(sg) < m_len)      y[ulong(sg) * p.rows + n0 + lane] = (gv0 * logistic(gv0)) * uv0;
        if (int(sg + 8u) < m_len) y[ulong(sg + 8u) * p.rows + n0 + lane] = (gv1 * logistic(gv1)) * uv1;
    }
}
#else
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) 2-bit g128 GEMM & fused SwiGLU!
kernel void q35_q2_g128_nax(device half *x_h [[buffer(0)]],
                            device const uint *w_u2 [[buffer(1)]],
                            device const ushort *scales [[buffer(2)]],
                            device const ushort *biases [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant Q35ProjShape &p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        q35_load_u2_g128_tile(w_u2, scales, biases, W_tg, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void q35_q2_g128_swiglu_nax(device half *x_h [[buffer(0)]],
                                   device const uint *wg [[buffer(1)]],
                                   device const ushort *sg_buf [[buffer(2)]],
                                   device const ushort *bg [[buffer(3)]],
                                   device const uint *wu [[buffer(4)]],
                                   device const ushort *su [[buffer(5)]],
                                   device const ushort *bu [[buffer(6)]],
                                   device float *y [[buffer(7)]],
                                   constant Q35ProjShape &p [[buffer(8)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc_g[4][4], acc_u[4][4];
    m3_zero_acc(acc_g);
    m3_zero_acc(acc_u);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        q35_load_u2_g128_tile(wg, sg_buf, bg, W_tg, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_g, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q35_load_u2_g128_tile(wu, su, bu, W_tg, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_u, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_swiglu_f32_64x64(acc_g, acc_u, smem, y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#endif // __METAL_VERSION__ >= 310
