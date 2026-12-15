// Freestanding Hexagon v75 HMX (979.2 MHz) + HVX (128B) FP16 Backbone Engine
// for Valve Steam Frame (SM8650).
//
// Features:
//  - Idempotent bare-metal HMX power-on + 979.2 MHz MXU_PLL TURBO (verified 11.73 TFLOPS FP16)
//  - Automatic RSCp recovery if MXU_RCG UPDATE bit was left stuck
//  - Native HMX 2-pixel interleaved VTCM layout (zero vshuff/vdeal in conv & unpack!)
//  - 3-tap-at-once aligned 128B HVX im2col for both stride=1 and stride=2
//  - Dynamic 896 KB VTCM AH/WH pool guaranteeing 1.0x DDR weight read per layer
//  - Multi-crop batching across all layers after first spatial downsample
//  - Aligned 128B HVX VTCM->DDR output transfer

#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "cdsp_hmx_protocol.h"

// ---- Lower 4 MB of 8 MB VTCM (0x31000000 .. 0x31400000) ----
// Completely below Valve Gazenet eye tracking (0x31700000 .. 0x31776600), and mutually
// exclusive with K2v3 controller tracking via the atomic sh[2] function lock!
#define VTCM_BUF0_ADDR    0x31000000u  // 1.26 MB (0x142000): fits 1x(128x160x32), 2x(64x80x64), 4x(48x48x32)
#define VTCM_BUF1_ADDR    0x31142000u  // 1.26 MB (0x142000)
#define VTCM_BUF2_ADDR    0x31284000u  // 600 KB  (0x096000): fits 4x(48x48x32)=576KB batched skip!
#define VTCM_BIAS_ADDR    0x3131a000u  // 8 KB    (256B aligned HMX scale/bias for up to 32 Nc = 1024 ch)
#define VTCM_OUT_TILE     0x3131c000u  // 2048 B  (2048B aligned HMX output tile)
#define VTCM_POOL_BASE    0x31320000u  // 896 KB  (448 x 2048B dynamic AH + WH tile pool; ends at 0x31400000)
#define VTCM_POOL_TILES   448u

static inline uint16_t *vtcm_buf_ptr(uint32_t idx) {
    if (idx == 0) return (uint16_t *)VTCM_BUF0_ADDR;
    if (idx == 1) return (uint16_t *)VTCM_BUF1_ADDR;
    return (uint16_t *)VTCM_BUF2_ADDR;
}

static inline uint64_t read_qtimer(void) { uint64_t t; __asm__ volatile("%0 = c31:30" : "=r"(t)); return t; }
static inline uint32_t read_ssr(void)    { uint32_t v; __asm__ volatile("%0 = ssr" : "=r"(v)); return v; }

static void delay_us(uint32_t us) {
    uint64_t end = read_qtimer() + (uint64_t)us * 20;
    while (read_qtimer() < end) { __asm__ volatile("pause(#16)"); }
}

static uint32_t udiv32(uint32_t n, uint32_t d) {
    uint32_t q = 0, r = 0;
    for (int i = 31; i >= 0; i--) {
        r = (r << 1) | ((n >> i) & 1u);
        if (r >= d) { r -= d; q |= (1u << i); }
    }
    return q;
}

static void dcache_inv(const void *ptr, uint32_t bytes) {
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + bytes;
    for (; p < end; p += 64) __asm__ volatile("dcinva(%0)" :: "r"(p) : "memory");
    __asm__ volatile("syncht" ::: "memory");
}

static void dcache_clean(const void *ptr, uint32_t bytes) {
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + bytes;
    for (; p < end; p += 64) __asm__ volatile("dccleana(%0)" :: "r"(p) : "memory");
    __asm__ volatile("syncht" ::: "memory");
}

static inline void hvx_copy_aligned(void *dst, const void *src, uint32_t bytes) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    uint32_t n = bytes >> 7;
    uint32_t i = 0;
    for (; i + 3 < n; i += 4) {
        HVX_Vector v0 = s[i + 0];
        HVX_Vector v1 = s[i + 1];
        HVX_Vector v2 = s[i + 2];
        HVX_Vector v3 = s[i + 3];
        d[i + 0] = v0;
        d[i + 1] = v1;
        d[i + 2] = v2;
        d[i + 3] = v3;
    }
    for (; i < n; i++) d[i] = s[i];
}

// ---- Verified HMX FP16 raw machine instructions (Hexagon v73/v75) ----
static inline __attribute__((always_inline)) void hmx_clear_acc_hf(void) {
    __asm__ volatile(".word 0xA6E0C013\n" ::: "memory");
}
static inline __attribute__((always_inline)) void hmx_set_bias(const void *scales) {
    register const void *r0 __asm__("r0") = scales;
    __asm__ volatile(".word 0x9200C3FE\n" :: "r"(r0) : "memory");
}
static inline __attribute__((always_inline)) void hmx_load_tiles_hf(const void *act, const void *wt, uint32_t limit) {
    register const void *r0 __asm__("r0") = act;
    register uint32_t    r1 __asm__("r1") = limit;
    register const void *r2 __asm__("r2") = wt;
    register uint32_t    r3 __asm__("r3") = limit;
    __asm__ volatile(
        ".word 0x920041E2\n"
        ".word 0x9202E3EF\n"
        :: "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory"
    );
}
static inline __attribute__((always_inline)) void hmx_store_acc_hf(void *out_ptr) {
    register uint32_t r0 __asm__("r0") = 2;
    register void    *r1 __asm__("r1") = out_ptr;
    register uint32_t r2 __asm__("r2") = 0;
    __asm__ volatile(
        ".word 0xA6E0DA10\n"
        ".word 0xA6E1C218\n"
        :: "r"(r0), "r"(r1), "r"(r2) : "memory"
    );
}

static const uint32_t rsc0_seq[76] = {
    0x18011800, 0x70285025, 0x503c503b, 0x403c5038, 0x40255037, 0x4038403b, 0x60204037, 0x70265023,
    0x502e4023, 0x1000402e, 0x503d502d, 0x70275024, 0x50364024, 0x403d7020, 0x5039503c, 0x7025403c,
    0x503a4030, 0x10005026, 0x38407021, 0x70035004, 0x50065007, 0x70095009, 0x700a500a, 0x5005500b,
    0x6006500c, 0x50115010, 0x50305013, 0x50335031, 0x50325014, 0x50017023, 0x40017001, 0x70005000,
    0x50034000, 0x5002501f, 0x40077002, 0x40324014, 0x40114013, 0x40314033, 0x7006400c, 0x401f700b,
    0x40064003, 0x70074005, 0x501e4010, 0x401e700d, 0x500f400b, 0x7005400a, 0x70044009, 0x400f7014,
    0x40155015, 0x50284004, 0x50273841, 0x70227029, 0x70211000, 0x50043840, 0x50065007, 0x70095009,
    0x5005500b, 0x6006500c, 0x50015014, 0x40017001, 0x70005000, 0x50034000, 0x5002501f, 0x40077002,
    0x400c4014, 0x401f7006, 0x40064003, 0x501e4005, 0x401e700d, 0x500f400b, 0x70044009, 0x400f7014,
    0x40155015, 0x50284004, 0x70223841, 0x00001000
};

static void rsc_trigger(volatile uint32_t *rsc, uint32_t start_addr) {
    rsc[0x464/4] = start_addr; __asm__ volatile("barrier");
    rsc[0x460/4] = 1;          __asm__ volatile("barrier");
    for (int i = 0; i < 5000 && !(rsc[0x410/4] & 1u); i++) delay_us(2);
    rsc[0x460/4] = 0;
    rsc[0x410/4] = (rsc[0x410/4] & 1u) | 0x80000000u;
    for (int i = 0; i < 1000 && (rsc[0x404/4] & 1u); i++) delay_us(2);
}

static uint32_t g_hmx_inited = 0;

static int hmx_ensure_power_on(void) {
    volatile uint32_t *rsc     = (volatile uint32_t *)0x323c0000;
    volatile uint32_t *cc      = (volatile uint32_t *)0x32348000;
    volatile uint32_t *mxu_pll = (volatile uint32_t *)0x32341000;

    if (g_hmx_inited && !(cc[0x1a0/4] & 0x80000000u) && (mxu_pll[0] & 0x80000000u)) {
        return 0;
    }

    for (int i = 0; i < 76; i++) rsc[0x550/4 + i] = rsc0_seq[i];
    for (int k = 0; k < 4; k++) rsc[(0x204 + k * 32)/4] = 1;
    rsc[0x4bc/4 + 0] = 0x0004;
    rsc[0x4bc/4 + 1] = 0x0028;
    rsc[0x110/4] = 1;
    rsc[0x11c/4] = 96000;
    *(volatile uint32_t *)0x3201a018 = 0;
    __asm__ volatile("barrier");

    if (cc[0x180/4] & 1u) {
        cc[0x1a0/4] = 0;
        delay_us(20);
        rsc_trigger(rsc, 20);
        delay_us(50);
    }

    rsc_trigger(rsc, 2);

    if (!(mxu_pll[0] & 0x80000000u) || (mxu_pll[0x10/4] != 0x44440033u) || (mxu_pll[0x18/4] != 0x00008407u)) {
        if (!(cc[0x180/4] & 1u)) {
            cc[0x184/4] = 0x00000001u;
            __asm__ volatile("barrier");
            cc[0x180/4] = 0x00000001u;
            for (int i = 0; i < 1000 && (cc[0x180/4] & 1u); i++) delay_us(2);
        }
        mxu_pll[0x00/4] = 0;
        mxu_pll[0x04/4] = 0;
        delay_us(10);
        mxu_pll[0x10/4] = 0x44440033u;  // 979.2 MHz TURBO
        mxu_pll[0x14/4] = 0;
        mxu_pll[0x18/4] = 0x00008407u;  // MAIN | EVEN | ODD outputs enabled
        mxu_pll[0x1c/4] = 0x00000005u;
        __asm__ volatile("barrier");
        mxu_pll[0x04/4] = 1;
        mxu_pll[0x00/4] = 4;
        delay_us(50);
        for (int i = 0; i < 2000 && !(mxu_pll[0] & 0x80000000u); i++) delay_us(5);
        if (!(mxu_pll[0] & 0x80000000u)) return -1;
        mxu_pll[0x00/4] = 5;
        delay_us(20);
    }

    cc[0x1e0/4] = 1;
    cc[0x200/4] = 1;
    cc[0x220/4] = 1;
    cc[0x1a0/4] = 1;
    if ((cc[0x184/4] & 0x700u) != 0x200u || (cc[0x180/4] & 1u)) {
        for (uint32_t s = 0; s <= 2; s++) {
            cc[0x184/4] = (s << 8) | 0x01u;
            __asm__ volatile("barrier");
            cc[0x180/4] = 0x00000001u;
            for (int i = 0; i < 1000 && (cc[0x180/4] & 1u); i++) delay_us(2);
        }
    }
    for (int i = 0; i < 1000 && (cc[0x1a0/4] & 0x80000000u); i++) delay_us(2);
    if (cc[0x1a0/4] & 0x80000000u) return -2;
    g_hmx_inited = 1;
    return 0;
}

// Pack one 32-pixel AH block (Kt x 2048B) in native HMX 2-pixel interleaved format.
// Input tensors (for C >= 32) are ALSO in native HMX 2-pixel interleaved format:
//   src_v[j] = interleaved (pixel 2j, pixel 2j+1) for channels [cg*32 .. cg*32+31]
//   where even halfwords = pixel 2j, odd halfwords = pixel 2j+1.
// All widths W and OW in det_v81/fwdpe/umetrack are even, so every pixel-pair (2j, 2j+1)
// is 128B-aligned and lies strictly within a single row!
static void pack_ah_block(uint8_t *ah_dst, const uint16_t *in_buf,
                          const CdspHmxOp *op, uint32_t crop_idx, uint32_t n_crops,
                          uint32_t p0, uint32_t M_per_crop) {
    const uint32_t H = op->in_h, W = op->in_w, C = op->in_c;
    const uint32_t OW = op->out_w;
    const uint32_t Ksz = op->k, S = op->stride, P = op->pad;
    const HVX_Vector vzero = Q6_V_vzero();
    // Predicate true on even halfwords (0, 2, 4, ..., 62), false on odd halfwords (1, 3, ..., 63)
    const HVX_VectorPred q_even = Q6_Q_vcmp_eq_VhVh(Q6_V_vsplat_R(0xffff0000u), vzero);

    // ---- Layer 0: C == 1 (3x3 stride=1 pad=1, grayscale FP16 input in L1D-cached DDR) ----
    // Assemble 9 uint32_t (odd<<16 | even) pairs directly in an HVX register via vlalign!
    // Zero stack buffer, zero store-to-load forwarding stalls!
    if (C == 1) {
        HVX_Vector *out_v = (HVX_Vector *)ah_dst;
        uint32_t y_cur = udiv32(p0, OW), x_cur = p0 - y_cur * OW;
        const int fast_3x3_s1 = (Ksz == 3 && S == 1 && P == 1);

        for (uint32_t rr = 0; rr < 16; rr++) {
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7, w8;
            uint32_t pe = p0 + rr * 2;
            if (fast_3x3_s1 && pe + 1 < M_per_crop &&
                y_cur >= 1 && y_cur + 1 < H && x_cur >= 1 && x_cur + 2 < W) {
                const uint16_t *r0 = in_buf + (y_cur - 1) * W + (x_cur - 1);
                const uint16_t *r1 = r0 + W;
                const uint16_t *r2 = r1 + W;
                w0 = ((uint32_t)r0[1] << 16) | r0[0];
                w1 = ((uint32_t)r0[2] << 16) | r0[1];
                w2 = ((uint32_t)r0[3] << 16) | r0[2];
                w3 = ((uint32_t)r1[1] << 16) | r1[0];
                w4 = ((uint32_t)r1[2] << 16) | r1[1];
                w5 = ((uint32_t)r1[3] << 16) | r1[2];
                w6 = ((uint32_t)r2[1] << 16) | r2[0];
                w7 = ((uint32_t)r2[2] << 16) | r2[1];
                w8 = ((uint32_t)r2[3] << 16) | r2[2];
                x_cur += 2;
                if (x_cur >= OW) { x_cur -= OW; y_cur++; }
            } else {
                uint16_t e_arr[9] = {0,0,0,0,0,0,0,0,0};
                uint16_t o_arr[9] = {0,0,0,0,0,0,0,0,0};
                if (pe < M_per_crop) {
                    int32_t iy0 = (int32_t)(y_cur * S) - (int32_t)P;
                    int32_t ix0 = (int32_t)(x_cur * S) - (int32_t)P;
                    for (uint32_t ky = 0; ky < Ksz; ky++) {
                        int32_t iy = iy0 + (int32_t)ky;
                        if ((uint32_t)iy >= H) continue;
                        const uint16_t *in_row = in_buf + (uint32_t)iy * W;
                        for (uint32_t kx = 0; kx < Ksz; kx++) {
                            int32_t ix = ix0 + (int32_t)kx;
                            if ((uint32_t)ix < W) e_arr[ky * Ksz + kx] = in_row[ix];
                        }
                    }
                }
                if (++x_cur == OW) { x_cur = 0; y_cur++; }
                if (pe + 1 < M_per_crop) {
                    int32_t iy0 = (int32_t)(y_cur * S) - (int32_t)P;
                    int32_t ix0 = (int32_t)(x_cur * S) - (int32_t)P;
                    for (uint32_t ky = 0; ky < Ksz; ky++) {
                        int32_t iy = iy0 + (int32_t)ky;
                        if ((uint32_t)iy >= H) continue;
                        const uint16_t *in_row = in_buf + (uint32_t)iy * W;
                        for (uint32_t kx = 0; kx < Ksz; kx++) {
                            int32_t ix = ix0 + (int32_t)kx;
                            if ((uint32_t)ix < W) o_arr[ky * Ksz + kx] = in_row[ix];
                        }
                    }
                }
                if (++x_cur == OW) { x_cur = 0; y_cur++; }
                w0 = ((uint32_t)o_arr[0] << 16) | e_arr[0];
                w1 = ((uint32_t)o_arr[1] << 16) | e_arr[1];
                w2 = ((uint32_t)o_arr[2] << 16) | e_arr[2];
                w3 = ((uint32_t)o_arr[3] << 16) | e_arr[3];
                w4 = ((uint32_t)o_arr[4] << 16) | e_arr[4];
                w5 = ((uint32_t)o_arr[5] << 16) | e_arr[5];
                w6 = ((uint32_t)o_arr[6] << 16) | e_arr[6];
                w7 = ((uint32_t)o_arr[7] << 16) | e_arr[7];
                w8 = ((uint32_t)o_arr[8] << 16) | e_arr[8];
            }
            HVX_Vector v = vzero;
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w8), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w7), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w6), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w5), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w4), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w3), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w2), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w1), 4);
            v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w0), 4);
            out_v[rr] = v;
        }
        return;
    }

    const uint32_t c32 = C >> 5;
    const uint32_t hw_in_pad = (H * W + 1u) & ~1u;
    const uint32_t vecs_per_crop = hw_in_pad >> 1;
    const uint32_t vecs_per_cg   = n_crops * vecs_per_crop;
    const uint32_t crop_vec_off  = crop_idx * vecs_per_crop;
    const HVX_Vector *in_v       = (const HVX_Vector *)in_buf;
    const uint32_t w_half        = W >> 1;

    // ---- Fast path 1: 1x1 stride=1 pad=0 -> PURE 128B aligned copy (43.7 GB/s!) ----
    if (Ksz == 1 && S == 1 && P == 0) {
        const uint32_t j0 = p0 >> 1;
        const uint32_t valid_pairs = (M_per_crop > p0) ? ((M_per_crop - p0 + 1u) >> 1) : 0u;
        const uint32_t np = (valid_pairs > 16u) ? 16u : valid_pairs;
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_v = in_v + cg * vecs_per_cg + crop_vec_off + j0;
            HVX_Vector *out_v = (HVX_Vector *)(ah_dst + cg * 2048u);
            uint32_t rr = 0;
            for (; rr + 3 < np; rr += 4) {
                HVX_Vector v0 = src_v[rr + 0], v1 = src_v[rr + 1];
                HVX_Vector v2 = src_v[rr + 2], v3 = src_v[rr + 3];
                out_v[rr + 0] = v0; out_v[rr + 1] = v1;
                out_v[rr + 2] = v2; out_v[rr + 3] = v3;
            }
            for (; rr < np; rr++) out_v[rr] = src_v[rr];
            for (; rr < 16u; rr++) out_v[rr] = vzero;
        }
        return;
    }

    // Precompute (y, x_half) for each of the 16 output pixel-pairs on L1D stack
    uint16_t py[16], pxh[16];
    uint32_t valid_pairs = (M_per_crop > p0) ? ((M_per_crop - p0 + 1u) >> 1) : 0u;
    if (valid_pairs > 16u) valid_pairs = 16u;
    const uint32_t ow_half = OW >> 1;
    uint32_t y_cur = udiv32(p0 >> 1, ow_half);
    uint32_t xh_cur = (p0 >> 1) - y_cur * ow_half;
    for (uint32_t rr = 0; rr < valid_pairs; rr++) {
        py[rr]  = (uint16_t)y_cur;
        pxh[rr] = (uint16_t)xh_cur;
        if (++xh_cur == ow_half) { xh_cur = 0; y_cur++; }
    }

    // ---- Fast path 2: 1x1 stride=2 pad=0 (ResNet skip downsample) ----
    if (Ksz == 1 && S == 2 && P == 0) {
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_base = in_v + cg * vecs_per_cg + crop_vec_off;
            HVX_Vector *out_v = (HVX_Vector *)(ah_dst + cg * 2048u);
            for (uint32_t rr = 0; rr < valid_pairs; rr++) {
                uint32_t j = (uint32_t)py[rr] * 2u * w_half + (uint32_t)pxh[rr] * 2u;
                HVX_Vector v0 = src_base[j];
                HVX_Vector v1 = src_base[j + 1];
                out_v[rr] = Q6_V_vmux_QVV(q_even, v0, Q6_V_vror_VR(v1, 126));
            }
            for (uint32_t rr = valid_pairs; rr < 16u; rr++) out_v[rr] = vzero;
        }
        return;
    }

    // ---- Fast path 3: 3x3 stride=1 pad=1 (3 dx-taps produced per aligned load!) ----
    if (Ksz == 3 && S == 1 && P == 1) {
        const uint32_t tap_stride_v = c32 * 16u; // 16 HVX vectors (2048B) per tile
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_base = in_v + cg * vecs_per_cg + crop_vec_off;
            for (int32_t dy = -1; dy <= 1; dy++) {
                HVX_Vector *out_m1 = (HVX_Vector *)ah_dst + ((uint32_t)(dy + 1) * 3u * c32 + cg) * 16u;
                HVX_Vector *out_0  = out_m1 + tap_stride_v;
                HVX_Vector *out_p1 = out_0  + tap_stride_v;

                for (uint32_t rr = 0; rr < valid_pairs; rr++) {
                    int32_t iy = (int32_t)py[rr] + dy;
                    if ((uint32_t)iy >= H) {
                        out_m1[rr] = vzero;
                        out_0 [rr] = vzero;
                        out_p1[rr] = vzero;
                    } else {
                        uint32_t xh = pxh[rr];
                        const HVX_Vector *row_v = src_base + (uint32_t)iy * w_half;
                        HVX_Vector v_cur  = row_v[xh];
                        HVX_Vector v_prev = (xh > 0u) ? row_v[xh - 1u] : vzero;
                        HVX_Vector v_next = (xh + 1u < w_half) ? row_v[xh + 1u] : vzero;
                        out_m1[rr] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v_prev, 2), Q6_V_vror_VR(v_cur, 126));
                        out_0 [rr] = v_cur;
                        out_p1[rr] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v_cur, 2), Q6_V_vror_VR(v_next, 126));
                    }
                }
                for (uint32_t rr = valid_pairs; rr < 16u; rr++) {
                    out_m1[rr] = vzero;
                    out_0 [rr] = vzero;
                    out_p1[rr] = vzero;
                }
            }
        }
        return;
    }

    // ---- Fast path 3b: 3x3 stride=1 pad=0 (e.g. fwdpe 6x6 -> 4x4 final conv) ----
    if (Ksz == 3 && S == 1 && P == 0) {
        const uint32_t tap_stride_v = c32 * 16u;
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_base = in_v + cg * vecs_per_cg + crop_vec_off;
            for (uint32_t ky = 0; ky < 3u; ky++) {
                HVX_Vector *out_0 = (HVX_Vector *)ah_dst + (ky * 3u * c32 + cg) * 16u;
                HVX_Vector *out_1 = out_0 + tap_stride_v;
                HVX_Vector *out_2 = out_1 + tap_stride_v;
                for (uint32_t rr = 0; rr < valid_pairs; rr++) {
                    const HVX_Vector *row_v = src_base + ((uint32_t)py[rr] + ky) * w_half;
                    uint32_t oxh = pxh[rr];
                    HVX_Vector v0 = row_v[oxh];
                    HVX_Vector v1 = row_v[oxh + 1u];
                    out_0[rr] = v0;
                    out_1[rr] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v0, 2), Q6_V_vror_VR(v1, 126));
                    out_2[rr] = v1;
                }
                for (uint32_t rr = valid_pairs; rr < 16u; rr++) {
                    out_0[rr] = vzero;
                    out_1[rr] = vzero;
                    out_2[rr] = vzero;
                }
            }
        }
        return;
    }

    // ---- Fast path 4: 3x3 stride=2 pad=1 (3 dx-taps produced per aligned pair!) ----
    if (Ksz == 3 && S == 2 && P == 1) {
        const uint32_t tap_stride_v = c32 * 16u;
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_base = in_v + cg * vecs_per_cg + crop_vec_off;
            for (int32_t dy = -1; dy <= 1; dy++) {
                HVX_Vector *out_m1 = (HVX_Vector *)ah_dst + ((uint32_t)(dy + 1) * 3u * c32 + cg) * 16u;
                HVX_Vector *out_0  = out_m1 + tap_stride_v;
                HVX_Vector *out_p1 = out_0  + tap_stride_v;

                for (uint32_t rr = 0; rr < valid_pairs; rr++) {
                    int32_t iy = (int32_t)(py[rr] * 2u) + dy;
                    if ((uint32_t)iy >= H) {
                        out_m1[rr] = vzero;
                        out_0 [rr] = vzero;
                        out_p1[rr] = vzero;
                    } else {
                        uint32_t ix_h = (uint32_t)pxh[rr] * 2u; // input vector index for (2*ox, 2*ox+1)
                        const HVX_Vector *row_v = src_base + (uint32_t)iy * w_half;
                        HVX_Vector v_prev = (ix_h > 0u) ? row_v[ix_h - 1u] : vzero;
                        HVX_Vector v0     = row_v[ix_h];
                        HVX_Vector v1     = (ix_h + 1u < w_half) ? row_v[ix_h + 1u] : vzero;
                        out_m1[rr] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v_prev, 2), v0);
                        out_0 [rr] = Q6_V_vmux_QVV(q_even, v0, Q6_V_vror_VR(v1, 126));
                        out_p1[rr] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v0, 2), v1);
                    }
                }
                for (uint32_t rr = valid_pairs; rr < 16u; rr++) {
                    out_m1[rr] = vzero;
                    out_0 [rr] = vzero;
                    out_p1[rr] = vzero;
                }
            }
        }
        return;
    }
}

// Store HMX 32x32 FP16 output tile directly in native HMX 2-pixel interleaved layout!
// Zero vdeal, zero pack_two_64b — just fused ReLU + aligned 128B store!
static inline void store_out_tile_native(uint16_t *out_buf, const uint8_t *tile_src,
                                         uint32_t crop_idx, uint32_t n_crops,
                                         uint32_t p0, uint32_t M_per_crop, uint32_t hw_out_pad,
                                         uint32_t ct, uint32_t relu) {
    const HVX_Vector *tv = (const HVX_Vector *)tile_src;
    HVX_Vector *dst_v = (HVX_Vector *)(out_buf + (ct * n_crops + crop_idx) * hw_out_pad * 32u) + (p0 >> 1);
    uint32_t pairs = (M_per_crop > p0) ? ((M_per_crop - p0 + 1u) >> 1) : 0u;
    if (pairs > 16u) pairs = 16u;

    if (relu) {
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t rr = 0; rr < pairs; rr++) {
            HVX_Vector v = tv[rr];
            dst_v[rr] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v, vzero), v, vzero);
        }
    } else {
        for (uint32_t rr = 0; rr < pairs; rr++) {
            dst_v[rr] = tv[rr];
        }
    }
}

static void run_conv2d_batched(const CdspHmxOp *op, const uint16_t *in_override,
                               uint32_t in_n_crops, uint32_t out_n_crops,
                               uint32_t crop_start, uint32_t crop_count, uint32_t dst_crop_base) {
    const uint16_t *in_buf = in_override ? in_override : vtcm_buf_ptr(op->in_buf);
    uint16_t *out_buf      = vtcm_buf_ptr(op->out_buf);
    const uint32_t M_one   = op->out_h * op->out_w;
    const uint32_t hw_pad  = (M_one + 1u) & ~1u;
    const uint32_t Mr_one  = (M_one + 31u) >> 5;
    const uint32_t Mr_tot  = Mr_one * crop_count;
    const uint32_t C_pad   = (op->out_c + 31u) & ~31u;
    const uint32_t Nc      = C_pad >> 5;
    const uint32_t K       = (op->in_c == 1) ? (op->k * op->k) : (op->in_c * op->k * op->k);
    const uint32_t Kt      = (K + 31u) >> 5;

    uint8_t *pool_base = (uint8_t *)VTCM_POOL_BASE;
    uint8_t *out_tile  = (uint8_t *)VTCM_OUT_TILE;
    uint8_t *bias_all  = (uint8_t *)VTCM_BIAS_ADDR;

    // Copy all Nc * 256B bias blocks ONCE per layer
    hvx_copy_aligned(bias_all, (const void *)(uintptr_t)op->bias_ddr_va, Nc * 256u);

    const uint32_t total_wh_tiles = Nc * Kt;

    if (total_wh_tiles <= 320u) {
        // Case A: ALL weights fit in VTCM (<= 640 KB), leaving >= 256 KB for AH tiles!
        // Covers EVERY layer up to 128->256 3x3 with ZERO DDR weight reloads and 1.0x AH pack!
        uint8_t *wh_base = pool_base;
        uint8_t *ah_base = pool_base + total_wh_tiles * 2048u;
        uint32_t mr_chunk = udiv32(VTCM_POOL_TILES - total_wh_tiles, Kt);
        if (mr_chunk == 0) mr_chunk = 1;
        if (mr_chunk > Mr_tot) mr_chunk = Mr_tot;

        hvx_copy_aligned(wh_base, (const void *)(uintptr_t)op->wh_ddr_va, total_wh_tiles * 2048u);

        for (uint32_t rt0 = 0; rt0 < Mr_tot; rt0 += mr_chunk) {
            uint32_t rt_cnt = Mr_tot - rt0;
            if (rt_cnt > mr_chunk) rt_cnt = mr_chunk;

            for (uint32_t r = 0; r < rt_cnt; r++) {
                uint32_t g_rt = rt0 + r;
                uint32_t c_rel = udiv32(g_rt, Mr_one);
                uint32_t l_rt  = g_rt - c_rel * Mr_one;
                pack_ah_block(ah_base + r * Kt * 2048u, in_buf, op,
                              crop_start + c_rel, in_n_crops, l_rt * 32u, M_one);
            }

            for (uint32_t ct = 0; ct < Nc; ct++) {
                const uint8_t *wh_ct = wh_base + ct * Kt * 2048u;
                hmx_set_bias(bias_all + ct * 256u);

                for (uint32_t r = 0; r < rt_cnt; r++) {
                    uint32_t g_rt = rt0 + r;
                    uint32_t c_rel = udiv32(g_rt, Mr_one);
                    uint32_t l_rt  = g_rt - c_rel * Mr_one;
                    const uint8_t *ah_r = ah_base + r * Kt * 2048u;

                    hmx_clear_acc_hf();
                    for (uint32_t kt = 0; kt < Kt; kt += 32u) {
                        uint32_t batch = Kt - kt;
                        if (batch > 32u) batch = 32u;
                        hmx_load_tiles_hf(ah_r + kt * 2048u, wh_ct + kt * 2048u, batch * 2048u - 1u);
                    }
                    hmx_store_acc_hf(out_tile);

                    store_out_tile_native(out_buf, out_tile, dst_crop_base + c_rel, out_n_crops,
                                          l_rt * 32u, M_one, hw_pad, ct, op->relu);
                }
            }
        }
    } else {
        // Case B: Large weight layer (e.g., 256->256 3x3: Nc=8, Kt=72).
        // Stream one ct's weights (Kt * 2KB = 144 KB) into wh_base ONCE from DDR!
        uint8_t *wh_base = pool_base;
        uint8_t *ah_base = pool_base + Kt * 2048u;
        uint32_t mr_chunk = udiv32(VTCM_POOL_TILES - Kt, Kt);
        if (mr_chunk == 0) mr_chunk = 1;

        if (Mr_tot <= mr_chunk) {
            // Subcase B1: ALL AH blocks fit in VTCM -> pack AH ONCE and load WH ONCE!
            for (uint32_t r = 0; r < Mr_tot; r++) {
                uint32_t c_rel = udiv32(r, Mr_one);
                uint32_t l_rt  = r - c_rel * Mr_one;
                pack_ah_block(ah_base + r * Kt * 2048u, in_buf, op,
                              crop_start + c_rel, in_n_crops, l_rt * 32u, M_one);
            }

            for (uint32_t ct = 0; ct < Nc; ct++) {
                hvx_copy_aligned(wh_base,
                                 (const uint8_t *)(uintptr_t)op->wh_ddr_va + ct * Kt * 2048u,
                                 Kt * 2048u);
                hmx_set_bias(bias_all + ct * 256u);

                for (uint32_t r = 0; r < Mr_tot; r++) {
                    uint32_t c_rel = udiv32(r, Mr_one);
                    uint32_t l_rt  = r - c_rel * Mr_one;
                    const uint8_t *ah_r = ah_base + r * Kt * 2048u;

                    hmx_clear_acc_hf();
                    for (uint32_t kt = 0; kt < Kt; kt += 32u) {
                        uint32_t batch = Kt - kt;
                        if (batch > 32u) batch = 32u;
                        hmx_load_tiles_hf(ah_r + kt * 2048u, wh_base + kt * 2048u, batch * 2048u - 1u);
                    }
                    hmx_store_acc_hf(out_tile);

                    store_out_tile_native(out_buf, out_tile, dst_crop_base + c_rel, out_n_crops,
                                          l_rt * 32u, M_one, hw_pad, ct, op->relu);
                }
            }
        } else {
            // Subcase B2: Outer ct (1.0x DDR weight read!), inner rt0 (fast VTCM AH pack)
            for (uint32_t ct = 0; ct < Nc; ct++) {
                hvx_copy_aligned(wh_base,
                                 (const uint8_t *)(uintptr_t)op->wh_ddr_va + ct * Kt * 2048u,
                                 Kt * 2048u);
                hmx_set_bias(bias_all + ct * 256u);

                for (uint32_t rt0 = 0; rt0 < Mr_tot; rt0 += mr_chunk) {
                    uint32_t rt_cnt = Mr_tot - rt0;
                    if (rt_cnt > mr_chunk) rt_cnt = mr_chunk;

                    for (uint32_t r = 0; r < rt_cnt; r++) {
                        uint32_t g_rt = rt0 + r;
                        uint32_t c_rel = udiv32(g_rt, Mr_one);
                        uint32_t l_rt  = g_rt - c_rel * Mr_one;
                        pack_ah_block(ah_base + r * Kt * 2048u, in_buf, op,
                                      crop_start + c_rel, in_n_crops, l_rt * 32u, M_one);
                    }

                    for (uint32_t r = 0; r < rt_cnt; r++) {
                        uint32_t g_rt = rt0 + r;
                        uint32_t c_rel = udiv32(g_rt, Mr_one);
                        uint32_t l_rt  = g_rt - c_rel * Mr_one;
                        const uint8_t *ah_r = ah_base + r * Kt * 2048u;

                        hmx_clear_acc_hf();
                        for (uint32_t kt = 0; kt < Kt; kt += 32u) {
                            uint32_t batch = Kt - kt;
                            if (batch > 32u) batch = 32u;
                            hmx_load_tiles_hf(ah_r + kt * 2048u, wh_base + kt * 2048u, batch * 2048u - 1u);
                        }
                        hmx_store_acc_hf(out_tile);

                        store_out_tile_native(out_buf, out_tile, dst_crop_base + c_rel, out_n_crops,
                                              l_rt * 32u, M_one, hw_pad, ct, op->relu);
                    }
                }
            }
        }
    }
}

static inline HVX_Vector fp16_to_sortable(HVX_Vector v) {
    HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector mask  = Q6_Vh_vsplat_R(0x7fff);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(vzero, v), Q6_V_vxor_VV(v, mask), v);
}

// MaxPool2x2 directly on native HMX 2-pixel interleaved VTCM layout (aligned 128B loads!)
static void run_maxpool2x2_crop(const CdspHmxOp *op, uint32_t out_n_crops, uint32_t dst_crop_idx) {
    const HVX_Vector *in_v  = (const HVX_Vector *)vtcm_buf_ptr(op->in_buf);
    HVX_Vector *out_v       = (HVX_Vector *)vtcm_buf_ptr(op->out_buf);
    const uint32_t IH = op->in_h, IW = op->in_w, OH = op->out_h, OW = op->out_w;
    const uint32_t iw_half  = IW >> 1;
    const uint32_t ow_half  = OW >> 1;
    const uint32_t in_vecs  = ((IH * IW + 1u) & ~1u) >> 1;
    const uint32_t out_vecs = ((OH * OW + 1u) & ~1u) >> 1;
    const uint32_t c32      = ((op->in_c + 31u) & ~31u) >> 5;
    const HVX_VectorPred q_even = Q6_Q_vcmp_eq_VhVh(Q6_V_vsplat_R(0xffff0000u), Q6_V_vzero());

    for (uint32_t cg = 0; cg < c32; cg++) {
        const HVX_Vector *src_blk = in_v + cg * in_vecs;
        HVX_Vector *dst_blk       = out_v + (cg * out_n_crops + dst_crop_idx) * out_vecs;
        for (uint32_t oy = 0; oy < OH; oy++) {
            uint32_t iy0 = oy * 2u;
            uint32_t iy1 = (iy0 + 1u < IH) ? (iy0 + 1u) : iy0;
            const HVX_Vector *r0 = src_blk + iy0 * iw_half;
            const HVX_Vector *r1 = src_blk + iy1 * iw_half;
            HVX_Vector *dr       = dst_blk + oy * ow_half;
            for (uint32_t oxh = 0; oxh < ow_half; oxh++) {
                uint32_t ix = oxh * 2u;
                // Pair A: input pixels (2*ox, 2*ox+1) -> vertical max then horizontal max in even halfwords
                HVX_Vector va = Q6_Vh_vmax_VhVh(fp16_to_sortable(r0[ix]), fp16_to_sortable(r1[ix]));
                HVX_Vector ma = fp16_to_sortable(Q6_Vh_vmax_VhVh(va, Q6_V_vror_VR(va, 2)));
                // Pair B: input pixels (2*(ox+1), 2*(ox+1)+1) -> even halfwords
                HVX_Vector vb = Q6_Vh_vmax_VhVh(fp16_to_sortable(r0[ix + 1u]), fp16_to_sortable(r1[ix + 1u]));
                HVX_Vector mb = fp16_to_sortable(Q6_Vh_vmax_VhVh(vb, Q6_V_vror_VR(vb, 2)));
                dr[oxh] = Q6_V_vmux_QVV(q_even, ma, Q6_V_vror_VR(mb, 126));
            }
        }
    }
}

static void run_add_relu_batched(const CdspHmxOp *op, uint32_t n_crops) {
    const HVX_Vector *a = (const HVX_Vector *)vtcm_buf_ptr(op->in_buf);
    const HVX_Vector *b = (const HVX_Vector *)vtcm_buf_ptr(op->in_buf2);
    HVX_Vector *o       = (HVX_Vector *)vtcm_buf_ptr(op->out_buf);
    const uint32_t C_pad = (op->out_c + 31u) & ~31u;
    const uint32_t hw_pad = (op->out_h * op->out_w + 1u) & ~1u;
    const uint32_t nvecs = (n_crops * hw_pad * C_pad) >> 6;
    const HVX_Vector vzero = Q6_V_vzero();

    for (uint32_t i = 0; i < nvecs; i++) {
        HVX_Vector sum = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i], b[i]));
        if (op->relu) {
            sum = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(sum, vzero), sum, vzero);
        }
        o[i] = sum;
    }
}

// Fast aligned 128B HVX VTCM->DDR output write in native HMX layout [n_crops][Nc][hw_pad/2][64 u16].
// ARM64 unpacks directly to NCHW FP32 in <0.15ms, eliminating scalar DDR writes on CDSP!
static void write_output_native_batched(uint8_t *dst_ddr, const uint16_t *src_vtcm,
                                        uint32_t n_crops, uint32_t out_c, uint32_t oh, uint32_t ow) {
    const uint32_t Nc = ((out_c + 31u) & ~31u) >> 5;
    const uint32_t hw_pad = (oh * ow + 1u) & ~1u;
    const uint32_t cg_crop_bytes = hw_pad * 64u;
    for (uint32_t crop = 0; crop < n_crops; crop++) {
        for (uint32_t cg = 0; cg < Nc; cg++) {
            const uint8_t *sp = (const uint8_t *)src_vtcm + (cg * n_crops + crop) * cg_crop_bytes;
            uint8_t *dp = dst_ddr + (crop * Nc + cg) * cg_crop_bytes;
            hvx_copy_aligned(dp, sp, cg_crop_bytes);
        }
    }
}

static int run_model(const CdspHmxCtrl *ctrl) {
    if (ctrl->model_slot >= CDSP_HMX_MAX_SLOTS) return -10;
    const CdspHmxModelDesc *desc =
        (const CdspHmxModelDesc *)(uintptr_t)(CDSP_DDR_BASE + CDSP_DESC_OFF + ctrl->model_slot * sizeof(CdspHmxModelDesc));
    dcache_inv(desc, sizeof(CdspHmxModelDesc));
    if (desc->magic != CDSP_MODEL_DESC_MAGIC || desc->num_ops == 0 || desc->num_ops > CDSP_HMX_MAX_OPS) {
        return -11;
    }

    const uint32_t in_crop_bytes = desc->in_h * desc->in_w * 2u;
    const uint32_t out_nc        = ((desc->out_c + 31u) & ~31u) >> 5;
    const uint32_t out_hw_pad    = (desc->out_h * desc->out_w + 1u) & ~1u;
    const uint32_t out_raw_crop  = out_nc * out_hw_pad * 64u;
    const uint32_t n_crops       = ctrl->n_crops;

    dcache_inv((const void *)(uintptr_t)ctrl->in_ddr_va, n_crops * in_crop_bytes);

    static uint32_t s_slot_gen[CDSP_HMX_MAX_SLOTS] = {0, 0};
    uint32_t req_gen = ctrl->reserved[0];
    if (req_gen != s_slot_gen[ctrl->model_slot]) {
        uint32_t w_base = (ctrl->model_slot == 0) ? (CDSP_DDR_BASE + CDSP_SLOT0_OFF) : (CDSP_DDR_BASE + CDSP_SLOT1_OFF);
        uint32_t w_size = (ctrl->model_slot == 0) ? CDSP_SLOT0_SIZE : CDSP_SLOT1_SIZE;
        dcache_inv((const void *)(uintptr_t)w_base, w_size);
        s_slot_gen[ctrl->model_slot] = req_gen;
    }

    int can_batch_at_2 = 0;
    if (n_crops > 1 && desc->num_ops >= 3 &&
        desc->ops[0].type == CDSP_OP_CONV2D &&
        (desc->ops[1].type == CDSP_OP_MAXPOOL2X2 || desc->ops[1].type == CDSP_OP_CONV2D)) {
        uint32_t op1_c_pad = (desc->ops[1].out_c + 31u) & ~31u;
        uint32_t op1_hw_pad = (desc->ops[1].out_h * desc->ops[1].out_w + 1u) & ~1u;
        uint32_t op1_batched_bytes = n_crops * op1_hw_pad * op1_c_pad * 2u;
        if (op1_batched_bytes <= 0x142000u) {
            can_batch_at_2 = 1;
            for (uint32_t oi = 2; oi < desc->num_ops; oi++) {
                const CdspHmxOp *op = &desc->ops[oi];
                uint32_t cp = (op->out_c + 31u) & ~31u;
                uint32_t hp = (op->out_h * op->out_w + 1u) & ~1u;
                uint32_t bsz = n_crops * hp * cp * 2u;
                uint32_t cap = (op->out_buf == 2) ? 0x096000u : 0x142000u;
                if (bsz > cap) { can_batch_at_2 = 0; break; }
            }
        }
    }

    if (can_batch_at_2) {
        for (uint32_t crop = 0; crop < n_crops; crop++) {
            const uint16_t *in_src = (const uint16_t *)(uintptr_t)(ctrl->in_ddr_va + crop * in_crop_bytes);
            // Read op0 grayscale input directly from L1D-cached DDR (20x faster than scalar VTCM reads!)
            run_conv2d_batched(&desc->ops[0], in_src, 1, 1, 0, 1, 0);
            if (desc->ops[1].type == CDSP_OP_MAXPOOL2X2) {
                run_maxpool2x2_crop(&desc->ops[1], n_crops, crop);
            } else {
                run_conv2d_batched(&desc->ops[1], 0, 1, n_crops, 0, 1, crop);
            }
        }
        for (uint32_t oi = 2; oi < desc->num_ops; oi++) {
            const CdspHmxOp *op = &desc->ops[oi];
            if (op->type == CDSP_OP_CONV2D) {
                run_conv2d_batched(op, 0, n_crops, n_crops, 0, n_crops, 0);
            } else if (op->type == CDSP_OP_ADD_RELU) {
                run_add_relu_batched(op, n_crops);
            } else {
                return -12;
            }
        }
        write_output_native_batched((uint8_t *)(uintptr_t)ctrl->out_ddr_va,
                                    vtcm_buf_ptr(desc->out_buf), n_crops,
                                    desc->out_c, desc->out_h, desc->out_w);
    } else {
        for (uint32_t crop = 0; crop < n_crops; crop++) {
            const uint16_t *in_src = (const uint16_t *)(uintptr_t)(ctrl->in_ddr_va + crop * in_crop_bytes);
            for (uint32_t oi = 0; oi < desc->num_ops; oi++) {
                const CdspHmxOp *op = &desc->ops[oi];
                if (op->type == CDSP_OP_CONV2D) {
                    run_conv2d_batched(op, (oi == 0) ? in_src : 0, 1, 1, 0, 1, 0);
                } else if (op->type == CDSP_OP_MAXPOOL2X2) {
                    run_maxpool2x2_crop(op, 1, 0);
                } else if (op->type == CDSP_OP_ADD_RELU) {
                    run_add_relu_batched(op, 1);
                } else {
                    return -12;
                }
            }
            write_output_native_batched((uint8_t *)(uintptr_t)(ctrl->out_ddr_va + crop * out_raw_crop),
                                        vtcm_buf_ptr(desc->out_buf), 1,
                                        desc->out_c, desc->out_h, desc->out_w);
        }
    }

    dcache_clean((const void *)(uintptr_t)ctrl->out_ddr_va, n_crops * out_raw_crop);
    return 0;
}

extern void _orig_flops(void);

__attribute__((section(".text.entry")))
void _hmx_entry(void) {
    volatile CdspHmxCtrl *ctrl = (volatile CdspHmxCtrl *)CDSP_HMX_CTRL_UNCACHED;
    if (ctrl->magic != CDSP_HMX_REQ_MAGIC) {
        _orig_flops();
        return;
    }

    uint64_t t0 = read_qtimer();
    int rc = hmx_ensure_power_on();

    uint32_t ssr_save = read_ssr();
    if (rc == 0) {
        // htid 4 (CDSP Operations main) has XE=0 at boot; htid 3 (Gazenet eye tracking) owns XA=3!
        // Use XA=0 (owned by htid 0, which is 100% asleep while htid 4 holds the sh[2] ops lock)
        // so we NEVER collide with concurrent Gazenet eye tracking!
        uint32_t ssr = (ssr_save & (1u << 31))
            ? (ssr_save | (1u << 26))
            : ((ssr_save & ~(7u << 27)) | (1u << 31) | (0u << 27) | (1u << 26));
        __asm__ volatile("ssr = %0; isync" :: "r"(ssr));

        if (ctrl->cmd == CDSP_HMX_CMD_PING) {
            rc = 0;
        } else if (ctrl->cmd == CDSP_HMX_CMD_RUN_MODEL) {
            CdspHmxCtrl local_ctrl;
            local_ctrl.model_slot  = ctrl->model_slot;
            local_ctrl.n_crops     = ctrl->n_crops;
            local_ctrl.in_ddr_va   = ctrl->in_ddr_va;
            local_ctrl.out_ddr_va  = ctrl->out_ddr_va;
            local_ctrl.reserved[0] = ctrl->reserved[0];
            rc = run_model(&local_ctrl);
        } else {
            rc = -3;
        }

        __asm__ volatile("ssr = %0; isync" :: "r"(ssr_save));
    }

    uint64_t t1 = read_qtimer();
    uint32_t dt = (uint32_t)(t1 - t0);
    ctrl->proto_ver   = CDSP_HMX_PROTO_VER;
    ctrl->status      = (uint32_t)rc;
    ctrl->elapsed_us  = (uint32_t)(((uint64_t)dt * 3413u) >> 16);
    ctrl->hmx_cbcr    = *(volatile uint32_t *)0x323481a0;
    ctrl->pll_mode    = *(volatile uint32_t *)0x32341000;
    ctrl->magic       = CDSP_HMX_ACK_MAGIC;
    __asm__ volatile("barrier");
}
