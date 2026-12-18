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

// ---- Lower 6.93 MB of 8 MB VTCM (0x31000000 .. 0x316f0000) ----
// Completely below Valve Gazenet eye tracking (0x31700000 .. 0x31776600, 64 KB guard band),
// and mutually exclusive with K2v3 controller tracking via the atomic sh[2] function lock!
// Note: HMX mxmem instructions cannot cross the 4 MB TLB boundary at 0x31400000, so
// WH_SLOT[0..1] and AH_POOL reside strictly inside TLB[9] (0x31400000 .. 0x316f0000).
#define VTCM_BUF0_ADDR     0x31000000u  // 1.26 MB (0x142000): fits 1x(128x160x32), 2x(64x80x64), 4x(48x48x32)
#define VTCM_BUF1_ADDR     0x31142000u  // 1.26 MB (0x142000)
#define VTCM_BUF2_ADDR     0x31284000u  // 600 KB  (0x096000): fits 4x(48x48x32)=576KB batched skip!
#define VTCM_OUT_TILE0     0x3131a000u  // 2048 B  (double-buffered HMX output tile 0)
#define VTCM_OUT_TILE1     0x3131a800u  // 2048 B  (double-buffered HMX output tile 1)
#define VTCM_STATIC_BIAS0  0x3131b000u  // 2048 B  (op0 bias)
#define VTCM_STATIC_BIAS1  0x3131b800u  // 2048 B  (op1 bias)
#define VTCM_STATIC_WH0    0x3131c000u  // 16 KB   (op0 resident weights, 8 tiles max)
#define VTCM_STATIC_WH1    0x31320000u  // 256 KB  (op1 resident weights, 128 tiles max)
#define VTCM_BIAS_RING     0x31360000u  // 192 KB  (96 ops x 2048B non-overlapping bias ring; ends 0x31390000)
#define VTCM_WH_RING_BASE  0x31400000u  // 2.66 MB (1360 x 2048B continuous lookahead WH ring inside TLB[9])
#define VTCM_WH_RING_TILES 1360u
#define VTCM_AH_POOL_ADDR  0x316a8000u  // 288 KB  (144 x 2048B AH pack pool inside TLB[9]; ends 0x316f0000)
#define VTCM_AH_POOL_TILES 144u
#define VTCM_POOL_BASE     0x31400000u  // Fallback full TLB[9] pool (1504 tiles)
#define VTCM_POOL_TILES    1504u

// Valve CDSP firmware worker dispatch registers (uncached r21 = 0xf0b12000)
// htid 1 (XA=1) and htid 2 (XA=2) sleep at 0x87000e80 wait(r0) and execute callr(*(r21+24)) on resume(6).
// htid 0 (XA=0) stays asleep (htid 4 borrows XA=0 + XE2=1); htid 3 (Gazenet, XA=3) is NEVER touched!
#define VALVE_WORKER_FNID_ADDR  0xf0b12000u
#define VALVE_WORKER_FPTR_ADDR  0xf0b12018u

static inline uint32_t read_htid(void) { uint32_t v; __asm__ volatile("%0 = htid" : "=r"(v)); return v; }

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

// Fast 2-cycle unsigned division by precomputed reciprocal (exact for all n < 2^31, d >= 1)
static inline uint32_t fast_rcp32(uint32_t d) {
    return (d <= 1u) ? 0u : (udiv32(0xffffffffu, d) + 1u);
}
static inline uint32_t fast_div32(uint32_t n, uint32_t d, uint32_t rcp) {
    if (d <= 1u) return n;
    uint32_t q = (uint32_t)(((uint64_t)n * rcp) >> 32);
    if (q * d + d <= n) q++;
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
static __attribute__((noinline)) void pack_ah_block(uint8_t *ah_dst, const uint16_t *in_buf,
                          const CdspHmxOp *op, uint32_t crop_idx, uint32_t n_crops,
                          uint32_t p0, uint32_t M_per_crop, uint32_t ow_rcp) {
    const uint32_t H = op->in_h, W = op->in_w, C = op->in_c;
    const uint32_t OW = op->out_w;
    const uint32_t Ksz = op->k, S = op->stride, P = op->pad;
    const HVX_Vector vzero = Q6_V_vzero();
    // Predicate true on even halfwords (0, 2, 4, ..., 62), false on odd halfwords (1, 3, ..., 63)
    const HVX_VectorPred q_even = Q6_Q_vcmp_eq_VhVh(Q6_V_vsplat_R(0xffff0000u), vzero);

    // ---- Layer 0: C == 1 (3x3 stride=1 pad=1, grayscale FP16 input in L1D-cached DDR) ----
    // Optimized row-based 2-way unrolled HVX vlalign assembly (zero stack buffer, branchless interior).
    if (C == 1) {
        HVX_Vector *out_v = (HVX_Vector *)ah_dst;
        uint32_t y_cur = fast_div32(p0, OW, ow_rcp), x_cur = p0 - y_cur * OW;
        const int fast_row = (Ksz == 3 && S == 1 && P == 1 && (x_cur + 32u <= OW) && (p0 + 32u <= M_per_crop));

        if (fast_row) {
            static const uint16_t kZeroRow[36] = {0};
            const uint16_t *r0_base = (y_cur > 0u)      ? (in_buf + (y_cur - 1u) * W + x_cur) : (kZeroRow + 2);
            const uint16_t *r1_base =                      in_buf +  y_cur       * W + x_cur;
            const uint16_t *r2_base = (y_cur + 1u < H)  ? (in_buf + (y_cur + 1u) * W + x_cur) : (kZeroRow + 2);
            const int has_left  = (x_cur > 0u);
            const int has_right = (x_cur + 32u < W);

            if (has_left && has_right) {
                // 100% branchless interior fast path (hardware loop pipelined!)
                for (uint32_t rr = 0; rr < 16u; rr += 2u) {
                    const uint16_t *p0a = r0_base + rr * 2u;
                    const uint16_t *p1a = r1_base + rr * 2u;
                    const uint16_t *p2a = r2_base + rr * 2u;
                    HVX_Vector vA = vzero, vB = vzero;
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p2a[2] << 16) | p2a[1]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p2a[4] << 16) | p2a[3]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p2a[1] << 16) | p2a[0]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p2a[3] << 16) | p2a[2]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p2a[0] << 16) | p2a[-1]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p2a[2] << 16) | p2a[1]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p1a[2] << 16) | p1a[1]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p1a[4] << 16) | p1a[3]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p1a[1] << 16) | p1a[0]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p1a[3] << 16) | p1a[2]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p1a[0] << 16) | p1a[-1]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p1a[2] << 16) | p1a[1]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p0a[2] << 16) | p0a[1]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p0a[4] << 16) | p0a[3]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p0a[1] << 16) | p0a[0]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p0a[3] << 16) | p0a[2]), 4);
                    vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(((uint32_t)p0a[0] << 16) | p0a[-1]), 4);
                    vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(((uint32_t)p0a[2] << 16) | p0a[1]), 4);
                    out_v[rr + 0u] = vA;
                    out_v[rr + 1u] = vB;
                }
                return;
            }

            for (uint32_t rr = 0; rr < 16u; rr += 2u) {
                uint32_t wA[9], wB[9];
                // Pair A (rr)
                {
                    uint32_t ox = rr * 2u;
                    const uint16_t *p0a = r0_base + ox;
                    const uint16_t *p1a = r1_base + ox;
                    const uint16_t *p2a = r2_base + ox;
                    uint16_t a0 = (rr == 0u && !has_left) ? 0u : p0a[-1];
                    uint16_t b0 = (rr == 0u && !has_left) ? 0u : p1a[-1];
                    uint16_t c0 = (rr == 0u && !has_left) ? 0u : p2a[-1];
                    wA[0] = ((uint32_t)p0a[0] << 16) | a0;
                    wA[1] = ((uint32_t)p0a[1] << 16) | p0a[0];
                    wA[2] = ((uint32_t)p0a[2] << 16) | p0a[1];
                    wA[3] = ((uint32_t)p1a[0] << 16) | b0;
                    wA[4] = ((uint32_t)p1a[1] << 16) | p1a[0];
                    wA[5] = ((uint32_t)p1a[2] << 16) | p1a[1];
                    wA[6] = ((uint32_t)p2a[0] << 16) | c0;
                    wA[7] = ((uint32_t)p2a[1] << 16) | p2a[0];
                    wA[8] = ((uint32_t)p2a[2] << 16) | p2a[1];
                }
                // Pair B (rr + 1)
                {
                    uint32_t ox = (rr + 1u) * 2u;
                    const uint16_t *p0b = r0_base + ox;
                    const uint16_t *p1b = r1_base + ox;
                    const uint16_t *p2b = r2_base + ox;
                    uint16_t a3 = (rr == 14u && !has_right) ? 0u : p0b[2];
                    uint16_t b3 = (rr == 14u && !has_right) ? 0u : p1b[2];
                    uint16_t c3 = (rr == 14u && !has_right) ? 0u : p2b[2];
                    wB[0] = ((uint32_t)p0b[0] << 16) | p0b[-1];
                    wB[1] = ((uint32_t)p0b[1] << 16) | p0b[0];
                    wB[2] = ((uint32_t)a3     << 16) | p0b[1];
                    wB[3] = ((uint32_t)p1b[0] << 16) | p1b[-1];
                    wB[4] = ((uint32_t)p1b[1] << 16) | p1b[0];
                    wB[5] = ((uint32_t)b3     << 16) | p1b[1];
                    wB[6] = ((uint32_t)p2b[0] << 16) | p2b[-1];
                    wB[7] = ((uint32_t)p2b[1] << 16) | p2b[0];
                    wB[8] = ((uint32_t)c3     << 16) | p2b[1];
                }
                HVX_Vector vA = vzero, vB = vzero;
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[8]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[8]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[7]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[7]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[6]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[6]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[5]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[5]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[4]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[4]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[3]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[3]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[2]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[2]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[1]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[1]), 4);
                vA = Q6_V_vlalign_VVI(vA, Q6_V_vsplat_R(wA[0]), 4);
                vB = Q6_V_vlalign_VVI(vB, Q6_V_vsplat_R(wB[0]), 4);
                out_v[rr + 0u] = vA;
                out_v[rr + 1u] = vB;
            }
            return;
        }

        for (uint32_t rr = 0; rr < 16; rr++) {
            uint32_t pe = p0 + rr * 2;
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
            HVX_Vector v = vzero;
            for (int k = 8; k >= 0; k--) {
                uint32_t w = ((uint32_t)o_arr[k] << 16) | e_arr[k];
                v = Q6_V_vlalign_VVI(v, Q6_V_vsplat_R(w), 4);
            }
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

    uint32_t valid_pairs = (M_per_crop > p0) ? ((M_per_crop - p0 + 1u) >> 1) : 0u;
    if (valid_pairs > 16u) valid_pairs = 16u;
    const uint32_t ow_half = OW >> 1;
    const uint32_t y0_init = fast_div32(p0 >> 1, ow_half, ow_rcp);
    const uint32_t xh0_init = (p0 >> 1) - y0_init * ow_half;

    // ---- Fast path 3: 3x3 stride=1 pad=1 (sliding-window row runs: 1 load + 2 vror + 1 vmux per pair!) ----
    if (Ksz == 3 && S == 1 && P == 1) {
        const uint32_t tap_stride_v = c32 * 16u;
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_base = in_v + cg * vecs_per_cg + crop_vec_off;
            for (int32_t dy = -1; dy <= 1; dy++) {
                HVX_Vector *out_m1 = (HVX_Vector *)ah_dst + ((uint32_t)(dy + 1) * 3u * c32 + cg) * 16u;
                HVX_Vector *out_0  = out_m1 + tap_stride_v;
                HVX_Vector *out_p1 = out_0  + tap_stride_v;

                uint32_t rr = 0;
                uint32_t ry = y0_init;
                uint32_t rxh = xh0_init;
                while (rr < valid_pairs) {
                    uint32_t run = valid_pairs - rr;
                    uint32_t rem_row = ow_half - rxh;
                    if (run > rem_row) run = rem_row;
                    int32_t iy = (int32_t)ry + dy;
                    if ((uint32_t)iy >= H) {
                        for (uint32_t k = 0; k < run; k++) {
                            out_m1[rr + k] = vzero;
                            out_0 [rr + k] = vzero;
                            out_p1[rr + k] = vzero;
                        }
                    } else {
                        const HVX_Vector *row_v = src_base + (uint32_t)iy * w_half;
                        HVX_Vector v_prev = (rxh > 0u) ? row_v[rxh - 1u] : vzero;
                        HVX_Vector v_cur  = row_v[rxh];
                        HVX_Vector v_cur_l2 = Q6_V_vror_VR(v_cur, 126);
                        HVX_Vector v_left = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v_prev, 2), v_cur_l2);
                        for (uint32_t k = 0; k < run; k++) {
                            uint32_t xh_next = rxh + k + 1u;
                            HVX_Vector v_next = (xh_next < w_half) ? row_v[xh_next] : vzero;
                            HVX_Vector v_next_l2 = Q6_V_vror_VR(v_next, 126);
                            HVX_Vector v_right = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v_cur, 2), v_next_l2);
                            out_m1[rr + k] = v_left;
                            out_0 [rr + k] = v_cur;
                            out_p1[rr + k] = v_right;
                            v_left = v_right;
                            v_cur  = v_next;
                        }
                    }
                    rr += run;
                    rxh = 0;
                    ry++;
                }
                for (; rr < 16u; rr++) {
                    out_m1[rr] = vzero;
                    out_0 [rr] = vzero;
                    out_p1[rr] = vzero;
                }
            }
        }
        return;
    }

    // ---- Fast path 4: 3x3 stride=2 pad=1 (sliding-window row runs: 2 loads per pair!) ----
    if (Ksz == 3 && S == 2 && P == 1) {
        const uint32_t tap_stride_v = c32 * 16u;
        for (uint32_t cg = 0; cg < c32; cg++) {
            const HVX_Vector *src_base = in_v + cg * vecs_per_cg + crop_vec_off;
            for (int32_t dy = -1; dy <= 1; dy++) {
                HVX_Vector *out_m1 = (HVX_Vector *)ah_dst + ((uint32_t)(dy + 1) * 3u * c32 + cg) * 16u;
                HVX_Vector *out_0  = out_m1 + tap_stride_v;
                HVX_Vector *out_p1 = out_0  + tap_stride_v;

                uint32_t rr = 0;
                uint32_t ry = y0_init;
                uint32_t rxh = xh0_init;
                while (rr < valid_pairs) {
                    uint32_t run = valid_pairs - rr;
                    uint32_t rem_row = ow_half - rxh;
                    if (run > rem_row) run = rem_row;
                    int32_t iy = (int32_t)(ry * 2u) + dy;
                    if ((uint32_t)iy >= H) {
                        for (uint32_t k = 0; k < run; k++) {
                            out_m1[rr + k] = vzero;
                            out_0 [rr + k] = vzero;
                            out_p1[rr + k] = vzero;
                        }
                    } else {
                        const HVX_Vector *row_v = src_base + (uint32_t)iy * w_half;
                        uint32_t ix_h = rxh * 2u;
                        HVX_Vector v_prev = (ix_h > 0u) ? row_v[ix_h - 1u] : vzero;
                        for (uint32_t k = 0; k < run; k++) {
                            HVX_Vector v0 = row_v[ix_h];
                            HVX_Vector v1 = (ix_h + 1u < w_half) ? row_v[ix_h + 1u] : vzero;
                            out_m1[rr + k] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v_prev, 2), v0);
                            out_0 [rr + k] = Q6_V_vmux_QVV(q_even, v0, Q6_V_vror_VR(v1, 126));
                            out_p1[rr + k] = Q6_V_vmux_QVV(q_even, Q6_V_vror_VR(v0, 2), v1);
                            v_prev = v1;
                            ix_h += 2u;
                        }
                    }
                    rr += run;
                    rxh = 0;
                    ry++;
                }
                for (; rr < 16u; rr++) {
                    out_m1[rr] = vzero;
                    out_0 [rr] = vzero;
                    out_p1[rr] = vzero;
                }
            }
        }
        return;
    }

    // Precompute (y, x_half) for remaining less-frequent kernels (1x1 s2, 3x3 s1 p0)
    uint16_t py[16], pxh[16];
    uint32_t y_cur = y0_init;
    uint32_t xh_cur = xh0_init;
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
        uint32_t rr = 0;
        for (; rr + 3u < pairs; rr += 4u) {
            HVX_Vector v0 = tv[rr + 0u], v1 = tv[rr + 1u], v2 = tv[rr + 2u], v3 = tv[rr + 3u];
            dst_v[rr + 0u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v0, vzero), v0, vzero);
            dst_v[rr + 1u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v1, vzero), v1, vzero);
            dst_v[rr + 2u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v2, vzero), v2, vzero);
            dst_v[rr + 3u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v3, vzero), v3, vzero);
        }
        for (; rr < pairs; rr++) {
            HVX_Vector v = tv[rr];
            dst_v[rr] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(v, vzero), v, vzero);
        }
    } else {
        uint32_t rr = 0;
        for (; rr + 3u < pairs; rr += 4u) {
            HVX_Vector v0 = tv[rr + 0u], v1 = tv[rr + 1u], v2 = tv[rr + 2u], v3 = tv[rr + 3u];
            dst_v[rr + 0u] = v0; dst_v[rr + 1u] = v1;
            dst_v[rr + 2u] = v2; dst_v[rr + 3u] = v3;
        }
        for (; rr < pairs; rr++) {
            dst_v[rr] = tv[rr];
        }
    }
}

static inline HVX_Vector fp16_to_sortable(HVX_Vector v) {
    HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector mask  = Q6_Vh_vsplat_R(0x7fff);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(vzero, v), Q6_V_vxor_VV(v, mask), v);
}

// Single-row MaxPool2x2 worker helper (called in parallel by htid 4, 1, 2)
static void maxpool2x2_row(const CdspHmxOp *op, uint32_t out_n_crops, uint32_t dst_crop_idx, uint32_t oy) {
    const HVX_Vector *in_v  = (const HVX_Vector *)vtcm_buf_ptr(op->in_buf);
    HVX_Vector *out_v       = (HVX_Vector *)vtcm_buf_ptr(op->out_buf);
    const uint32_t IH = op->in_h, IW = op->in_w, OH = op->out_h, OW = op->out_w;
    const uint32_t iw_half  = IW >> 1;
    const uint32_t ow_half  = OW >> 1;
    const uint32_t in_vecs  = ((IH * IW + 1u) & ~1u) >> 1;
    const uint32_t out_vecs = ((OH * OW + 1u) & ~1u) >> 1;
    const uint32_t c32      = ((op->in_c + 31u) & ~31u) >> 5;
    const HVX_VectorPred q_even = Q6_Q_vcmp_eq_VhVh(Q6_V_vsplat_R(0xffff0000u), Q6_V_vzero());
    const uint32_t iy0 = oy * 2u;
    const uint32_t iy1 = (iy0 + 1u < IH) ? (iy0 + 1u) : iy0;

    for (uint32_t cg = 0; cg < c32; cg++) {
        const HVX_Vector *src_blk = in_v + cg * in_vecs;
        HVX_Vector *dst_blk       = out_v + (cg * out_n_crops + dst_crop_idx) * out_vecs;
        const HVX_Vector *r0 = src_blk + iy0 * iw_half;
        const HVX_Vector *r1 = src_blk + iy1 * iw_half;
        HVX_Vector *dr       = dst_blk + oy * ow_half;
        if (op->relu) {
            for (uint32_t oxh = 0; oxh < ow_half; oxh++) {
                uint32_t ix = oxh * 2u;
                HVX_Vector va = Q6_Vh_vmax_VhVh(r0[ix], r1[ix]);
                HVX_Vector ma = Q6_Vh_vmax_VhVh(va, Q6_V_vror_VR(va, 2));
                HVX_Vector vb = Q6_Vh_vmax_VhVh(r0[ix + 1u], r1[ix + 1u]);
                HVX_Vector mb = Q6_Vh_vmax_VhVh(vb, Q6_V_vror_VR(vb, 2));
                dr[oxh] = Q6_V_vmux_QVV(q_even, ma, Q6_V_vror_VR(mb, 126));
            }
        } else {
            for (uint32_t oxh = 0; oxh < ow_half; oxh++) {
                uint32_t ix = oxh * 2u;
                HVX_Vector va = Q6_Vh_vmax_VhVh(fp16_to_sortable(r0[ix]), fp16_to_sortable(r1[ix]));
                HVX_Vector ma = fp16_to_sortable(Q6_Vh_vmax_VhVh(va, Q6_V_vror_VR(va, 2)));
                HVX_Vector vb = Q6_Vh_vmax_VhVh(fp16_to_sortable(r0[ix + 1u]), fp16_to_sortable(r1[ix + 1u]));
                HVX_Vector mb = fp16_to_sortable(Q6_Vh_vmax_VhVh(vb, Q6_V_vror_VR(vb, 2)));
                dr[oxh] = Q6_V_vmux_QVV(q_even, ma, Q6_V_vror_VR(mb, 126));
            }
        }
    }
}

// Chunked Add+ReLU worker helper (called in parallel by htid 4, 1, 2)
static void add_relu_range(const CdspHmxOp *op, uint32_t start, uint32_t end) {
    const HVX_Vector *a = (const HVX_Vector *)vtcm_buf_ptr(op->in_buf);
    const HVX_Vector *b = (const HVX_Vector *)vtcm_buf_ptr(op->in_buf2);
    HVX_Vector *o       = (HVX_Vector *)vtcm_buf_ptr(op->out_buf);
    const HVX_Vector vzero = Q6_V_vzero();
    uint32_t i = start;
    if (op->relu) {
        for (; i + 3u < end; i += 4u) {
            HVX_Vector s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 0u], b[i + 0u]));
            HVX_Vector s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 1u], b[i + 1u]));
            HVX_Vector s2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 2u], b[i + 2u]));
            HVX_Vector s3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 3u], b[i + 3u]));
            o[i + 0u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(s0, vzero), s0, vzero);
            o[i + 1u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(s1, vzero), s1, vzero);
            o[i + 2u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(s2, vzero), s2, vzero);
            o[i + 3u] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(s3, vzero), s3, vzero);
        }
        for (; i < end; i++) {
            HVX_Vector sum = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i], b[i]));
            o[i] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(sum, vzero), sum, vzero);
        }
    } else {
        for (; i + 3u < end; i += 4u) {
            o[i + 0u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 0u], b[i + 0u]));
            o[i + 1u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 1u], b[i + 1u]));
            o[i + 2u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 2u], b[i + 2u]));
            o[i + 3u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i + 3u], b[i + 3u]));
        }
        for (; i < end; i++) {
            o[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a[i], b[i]));
        }
    }
}

// ---- Multi-Threaded SMT Worker Pool (htid 4 = XA0+HMX, htid 1 = XA1, htid 2 = XA2+DDR Prefetch) ----
enum MtTaskKind {
    MT_TASK_NONE     = 0,
    MT_TASK_PACK_AH  = 1,
    MT_TASK_MAXPOOL  = 2,
    MT_TASK_ADD_RELU = 3,
};

typedef struct PfJob {
    uint32_t wh_src_va;
    uint32_t wh_tiles;
    uint32_t bias_src_va;
    uint32_t bias_bytes;
    uint8_t *wh_vtcm;
    uint8_t *bias_vtcm;
    uint32_t end_virt;
} PfJob;

typedef struct MtState {
    volatile uint32_t awake_mask;
    volatile uint32_t exit_req;
    volatile uint32_t exited_mask;

    // Separate generation counters for w1 (htid 1) and w2 (htid 2) -> zero race possible!
    volatile uint32_t w1_task_gen;
    volatile uint32_t w1_done_gen;
    volatile uint32_t w2_task_gen;
    volatile uint32_t w2_done_gen;

    volatile uint32_t task_kind;
    volatile uint32_t work_next;
    volatile uint32_t work_total;

    const CdspHmxOp  *t_op;
    const uint16_t   *t_in_buf;
    uint8_t          *t_ah_base;
    uint32_t          t_in_n_crops;
    uint32_t          t_out_n_crops;
    uint32_t          t_crop_start;
    uint32_t          t_dst_crop_idx;
    uint32_t          t_rt0;
    uint32_t          t_mr_one;
    uint32_t          t_mr_rcp;
    uint32_t          t_ow_rcp;
    uint32_t          t_m_one;
    uint32_t          t_kt;
    uint32_t          t_nvecs;

    // Continuous Multi-Layer Lookahead VTCM Weight Ring Buffer (executed by htid 2)
    volatile uint32_t pf_count;      // total queued prefetch jobs
    volatile uint32_t pf_ready_cnt;  // number of jobs completed by htid 2
    volatile uint32_t ring_tail;     // oldest virtual tile still in use by htid 4
    PfJob             pf_q[CDSP_HMX_MAX_OPS];
} MtState;

static MtState g_mt;
static uint64_t g_prof_pf_wait, g_prof_pack, g_prof_hmx, g_prof_op01, g_prof_misc;

static __attribute__((noinline)) void mt_execute_task(void) {
    const uint32_t kind  = g_mt.task_kind;
    const uint32_t total = g_mt.work_total;
    if (kind == MT_TASK_PACK_AH) {
        const CdspHmxOp *op  = g_mt.t_op;
        const uint16_t *inb  = g_mt.t_in_buf;
        uint8_t *ah_base     = g_mt.t_ah_base;
        const uint32_t in_nc = g_mt.t_in_n_crops;
        const uint32_t c_st  = g_mt.t_crop_start;
        const uint32_t rt0   = g_mt.t_rt0;
        const uint32_t mr1   = g_mt.t_mr_one;
        const uint32_t mr_r  = g_mt.t_mr_rcp;
        const uint32_t ow_r  = g_mt.t_ow_rcp;
        const uint32_t m1    = g_mt.t_m_one;
        const uint32_t kt_b  = g_mt.t_kt * 2048u;
        for (;;) {
            uint32_t r = __atomic_fetch_add(&g_mt.work_next, 1u, __ATOMIC_RELAXED);
            if (r >= total) break;
            uint32_t g_rt  = rt0 + r;
            uint32_t c_rel = fast_div32(g_rt, mr1, mr_r);
            uint32_t l_rt  = g_rt - c_rel * mr1;
            pack_ah_block(ah_base + r * kt_b, inb, op, c_st + c_rel, in_nc, l_rt * 32u, m1, ow_r);
        }
    } else if (kind == MT_TASK_MAXPOOL) {
        const CdspHmxOp *op = g_mt.t_op;
        const uint32_t out_nc = g_mt.t_out_n_crops;
        const uint32_t dst_c  = g_mt.t_dst_crop_idx;
        for (;;) {
            uint32_t oy = __atomic_fetch_add(&g_mt.work_next, 1u, __ATOMIC_RELAXED);
            if (oy >= total) break;
            maxpool2x2_row(op, out_nc, dst_c, oy);
        }
    } else if (kind == MT_TASK_ADD_RELU) {
        const CdspHmxOp *op = g_mt.t_op;
        const uint32_t nvecs = g_mt.t_nvecs;
        for (;;) {
            uint32_t idx = __atomic_fetch_add(&g_mt.work_next, 1u, __ATOMIC_RELAXED);
            if (idx >= total) break;
            uint32_t s = idx * 64u;
            uint32_t e = s + 64u;
            if (e > nvecs) e = nvecs;
            add_relu_range(op, s, e);
        }
    }
}

static __attribute__((noinline)) void mt_worker_entry(void) {
    uint32_t tid = read_htid();
    __atomic_or_fetch(&g_mt.awake_mask, 1u << tid, __ATOMIC_RELEASE);

    if (tid == 1u) {
        uint32_t seen_g = 0;
        for (;;) {
            if (__atomic_load_n(&g_mt.exit_req, __ATOMIC_ACQUIRE)) break;
            uint32_t g = __atomic_load_n(&g_mt.w1_task_gen, __ATOMIC_ACQUIRE);
            if (g != seen_g) {
                mt_execute_task();
                seen_g = g;
                __atomic_store_n(&g_mt.w1_done_gen, g, __ATOMIC_RELEASE);
            } else {
                __asm__ volatile("pause(#16)");
            }
        }
    } else if (tid == 2u) {
        uint32_t pf_idx = 0, ring_head = 0, phys_head = 0, seen_g = 0;
        const uint32_t pf_total = g_mt.pf_count;
        for (;;) {
            if (__atomic_load_n(&g_mt.exit_req, __ATOMIC_ACQUIRE)) break;
            if (pf_idx < pf_total) {
                PfJob *job = &g_mt.pf_q[pf_idx];
                uint32_t nt = job->wh_tiles;
                uint32_t next_head = ring_head;
                uint32_t next_phys = phys_head;
                if (next_phys + nt > VTCM_WH_RING_TILES) {
                    next_head += (VTCM_WH_RING_TILES - next_phys);
                    next_phys = 0u;
                }
                uint32_t end_v = next_head + nt;
                if (end_v - __atomic_load_n(&g_mt.ring_tail, __ATOMIC_ACQUIRE) <= VTCM_WH_RING_TILES) {
                    uint8_t *w_dst = (uint8_t *)(VTCM_WH_RING_BASE + next_phys * 2048u);
                    uint8_t *b_dst = (uint8_t *)(VTCM_BIAS_RING + pf_idx * 2048u);
                    hvx_copy_aligned(b_dst, (const void *)(uintptr_t)job->bias_src_va, job->bias_bytes);
                    hvx_copy_aligned(w_dst, (const void *)(uintptr_t)job->wh_src_va, nt * 2048u);
                    job->wh_vtcm   = w_dst;
                    job->bias_vtcm = b_dst;
                    job->end_virt  = end_v;
                    ring_head = end_v;
                    phys_head = next_phys + nt;
                    if (phys_head == VTCM_WH_RING_TILES) phys_head = 0u;
                    pf_idx++;
                    __atomic_store_n(&g_mt.pf_ready_cnt, pf_idx, __ATOMIC_RELEASE);
                    continue;
                }
            }
            // Once all layers are prefetched (pf_idx == pf_total), htid 2 helps HVX compute tasks!
            uint32_t g = __atomic_load_n(&g_mt.w2_task_gen, __ATOMIC_ACQUIRE);
            if (g != seen_g) {
                mt_execute_task();
                seen_g = g;
                __atomic_store_n(&g_mt.w2_done_gen, g, __ATOMIC_RELEASE);
            } else {
                __asm__ volatile("pause(#16)");
            }
        }
    }

    __atomic_or_fetch(&g_mt.exited_mask, 1u << tid, __ATOMIC_RELEASE);
}

static void mt_start_workers(uint32_t pf_count) {
    g_mt.awake_mask   = 0;
    g_mt.exit_req     = 0;
    g_mt.exited_mask  = 0;
    g_mt.w1_task_gen  = 0;
    g_mt.w1_done_gen  = 0;
    g_mt.w2_task_gen  = 0;
    g_mt.w2_done_gen  = 0;
    g_mt.pf_count     = pf_count;
    g_mt.pf_ready_cnt = 0;
    g_mt.ring_tail    = 0;
    __asm__ volatile("barrier");

    *(volatile uint32_t *)VALVE_WORKER_FNID_ADDR = 0u;
    *(volatile uint32_t *)VALVE_WORKER_FPTR_ADDR = (uint32_t)(uintptr_t)mt_worker_entry;
    __asm__ volatile("barrier");

    // Wake ONLY htid 1 & htid 2 (mask = 0x6). Never touches htid 0 or htid 3 (Gazenet)!
    for (int tries = 0; tries < 2000; tries++) {
        uint32_t awake = __atomic_load_n(&g_mt.awake_mask, __ATOMIC_ACQUIRE);
        if ((awake & 6u) == 6u) break;
        uint32_t missing = 6u & ~awake;
        __asm__ volatile("resume(%0)" :: "r"(missing));
        for (int p = 0; p < 8; p++) __asm__ volatile("pause(#32)");
    }
}

static inline int mt_prefetch_all_done(void) {
    return __atomic_load_n(&g_mt.pf_ready_cnt, __ATOMIC_ACQUIRE) >= g_mt.pf_count;
}

static inline void mt_wait_pf_job(uint32_t job_idx) {
    if (__atomic_load_n(&g_mt.pf_ready_cnt, __ATOMIC_ACQUIRE) > job_idx) return;
    uint64_t t0 = read_qtimer();
    while (__atomic_load_n(&g_mt.pf_ready_cnt, __ATOMIC_ACQUIRE) <= job_idx) {
        __asm__ volatile("pause(#16)");
    }
    g_prof_pf_wait += read_qtimer() - t0;
}

static void mt_stop_workers(void) {
    *(volatile uint32_t *)VALVE_WORKER_FPTR_ADDR = 0u;
    __asm__ volatile("barrier");
    __atomic_store_n(&g_mt.exit_req, 1u, __ATOMIC_RELEASE);
    while ((__atomic_load_n(&g_mt.exited_mask, __ATOMIC_ACQUIRE) & 6u) != 6u) {
        __asm__ volatile("pause(#16)");
    }
}

// Dispatch parallel HVX work across htid 4 + htid 1 (+ htid 2 once all weights are prefetched!)
static void mt_dispatch_and_join(uint32_t kind, uint32_t total) {
    g_mt.task_kind  = kind;
    g_mt.work_total = total;
    __atomic_store_n(&g_mt.work_next, 0u, __ATOMIC_RELEASE);

    uint32_t g1 = g_mt.w1_task_gen + 1u;
    __atomic_store_n(&g_mt.w1_task_gen, g1, __ATOMIC_RELEASE);

    int use_w2 = (total >= 3u) && mt_prefetch_all_done();
    uint32_t g2 = g_mt.w2_task_gen;
    if (use_w2) {
        g2++;
        __atomic_store_n(&g_mt.w2_task_gen, g2, __ATOMIC_RELEASE);
    }

    mt_execute_task();

    while (__atomic_load_n(&g_mt.w1_done_gen, __ATOMIC_ACQUIRE) != g1) {
        __asm__ volatile("pause(#16)");
    }
    if (use_w2) {
        while (__atomic_load_n(&g_mt.w2_done_gen, __ATOMIC_ACQUIRE) != g2) {
            __asm__ volatile("pause(#16)");
        }
    }
}

static void run_maxpool2x2_crop(const CdspHmxOp *op, uint32_t out_n_crops, uint32_t dst_crop_idx) {
    g_mt.t_op           = op;
    g_mt.t_out_n_crops  = out_n_crops;
    g_mt.t_dst_crop_idx = dst_crop_idx;
    mt_dispatch_and_join(MT_TASK_MAXPOOL, op->out_h);
}

static void run_add_relu_batched(const CdspHmxOp *op, uint32_t n_crops) {
    const uint32_t C_pad  = (op->out_c + 31u) & ~31u;
    const uint32_t hw_pad = (op->out_h * op->out_w + 1u) & ~1u;
    const uint32_t nvecs  = (n_crops * hw_pad * C_pad) >> 6;
    if (nvecs <= 128u) {
        add_relu_range(op, 0u, nvecs);
        return;
    }
    g_mt.t_op    = op;
    g_mt.t_nvecs = nvecs;
    mt_dispatch_and_join(MT_TASK_ADD_RELU, (nvecs + 63u) >> 6);
}

static void run_conv2d_mt(const CdspHmxOp *op, const uint16_t *in_override,
                          uint32_t in_n_crops, uint32_t out_n_crops,
                          uint32_t crop_start, uint32_t crop_count, uint32_t dst_crop_base,
                          const uint8_t *wh_base, const uint8_t *bias_all) {
    const uint16_t *in_buf = in_override ? in_override : vtcm_buf_ptr(op->in_buf);
    uint16_t *out_buf      = vtcm_buf_ptr(op->out_buf);
    const uint32_t M_one   = op->out_h * op->out_w;
    const uint32_t hw_pad  = (M_one + 1u) & ~1u;
    const uint32_t Mr_one  = (M_one + 31u) >> 5;
    const uint32_t Mr_tot  = Mr_one * crop_count;
    const uint32_t C_pad   = (op->out_c + 31u) & ~31u;
    const uint32_t Nc      = C_pad >> 5;
    const uint32_t K       = (op->in_c == 1u) ? (op->k * op->k) : (op->in_c * op->k * op->k);
    const uint32_t Kt      = (K + 31u) >> 5;
    uint8_t *ah_base       = (uint8_t *)VTCM_AH_POOL_ADDR;
    uint8_t *out_tiles[2]  = { (uint8_t *)VTCM_OUT_TILE0, (uint8_t *)VTCM_OUT_TILE1 };

    const uint32_t mr_rcp  = fast_rcp32(Mr_one);
    const uint32_t ow_rcp  = fast_rcp32((op->in_c == 1u) ? op->out_w : (op->out_w >> 1));

    uint32_t mr_chunk = udiv32(VTCM_AH_POOL_TILES, Kt);
    if (mr_chunk == 0) mr_chunk = 1;
    if (mr_chunk > Mr_tot) mr_chunk = Mr_tot;

    uint32_t c_rt0 = 0, l_rt0 = 0;
    for (uint32_t rt0 = 0; rt0 < Mr_tot; rt0 += mr_chunk) {
        uint32_t rt_cnt = Mr_tot - rt0;
        if (rt_cnt > mr_chunk) rt_cnt = mr_chunk;

        uint64_t tp0 = read_qtimer();
        if (rt_cnt >= 2u) {
            g_mt.t_op         = op;
            g_mt.t_in_buf     = in_buf;
            g_mt.t_ah_base    = ah_base;
            g_mt.t_in_n_crops = in_n_crops;
            g_mt.t_crop_start = crop_start;
            g_mt.t_rt0        = rt0;
            g_mt.t_mr_one     = Mr_one;
            g_mt.t_mr_rcp     = mr_rcp;
            g_mt.t_ow_rcp     = ow_rcp;
            g_mt.t_m_one      = M_one;
            g_mt.t_kt         = Kt;
            mt_dispatch_and_join(MT_TASK_PACK_AH, rt_cnt);
        } else {
            pack_ah_block(ah_base, in_buf, op, crop_start + c_rt0, in_n_crops, l_rt0 * 32u, M_one, ow_rcp);
        }
        uint64_t tp1 = read_qtimer();
        g_prof_pack += tp1 - tp0;

        uint32_t c_rel = c_rt0, l_rt = l_rt0;
        for (uint32_t ct = 0; ct < Nc; ct++) {
            const uint8_t *wh_ct = wh_base + ct * Kt * 2048u;
            hmx_set_bias(bias_all + ct * 256u);

            c_rel = c_rt0; l_rt = l_rt0;
            uint32_t prev_c = 0, prev_l = 0;
            for (uint32_t r = 0; r < rt_cnt; r++) {
                const uint8_t *ah_r = ah_base + r * Kt * 2048u;
                hmx_clear_acc_hf();
                for (uint32_t kt = 0; kt < Kt; kt += 32u) {
                    uint32_t batch = Kt - kt;
                    if (batch > 32u) batch = 32u;
                    hmx_load_tiles_hf(ah_r + kt * 2048u, wh_ct + kt * 2048u, batch * 2048u - 1u);
                }
                // Overlap HVX ReLU+store of tile (r-1) WHILE HMX computes tile r!
                if (r > 0u) {
                    store_out_tile_native(out_buf, out_tiles[(r - 1u) & 1u], dst_crop_base + prev_c, out_n_crops,
                                          prev_l * 32u, M_one, hw_pad, ct, op->relu);
                }
                hmx_store_acc_hf(out_tiles[r & 1u]);
                prev_c = c_rel; prev_l = l_rt;
                if (++l_rt == Mr_one) { l_rt = 0; c_rel++; }
            }
            if (rt_cnt > 0u) {
                store_out_tile_native(out_buf, out_tiles[(rt_cnt - 1u) & 1u], dst_crop_base + prev_c, out_n_crops,
                                      prev_l * 32u, M_one, hw_pad, ct, op->relu);
            }
        }
        g_prof_hmx += read_qtimer() - tp1;
        c_rt0 = c_rel; l_rt0 = l_rt;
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

static uint32_t queue_conv_pf_jobs(const CdspHmxModelDesc *desc, uint32_t start_oi) {
    uint32_t cnt = 0;
    for (uint32_t oi = start_oi; oi < desc->num_ops; oi++) {
        const CdspHmxOp *op = &desc->ops[oi];
        if (op->type != CDSP_OP_CONV2D) continue;
        uint32_t Nc = ((op->out_c + 31u) & ~31u) >> 5;
        uint32_t K  = (op->in_c == 1u) ? (op->k * op->k) : (op->in_c * op->k * op->k);
        uint32_t Kt = (K + 31u) >> 5;
        g_mt.pf_q[cnt].wh_src_va   = op->wh_ddr_va;
        g_mt.pf_q[cnt].wh_tiles    = Nc * Kt;
        g_mt.pf_q[cnt].bias_src_va = op->bias_ddr_va;
        g_mt.pf_q[cnt].bias_bytes  = Nc * 256u;
        cnt++;
    }
    return cnt;
}

static void load_static_op_weights(const CdspHmxOp *op, uint8_t *wh_dst, uint8_t *bias_dst) {
    uint32_t Nc = ((op->out_c + 31u) & ~31u) >> 5;
    uint32_t K  = (op->in_c == 1u) ? (op->k * op->k) : (op->in_c * op->k * op->k);
    uint32_t Kt = (K + 31u) >> 5;
    hvx_copy_aligned(bias_dst, (const void *)(uintptr_t)op->bias_ddr_va, Nc * 256u);
    hvx_copy_aligned(wh_dst,   (const void *)(uintptr_t)op->wh_ddr_va, Nc * Kt * 2048u);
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

    g_prof_pf_wait = g_prof_pack = g_prof_hmx = g_prof_op01 = g_prof_misc = 0;

    int rc = 0;
    if (can_batch_at_2) {
        const CdspHmxOp *op0 = &desc->ops[0];
        const CdspHmxOp *op1 = &desc->ops[1];
        // Preload tiny op0 (2 KB) & op1 (36 KB if Conv) into static TLB[8] slots BEFORE waking htid 2,
        // then htid 2 immediately streams ALL oi >= 2 weights continuously into the 2.5 MB TLB[9] ring!
        load_static_op_weights(op0, (uint8_t *)VTCM_STATIC_WH0, (uint8_t *)VTCM_STATIC_BIAS0);
        if (op1->type == CDSP_OP_CONV2D) {
            load_static_op_weights(op1, (uint8_t *)VTCM_STATIC_WH1, (uint8_t *)VTCM_STATIC_BIAS1);
        }
        uint32_t pf_cnt = queue_conv_pf_jobs(desc, 2u);
        mt_start_workers(pf_cnt);

        uint64_t t_op01_start = read_qtimer();
        for (uint32_t crop = 0; crop < n_crops; crop++) {
            const uint16_t *in_src = (const uint16_t *)(uintptr_t)(ctrl->in_ddr_va + crop * in_crop_bytes);
            run_conv2d_mt(op0, in_src, 1, 1, 0, 1, 0,
                          (const uint8_t *)VTCM_STATIC_WH0, (const uint8_t *)VTCM_STATIC_BIAS0);
            if (op1->type == CDSP_OP_MAXPOOL2X2) {
                run_maxpool2x2_crop(op1, n_crops, crop);
            } else {
                run_conv2d_mt(op1, 0, 1, n_crops, 0, 1, crop,
                              (const uint8_t *)VTCM_STATIC_WH1, (const uint8_t *)VTCM_STATIC_BIAS1);
            }
        }
        g_prof_op01 = read_qtimer() - t_op01_start;

        uint32_t pf_idx = 0;
        for (uint32_t oi = 2; oi < desc->num_ops; oi++) {
            const CdspHmxOp *op = &desc->ops[oi];
            if (op->type == CDSP_OP_CONV2D) {
                mt_wait_pf_job(pf_idx);
                const PfJob *job = &g_mt.pf_q[pf_idx];
                run_conv2d_mt(op, 0, n_crops, n_crops, 0, n_crops, 0, job->wh_vtcm, job->bias_vtcm);
                __atomic_store_n(&g_mt.ring_tail, job->end_virt, __ATOMIC_RELEASE);
                pf_idx++;
            } else if (op->type == CDSP_OP_ADD_RELU) {
                run_add_relu_batched(op, n_crops);
            } else {
                rc = -12;
                break;
            }
        }
        if (rc == 0) {
            uint64_t tm0 = read_qtimer();
            write_output_native_batched((uint8_t *)(uintptr_t)ctrl->out_ddr_va,
                                        vtcm_buf_ptr(desc->out_buf), n_crops,
                                        desc->out_c, desc->out_h, desc->out_w);
            g_prof_misc += read_qtimer() - tm0;
        }
        mt_stop_workers();
    } else {
        for (uint32_t crop = 0; crop < n_crops && rc == 0; crop++) {
            uint32_t pf_cnt = queue_conv_pf_jobs(desc, 0u);
            mt_start_workers(pf_cnt);
            const uint16_t *in_src = (const uint16_t *)(uintptr_t)(ctrl->in_ddr_va + crop * in_crop_bytes);
            uint32_t pf_idx = 0;
            for (uint32_t oi = 0; oi < desc->num_ops; oi++) {
                const CdspHmxOp *op = &desc->ops[oi];
                if (op->type == CDSP_OP_CONV2D) {
                    mt_wait_pf_job(pf_idx);
                    const PfJob *job = &g_mt.pf_q[pf_idx];
                    run_conv2d_mt(op, (oi == 0) ? in_src : 0, 1, 1, 0, 1, 0, job->wh_vtcm, job->bias_vtcm);
                    __atomic_store_n(&g_mt.ring_tail, job->end_virt, __ATOMIC_RELEASE);
                    pf_idx++;
                } else if (op->type == CDSP_OP_MAXPOOL2X2) {
                    run_maxpool2x2_crop(op, 1, 0);
                } else if (op->type == CDSP_OP_ADD_RELU) {
                    run_add_relu_batched(op, 1);
                } else {
                    rc = -12;
                    break;
                }
            }
            if (rc == 0) {
                write_output_native_batched((uint8_t *)(uintptr_t)(ctrl->out_ddr_va + crop * out_raw_crop),
                                            vtcm_buf_ptr(desc->out_buf), 1,
                                            desc->out_c, desc->out_h, desc->out_w);
            }
            mt_stop_workers();
        }
    }

    if (rc == 0) {
        dcache_clean((const void *)(uintptr_t)ctrl->out_ddr_va, n_crops * out_raw_crop);
    }
    return rc;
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
    ctrl->reserved[0] = (uint32_t)((g_prof_pf_wait * 3413u) >> 16);
    ctrl->reserved[1] = (uint32_t)((g_prof_pack    * 3413u) >> 16);
    ctrl->reserved[2] = (uint32_t)((g_prof_hmx     * 3413u) >> 16);
    ctrl->reserved[3] = (uint32_t)((g_prof_op01    * 3413u) >> 16);
    ctrl->reserved[4] = (uint32_t)((g_prof_misc    * 3413u) >> 16);
    ctrl->hmx_cbcr    = *(volatile uint32_t *)0x323481a0;
    ctrl->pll_mode    = *(volatile uint32_t *)0x32341000;
    ctrl->magic       = CDSP_HMX_ACK_MAGIC;
    __asm__ volatile("barrier");
}
