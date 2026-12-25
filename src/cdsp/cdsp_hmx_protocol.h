// Shared ARM64 <-> Hexagon v75 CDSP HMX protocol and memory map.
// Included by both the freestanding Hexagon kernel (src/cdsp/hmx_kernel.c)
// and the ARM64 host backend (src/backends/cdsp_hmx_backbone.cpp).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Fixed 32 MB CDSP DMA-BUF layout (CDSP VA 0x87000000 .. 0x89000000) ----
// Verified against SteamOS 0.5.11 cdsp_sm8650.mbn (SHA256 4f9fd567...).
// Cached DDR base:   0x87000000 (offset +0x0000000 in cdsp_dmabuf_fd)
// Uncached DDR base: 0xf0000000 (offset +0x0000000 in cdsp_dmabuf_fd, CPU mmap offset 0x80000000)
#define CDSP_DDR_BASE          0x87000000u
#define CDSP_UNCACHED_BASE     0xf0000000u
#define CDSP_DMABUF_SIZE       0x02000000u  // 32 MB

// Control block placed at end of unused Region B (+0x1fff000, 4 KB, uncached 0xf1fff000)
// Completely outside Valve's cdspSharedData (+0xa91000..+0xb22000)!
#define CDSP_SHARED_OFF        0x00a91000u
#define CDSP_HMX_CTRL_OFF      0x01fff000u
#define CDSP_HMX_CTRL_UNCACHED (CDSP_UNCACHED_BASE + CDSP_HMX_CTRL_OFF)

// Unused Region A (0x87600000 .. 0x87a00000 = 4.0 MB):
//   - Slot 0 weights (det_v81_backbone FP16 WH tiles + bias): 3.0 MB
//   - I/O staging buffer (input crops FP16 + output features FP16): 1.0 MB
#define CDSP_SLOT0_OFF         0x00600000u
#define CDSP_SLOT0_SIZE        0x00300000u  // 3.0 MB (det_v81 ~2.4 MB)
#define CDSP_IO_OFF            0x00900000u
#define CDSP_IO_SIZE           0x00100000u  // 1.0 MB (input + output FP16)

// Unused Region B (0x88700000 .. 0x89000000 = 9.0 MB):
//   - Slot 1 weights (fwdpe_backbone / umetrack_backbone FP16 WH tiles + bias): 8.5 MB
//   - Model descriptors (Slot 0 & Slot 1): 512 KB
#define CDSP_SLOT1_OFF         0x01700000u
#define CDSP_SLOT1_SIZE        0x00880000u  // 8.5 MB (fwdpe ~7.9 MB)
#define CDSP_DESC_OFF          0x01f80000u
#define CDSP_DESC_SIZE         0x00080000u  // 512 KB

#define CDSP_HMX_MAX_SLOTS     2
#define CDSP_HMX_MAX_OPS       96

// Control magic & commands
#define CDSP_HMX_REQ_MAGIC     0x554D4548u  // "UMEH" (host -> CDSP)
#define CDSP_HMX_ACK_MAGIC     0x484D584Fu  // "HMXO" (CDSP -> host)
#define CDSP_HMX_PROTO_VER     1u

enum CdspHmxCmd {
    CDSP_HMX_CMD_PING = 1,      // Power on HMX (979.2 MHz) and return version/status
    CDSP_HMX_CMD_RUN_MODEL = 2, // Run model in slot `model_slot` for `n_crops` crops
};

enum CdspHmxOpType {
    CDSP_OP_CONV2D     = 1,
    CDSP_OP_MAXPOOL2X2 = 2,
    CDSP_OP_ADD_RELU   = 3,
};

// One layer in a compiled HMX FP16 backbone graph.
// Buffers 0, 1, 2 are fixed VTCM scratch buffers (ping, pong, skip).
typedef struct CdspHmxOp {
    uint32_t type;        // CdspHmxOpType
    uint32_t in_buf;      // 0, 1, or 2
    uint32_t in_buf2;     // for OP_ADD_RELU (second operand: 0, 1, or 2)
    uint32_t out_buf;     // 0, 1, or 2
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;        // logical input channels (1 for layer 0, or 32/64/128/256)
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;       // logical output channels (e.g. 32/64/128/256/60/72)
    uint32_t k;           // kernel size: 1 or 3
    uint32_t stride;      // 1 or 2
    uint32_t pad;         // 0 or 1
    uint32_t relu;        // 1 = fused ReLU
    uint32_t wh_ddr_va;   // CDSP cached VA of pre-packed WH tiles [Nc][Kt][2048B]
    uint32_t bias_ddr_va; // CDSP cached VA of per-ct 256B HMX scale/bias blocks [Nc][256B]
} CdspHmxOp;

typedef struct CdspHmxModelDesc {
    uint32_t magic;       // 0x4D444C31 ("MDL1")
    uint32_t num_ops;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_c;       // logical output channels
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_buf;     // VTCM buffer index (0..2) holding final output
    CdspHmxOp ops[CDSP_HMX_MAX_OPS];
} CdspHmxModelDesc;

#define CDSP_MODEL_DESC_MAGIC  0x4D444C31u

// Control block placed at CDSP_HMX_CTRL_UNCACHED (0xf0ad1080)
typedef struct CdspHmxCtrl {
    uint32_t magic;        // in: CDSP_HMX_REQ_MAGIC -> out: CDSP_HMX_ACK_MAGIC
    uint32_t proto_ver;    // out: CDSP_HMX_PROTO_VER
    uint32_t cmd;          // in: CdspHmxCmd
    uint32_t model_slot;   // in: 0 or 1
    uint32_t n_crops;      // in: number of crops (1..4)
    uint32_t in_ddr_va;    // in: CDSP cached VA of FP16 input crops [n_crops][in_h*in_w]
    uint32_t out_ddr_va;   // in: CDSP cached VA of FP16 NCHW output [n_crops][out_c][out_h][out_w]
    uint32_t status;       // out: 0 = OK, non-zero = error code
    uint32_t elapsed_us;   // out: CDSP wall time (QTimer 19.2 MHz -> us)
    uint32_t hmx_cbcr;     // out: 0x323481a0 (expect 0x00000001)
    uint32_t pll_mode;     // out: 0x32341000 (expect 0xe0000005)
    uint32_t reserved[5];
} CdspHmxCtrl;

#ifdef __cplusplus
}
#endif
