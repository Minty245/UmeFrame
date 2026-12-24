// Steam Frame CDSP HMX (Hexagon v75 Matrix eXtensions, 979.2 MHz FP16) backbone runner.
// Connects to Valve's @dsp_service over SCM_RIGHTS, packs ncnn FP32 .param/.bin models into
// HMX 32x32 FP16 WH tiles in CDSP DMA-BUF, and executes inference on bare-metal HMX + HVX.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "backends/ort_session.h"

namespace fht {

class CdspHmxBackbone {
public:
    CdspHmxBackbone();
    ~CdspHmxBackbone();

    // Load `files` + ".ncnn.param" / ".ncnn.bin" and upload packed FP16 WH tiles to CDSP.
    bool load(const std::string& files, std::string& error);

    // Run `n` grayscale crops of size h x w (FP32) on CDSP HMX -> features {n, out_c, out_h, out_w} (FP32).
    // If supplied, `active` has one entry per crop and marks unused slots (e.g. empty detector views) whose
    // features are computed once and cached, matching the CPU ncnn path.
    bool run(const float* crops, int n, int h, int w, Tensor& features, std::string& error,
             const bool* active = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fht
