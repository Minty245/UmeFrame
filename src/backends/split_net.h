// A network either whole in ONNX Runtime or split (umetrack_backbone): its image backbone, the convolutions that
// read each camera crop and most of the work, in ncnn, and the rest (the "head", tools/umetrack/split_backbone.py) in
// ONNX Runtime. ncnn runs these convolutions ~2x faster in 8 bits on the Frame's cores than ONNX Runtime's int8
// kernels (2026-12-06, tracking network, both hands: 28.5 ms whole in ONNX Runtime, 15.3 ms split, 8-bit).
// Used for the tracking network (UmeTrack / Meta's DPE) and Meta's hand detector.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "backends/ort_session.h"

namespace fht {

// The backbone in ncnn. Safe to run from several threads.
class Backbone {
public:
    enum class Precision { Fp32, Fp16, Int8, CdspHmx };
    // "ncnn_int8" -> Int8, "ncnn_fp16" -> Fp16, "ncnn_fp32" -> Fp32, "cdsp_hmx" -> CdspHmx; false for anything else.
    static bool precision_of(const std::string& mode, Precision& p);
    Backbone();
    ~Backbone();
    // `files`: path without ".ncnn.param" / ".ncnn.bin". `threads`: crops run side by side on this many threads.
    bool load(const std::string& files, Precision precision, int threads, std::string& error);
    // `n` crops of h x w floats -> features {n, C, H, W}. If supplied, `active` has one entry per crop and marks
    // the detector's unused slots, whose input is all black and whose features can be reused.
    bool run(const float* crops, int n, int h, int w, Tensor& features, std::string& error, const bool* active = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class SplitNet {
public:
    struct Timing {
        double backbone_ms = 0;
        double head_ms = 0;  // whole model when no split is loaded
    };
    // The whole network in ONNX Runtime.
    bool load(const std::string& path, int threads, std::string& error) {
        backbone_.reset();
        return session_.load(path, threads, error);
    }
    // Split: `head_path` is the network without its backbone, which then runs in `backbone`.
    bool load_split(std::shared_ptr<Backbone> backbone, const std::string& head_path, int threads, std::string& error);
    // Same as OrtSession::run on the whole network ("images" is {batch, crops per item, h, w}).
    bool run(const std::vector<Tensor*>& inputs, std::vector<Tensor*>& outputs, std::string& error,
             const bool* active = nullptr, Timing* timing = nullptr);
    bool has_output(const std::string& name) const { return session_.has_output(name); }
    std::vector<int64_t> input_shape(const std::string& name) const { return session_.input_shape(name); }
    bool split() const { return backbone_ != nullptr; }

private:
    OrtSession session_;  // the whole network, or its head
    std::shared_ptr<Backbone> backbone_;
    Tensor features_{"backbone_features", {}, {}};
    std::vector<Tensor*> head_inputs_;
};

}  // namespace fht
