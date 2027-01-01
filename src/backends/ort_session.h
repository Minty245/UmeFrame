// Thin wrapper over ONNX Runtime's C API: load a model, run it on float tensors.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fht {

struct Tensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

class OrtSession {
public:
    OrtSession();
    ~OrtSession();
    OrtSession(const OrtSession&) = delete;
    OrtSession& operator=(const OrtSession&) = delete;

    // `threads`: intra-op threads for this model (small models: 1-2 is best for latency per core).
    bool load(const std::string& path, int threads, std::string& error);
    // Runs with `inputs` (names and shapes must match the model) and fills `outputs` (names set by the caller).
    bool run(const std::vector<Tensor*>& inputs, std::vector<Tensor*>& outputs, std::string& error);
    // Model inspection (after load): does it have this output; an input's shape (-1 for dynamic dims, empty if none).
    bool has_output(const std::string& name) const;
    std::vector<int64_t> input_shape(const std::string& name) const;

    // Optional execution provider for all sessions loaded after this call (config `ort_provider`): cpu (default),
    // cuda, tensorrt, rocm, openvino, directml, coreml. If the provider isn't installed, sessions fall back to CPU
    // and status() says why.
    static void set_default_execution_provider(const std::string& name);
    static std::string default_execution_provider();
    static std::string provider_status();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fht
