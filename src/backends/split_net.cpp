#include "backends/split_net.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <mutex>

#include "backends/cdsp_hmx_backbone.h"

#ifdef FHT_WITH_NCNN
#include <ncnn/net.h>
#endif

namespace fht {

bool Backbone::precision_of(const std::string& mode, Precision& p) {
    if (mode == "ncnn_int8") p = Precision::Int8;
    else if (mode == "ncnn_fp16") p = Precision::Fp16;
    else if (mode == "ncnn_fp32") p = Precision::Fp32;
    else if (mode == "cdsp_hmx") p = Precision::CdspHmx;
    else return false;
    return true;
}

#ifdef FHT_WITH_NCNN
namespace {
constexpr int kCdspMaxConsecutiveFailures = 3;
}  // namespace
#endif

struct Backbone::Impl {
    std::unique_ptr<CdspHmxBackbone> cdsp;
    std::atomic<bool> cdsp_active{false};
    std::atomic<int> cdsp_failures{0};
    std::string cdsp_files;
    int cdsp_fallback_threads = 1;
    std::mutex cdsp_fb_m;
#ifdef FHT_WITH_NCNN
    ncnn::Net net;
    int threads = 1;
    int in = 0, out = 0;  // blob indices
    std::mutex black_m;
    ncnn::Mat black;      // features of an all-black crop of black_h x black_w, once worked out
    int black_h = 0, black_w = 0;

    bool load_ncnn(const std::string& files, Precision precision, int nthreads, std::string& error) {
        net.clear();
        {
            std::lock_guard<std::mutex> lk(black_m);
            black.release();
            black_h = black_w = 0;
        }
        ncnn::Option& o = net.opt;
        o.num_threads = 1;  // each crop on one thread; crops run side by side (run())
        o.lightmode = true;
        o.use_vulkan_compute = false;
        bool half = precision != Precision::Fp32;  // int8 too: what isn't int8 runs in fp16 (ncnn's default)
        o.use_fp16_packed = o.use_fp16_storage = o.use_fp16_arithmetic = half;
        o.use_bf16_storage = false;
        o.use_int8_inference = precision == Precision::Int8;
        if (net.load_param((files + ".ncnn.param").c_str()) != 0 ||
            net.load_model((files + ".ncnn.bin").c_str()) != 0) {
            error = files + ".ncnn.param/.bin didn't load";
            return false;
        }
        const std::vector<int>& ins = net.input_indexes();
        const std::vector<int>& outs = net.output_indexes();
        if (ins.size() != 1 || outs.size() != 1) {
            error = files + ".ncnn.param: expected one input and one output";
            return false;
        }
        in = ins[0];
        out = outs[0];
        threads = std::max(1, nthreads);
        return true;
    }
#endif
};

Backbone::Backbone() : impl_(std::make_unique<Impl>()) {}
Backbone::~Backbone() = default;

bool Backbone::load(const std::string& files, Precision precision, int threads, std::string& error) {
    if (precision == Precision::CdspHmx) {
        auto c = std::make_unique<CdspHmxBackbone>();
        if (!c->load(files, error)) return false;
        impl_->cdsp = std::move(c);
        impl_->cdsp_files = files;
        impl_->cdsp_fallback_threads = std::max(1, threads);
        impl_->cdsp_failures.store(0, std::memory_order_relaxed);
        impl_->cdsp_active.store(true, std::memory_order_release);
        return true;
    }
#ifdef FHT_WITH_NCNN
    impl_->cdsp_active.store(false, std::memory_order_release);
    impl_->cdsp.reset();
    return impl_->load_ncnn(files, precision, threads, error);
#else
    (void)files;
    (void)threads;
    error = "this build has no ncnn (frame_install.sh builds it: installer/build_ncnn.sh)";
    return false;
#endif
}

bool Backbone::run(const float* crops, int n, int h, int w, Tensor& features, std::string& error, const bool* active) {
    if (impl_->cdsp_active.load(std::memory_order_acquire)) {
        if (impl_->cdsp->run(crops, n, h, w, features, error, active)) {
            impl_->cdsp_failures.store(0, std::memory_order_relaxed);
            return true;
        }
#ifdef FHT_WITH_NCNN
        bool switched = false;
        {
            std::lock_guard<std::mutex> lk(impl_->cdsp_fb_m);
            if (!impl_->cdsp_active.load(std::memory_order_relaxed)) {
                switched = true;  // another thread already fell back to CPU
            } else {
                const int fails = impl_->cdsp_failures.fetch_add(1, std::memory_order_relaxed) + 1;
                if (fails >= kCdspMaxConsecutiveFailures) {
                    std::string fb_err;
                    if (impl_->load_ncnn(impl_->cdsp_files, Precision::Fp16, impl_->cdsp_fallback_threads, fb_err)) {
                        std::fprintf(stderr,
                                     "fht-trackerd: cdsp_hmx: %d consecutive failures (%s); falling back to CPU ncnn_fp16\n",
                                     fails, error.c_str());
                        impl_->cdsp_active.store(false, std::memory_order_release);
                        switched = true;
                    } else {
                        std::fprintf(stderr,
                                     "fht-trackerd: cdsp_hmx: %d consecutive failures (%s); CPU ncnn_fp16 fallback failed (%s)\n",
                                     fails, error.c_str(), fb_err.c_str());
                    }
                }
            }
        }
        if (!switched) return false;
        error.clear();
        // Fall through to run this frame on CPU ncnn_fp16.
#else
        return false;
#endif
    }
#ifdef FHT_WITH_NCNN
    const size_t px = static_cast<size_t>(h) * w;
    std::vector<ncnn::Mat> out(static_cast<size_t>(n));
    auto infer = [&](const float* crop, ncnn::Mat& result) {
        // ncnn reads the crop in place (it only reads its input).
        ncnn::Mat in(w, h, 1, const_cast<float*>(crop));
        ncnn::Extractor ex = impl_->net.create_extractor();
        return ex.input(impl_->in, in) == 0 && ex.extract(impl_->out, result) == 0;
    };
    std::vector<int> todo;
    todo.reserve(n);
    ncnn::Mat black;
    for (int k = 0; k < n; ++k) {
        if (!active || active[k]) {
            todo.push_back(k);
            continue;
        }
        if (black.empty()) {
            std::lock_guard<std::mutex> lk(impl_->black_m);
            if (impl_->black.empty() || impl_->black_h != h || impl_->black_w != w) {
                if (!infer(crops + k * px, black)) {
                    error = "backbone failed on an empty detector slot";
                    return false;
                }
                impl_->black = black;
                impl_->black_h = h;
                impl_->black_w = w;
            }
            black = impl_->black;
        }
        out[k] = black;
    }
    // Run the active crops side by side, using this thread for the first group.
    const int m = static_cast<int>(todo.size());
    const int groups = std::max(1, std::min(impl_->threads, m));
    auto group = [&](int g) {
        bool ok = true;
        for (int j = g; j < m; j += groups) ok = infer(crops + todo[j] * px, out[todo[j]]) && ok;
        return ok;
    };
    std::vector<std::future<bool>> others;
    for (int g = 1; g < groups; ++g) others.push_back(std::async(std::launch::async, group, g));
    bool ok = group(0);
    for (auto& f : others) ok = f.get() && ok;
    if (!ok || out.empty() || out[0].dims != 3) {
        error = "backbone failed";
        return false;
    }
    const int c = out[0].c, oh = out[0].h, ow = out[0].w;
    features.shape = {n, c, oh, ow};
    features.data.resize(static_cast<size_t>(n) * c * oh * ow);
    float* dst = features.data.data();
    for (int k = 0; k < n; ++k)
        for (int q = 0; q < c; ++q) {
            std::memcpy(dst, static_cast<const float*>(out[k].channel(q)), sizeof(float) * oh * ow);
            dst += oh * ow;
        }
    return true;
#else
    (void)crops;
    (void)n;
    (void)h;
    (void)w;
    (void)features;
    (void)active;
    error = "no ncnn";
    return false;
#endif
}

bool SplitNet::load_split(std::shared_ptr<Backbone> backbone, const std::string& head_path, int threads,
                          std::string& error) {
    if (!session_.load(head_path, threads, error)) return false;
    backbone_ = std::move(backbone);
    return true;
}

bool SplitNet::run(const std::vector<Tensor*>& inputs, std::vector<Tensor*>& outputs, std::string& error,
                   const bool* active, Timing* timing) {
    using Clock = std::chrono::steady_clock;
    auto start = timing ? Clock::now() : Clock::time_point{};
    auto run_head = [&](const std::vector<Tensor*>& in) {
        bool ok = session_.run(in, outputs, error);
        if (timing) timing->head_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return ok;
    };
    if (!backbone_) return run_head(inputs);
    const Tensor* images = nullptr;
    for (const Tensor* t : inputs)
        if (t->name == "images") images = t;
    if (!images || images->shape.size() != 4) {
        error = "no images input";
        return false;
    }
    const int n = static_cast<int>(images->shape[0] * images->shape[1]);
    if (!backbone_->run(images->data.data(), n, static_cast<int>(images->shape[2]), static_cast<int>(images->shape[3]),
                        features_, error, active))
        return false;
    if (timing) {
        auto end = Clock::now();
        timing->backbone_ms = std::chrono::duration<double, std::milli>(end - start).count();
        start = end;
    }
    head_inputs_.reserve(inputs.size() + 1);
    head_inputs_.assign(inputs.begin(), inputs.end());
    head_inputs_.push_back(&features_);
    return run_head(head_inputs_);
}

}  // namespace fht
