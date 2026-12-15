// Standalone Steam Frame CDSP HMX backbone accuracy & latency benchmark.
// Compares cdsp_hmx (Hexagon v75 HMX 979.2 MHz FP16) against ncnn_fp16 and ncnn_int8 on
// det_v81_backbone, fwdpe_backbone, and umetrack_backbone.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/split_net.h"

namespace {

struct BenchCase {
    const char* name;
    const char* base_fp;
    const char* base_i8;
    int n_crops;
    int h;
    int w;
};

void compare_tensors(const fht::Tensor& ref, const fht::Tensor& got,
                     double& max_abs, double& mean_abs, double& cos_sim) {
    max_abs = 0.0;
    mean_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(ref.data.size(), got.data.size());
    for (size_t i = 0; i < n; ++i) {
        double a = ref.data[i], b = got.data[i];
        double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        mean_abs += d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    if (n > 0) mean_abs /= static_cast<double>(n);
    cos_sim = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir = std::string(std::getenv("HOME") ? std::getenv("HOME") : "/home/steamos") +
                      "/.local/share/frame-hand-tracking/models/umetrack";
    int iters = 20;
    if (argc >= 2) dir = argv[1];
    if (argc >= 3) iters = std::max(1, std::atoi(argv[2]));

    const BenchCase cases[] = {
        {"det_v81_backbone (2 cams)",  "det_v81_backbone",  "det_v81_backbone_int8",  2, 128, 160},
        {"fwdpe_backbone (2 hands)",   "fwdpe_backbone",    "fwdpe_backbone_int8",    4,  96,  96},
        {"umetrack_backbone (2 hands)","umetrack_backbone", "umetrack_backbone_int8", 4,  96,  96},
    };

    for (const auto& c : cases) {
        std::string fp_path = dir + "/" + c.base_fp;
        std::string i8_path = dir + "/" + c.base_i8;

        // Deterministic synthetic input crops in [0, 1]
        const size_t px = static_cast<size_t>(c.h) * c.w;
        std::vector<float> crops(static_cast<size_t>(c.n_crops) * px);
        for (size_t i = 0; i < crops.size(); ++i) {
            crops[i] = static_cast<float>((i * 1315423911u) & 0xffu) / 255.0f;
        }

        fht::Backbone ref_bb, i8_bb, hmx_bb;
        std::string err;
        if (!ref_bb.load(fp_path, fht::Backbone::Precision::Fp32, 3, err)) {
            std::printf("[SKIP] %s: %s\n", c.name, err.c_str());
            continue;
        }
        bool have_i8 = i8_bb.load(i8_path, fht::Backbone::Precision::Int8, 3, err);
        if (!hmx_bb.load(fp_path, fht::Backbone::Precision::CdspHmx, 1, err)) {
            std::printf("[FAIL] %s cdsp_hmx load: %s\n", c.name, err.c_str());
            return 1;
        }

        fht::Tensor t_ref{"ref", {}, {}}, t_i8{"i8", {}, {}}, t_hmx{"hmx", {}, {}};
        if (!ref_bb.run(crops.data(), c.n_crops, c.h, c.w, t_ref, err)) {
            std::printf("[FAIL] %s ref run: %s\n", c.name, err.c_str());
            return 1;
        }
        if (!hmx_bb.run(crops.data(), c.n_crops, c.h, c.w, t_hmx, err)) {
            std::printf("[FAIL] %s cdsp_hmx run: %s\n", c.name, err.c_str());
            return 1;
        }

        double max_abs = 0, mean_abs = 0, cos_sim = 0;
        compare_tensors(t_ref, t_hmx, max_abs, mean_abs, cos_sim);

        auto bench = [&](fht::Backbone& bb, fht::Tensor& out) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                if (!bb.run(crops.data(), c.n_crops, c.h, c.w, out, err)) return -1.0;
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        double hmx_ms = bench(hmx_bb, t_hmx);
        double i8_ms = have_i8 ? bench(i8_bb, t_i8) : -1.0;

        std::printf("=== %s (%dx%dx%d -> %lldx%lldx%lldx%lld) ===\n",
                    c.name, c.n_crops, c.h, c.w,
                    (long long)t_hmx.shape[0], (long long)t_hmx.shape[1],
                    (long long)t_hmx.shape[2], (long long)t_hmx.shape[3]);
        std::printf("  Accuracy vs ncnn_fp32: cos_sim=%.6f  mean_abs=%.5f  max_abs=%.5f\n",
                    cos_sim, mean_abs, max_abs);
        if (have_i8) {
            double i8_max = 0, i8_mean = 0, i8_cos = 0;
            compare_tensors(t_ref, t_i8, i8_max, i8_mean, i8_cos);
            std::printf("  (ref ncnn_int8 vs fp32: cos_sim=%.6f  mean_abs=%.5f  max_abs=%.5f)\n",
                        i8_cos, i8_mean, i8_max);
            std::printf("  Latency (%d iters): cdsp_hmx = %.2f ms  |  ncnn_int8 (3T CPU) = %.2f ms  |  speedup = %.2fx\n",
                        iters, hmx_ms, i8_ms, hmx_ms > 0 ? i8_ms / hmx_ms : 0.0);
        } else {
            std::printf("  Latency (%d iters): cdsp_hmx = %.2f ms\n", iters, hmx_ms);
        }
    }
    return 0;
}
