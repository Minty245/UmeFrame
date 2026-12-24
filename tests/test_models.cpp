// Model tests (built with the model backends): MediaPipe's models in ncnn give what they give in ONNX Runtime.
// Without ncnn in the build it says so and passes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "backends/mediapipe/mp_hands.h"
#include "backends/split_net.h"

using namespace fht::mediapipe;

static int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

// A gray test image: a soft gradient with a bright, hand-sized blob and some fine texture.
static std::vector<uint8_t> test_image(int w, int h) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 60 + 40 * std::sin(x * 0.02f) * std::cos(y * 0.03f) + 10 * std::sin(x * 0.7f + y * 0.3f);
            float dx = (x - w * 0.55f) / (w * 0.12f), dy = (y - h * 0.5f) / (h * 0.2f);
            if (dx * dx + dy * dy < 1) v += 120;
            px[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    return px;
}

static void compare(bool lite) {
    const char* which = lite ? "lite" : "full";
    HandModels onnx, nc;
    std::string e1, e2;
    CHECK(onnx.load(FHT_MEDIAPIPE_DIR, lite, 1, e1, "onnx"));
    CHECK(nc.load(FHT_MEDIAPIPE_DIR, lite, 1, e2, "ncnn"));
    CHECK(!onnx.in_ncnn());
    if (!nc.in_ncnn()) {
        std::fprintf(stderr, "FAIL %s: not in ncnn: %s\n", which, nc.engine_note().c_str());
        ++failures;
        return;
    }
    const int w = 640, h = 480;
    std::vector<uint8_t> px = test_image(w, h);
    Image img{px.data(), w, h, w};

    // Palm detector: the same best palm (score, place, size) at a low threshold.
    auto a = onnx.detect_palms(img, 0, 0.01f), b = nc.detect_palms(img, 0, 0.01f);
    CHECK(!a.empty() && !b.empty());
    if (!a.empty() && !b.empty()) {
        std::printf("%s palm detector: best score %.3f / %.3f, center (%.1f, %.1f) / (%.1f, %.1f)\n", which, a[0].score,
                    b[0].score, a[0].cx, a[0].cy, b[0].cx, b[0].cy);
        CHECK(std::fabs(a[0].score - b[0].score) < 0.05f);
        CHECK(std::hypot(a[0].cx - b[0].cx, a[0].cy - b[0].cy) < 3.0f);
        CHECK(std::fabs(a[0].w - b[0].w) < 3.0f);
    }
    // Landmarks in a turned crop over the blob.
    HandRect r{w * 0.55f, h * 0.5f, 220.0f, 0.4f};
    HandLandmarks la = onnx.landmarks(img, r), lb = nc.landmarks(img, r);
    CHECK(la.valid && lb.valid);
    float worst = 0, worst_world = 0;
    for (int j = 0; j < kLandmarks; ++j) {
        worst = std::max(worst, std::hypot(la.px[2 * j] - lb.px[2 * j], la.px[2 * j + 1] - lb.px[2 * j + 1]));
        worst_world = std::max(worst_world, length(la.world[j] - lb.world[j]));
    }
    std::printf("%s landmarks: furthest point %.2f px apart, world %.2f mm; presence %.3f / %.3f, handedness %.3f / %.3f\n",
                which, worst, worst_world * 1000, la.presence, lb.presence, la.right_score, lb.right_score);
    // x86 (16-bit weights, 32-bit arithmetic): lite 0.11 px / 1.4 mm, full 0.11 px / 1.4 mm. ARM (the release
    // build, 16-bit arithmetic too; 2026-12-07): lite 0.36 px / 1.4 mm, full 1.9 px / 6.0 mm. The test image isn't a
    // hand (presence ~0), where the model's answers are least settled, so the full model gets more room.
    CHECK(worst < (lite ? 2.0f : 3.0f));              // image pixels (the crop is 220 px, the model sees 224)
    CHECK(worst_world < (lite ? 0.004f : 0.008f));    // 4 mm / 8 mm
    CHECK(std::fabs(la.presence - lb.presence) < 0.03f);
    CHECK(std::fabs(la.right_score - lb.right_score) < 0.03f);
}

static void test_backbone_cdsp_precision() {
    fht::Backbone::Precision p = fht::Backbone::Precision::Int8;
    CHECK(fht::Backbone::precision_of("cdsp_hmx", p));
    CHECK(p == fht::Backbone::Precision::CdspHmx);
    CHECK(fht::Backbone::precision_of("ncnn_fp16", p) && p == fht::Backbone::Precision::Fp16);
    CHECK(!fht::Backbone::precision_of("unknown_mode", p));
    fht::Backbone bb;
    std::string err;
    CHECK(!bb.load("/nonexistent/umetrack_backbone", fht::Backbone::Precision::CdspHmx, 2, err));
    CHECK(!err.empty());
}

int main() {
    test_backbone_cdsp_precision();
#ifdef FHT_WITH_NCNN
    compare(true);
    compare(false);
#else
    std::printf("built without ncnn: nothing to compare\n");
#endif
    if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
    else std::printf("model tests passed\n");
    return failures ? 1 : 0;
}
