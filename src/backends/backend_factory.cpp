// Backend factory, plus two backends that need no models:
//   null      - reports no hands (pipeline and power testing)
//   synthetic - a hand waving in front of you, driven by the camera clock: proves frames -> backend -> drivers works
//               end to end on the Frame before a real model is in place.
#include <cmath>

#include "backends/backend.h"
#include "common/synthetic_hand.h"

namespace fht {
namespace {

class NullBackend : public Backend {
public:
    std::string name() const override { return "null"; }
    bool init(const CameraRig&, const Config&, std::string&) override { return true; }
    BackendOutput process(const BackendInput& in) override {
        BackendOutput o;
        o.hands[0].side = Side::Left;
        o.hands[1].side = Side::Right;
        o.hands[0].timestamp_ns = o.hands[1].timestamp_ns = in.frames.empty() ? 0 : in.frames[0].timestamp_ns;
        return o;
    }
    bool idle() const override { return true; }
};

class SyntheticBackend : public Backend {
public:
    std::string name() const override { return "synthetic"; }
    bool init(const CameraRig&, const Config&, std::string&) override { return true; }
    BackendOutput process(const BackendInput& in) override {
        int64_t ts = in.frames.empty() ? 0 : in.frames[0].timestamp_ns;
        double t = static_cast<double>(ts) * 1e-9;
        float pinch = static_cast<float>(0.5 - 0.5 * std::cos(t * 3.0));
        float sway = static_cast<float>(0.05 * std::sin(t * 1.3));
        auto rot_z = [](float a) { return Quat{std::cos(a / 2), 0, 0, std::sin(a / 2)}; };
        const float half_pi = 1.5707963f;
        BackendOutput o;
        o.hands[0] = make_synthetic_hand(Side::Left, Pose{{-0.17f + sway, -0.25f, -0.40f}, rot_z(half_pi)},
                                         SyntheticPose{pinch, 0.1f}, ts);
        o.hands[1] = make_synthetic_hand(Side::Right, Pose{{0.17f + sway, -0.25f, -0.40f}, rot_z(-half_pi)},
                                         SyntheticPose{1.0f - pinch, 0.1f}, ts);
        return o;
    }
    bool idle() const override { return false; }
};

}  // namespace

#ifdef FHT_WITH_ORT
std::unique_ptr<Backend> make_umetrack_backend();
#endif

std::unique_ptr<Backend> make_backend(const std::string& name) {
#ifdef FHT_WITH_ORT
    if (name == "umetrack") return make_umetrack_backend();
#endif
    if (name == "null") return std::make_unique<NullBackend>();
    if (name == "synthetic") return std::make_unique<SyntheticBackend>();
    return nullptr;  // umetrack need ONNX Runtime at build time
}

}  // namespace fht
