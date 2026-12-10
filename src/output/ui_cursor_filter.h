#pragma once

#include <algorithm>
#include <cstdint>
#include "gestures/powered_one_euro.h"

namespace fht {

// The input is the interpolated room-space pointer at this display tick.
// Dampen fine ray jitter and shorten the response as the user sweeps away.
class UiCursorFilter {
public:
    Pose update(const Pose& target, int64_t now_ns) {
        if (!ready_) {
            ready_ = true;
            last_ns_ = now_ns;
            pose_ = target;
            return pose_;
        }
        if (now_ns <= last_ns_) return pose_;
        const float dt = std::min(static_cast<float>(now_ns - last_ns_) * 1e-9f, 0.025f);
        last_ns_ = now_ns;
        const Vec3 forward{0, 0, -1};
        const float ray_step = distance(rotate(pose_.orientation, forward), rotate(target.orientation, forward));
        const float move = std::max(ray_step, 2.0f * distance(pose_.position, target.position));
        const float turn = std::clamp((move - 0.014f) / 0.073f, 0.0f, 1.0f);
        const float time_constant = 0.034f - 0.026f * turn;
        const float weight = dt / (dt + time_constant);
        pose_.position = pose_.position + (target.position - pose_.position) * weight;
        pose_.orientation = PoweredOneEuroQuat::slerp(pose_.orientation, target.orientation, weight);
        return pose_;
    }

    void reset() { ready_ = false; }

private:
    bool ready_ = false;
    int64_t last_ns_ = 0;
    Pose pose_{};
};

}  // namespace fht
