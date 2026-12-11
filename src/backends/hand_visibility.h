#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>

#include "backends/backend.h"

namespace fht {

// An established hand can have clear image evidence yet less precise fingers
// during fast motion. Never initialize from this band or let it renew itself.
inline bool continue_measured_pose(float sigma, float limit, float existence, int good_frames,
                                   int64_t since_strict, int64_t step, float wrist_error) {
    return good_frames >= 3 && sigma > limit && sigma <= std::min(0.022f, 1.30f * limit) &&
           existence >= 0.70f && since_strict > 0 && since_strict <= 150'000'000 &&
           step > 0 && step <= 55'000'000 && wrist_error < 0.05f;
}

inline bool can_predict_missing_hand(int good_frames, int64_t measured_age_ns, double limit_ms) {
    return good_frames >= 3 && measured_age_ns > 0 &&
           measured_age_ns <= std::min(limit_ms, 50.0) * 1'000'000;
}

inline bool plausible_short_prediction(const std::array<Vec3, 21>& measured, const std::array<Vec3, 21>& estimated) {
    if (!(distance(estimated[0], measured[0]) <= 0.045f)) return false;
    for (size_t j = 1; j < measured.size(); ++j)
        if (!(distance(estimated[j], measured[j]) <= 0.075f)) return false;
    return true;
}

// Inputs are MediaPipe-order joints in the head frame (meters, forward is -Z).
// A side camera can still see the wrist after it passes the headset. Only admit
// these poses if the wrist and most of the hand fit a calibrated camera together.
inline bool plausible_hand(const std::array<Vec3, 21>& joints, const CameraRig& rig) {
    const Vec3 wrist = joints[0];
    const float span = distance(wrist, joints[12]);
    if (!(length(wrist) < 1.1f && span < 0.30f)) return false;
    if (span <= 0.06f) {
        // A fully curled middle finger can end next to the wrist. Check its
        // palm and bones before rejecting the pose as too small.
        const float palm = distance(wrist, joints[9]);
        const float proximal = distance(joints[9], joints[10]);
        const float intermediate = distance(joints[10], joints[11]);
        const float distal = distance(joints[11], joints[12]);
        if (!(palm >= 0.035f && palm <= 0.125f &&
              proximal >= 0.012f && proximal <= 0.065f &&
              intermediate >= 0.007f && intermediate <= 0.045f &&
              distal >= 0.006f && distal <= 0.040f)) return false;
    }
    if (wrist.z < 0.10f) return true;
    if (std::abs(wrist.x) < 0.18f || wrist.z > 0.8f * std::abs(wrist.x)) return false;
    for (const auto& c : rig.cameras) {
        if (!c.calibrated || !c.kb4.valid()) continue;
        const auto view = inverse(c.head_from_camera);
        int visible = 0;
        for (size_t i = 0; i < joints.size(); ++i) {
            const auto p = transform(view, joints[i]);
            double u, v;
            if (p.z > 0.0f && c.kb4.project(p, u, v) && u >= 0 && v >= 0 && u < c.width - 1 && v < c.height - 1) {
                if (++visible >= 11) return true;
            } else if (i == 0) break;
        }
    }
    return false;
}

}  // namespace fht
