#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "fht/math.h"

namespace fht::umetrack {

// Visual continuity for fast hands near the headset. All poses here are in
// the tracking space. Only a confident camera measurement changes the motion.
class CloseHandRecovery {
public:
    using Points = std::array<Vec3, 21>;

    void measure(int64_t ts, const Points& pose, Vec3 head) {
        const int64_t step = ts - measured_at_;
        if (measured_at_ && step >= 5'000'000 && step <= 55'000'000) {
            const float dt = static_cast<float>(step) * 1e-9f;
            const Vec3 wrist_speed = (pose[0] - measured_[0]) * (1.0f / dt);
            wrist_velocity_ = lerp(wrist_velocity_, limited(wrist_speed, 3.0f), 0.65f);
            float finger_speed = 0;
            for (size_t j = 1; j < pose.size(); ++j) {
                const Vec3 rel_speed = ((pose[j] - pose[0]) - (measured_[j] - measured_[0])) * (1.0f / dt);
                joint_velocity_[j] = lerp(joint_velocity_[j], limited(rel_speed, 1.5f), 0.60f);
                finger_speed = std::max(finger_speed, length(joint_velocity_[j]));
            }
            samples_ = std::min(samples_ + 1, 3);
            fast_close_ = samples_ >= 3 && close_to_head(pose, head, 0.35f) &&
                          (length(wrist_velocity_) >= 0.35f || finger_speed >= 0.40f);
        } else {
            wrist_velocity_ = {};
            joint_velocity_ = {};
            samples_ = 1;
            fast_close_ = false;
        }
        measured_ = pose;
        measured_at_ = ts;
    }

    bool predict(int64_t ts, double limit_ms, Vec3 head, Points& out) const {
        const auto dt_ns = ts - measured_at_;
        if (!fast_close_ || dt_ns <= 0 || dt_ns > std::clamp(limit_ms, 0.0, 110.0) * 1e6 ||
            !close_to_head(measured_, head, 0.42f))
            return false;
        const float dt = static_cast<float>(dt_ns) * 1e-9f;
        // Gradually brake instead of carrying full velocity through a long
        // miss. Keep finger movement about the wrist small.
        const Vec3 travel = limited(wrist_velocity_ * (dt / (1.0f + 14.0f * dt)), 0.055f);
        out[0] = measured_[0] + travel;
        for (size_t j = 1; j < out.size(); ++j)
            out[j] = measured_[j] + travel + limited(joint_velocity_[j] * (dt / (1.0f + 25.0f * dt)), 0.023f);
        return true;
    }

    void missed(bool predicted, int64_t ts, const Points& shown) {
        // Save the last pose shown in the room even if the search drops and
        // creates a new track. Do not use estimates as motion observations.
        if (!gap_) {
            gap_ = true;
            fade_at_ = 0;
        }
        if (predicted) display(ts, shown);
    }

    bool recover(int64_t ts, double fade_ms, Vec3 head, Points& pose) {
        if (gap_) {
            gap_ = false;
            if (shown_at_ && ts > shown_at_ && ts - shown_at_ < 2'000'000'000 &&
                distance(shown_[0], pose[0]) < 0.24f &&
                (close_to_head(shown_, head, 0.38f) || close_to_head(pose, head, 0.38f))) {
                float largest_delta = 0;
                for (size_t j = 0; j < pose.size(); ++j) {
                    correction_[j] = shown_[j] - pose[j];
                    largest_delta = std::max(largest_delta, length(correction_[j]));
                }
                if (largest_delta > 0.008f) fade_at_ = ts;
            }
        }
        bool blending = false;
        if (fade_at_) {
            const double age = static_cast<double>(ts - fade_at_) * 1e-6;
            if (age < 0 || age >= fade_ms) fade_at_ = 0;
            else {
                const float u = static_cast<float>(age / fade_ms);
                const float remaining = 0.92f * (1.0f - u * u * (3.0f - 2.0f * u));
                for (size_t j = 0; j < pose.size(); ++j) pose[j] = pose[j] + correction_[j] * remaining;
                blending = true;
            }
        }
        display(ts, pose);
        return blending;
    }

private:
    static bool close_to_head(const Points& pose, Vec3 head, float wrist_limit) {
        return distance(pose[0], head) <= wrist_limit ||
               distance(pose[8], head) <= 0.26f || distance(pose[12], head) <= 0.26f;
    }

    static Vec3 limited(Vec3 v, float max) {
        const float n = length(v);
        return n > max ? v * (max / n) : v;
    }
    void display(int64_t ts, const Points& pose) {
        shown_at_ = ts;
        shown_ = pose;
    }

    Points measured_{}, joint_velocity_{}, shown_{}, correction_{};
    Vec3 wrist_velocity_{};
    int64_t measured_at_ = 0, shown_at_ = 0, fade_at_ = 0;
    int samples_ = 0;
    bool fast_close_ = false, gap_ = false;
};

}  // namespace fht::umetrack
