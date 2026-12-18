#pragma once

#include <cmath>
#include <cstdint>

#include "common/motion_math.h"

namespace fht {

// The velocity SteamVR extrapolates a hand with, measured from the device poses actually shown and smoothed.
// The reconstruction segment's own velocity flips at once when a hand reverses, and SteamVR then carries the hand
// past the turn. Steam Link does the same on Quest 3: it smooths the wrist velocity 80/20 per update before sending
// it (about 50 ms at 90 Hz). This is that, as a time constant, so it behaves the same at any display rate.
class DisplayVelocity {
public:
    struct Result {
        upsampler::Vec3d v{}, w{};  // m/s and rad/s, world frame
    };

    static constexpr double kTimeConstant = 0.05;   // s: 0.8 / 0.2 per frame at 90 Hz
    static constexpr double kMaxGap = 0.1;          // s: a longer gap between shown poses starts over
    // Glitch limits only, above real hand motion: throws pass 3.5 m/s and the wrist turns at 20-30 rad/s (captures,
    // 2026-12-18). At 8 rad/s the sent turn fell short of the shown one and SteamVR's extrapolation snapped back.
    static constexpr double kMaxSpeed = 10.0;        // m/s
    static constexpr double kMaxAngularSpeed = 30.0; // rad/s

    // A shown device pose at display time t_ns. Returns the smoothed velocity to send with it.
    Result update(upsampler::Vec3d position, upsampler::Quatd rotation, int64_t t_ns) {
        if (!have_ || t_ns <= last_ns_ || (t_ns - last_ns_) * 1e-9 > kMaxGap) {
            have_ = true;
            started_ = false;
            last_ns_ = t_ns;
            last_position_ = position;
            last_rotation_ = rotation;
            out_ = {};
            return out_;
        }
        const double dt = (t_ns - last_ns_) * 1e-9;
        const upsampler::Vec3d v = clamp_norm((position - last_position_) / dt, kMaxSpeed);
        const upsampler::Vec3d w =
            clamp_norm(upsampler::rotvec(upsampler::normalized(rotation * upsampler::conj(last_rotation_))) / dt,
                       kMaxAngularSpeed);
        if (!started_) {
            out_ = {v, w};
            started_ = true;
        } else {
            const double alpha = 1 - std::exp(-dt / kTimeConstant);
            out_.v = out_.v + (v - out_.v) * alpha;
            out_.w = out_.w + (w - out_.w) * alpha;
        }
        last_ns_ = t_ns;
        last_position_ = position;
        last_rotation_ = rotation;
        return out_;
    }

    // Lost hand, or the device pose moved to something else (hand vs laser): start over.
    void reset() { have_ = false; }

private:
    static upsampler::Vec3d clamp_norm(upsampler::Vec3d v, double max) {
        const double n = upsampler::norm(v);
        return n > max ? v * (max / n) : v;
    }

    bool have_ = false, started_ = false;
    int64_t last_ns_ = 0;
    upsampler::Vec3d last_position_{};
    upsampler::Quatd last_rotation_{};
    Result out_{};
};

}  // namespace fht
