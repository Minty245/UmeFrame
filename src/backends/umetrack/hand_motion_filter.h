#pragma once

#include <array>
#include <bitset>
#include <cstdint>
#include <optional>

#include "backends/umetrack/ume_geometry.h"
#include "common/motion_math.h"
#include "gestures/displacement_one_euro.h"
#include "output/upsampler_preset.h"

namespace fht::hand_motion {

struct MotionPose {
    upsampler::Vec3d pos;
    upsampler::Quatd rot;
    std::array<double, umetrack::kJoints> angles{};
};

struct MotionSample {
    MotionPose pose;
    upsampler::Vec3d velocity, angular_velocity;
    std::array<double, umetrack::kJoints> angle_rates{};
    bool tracked = false, restart = false;
};

class HandMotionFilter {
public:
    std::optional<MotionSample> add(int64_t timestamp_ns, std::optional<MotionPose> pose,
                                       upsampler::Preset preset);
    void reset() { *this = {}; }
    bool active() const { return previous_.tracked; }
    bool has_gap(int64_t timestamp_ns) const {
        return active() && (timestamp_ns < timestamp_ns_ || timestamp_ns - timestamp_ns_ > 80'000'000);
    }

private:
    upsampler::DisplacementOneEuroFilter<upsampler::Vec3d> position_;
    upsampler::DisplacementOneEuroFilter<upsampler::Quatd> rotation_;
    std::array<upsampler::DisplacementOneEuroFilter<double>, umetrack::kJoints> angles_;
    MotionSample previous_;
    upsampler::Vec3d velocity_, angular_velocity_;
    std::array<double, umetrack::kJoints> angle_rates_{};
    bool velocity_started_ = false;
    int64_t timestamp_ns_ = 0;
    upsampler::Preset preset_ = upsampler::Preset::Vr;
};

struct MotionJoints {
    std::array<JointPose, kJointCount> joints_head;
    std::array<upsampler::Vec3d, kJointCount> joint_rates_local{};
    std::array<uint8_t, kJointCount> tau_ms{};
};

class MotionSkinner {
public:
    void initialize(const umetrack::HandSkeleton& skeleton);
    MotionJoints sample(const umetrack::HandSkeleton& skeleton, const MotionSample& input,
                           const Pose& room_from_head, bool right) const;
    static HandState skin(const umetrack::HandSkeleton& skeleton, const MotionPose& pose,
                          const Pose& room_from_head, bool right);
    const std::array<std::bitset<umetrack::kJoints>, kJointCount>& dependencies(bool right) const {
        return dependencies_[right];
    }

private:
    std::array<std::array<std::bitset<umetrack::kJoints>, kJointCount>, 2> dependencies_{};
};

}  // namespace fht::hand_motion
