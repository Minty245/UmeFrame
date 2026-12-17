#include "backends/umetrack/hand_motion_filter.h"

#include <limits>

#include "backends/mediapipe/hand_fusion.h"

namespace fht::hand_motion {
namespace {

using namespace upsampler;

struct SamplePreset {
    PoweredOneEuroParams<double> position, rotation, joints;
    Vec3d velocity_cutoffs, speed_caps;
};

constexpr SamplePreset kSamplePresets[]{
    {{0.6, 5, 7.5, 3.5, 1, 0.88, 3}, {0.25, 6, 0.5, 2, 0.95, 0.5, 3}, {0.25, 6, 0.5, 2, 0.95, 0.45, 3},
     {8, 8, 10}, {3.5, 8, 8}},
    {{0.55, 3.5, 5.33, 3.5, 1, 0.87, 3}, {0.2, 6, 0.4, 2, 1, 0.5, 3}, {0.25, 6, 0.5, 2, 0.95, 0.45, 3},
     {3, 4, 8}, {5, 8, 8}},
};

Vec3d cap_vector(Vec3d velocity, double cap) {
    const double speed = norm(velocity);
    return velocity * (std::min(speed, cap) / (speed + 1e-5));
}

template <typename T>
void lowpass(T& state, T value, double cutoff, double dt, bool started) {
    state = started ? state + (value - state) * one_euro_detail::lowpass_alpha(cutoff, dt) : value;
}

Quatd to_double(Quat q) { return normalized({q.w, q.x, q.y, q.z}); }

std::array<Quatd, kJointCount> local_rotations(const HandState& hand, Quatd root_head) {
    std::array<Quatd, kJointCount> result;
    for (int joint = 0; joint < kJointCount; ++joint) {
        const int parent = kJointParents[joint];
        const Quatd parent_rotation = parent < 0 ? root_head : to_double(hand.joints[parent].pose.orientation);
        result[joint] = conj(parent_rotation) * to_double(hand.joints[joint].pose.orientation);
    }
    return result;
}

}  // namespace

std::optional<MotionSample> HandMotionFilter::add(int64_t timestamp_ns, std::optional<MotionPose> pose,
                                                Preset preset) {
    if (!pose) {
        const bool restart = active();
        reset();
        MotionSample untracked;
        untracked.restart = restart;
        return untracked;
    }
    if (preset != preset_ || has_gap(timestamp_ns)) reset();
    if (active() && timestamp_ns == timestamp_ns_) return std::nullopt;
    const double dt = active() ? (timestamp_ns - timestamp_ns_) * 1e-9 : 0;
    const auto& params = kSamplePresets[preset == Preset::Fmm ? 1 : 0];
    pose->pos = position_.filter(pose->pos, dt, params.position);
    pose->rot = rotation_.filter(normalized(pose->rot), dt, params.rotation);
    for (size_t i = 0; i < pose->angles.size(); ++i)
        pose->angles[i] = angles_[i].filter(pose->angles[i], dt, params.joints);

    MotionSample next;
    next.pose = *pose;
    next.tracked = true;
    next.restart = !active();
    if (active()) {
        lowpass(velocity_, (pose->pos - previous_.pose.pos) / dt, params.velocity_cutoffs.x, dt, velocity_started_);
        lowpass(angular_velocity_, rotvec(pose->rot * conj(previous_.pose.rot)) / dt, params.velocity_cutoffs.y, dt,
                velocity_started_);
        next.velocity = cap_vector(velocity_, params.speed_caps.x);
        next.angular_velocity = cap_vector(angular_velocity_, params.speed_caps.y);
        for (size_t i = 0; i < pose->angles.size(); ++i) {
            lowpass(angle_rates_[i], (pose->angles[i] - previous_.pose.angles[i]) / dt, params.velocity_cutoffs.z, dt,
                    velocity_started_);
            next.angle_rates[i] = std::clamp(angle_rates_[i], -params.speed_caps.z, params.speed_caps.z);
        }
        velocity_started_ = true;
    }
    previous_ = next;
    timestamp_ns_ = timestamp_ns;
    preset_ = preset;
    return next;
}

HandState MotionSkinner::skin(const umetrack::HandSkeleton& skeleton, const MotionPose& pose,
                                const Pose& room_from_head, bool right) {
    Pose root{{float(pose.pos.x), float(pose.pos.y), float(pose.pos.z)},
              {float(pose.rot.w), float(pose.rot.x), float(pose.rot.y), float(pose.rot.z)}};
    auto wrist = umetrack::Mat4::from_pose(root);
    std::array<float, umetrack::kJoints> angles;
    std::copy(pose.angles.begin(), pose.angles.end(), angles.begin());
    if (right) wrist = wrist * umetrack::Mat4::scale(-1, 1, 1);
    mediapipe::Hand3D hand;
    hand.right = right;
    hand.presence = 1;
    hand.joints = umetrack::to_mediapipe_order(skeleton.skin(angles, wrist), skeleton.thumb_base(wrist));
    const auto head_from_room = inverse(room_from_head);
    for (auto& point : hand.joints) point = transform(head_from_room, point);
    return mediapipe::to_openxr(hand, 0);
}

void MotionSkinner::initialize(const umetrack::HandSkeleton& skeleton) {
    dependencies_ = {};
    MotionPose neutral;
    const auto angles = skeleton.neutral_angles();
    std::copy(angles.begin(), angles.end(), neutral.angles.begin());
    for (const bool right : {false, true}) {
        const auto before = local_rotations(skin(skeleton, neutral, {}, right), neutral.rot);
        for (size_t angle = 0; angle < angles.size(); ++angle) {
            auto perturbed = neutral;
            perturbed.angles[angle] += 0.05;
            const auto after = local_rotations(skin(skeleton, perturbed, {}, right), neutral.rot);
            for (int joint = 0; joint < kJointCount; ++joint)
                dependencies_[right][joint][angle] = norm(rotvec(conj(before[joint]) * after[joint])) > 1e-4;
        }
    }
}

MotionJoints MotionSkinner::sample(const umetrack::HandSkeleton& skeleton, const MotionSample& input,
                                        const Pose& room_from_head, bool right) const {
    constexpr double kDelta = 0.001;
    MotionJoints result;
    const auto base = skin(skeleton, input.pose, room_from_head, right);
    result.joints_head = base.joints;
    result.tau_ms.fill(255);
    if (std::all_of(input.angle_rates.begin(), input.angle_rates.end(), [](double rate) { return rate == 0; }))
        return result;

    auto advance = input.pose;
    std::array<double, umetrack::kJoints> limit_time;
    limit_time.fill(std::numeric_limits<double>::infinity());
    for (size_t angle = 0; angle < input.angle_rates.size(); ++angle) {
        const double rate = input.angle_rates[angle];
        advance.angles[angle] += kDelta * rate;
        if (rate != 0)
            limit_time[angle] = std::max(0.0, (skeleton.limits[angle][rate > 0] - input.pose.angles[angle]) / rate);
    }
    const auto root_head = conj(to_double(room_from_head.orientation)) * input.pose.rot;
    const auto local_base = local_rotations(base, root_head);
    const auto local_advance = local_rotations(skin(skeleton, advance, room_from_head, right), root_head);
    for (int joint = 0; joint < kJointCount; ++joint) {
        result.joint_rates_local[joint] = rotvec(conj(local_base[joint]) * local_advance[joint]) / kDelta;
        double tau = std::numeric_limits<double>::infinity();
        for (size_t angle = 0; angle < input.angle_rates.size(); ++angle)
            if (dependencies_[right][joint][angle]) tau = std::min(tau, limit_time[angle]);
        if (std::isfinite(tau)) result.tau_ms[joint] = static_cast<uint8_t>(std::min(254.0, std::floor(tau * 1000)));
    }
    return result;
}

}  // namespace fht::hand_motion
