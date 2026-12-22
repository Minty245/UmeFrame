#include "output/hand_reconstructor.h"

#include <algorithm>

#include "output/upsampler_preset.h"

namespace fht::upsampler {
namespace {

constexpr double kFixedBase = 0.077;
constexpr double kMaxLead = 0.1;
constexpr double kMaxHorizon = 0.2;
constexpr double kMinSegment = 0.001;
constexpr int64_t kStaleGapNs = 80'000'000, kQueryGapNs = 200'000'000;
constexpr std::array<double, 3> kOffsets{-0.015, -0.015, -0.030};
constexpr PoweredOneEuroParams<double> kPost{10000, 10000, 100, 1, 1, 1, 1};
// OpenXR lists the palm first, but the wrist is its parent.
constexpr std::array<int, kJointCount> kTreeOrder{1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                                 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};

double seconds(int64_t ns) { return static_cast<double>(ns) * 1e-9; }
Vec3d to_double(Vec3 v) { return {v.x, v.y, v.z}; }
Quatd to_double(Quat q) { return normalized(Quatd{q.w, q.x, q.y, q.z}); }
Vec3 to_float(Vec3d v) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }
Quat to_float(Quatd q) {
    return {static_cast<float>(q.w), static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z)};
}

}  // namespace

bool HandReconstructor::on_sample(const Sample& sample) {
    if ((sample.preset != 0 && sample.preset != 2) || (sample_ && sample.t_ns <= sample_->t_ns)) return false;

    const bool gap = sample_ && sample.t_ns - sample_->t_ns > kStaleGapNs;
    const bool preset_change = sample_ && sample.preset != sample_->preset;
    if (sample.restart || gap || preset_change) restart();

    const bool first = !sample_;
    const double dt = first ? 0.0 : seconds(sample.t_ns - sample_->t_ns);
    prev_sample_ns_ = first ? sample.t_ns : sample_->t_ns;
    prev_end_ = first ? sample.pose : end_;
    prev_base_ = base_;
    sample_ = sample;

    update_base(dt);
    end_ = sample.pose;
    if (first) prev_base_ = base_;
    else build_endpoint();
    if (sample.snap_aim) prev_end_.aim = end_.aim;
    return true;
}

void HandReconstructor::untracked() {
    if (!sample_) return;
    restart();
}

void HandReconstructor::reset_clock() {
    restart();
    last_query_ns_.reset();
}

void HandReconstructor::restart() {
    sample_.reset();
    base_ = kFixedBase;
    reset_query();
}

void HandReconstructor::reset_query() {
    lead_count_ = next_lead_ = 0;
    base_started_ = false;
    root_position_.reset();
    root_rotation_.reset();
    for (auto& j : joints_) j.reset();
}

void HandReconstructor::update_base(double sample_dt) {
    if (!lead_count_) {
        base_ = kFixedBase;
        return;
    }
    const double peak = *std::max_element(lead_history_.begin(), lead_history_.begin() + lead_count_);
    if (base_started_) base_ += one_euro_detail::lowpass_alpha(1.0, sample_dt) * (peak - base_);
    else base_ = peak;
    base_started_ = true;
}

void HandReconstructor::build_endpoint() {
    const auto& sample = *sample_;
    auto horizon = [&](int channel) {
        return std::clamp(base_ + kOffsets[channel], 0.0, kMaxHorizon);
    };
    // Scale the motion added to each endpoint. The endpoint times and display-rate segment stay intact.
    end_.position = end_.position + sample.v * (horizon(0) * strength_);
    end_.rotation = normalized(exp_rotation(sample.w * (horizon(1) * strength_)) * end_.rotation);
    const double h = horizon(2);
    for (int k = 0; k < kJointCount; ++k) {
        double capped = h;
        if (sample.tau_ms[k] != 255) capped = std::min(h, sample.tau_ms[k] * 0.001);
        end_.locals[k] = normalized(end_.locals[k] * exp_rotation(sample.joint_rates[k] * (capped * strength_)));
    }
}

double HandReconstructor::segment_duration() const {
    return seconds(sample_->t_ns - prev_sample_ns_) + base_ - prev_base_;
}

double HandReconstructor::placement(int64_t t_ns) const {
    const double lead = std::min(seconds(t_ns - sample_->t_ns), kMaxLead);
    return (seconds(sample_->t_ns - prev_sample_ns_) + lead - prev_base_) / segment_duration();
}

Body HandReconstructor::evaluate(int64_t t_ns) const {
    const auto& sample = *sample_;
    if (t_ns <= sample.t_ns || segment_duration() <= kMinSegment) return sample.pose;

    Body result;
    const double u = placement(t_ns);
    auto lerp = [u](Vec3d a, Vec3d b) { return a + (b - a) * u; };
    result.position = lerp(prev_end_.position, end_.position);
    result.rotation = normalized(slerp(prev_end_.rotation, end_.rotation, u));
    result.aim = normalized(slerp(prev_end_.aim, end_.aim, u));
    for (int k = 0; k < kJointCount; ++k) {
        result.locals[k] = normalized(slerp(prev_end_.locals[k], end_.locals[k], u));
        result.offsets[k] = lerp(prev_end_.offsets[k], end_.offsets[k]);
    }
    return result;
}

std::optional<Body> HandReconstructor::query(int64_t t_ns) {
    if (!sample_) return std::nullopt;
    if (t_ns <= sample_->t_ns) return evaluate(t_ns);
    if (last_query_ns_ && t_ns <= *last_query_ns_) return last_output_;
    const int64_t gap = last_query_ns_ ? t_ns - *last_query_ns_ : 0;
    if (last_query_ns_ && gap > kQueryGapNs) {
        ++query_resets_;
        reset_query();
    }

    const double lead = seconds(t_ns - sample_->t_ns);
    lead_history_[next_lead_] = std::min(lead, kMaxLead);
    next_lead_ = (next_lead_ + 1) % lead_history_.size();
    lead_count_ = std::min(lead_count_ + 1, lead_history_.size());

    Body result = evaluate(t_ns);
    const double dt = seconds(gap);
    result.position = root_position_.filter(result.position, dt, kPost);
    result.rotation = root_rotation_.filter(result.rotation, dt, kPost);
    for (int k = 0; k < kJointCount; ++k)
        result.locals[k] = joints_[k].filter(result.locals[k], dt, kPost);
    last_query_ns_ = t_ns;
    last_output_ = result;
    return result;
}

Pose HandReconstructor::aim_at_query(const Pose& aim, const Body& result) const {
    if (!sample_ || segment_duration() <= kMinSegment) return aim;
    return {aim.position + to_float(result.position - sample_->pose.position), to_float(result.aim)};
}

Body HandReconstructor::to_local(Pose root, const HandState& world) {
    Body body;
    body.position = to_double(root.position);
    body.rotation = to_double(root.orientation);
    for (int k = 0; k < kJointCount; ++k) {
        const int p = kJointParents[k];
        const Vec3d parent_pos = p < 0 ? body.position : to_double(world.joints[p].pose.position);
        const Quatd parent_rot = p < 0 ? body.rotation : to_double(world.joints[p].pose.orientation);
        const auto& joint = world.joints[k].pose;
        body.locals[k] = normalized(conj(parent_rot) * to_double(joint.orientation));
        body.offsets[k] = rotate(conj(parent_rot), to_double(joint.position) - parent_pos);
    }
    return body;
}

HandState HandReconstructor::compose(const Body& pose, HandState hand) {
    std::array<Vec3d, kJointCount> positions{};
    std::array<Quatd, kJointCount> rotations{};
    for (int k : kTreeOrder) {
        const int p = kJointParents[k];
        const Vec3d parent_pos = p < 0 ? pose.position : positions[p];
        const Quatd parent_rot = p < 0 ? pose.rotation : rotations[p];
        positions[k] = parent_pos + rotate(parent_rot, pose.offsets[k]);
        rotations[k] = normalized(parent_rot * pose.locals[k]);
        hand.joints[k].pose = {to_float(positions[k]), to_float(rotations[k])};
    }
    return hand;
}

}  // namespace fht::upsampler
