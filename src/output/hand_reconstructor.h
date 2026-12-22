#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "fht/hand.h"
#include "common/motion_math.h"
#include "gestures/displacement_one_euro.h"

namespace fht::upsampler {

struct Body {
    Vec3d position{};
    Quatd rotation{};
    std::array<Quatd, kJointCount> locals{};
    std::array<Vec3d, kJointCount> offsets{};
    Quatd aim{};
};

struct Sample {
    int64_t t_ns = 0;
    uint8_t preset = 0;
    bool restart = false;
    bool snap_aim = false;  // show this sample's aim at once instead of blending to it (a click just pinned the laser)
    Body pose;
    Vec3d v{}, w{};
    std::array<Vec3d, kJointCount> joint_rates{};
    std::array<uint8_t, kJointCount> tau_ms = [] {
        std::array<uint8_t, kJointCount> ages{};
        ages.fill(255);
        return ages;
    }();
};

class HandReconstructor {
public:
    bool on_sample(const Sample& sample);
    void untracked();
    void reset_clock();
    void set_prediction_strength(double strength) { strength_ = strength; }

    std::optional<Body> query(int64_t t_ns);
    // After a successful query, read the same segment without advancing query state.
    Body evaluate(int64_t t_ns) const;
    Pose aim_at_query(const Pose& aim, const Body& result) const;
    unsigned take_query_resets() { return std::exchange(query_resets_, 0); }

    static Body to_local(Pose root, const HandState& world);
    static HandState compose(const Body& pose, HandState hand);

private:
    void restart();
    void reset_query();
    void update_base(double sample_dt);
    void build_endpoint();
    double segment_duration() const;
    double placement(int64_t t_ns) const;

    std::optional<Sample> sample_;
    Body end_{}, prev_end_{};
    double base_ = 0.077, prev_base_ = 0.077;
    int64_t prev_sample_ns_ = 0;
    bool base_started_ = false;
    double strength_ = 0.5;
    std::array<double, 7> lead_history_{};
    size_t lead_count_ = 0, next_lead_ = 0;
    std::optional<int64_t> last_query_ns_;
    Body last_output_{};
    DisplacementOneEuroFilter<Vec3d> root_position_;
    DisplacementOneEuroFilter<Quatd> root_rotation_;
    std::array<DisplacementOneEuroFilter<Quatd>, kJointCount> joints_{};
    unsigned query_resets_ = 0;
};

}  // namespace fht::upsampler
