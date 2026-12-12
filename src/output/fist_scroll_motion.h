#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace fht {

class FistScrollMotion {
public:
    enum class Sample { Canceled, Unavailable, Open, Closed };
    struct Output {
        bool active = false;
        float axis = 0;
    };

    Output update(Sample sample, float contact_y, int64_t capture_ns, int64_t display_ns) {
        if (sample == Sample::Canceled || (sample == Sample::Closed && !std::isfinite(contact_y))) {
            reset();
            return {};
        }
        if (sample == Sample::Closed && state_ != State::Dragging) {
            state_ = State::Dragging;
            contact_y_ = contact_y;
            speed_ = target_speed_ = 0;
            capture_ns_ = capture_ns;
            fresh_ns_ = display_ns_ = display_ns;
            return {true, 0};
        }
        if (state_ == State::Idle) return {};
        const bool measured = sample == Sample::Closed || sample == Sample::Open;
        const bool fresh = measured && capture_ns > capture_ns_;
        if (state_ == State::Dragging && !fresh && display_ns - fresh_ns_ > 85'000'000) {
            reset();
            return {};
        }
        const float dt = std::clamp(static_cast<float>(display_ns - display_ns_) * 1e-9f, 0.0f, 0.03f);
        display_ns_ = display_ns;
        if (fresh) {
            const float sample_dt = static_cast<float>(capture_ns - capture_ns_) * 1e-9f;
            if (state_ == State::Dragging && sample_dt > 0.10f) speed_ = target_speed_ = 0;
            if (sample == Sample::Closed) {
                target_speed_ = sample_dt >= 0.004f && sample_dt <= 0.10f
                    ? std::clamp((contact_y - contact_y_) / sample_dt, -1.4f, 1.4f)
                    : 0.0f;
                contact_y_ = contact_y;
            }
            capture_ns_ = capture_ns;
            fresh_ns_ = display_ns;
        }
        if (state_ == State::Dragging && fresh && sample == Sample::Open) {
            // A quick flick can contribute only one camera step before the hand opens. Preserve
            // that measured velocity even if the drag filter has not had time to reach it.
            release_speed_ = std::abs(target_speed_) > std::abs(speed_) ? target_speed_ : speed_;
            if (std::abs(release_speed_) < 0.18f) {
                reset();
                return {};
            }
            state_ = State::Coasting;
            release_ns_ = display_ns;
        }
        constexpr float deadzone = 0.035f, full_speed = 0.90f;
        if (state_ == State::Coasting) {
            const float elapsed = static_cast<float>(display_ns - release_ns_) * 1e-9f;
            speed_ = release_speed_ * std::exp(-elapsed / 0.19f);
            if (elapsed > 0.65f || std::abs(speed_) <= deadzone) {
                reset();
                return {};
            }
        } else {
            if (display_ns - fresh_ns_ > 55'000'000) target_speed_ = 0;
            speed_ += (target_speed_ - speed_) * (dt / (dt + 0.018f));
        }
        // SteamVR's scroll axis has the opposite sign to natural content motion.
        const float magnitude = std::clamp((std::abs(speed_) - deadzone) / (full_speed - deadzone), 0.0f, 1.0f);
        return {true, -std::copysign(magnitude, speed_)};
    }

    void reset() { state_ = State::Idle; }
    bool dragging() const { return state_ == State::Dragging; }

private:
    enum class State { Idle, Dragging, Coasting };
    State state_ = State::Idle;
    float contact_y_ = 0, speed_ = 0, target_speed_ = 0, release_speed_ = 0;
    int64_t capture_ns_ = 0, display_ns_ = 0, fresh_ns_ = 0, release_ns_ = 0;
};

}  // namespace fht
