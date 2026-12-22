#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "fht/math.h"

namespace fht {

class PinchScrollMotion {
public:
    enum class Sample { Unavailable, Open, Closed };
    struct Output {
        bool active = false;
        float axis = 0;
    };

    Output update(Sample sample, float contact_y, int64_t capture_ns, int64_t display_ns) {
        if (sample == Sample::Closed && !std::isfinite(contact_y)) {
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
        const bool fresh = sample != Sample::Unavailable && capture_ns > capture_ns_;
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
                    ? std::clamp((contact_y - contact_y_) / sample_dt, -4.0f, 4.0f)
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
        // Laser speeds at 1 m, m/s: where the stick starts to move and where it's all the way over (Minty: twice as
        // sensitive as PR #25's 0.90). The glide ends once the stick is under kGlideEnd: the laser waits for the
        // glide, and the last faint part scrolls nothing you'd notice.
        constexpr float deadzone = 0.035f, full_speed = 0.45f, kGlideEnd = 0.2f;
        if (state_ == State::Coasting) {
            const float elapsed = static_cast<float>(display_ns - release_ns_) * 1e-9f;
            speed_ = release_speed_ * std::exp(-elapsed / 0.25f);
            if (std::abs(speed_) <= deadzone + kGlideEnd * (full_speed - deadzone)) {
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
    bool coasting() const { return state_ == State::Coasting; }

private:
    enum class State { Idle, Dragging, Coasting };
    State state_ = State::Idle;
    float contact_y_ = 0, speed_ = 0, target_speed_ = 0, release_speed_ = 0;
    int64_t capture_ns_ = 0, display_ns_ = 0, fresh_ns_ = 0, release_ns_ = 0;
};

// The middle pinch's scroll. Any new pinch (bits 0-3 of `pinches`: index to little finger) stops a page that's still
// gliding. As on a phone, that pinch only stops the page: it doesn't click too (stopping()).
class PinchScroll {
public:
    static constexpr uint8_t kMiddle = 1 << 1;

    PinchScrollMotion::Output update(uint8_t pinches, bool fresh, float contact_y, int64_t capture_ns, int64_t display_ns) {
        using Sample = PinchScrollMotion::Sample;
        if (fresh) {
            const uint8_t others = pinches & 0x0f & ~kMiddle;
            if ((pinches & ~pinches_ & 0x0f) && motion_.coasting()) {
                motion_.reset();
                stopping_ = others != 0;
            }
            if (!others) stopping_ = false;
            pinches_ = pinches;
        }
        const auto sample = !fresh ? Sample::Unavailable : (pinches & kMiddle) ? Sample::Closed : Sample::Open;
        return motion_.update(sample, contact_y, capture_ns, display_ns);
    }

    bool dragging() const { return motion_.dragging(); }
    bool coasting() const { return motion_.coasting(); }
    bool active() const { return dragging() || coasting(); }
    bool stopping() const { return stopping_; }  // the pinch that stopped a glide is still closed: no click from it
    void reset() {
        motion_.reset();
        pinches_ = 0;
        stopping_ = false;
    }

private:
    PinchScrollMotion motion_;
    uint8_t pinches_ = 0;
    bool stopping_ = false;
};

// Holds the laser where it was while a scroll lasts, then eases it back to the hand. SteamVR scrolls the window under
// the laser and stops as soon as the laser leaves it, which the scrolling hand's own movement did.
class LaserHold {
public:
    Pose update(const Pose& live, bool hold, int64_t now_ns) {
        if (hold) {
            if (state_ != State::Held) held_ = state_ == State::Easing ? shown_ : live;
            state_ = State::Held;
            return shown_ = held_;
        }
        if (state_ == State::Held) state_ = State::Easing, since_ns_ = now_ns;
        if (state_ == State::Easing) {
            const float k = static_cast<float>(now_ns - since_ns_) / kEaseNs;
            if (k < 1) {
                const float s = k * k * (3 - 2 * k);
                Quat a = held_.orientation, b = live.orientation;
                if (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z < 0) b = {-b.w, -b.x, -b.y, -b.z};
                Quat q{a.w + (b.w - a.w) * s, a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * s, a.z + (b.z - a.z) * s};
                const float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
                shown_.position = lerp(held_.position, live.position, s);
                shown_.orientation = n > 1e-6f ? Quat{q.w / n, q.x / n, q.y / n, q.z / n} : b;
                return shown_;
            }
            state_ = State::Live;
        }
        return live;
    }
    void reset() { state_ = State::Live; }

private:
    static constexpr float kEaseNs = 80e6f;
    enum class State { Live, Held, Easing };
    State state_ = State::Live;
    Pose held_{}, shown_{};
    int64_t since_ns_ = 0;
};

}  // namespace fht
