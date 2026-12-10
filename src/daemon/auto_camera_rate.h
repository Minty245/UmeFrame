#pragma once

#include <chrono>

namespace fht {

// Fast hands Auto waits for a settled hand state and gives the cameras time
// to resume after a switch. The caller acknowledges a successfully sent command.
class AutoCameraRate {
public:
    using Clock = std::chrono::steady_clock;
    enum class Rate { Unknown, Normal, Sixty };

    Rate update(Clock::time_point now, bool both, bool any = false, bool playtime = false) {
        if (!observed_ || both != both_) {
            observed_ = true;
            both_ = both;
            stable_since_ = now;
        }
        if (applied_ == Rate::Unknown) return Rate::Normal;
        if (playtime) return applied_ == Rate::Sixty ? Rate::Normal : Rate::Unknown;
        if (now - applied_at_ < std::chrono::milliseconds(1500)) return Rate::Unknown;
        if (both && applied_ == Rate::Normal && now - stable_since_ >= std::chrono::milliseconds(300))
            return Rate::Sixty;
        // Keep the camera cadence through a short one-hand recovery, including
        // the driver's visual hold. With both hands down, save power sooner.
        const auto off_delay = std::chrono::milliseconds(any ? 2000 : 600);
        if (!both && applied_ == Rate::Sixty && now - stable_since_ >= off_delay)
            return Rate::Normal;
        return Rate::Unknown;
    }

    void applied(Clock::time_point now, Rate rate) {
        applied_ = rate;
        applied_at_ = now;
    }

private:
    bool observed_ = false, both_ = false;
    Clock::time_point stable_since_{}, applied_at_{};
    Rate applied_ = Rate::Unknown;
};

}  // namespace fht
