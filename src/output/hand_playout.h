#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fht {

// Both hands travel in the same packet. Estimate the time needed to bracket a display sample once
// per real packet, using the receiver's timestamp even when RunFrame drains several at once.
class HandPacketTiming {
public:
    // A new clock or a pause starts a new timeline. The caller also discards old poses in that case.
    bool observe(int64_t capture_ns, int64_t arrival_ns, uint32_t sender) {
        const double offset = (double(arrival_ns) - double(capture_ns)) * 1e-6;
        const double gap = (double(capture_ns) - double(capture_)) * 1e-6;
        const bool reset = !ready_ || sender != sender_ || gap < 0 || gap > 250 ||
                           arrival_ns < arrival_ || arrival_ns - arrival_ > 250'000'000;
        if (!reset && gap == 0) return false;
        capture_ = capture_ns;
        arrival_ = arrival_ns;
        sender_ = sender;
        if (reset) {
            ready_ = true;
            count_ = next_ = 0;
            fastest_ = offset;
            interval_ = kInitialIntervalMs;
            usual_ = tail_ = offset + interval_;
            return true;
        }

        // Arrival i minus capture i-1 is the offset needed to interpolate right up to arrival i.
        // Measuring it directly accounts for skipped captures without adding separate worst cases.
        history_[next_] = {offset, gap};
        next_ = (next_ + 1) % kWindow;
        count_ = std::min(count_ + 1, kWindow);
        std::array<double, kWindow> deadlines, gaps;
        fastest_ = offset;
        for (int i = 0; i < count_; ++i) {
            const Entry& e = history_[i];
            fastest_ = std::min(fastest_, e.offset);
            deadlines[i] = e.offset + e.gap;
            gaps[i] = e.gap;
        }
        std::nth_element(gaps.begin(), gaps.begin() + count_ / 2, gaps.begin() + count_);
        interval_ = std::clamp(gaps[count_ / 2], 5.0, 100.0);
        // Nearest-rank p90. Ignore the largest observation even during warmup.
        const int penultimate = std::max(0, count_ - 2);
        const int usual_rank = std::min(penultimate, count_ - 1 - count_ / 10);
        std::nth_element(deadlines.begin(), deadlines.begin() + penultimate, deadlines.begin() + count_);
        if (usual_rank < penultimate)
            std::nth_element(deadlines.begin(), deadlines.begin() + usual_rank, deadlines.begin() + penultimate);
        usual_ = deadlines[usual_rank];
        tail_ = deadlines[penultimate];
        return false;
    }

    // Keep the clock difference in the target, so a new fastest packet doesn't shift the timeline.
    // Use at most half the prediction budget (and a third of a camera frame) for ordinary motion.
    // Leave headroom for jitter. A prepared look-ahead already covers that interval.
    double target_ms(double fixed_ms, double extra_ms, bool ahead) const {
        if (fixed_ms > 0) return fastest_ + fixed_ms;
        const double budget = std::clamp(extra_ms, 0.0, 20.0);
        const double lead = ahead ? 0 : std::min(0.5 * budget, interval_ / 3);
        const double deadline = std::max(usual_ - lead, tail_ - 0.7 * budget);
        const double allowance = std::clamp(deadline - fastest_ - interval_, -lead, 60.0 - 1.75 * budget);
        return fastest_ + allowance + (ahead ? 0 : interval_) + 2;
    }

    double fastest_ms() const { return fastest_; }
    double interval_ms() const { return interval_; }

private:
    struct Entry { double offset, gap; };
    static constexpr int kWindow = 40;
    static constexpr double kInitialIntervalMs = 1000.0 / 30.0;  // until two captures establish cadence
    std::array<Entry, kWindow> history_{};
    int count_ = 0, next_ = 0;
    int64_t capture_ = 0, arrival_ = 0;
    uint32_t sender_ = 0;
    bool ready_ = false;
    double fastest_ = 0, usual_ = kInitialIntervalMs, tail_ = kInitialIntervalMs, interval_ = kInitialIntervalMs;
};

// Follow the target without stepping backwards when a packet is late. The rate limits use elapsed
// time so they behave the same at different display refresh rates. The two hands can have different
// look-ahead availability and therefore keep separate cursors.
class HandPlayout {
public:
    double show_ns(int64_t now_ns, double target_ms) {
        if (!started_) {
            offset_ms_ = target_ms;
            started_ = true;
        } else {
            const double dt = std::clamp((now_ns - last_ns_) * 1e-6, 0.0, 50.0);
            // About 22% per tick at the stock 90 Hz. RunFrame can run at a different rate
            // from the panel, so use elapsed time for small corrections as well as large ones.
            const double gain = -std::expm1(-dt / 45.0);
            offset_ms_ += std::clamp(gain * (target_ms - offset_ms_), -0.10 * dt, 0.16 * dt);
        }
        last_ns_ = now_ns;
        return static_cast<double>(now_ns) - offset_ms_ * 1e6;
    }

private:
    bool started_ = false;
    int64_t last_ns_ = 0;
    double offset_ms_ = 0;
};

}  // namespace fht
