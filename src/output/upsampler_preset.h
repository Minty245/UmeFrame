#pragma once

#include <array>
#include <cstdint>
#include <deque>

#include "fht/hand.h"

namespace fht::upsampler {

enum class Preset : uint8_t { Vr, Fmm = 2 };

inline constexpr std::array<int, kJointCount> kJointParents{
    1, -1, 1, 2, 3, 4, 1, 6, 7, 8, 9, 1, 11, 12, 13, 14, 1, 16, 17, 18, 19, 1, 21, 22, 23, 24
};

// Measure cadence before transport jitter. Require two seconds in the new band.
class UpsamplerPresetChooser {
public:
    Preset observe(int64_t timestamp_ns, bool tracked) {
        if (!tracked || (!samples_.empty() && timestamp_ns <= samples_.back())) return preset_;
        constexpr int64_t window = 2'000'000'000;
        while (!samples_.empty() && timestamp_ns - samples_.front() > window) samples_.pop_front();
        samples_.push_back(timestamp_ns);
        if (samples_.size() < 2) return pending_ = preset_;
        const auto next = (samples_.size() - 1) * 1e9 / (timestamp_ns - samples_.front()) < 40 ? Preset::Vr : Preset::Fmm;
        if (next != pending_) {
            pending_ = next;
            since_ = timestamp_ns;
        } else if (timestamp_ns - since_ >= window) preset_ = next;
        return preset_;
    }

private:
    std::deque<int64_t> samples_;
    Preset preset_ = Preset::Vr, pending_ = Preset::Vr;
    int64_t since_ = 0;
};

}  // namespace fht::upsampler
