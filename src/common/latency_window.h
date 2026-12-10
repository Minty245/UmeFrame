#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fht {

// A fixed-memory reporting window. Percentiles use 1 ms buckets and round up; the last bucket uses the actual max.
class LatencyWindow {
public:
    void add(double ms) {
        if (!std::isfinite(ms) || ms < 0) return;
        ++bins_[static_cast<int>(std::min(ms, double(kLast)))];
        ++count_;
        sum_ += ms;
        max_ = std::max(max_, ms);
    }

    uint32_t count() const { return count_; }
    double mean() const { return count_ ? sum_ / count_ : 0; }
    double max() const { return max_; }

    double p95() const {
        if (!count_) return 0;
        const auto rank = (uint64_t(count_) * 95 + 99) / 100;
        uint64_t seen = 0;
        for (int i = 0; i < kLast; ++i) {
            seen += bins_[i];
            if (seen >= rank) return std::min(double(i + 1), max_);
        }
        return max_;
    }

private:
    static constexpr int kLast = 256;
    std::array<uint32_t, kLast + 1> bins_{};
    uint32_t count_ = 0;
    double sum_ = 0, max_ = 0;
};

}  // namespace fht
