#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace fht {

// Send and arrival are paired at receive time. The fastest delivery estimates
// the clock difference plus the minimum one-way network latency.
class SenderClock {
public:
    bool observe(int64_t send_ns, int64_t arrival_ns) {
        const double delta = static_cast<double>(arrival_ns - send_ns);
        const bool jumped = valid_ && std::abs(delta - offset_ns_) > 500'000'000.0;
        if (!valid_ || jumped) {
            offset_ns_ = delta;
        } else {
            const double creep = std::max<int64_t>(0, arrival_ns - arrival_ns_) * 0.0005;
            offset_ns_ = std::min(delta, offset_ns_ + creep);
        }
        valid_ = true;
        arrival_ns_ = arrival_ns;
        return jumped;
    }

    int64_t now_sender(int64_t local_ns) const { return local_ns - std::llround(offset_ns_); }
    double offset_ms() const { return offset_ns_ * 1e-6; }

private:
    bool valid_ = false;
    int64_t arrival_ns_ = 0;
    double offset_ns_ = 0;
};

}  // namespace fht
