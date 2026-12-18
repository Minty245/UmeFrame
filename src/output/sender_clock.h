#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace fht {

// Maps this machine's clock to the sender's: offset = arrival - send of the quickest deliveries (the clock difference
// plus the shortest one-way trip). Follows Steam Link's own clock sync (SVLRoot::SymmetricTimingUpdate, one way):
//  - A quicker packet moves the offset towards it by a share that shrinks as the estimate settles, at most 0.1 ms
//    per packet once settled. Taking each quicker packet at once stepped the shown time forward by several ms whenever one came in
//    over Wi-Fi, which shows as judder in a moving hand.
//  - A slower packet lets it creep back up, at most 5 us per packet.
//  - Packets far outside the settled window are outliers: they cost confidence instead of moving the offset. Once
//    confidence runs low (the route really changed), it starts over from the next packet.
// observe() returns true on a jump of over 500 ms (a restarted sender or a clock change), which also starts over.
class SenderClock {
public:
    bool observe(int64_t send_ns, int64_t arrival_ns) {
        const int64_t delta = arrival_ns - send_ns;
        const bool jumped = confidence_ > 0 && std::llabs(delta - offset_ns_) > 500'000'000;
        if (confidence_ == 0 || jumped) {
            offset_ns_ = delta;
            confidence_ = 1;
            return jumped;
        }
        const double window = 1e9 / (confidence_ + 5);  // ns: ~170 ms at first, 2.5 ms once settled
        const double gain = 5.0 / (confidence_ + 5);
        const int64_t error = delta - offset_ns_;
        if (error <= 0) {
            if (error >= -window / 2) {
                // Uncapped while still settling (the first ~20 packets), so a slow first packet doesn't leave the
                // hands late for seconds.
                const int64_t step = std::llround(-error * gain);
                offset_ns_ -= confidence_ < 20 ? step : std::min(kMaxStepDownNs, step);
                if (confidence_ < kMaxConfidence) ++confidence_;
            } else {
                confidence_ = confidence_ < 20 ? 0 : confidence_ - 4;
            }
        } else if (error > window) {
            --confidence_;  // a late packet says nothing about the clocks
        } else {
            offset_ns_ += std::min<int64_t>(kMaxStepUpNs, std::llround(error * gain / 10));
            if (confidence_ < kMaxConfidence) ++confidence_;
        }
        return false;
    }

    bool valid() const { return confidence_ > 0; }
    int64_t now_sender(int64_t local_ns) const { return local_ns - offset_ns_; }
    double offset_ms() const { return offset_ns_ * 1e-6; }

private:
    static constexpr int kMaxConfidence = 400;
    static constexpr int64_t kMaxStepDownNs = 100'000;
    static constexpr int64_t kMaxStepUpNs = 5'000;
    int confidence_ = 0;
    int64_t offset_ns_ = 0;
};

}  // namespace fht
