#pragma once

#include <cstdint>
#include <optional>
#include "fht/protocol.h"

namespace fht {

struct HandSampleStamp {
    uint32_t sequence = 0;
    int64_t capture_ns = 0;
    int64_t arrival_ns = 0;
    uint32_t sender = 0;
};

// Hold only the last measured room pose. A missing packet never refreshes the deadline.
class ShortHandHold {
public:
    void remember(HandSampleStamp sample) { last_ = sample; }
    void clear() { last_.reset(); }

    bool allowed(HandSampleStamp missing, int64_t now_ns) const {
        constexpr int64_t kLimit = 2'000'000'000;
        if (!last_ || missing.sender != last_->sender) return false;
        const bool stalled = missing.sequence == last_->sequence && missing.capture_ns == last_->capture_ns;
        const bool newer = wire::sequence_after(missing.sequence, last_->sequence) &&
                           missing.capture_ns >= last_->capture_ns;
        const int64_t age = now_ns - last_->arrival_ns;
        return (stalled || newer) && age >= 0 && age < kLimit;
    }

private:
    std::optional<HandSampleStamp> last_;
};

}  // namespace fht
