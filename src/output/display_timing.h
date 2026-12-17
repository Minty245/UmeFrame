#pragma once

#include <cmath>
#include <cstdint>

namespace fht {

// Both hands share one display target in the tracking service's clock domain.
struct DisplayTiming {
    int64_t sender_now_ns;
    double lead_seconds;

    DisplayTiming(int64_t now_ns, double display_hz, double vsync_to_photons)
        : sender_now_ns(now_ns), lead_seconds(1.0 / display_hz + vsync_to_photons) {}

    int64_t target_ns() const { return sender_now_ns + std::llround(lead_seconds * 1e9); }
};

}  // namespace fht
