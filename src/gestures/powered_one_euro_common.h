#pragma once

#include <cmath>

namespace fht {

// Shared power-law cutoff parameters; each filter retains its own derivative and jitter handling.
template <typename Scalar>
struct PoweredOneEuroParams {
    Scalar min_cutoff_hz = 0.6f, d_cutoff_hz = 5.0f, beta = 7.5f, power = 3.5f, gain = 1.0f, speed_offset = 0.88f,
          jitter_ratio = 3.0f;

    Scalar cutoff(Scalar speed) const {
        return min_cutoff_hz + beta * (std::pow(speed + speed_offset, power) - std::pow(speed_offset, power));
    }
};

namespace one_euro_detail {
// Preserve the precision and evaluation order used by each implementation.
inline float lowpass_alpha(float cutoff, float dt) {
    return dt / (dt + 1.0f / (2.0f * 3.14159265f * cutoff));
}
inline double lowpass_alpha(double cutoff, double dt) {
    constexpr double pi = 3.14159265358979323846;
    return dt / (1 / (2 * pi * cutoff) + dt);
}
}  // namespace one_euro_detail

}  // namespace fht
