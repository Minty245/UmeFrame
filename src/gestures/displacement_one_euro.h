#pragma once

#include "common/motion_math.h"
#include "gestures/powered_one_euro_common.h"

namespace fht::upsampler {

// Smooth displacement before dividing by the current interval. Quaternion derivatives
// remain quaternion differences blended with slerp rather than rotation-vector velocities.
template <typename T>
class DisplacementOneEuroFilter {
public:
    void reset() { started_ = derivative_started_ = false; }

    T filter(T value, double dt, const PoweredOneEuroParams<double>& params) {
        if (!started_) {
            started_ = true;
            previous_raw_ = previous_output_ = value;
            return value;
        }
        if (dt <= 0) return previous_output_;
        const T from_output = difference(value, previous_output_);
        const T from_raw = difference(value, previous_raw_);
        const double raw_speed = magnitude(from_raw) / dt;
        const double deviation_speed = params.jitter_ratio * magnitude(from_output) / dt;
        const double weight = raw_speed > deviation_speed ? 1 : raw_speed / (deviation_speed + 1e-6);
        const T displacement = blend(from_output, from_raw, weight);
        if (!derivative_started_) {
            derivative_started_ = true;
            derivative_ = displacement;
        } else {
            derivative_ = blend(derivative_, displacement, one_euro_detail::lowpass_alpha(params.d_cutoff_hz, dt));
        }
        const double speed = magnitude(derivative_) / dt;
        const double cutoff = params.cutoff(speed);
        previous_raw_ = value;
        previous_output_ = blend(previous_output_, value, params.gain * one_euro_detail::lowpass_alpha(cutoff, dt));
        return previous_output_;
    }

private:
    static T difference(T a, T b) { return a - b; }
    static double magnitude(T value) { return norm(value); }
    static double norm(double value) { return std::abs(value); }
    static double norm(Vec3d value) { return upsampler::norm(value); }
    static T blend(T a, T b, double t) { return a + (b - a) * t; }

    bool started_ = false, derivative_started_ = false;
    T previous_raw_{}, previous_output_{}, derivative_{};
};

template <>
inline Quatd DisplacementOneEuroFilter<Quatd>::difference(Quatd a, Quatd b) { return a * conj(b); }
template <>
inline double DisplacementOneEuroFilter<Quatd>::magnitude(Quatd q) {
    return 2 * std::acos(std::min(1.0, std::abs(q.w)));
}
template <>
inline Quatd DisplacementOneEuroFilter<Quatd>::blend(Quatd a, Quatd b, double t) { return normalized(slerp(a, b, t)); }

}  // namespace fht::upsampler
