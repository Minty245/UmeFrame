// Meta's powered one-euro smoothing (Quest hand tracking client, PoweredOneEuroFilterV3), rebuilt from our study of
// how it behaves; used for the pointer (aim) pose. Names and numbers only; no Meta code.
//
// A one-euro filter whose cutoff rises with speed along a power law instead of a straight line:
//   speed  = |low-pass(displacement / dt, d_cutoff)|
//   cutoff = min_cutoff + beta * ((speed + speed_offset)^power - speed_offset^power)
//   alpha  = gain * dt / (dt + 1 / (2*pi*cutoff));   y += alpha * (x - y)
// Before the derivative low-pass, the frame's displacement is blended between "raw minus last raw" and "raw minus last
// filtered", weighted min(1, raw speed / (jitter_ratio * deviation speed)) (the notes mark this weight as inferred).
// Units: meters and m/s for positions, radians and rad/s for rotations.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>

#include "fht/math.h"
#include "gestures/powered_one_euro_common.h"

namespace fht {

// Meta's presets (Quest 3 build, generic "V204" set). Root position, root rotation, joint rotations; then velocity filters
// (Hz), extrapolation offsets (ms) and max speeds (m/s, rad/s, rad/s) for each of the three.
struct MetaHandFilterPreset {
    PoweredOneEuroParams<float> root_pos, root_rot, joint_rot;
    float velocity_hz[3], extrapolation_ms[3], max_speed[3];
};

inline MetaHandFilterPreset meta_hand_filter_preset(const std::string& name) {
    if (name == "mr")  // HandsMR30hzUpsamplingV204
        return {{0.6f, 6, 8, 3.5f, 1, 0.88f, 3}, {0.3f, 6, 0.5f, 2.25f, 0.95f, 0.5f, 3}, {0.3f, 6, 0.5f, 2.25f, 0.95f, 0.45f, 3},
                {10, 20, 20}, {-42, -42, -42}, {3.5f, 8, 8}};
    if (name == "fmm")  // HandsFMM60hzUpsamplingV204 (fast motion)
        return {{0.55f, 3.5f, 5.33f, 3.5f, 1, 0.87f, 3}, {0.2f, 6, 0.4f, 2, 1, 0.5f, 3}, {0.25f, 6, 0.5f, 2, 0.95f, 0.45f, 3},
                {3, 4, 8}, {-15, -15, -30}, {5, 8, 8}};
    if (name == "pointer")  // ShellPointersUpsamplingV80: Meta's system laser pointer (heavier still-hand smoothing)
        return {{0.35f, 20, 3, 4, 1, 0.85f, 1}, {0.5f, 20, 0.77f, 50, 1, 1, 1}, {0.3f, 20, 1.6f, 2, 1, 1, 1},
                {1, 1, 1}, {-32, -55, -55}, {3.5f, 4.75f, 5.5f}};
    // HandsVR30hzUpsamplingV204 (default)
    return {{0.6f, 5, 7.5f, 3.5f, 1, 0.88f, 3}, {0.25f, 6, 0.5f, 2, 0.95f, 0.5f, 3}, {0.25f, 6, 0.5f, 2, 0.95f, 0.45f, 3},
            {8, 8, 10}, {-15, -15, -30}, {3.5f, 8, 8}};
}

// ShellPointersUpsamplingV80, applied in room space at capture time.
inline constexpr PoweredOneEuroParams<float> kPointerPosition{0.35f, 20, 3, 4, 1, 0.85f, 1};
inline constexpr PoweredOneEuroParams<float> kPointerRotation{0.5f, 20, 0.77f, 50, 1, 1, 1};

namespace velocity_one_euro_detail {
using one_euro_detail::lowpass_alpha;
inline float smoothing_alpha(const PoweredOneEuroParams<float>& p, float speed, float dt) {
    return std::clamp(p.gain * lowpass_alpha(std::max(p.cutoff(speed), 1e-3f), dt), 0.0f, 1.0f);
}
// Blend weight for the raw displacement vs the displacement from the filtered value (the jitter guard).
inline float jitter_weight(float raw_speed, float dev_speed, float ratio) {
    if (dev_speed <= 1e-9f || ratio <= 0) return 1.0f;
    return std::min(1.0f, raw_speed / (ratio * dev_speed));
}
}  // namespace velocity_one_euro_detail

// Smooth a position (meters); timestamps are absolute nanoseconds.
class VelocityOneEuroVec3 {
public:
    explicit VelocityOneEuroVec3(PoweredOneEuroParams<float> p = {}) : p_(p) {}
    void set_params(PoweredOneEuroParams<float> p) { p_ = p; }
    void reset() { init_ = false; }
    float speed() const { return speed_; }

    Vec3 filter(Vec3 x, int64_t t_ns) {
        using namespace velocity_one_euro_detail;
        if (!init_) {
            init_ = true;
            y_ = last_ = x;
            v_ = {};
            speed_ = 0;
            t_ = t_ns;
            return x;
        }
        float dt = static_cast<float>(t_ns - t_) * 1e-9f;
        if (dt <= 0) return y_;
        t_ = t_ns;
        Vec3 raw = x - last_, dev = x - y_;
        float w = jitter_weight(length(raw) / dt, length(dev) / dt, p_.jitter_ratio);
        Vec3 d = raw * w + dev * (1 - w);
        v_ = v_ + (d * (1.0f / dt) - v_) * lowpass_alpha(p_.d_cutoff_hz, dt);
        speed_ = length(v_);
        y_ = y_ + (x - y_) * smoothing_alpha(p_, speed_, dt);
        last_ = x;
        return y_;
    }

private:
    PoweredOneEuroParams<float> p_;
    bool init_ = false;
    Vec3 y_{}, last_{}, v_{};
    float speed_ = 0;
    int64_t t_ = 0;
};

// Smooth a rotation, measuring its speed as rotation vectors.
class VelocityOneEuroQuat {
public:
    explicit VelocityOneEuroQuat(PoweredOneEuroParams<float> p = {}) : p_(p) {}
    void set_params(PoweredOneEuroParams<float> p) { p_ = p; }
    void reset() { init_ = false; }
    float speed() const { return speed_; }

    Quat filter(Quat x, int64_t t_ns) {
        using namespace velocity_one_euro_detail;
        if (!init_) {
            init_ = true;
            y_ = last_ = x;
            v_ = {};
            speed_ = 0;
            t_ = t_ns;
            return x;
        }
        float dt = static_cast<float>(t_ns - t_) * 1e-9f;
        if (dt <= 0) return y_;
        t_ = t_ns;
        x = same_hemisphere(x, y_);
        Vec3 raw = rotvec(last_, x), dev = rotvec(y_, x);
        float w = jitter_weight(length(raw) / dt, length(dev) / dt, p_.jitter_ratio);
        Vec3 d = raw * w + dev * (1 - w);
        v_ = v_ + (d * (1.0f / dt) - v_) * lowpass_alpha(p_.d_cutoff_hz, dt);
        speed_ = length(v_);
        y_ = slerp(y_, x, smoothing_alpha(p_, speed_, dt));
        last_ = x;
        return y_;
    }

    // Rotation vector (axis * angle, radians) taking a to b, in world axes.
    static Vec3 rotvec(Quat a, Quat b) {
        Quat d = b * conjugate(a);
        if (d.w < 0) d = {-d.w, -d.x, -d.y, -d.z};
        Vec3 v{d.x, d.y, d.z};
        float s = length(v);
        if (s < 1e-9f) return {};
        float angle = 2.0f * std::atan2(s, d.w);
        return v * (angle / s);
    }
    static Quat same_hemisphere(Quat q, Quat ref) {
        return q.w * ref.w + q.x * ref.x + q.y * ref.y + q.z * ref.z < 0 ? Quat{-q.w, -q.x, -q.y, -q.z} : q;
    }
    static Quat slerp(Quat a, Quat b, float t) {
        b = same_hemisphere(b, a);
        float d = std::min(1.0f, a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z);
        Quat r;
        if (d > 0.9995f) {
            r = {a.w + t * (b.w - a.w), a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)};
        } else {
            float th = std::acos(d), s = std::sin(th);
            float wa = std::sin((1 - t) * th) / s, wb = std::sin(t * th) / s;
            r = {wa * a.w + wb * b.w, wa * a.x + wb * b.x, wa * a.y + wb * b.y, wa * a.z + wb * b.z};
        }
        float n = std::sqrt(r.w * r.w + r.x * r.x + r.y * r.y + r.z * r.z);
        return {r.w / n, r.x / n, r.y / n, r.z / n};
    }

private:
    PoweredOneEuroParams<float> p_;
    bool init_ = false;
    Quat y_{}, last_{};
    Vec3 v_{};
    float speed_ = 0;
    int64_t t_ = 0;
};

}  // namespace fht
