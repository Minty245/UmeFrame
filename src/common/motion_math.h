#pragma once

#include <algorithm>
#include <cmath>

namespace fht::upsampler {

inline constexpr double kPi = 3.14159265358979323846;

struct Vec3d {
    double x = 0, y = 0, z = 0;
};
struct Quatd {
    double w = 1, x = 0, y = 0, z = 0;
};

inline Vec3d operator+(Vec3d a, Vec3d b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d operator-(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d operator*(Vec3d a, double b) { return {a.x * b, a.y * b, a.z * b}; }
inline Vec3d operator/(Vec3d a, double b) { return a * (1 / b); }
inline double dot(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(Vec3d v) { return std::sqrt(dot(v, v)); }
inline Vec3d cross(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Quatd operator*(Quatd a, Quatd b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline double dot(Quatd a, Quatd b) { return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z; }
inline Quatd conj(Quatd q) { return {q.w, -q.x, -q.y, -q.z}; }
inline Quatd normalized(Quatd q) {
    const double magnitude = std::sqrt(dot(q, q));
    if (magnitude == 0) return {};
    return {q.w / magnitude, q.x / magnitude, q.y / magnitude, q.z / magnitude};
}
inline Vec3d rotate(Quatd q, Vec3d v) {
    const Vec3d axis{q.x, q.y, q.z};
    const Vec3d twice_cross = cross(axis, v) * 2;
    return v + twice_cross * q.w + cross(axis, twice_cross);
}
inline Quatd slerp(Quatd a, Quatd b, double t) {
    if (t == 0) return a;
    if (t == 1) return b;
    double cosine = dot(a, b);
    if (cosine < 0) {
        cosine = -cosine;
        b = {-b.w, -b.x, -b.y, -b.z};
    }
    double left = 1 - t, right = t;
    if (cosine <= 0.99999) {
        const double theta = std::acos(cosine);
        const double sine = std::sin(theta);
        left = std::sin(left * theta) / sine;
        right = std::sin(right * theta) / sine;
    }
    return normalized({left * a.w + right * b.w, left * a.x + right * b.x,
                       left * a.y + right * b.y, left * a.z + right * b.z});
}
inline Vec3d rotvec(Quatd q) {
    const Vec3d vector{q.x, q.y, q.z};
    const double squared = dot(vector, vector);
    if (squared < 0.0037) return vector * (2 * ((q.w > 0) - (q.w < 0)));
    const double sine = std::sqrt(squared);
    double half_angle = std::atan2(sine, q.w);
    if (q.w < 0) half_angle -= kPi;
    return vector * (2 * half_angle / sine);
}
inline Quatd exp_rotation(Vec3d v) {
    const double angle = norm(v);
    if (angle == 0) return {};
    const double sine_over_angle = std::sin(angle * 0.5) / angle;
    return {std::cos(angle * 0.5), v.x * sine_over_angle, v.y * sine_over_angle, v.z * sine_over_angle};
}

}  // namespace fht::upsampler
