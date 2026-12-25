// hand_model = passthrough, the CPU side: takes the tracker's newest picture of a hand (common/hand_photo.h) and readies
// it for the shaders (photo.vert, photo.frag). No hand model: the picture itself is shown, on a surface that follows the
// hand's depth, cut out a little around the hand, or as a circle when the area is wide (hand_passthrough_area_mm). It's
// drawn where your hand is now, so the picture moves with it between two pictures; what's further from the hand stays
// where it was in the room.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

#include "common/camera_model.h"
#include "common/hand_photo.h"
#include "fht/math.h"

namespace hand_photo_view {

using fht::Pose;
using fht::Quat;
using fht::Vec3;
namespace hp = fht::handphoto;

constexpr int kSize = hp::kSize, kViews = hp::kViews;
constexpr int kAtlasW = kSize * kViews, kAtlasH = kSize;  // the texture: the views side by side, one byte each
constexpr int kCells = 80;                                // the grid's cells each way (photo.vert)

// What the shaders need (std140; after the bones in the slot's uniform buffer). See photo.vert.
struct GpuView {
    float cam[16];  // camera from head, column-major
    float f[4];     // fx, fy, cx, cy in the picture's pixels
    float k[4];     // Kannala-Brandt
    float look[4];  // brightness, 1 = there's a picture
};
struct Gpu {
    GpuView view[kViews];
    float on[26][4], now[26][4], then[26][4];
    float turn[16], room[16];
    float mid[4];
    float c[4], x[4], y[4];
    float circle[4];
    float own[4], other[4];
};
static_assert(sizeof(GpuView) == 112 && sizeof(Gpu) == 2 * 112 + 78 * 16 + 2 * 64 + 7 * 16, "uniform layout");

// A wide area turns from the hand's shape into a circle, from the first of these to the second (meters past the hand).
constexpr float kCircleFrom = 0.025f, kCircleAt = 0.080f;
inline float roundness(float area) {
    const float t = std::clamp((area - kCircleFrom) / (kCircleAt - kCircleFrom), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

inline Vec3 middle(const Vec3 J[26]) {
    Vec3 m{};
    for (int j = 1; j < 26; ++j) m = m + J[j] * (1.0f / 25);
    return m;
}

// The circle without the area around it: big enough for an open hand's palm and most of its fingers, and the same size
// whatever the fingers do. Meters.
inline float circle_radius(const Vec3 J[26]) { return 0.075f * std::clamp(length(J[12] - J[1]) / 0.090f, 0.7f, 1.4f); }

class PhotoHand {
public:
    // Takes `side`'s newest picture. False if there's none newer, or the last one is still young: the picture is carried
    // with your hand at the display's rate, so 30 a second is plenty, whatever the cameras' rate (each costs CPU time).
    // brightness: 1 = the hand's average in the middle.
    bool update(const hp::Shared& s, int side, float brightness) {
        if (!photo_) photo_ = std::make_unique<hp::Photo>();
        const int64_t t = hp::newest_ns(s, side);
        if (capture_ns_ && t > capture_ns_ && t - capture_ns_ < 25'000'000) return false;
        if (!hp::get(s, side, seen_, *photo_)) return false;
        ready(*photo_, brightness);
        return true;
    }

    void ready(const hp::Photo& p, float brightness) {
        capture_ns_ = p.capture_ns;
        for (int j = 0; j < 26; ++j) joints_[j] = {p.joints[j][0], p.joints[j][1], p.joints[j][2]};
        head_known_ = p.head_known != 0;
        head_ = {{p.head[0], p.head[1], p.head[2]}, {p.head[3], p.head[4], p.head[5], p.head[6]}};
        for (int v = 0; v < kViews; ++v) view(p.view[v], v, brightness);
    }

    // The picture's bytes for the texture (kAtlasW x kAtlasH).
    static void copy(const hp::Photo& p, uint8_t* to) {
        for (int v = 0; v < kViews; ++v)
            for (int y = 0; y < kSize; ++y) {
                uint8_t* row = to + size_t(y) * kAtlasW + size_t(v) * kSize;
                if (p.view[v].valid) std::memcpy(row, p.view[v].px + size_t(y) * kSize, kSize);
                else std::memset(row, 0, kSize);
            }
    }
    void copy(uint8_t* to) const { copy(*photo_, to); }

    // For this frame: the joints now, between your eyes, the overlay (center, right, up, width), how much is shown past
    // the hand (m), and the middle of the other hand if it's shown too.
    void place(const Vec3 now[26], const Vec3& mid, const Vec3& c, const Vec3& x, const Vec3& y, float width, float area,
               const Vec3* other) {
        // Meters: a point down the wrist, the wrist, then thumb and fingers from the wrist's side to the tip.
        static constexpr float kRadius[26] = {.028f, .026f, .017f, .014f, .011f, .009f, .017f, .013f, .010f, .009f, .008f, .017f, .013f,
                                              .010f, .009f, .008f, .017f, .013f, .010f, .009f, .008f, .016f, .012f, .009f, .008f, .007f};
        constexpr float kWrist = 0.035f;  // how far below the wrist
        auto put = [](float (&to)[4], const Vec3& v, float w) { to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = w; };
        Vec3 J[2][26], axes[2][3];  // each: along the hand, across it, out of it
        std::copy(now, now + 26, J[0]);
        std::copy(joints_, joints_ + 26, J[1]);
        for (int i = 0; i < 2; ++i) {
            axes[i][0] = normalize(J[i][12] - J[i][1], {0, 1, 0});
            axes[i][2] = normalize(cross(axes[i][0], J[i][7] - J[i][22]), {0, 0, 1});
            axes[i][1] = cross(axes[i][2], axes[i][0]);
            J[i][0] = J[i][1] - axes[i][0] * kWrist;
        }
        const Vec3 z = cross(x, y);
        const float plane = dot(c - mid, z);
        auto seen = [&](const Vec3& p) {  // on the overlay, from between the eyes
            const float beyond = std::max(0.2f, dot(p - mid, z) / plane);
            const Vec3 on = mid + (p - mid) * (1 / beyond) - c;
            return Vec3{dot(on, x), dot(on, y), beyond};
        };
        for (int j = 0; j < 26; ++j) {
            const Vec3 on = seen(J[0][j]);
            put(gpu_.on[j], on, kRadius[j] / on.z);
            put(gpu_.now[j], J[0][j], 0);
            put(gpu_.then[j], J[1][j], 0);
        }
        auto part = [](const Vec3& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; };
        std::memset(gpu_.turn, 0, sizeof(gpu_.turn));
        for (int col = 0; col < 3; ++col)
            for (int k = 0; k < 3; ++k) {
                const Vec3 v = axes[1][k] * part(axes[0][k], col);
                gpu_.turn[col * 4] += v.x, gpu_.turn[col * 4 + 1] += v.y, gpu_.turn[col * 4 + 2] += v.z;
            }
        // Where the room was: only if the head pose fits (the hand then can't be far from the hand now).
        std::memset(gpu_.room, 0, sizeof(gpu_.room));
        const Vec3 own = middle(now);
        if (head_known_ && distance(transform(head_, middle(joints_)), own) < 0.25f) {
            matrix(inverse(head_), gpu_.room);
            gpu_.room[15] = 1;
        }
        const Vec3 at = seen(own);
        put(gpu_.mid, mid, 0);
        put(gpu_.c, c, width / 2);
        put(gpu_.x, x, 0);
        put(gpu_.y, y, 0);
        put(gpu_.circle, {at.x, at.y, circle_radius(now) / at.z}, roundness(area));
        put(gpu_.own, own, 0);
        put(gpu_.other, other ? *other : Vec3{}, other ? 1.0f : 0.0f);
    }

    const Gpu& gpu() const { return gpu_; }
    int64_t capture_ns() const { return capture_ns_; }

private:
    static void matrix(const Pose& p, float (&m)[16]) {
        const Vec3 col[4] = {rotate(p.orientation, {1, 0, 0}), rotate(p.orientation, {0, 1, 0}), rotate(p.orientation, {0, 0, 1}), p.position};
        for (int c = 0; c < 4; ++c) m[c * 4] = col[c].x, m[c * 4 + 1] = col[c].y, m[c * 4 + 2] = col[c].z, m[c * 4 + 3] = 0;
        m[15] = 1;
    }

    void view(const hp::View& in, int n, float brightness) {
        GpuView& g = gpu_.view[n];
        std::memset(&g, 0, sizeof(g));
        if (!in.valid) return;
        const float* q = in.camera_from_head;
        const Pose cam{{q[0], q[1], q[2]}, {q[3], q[4], q[5], q[6]}};
        matrix(cam, g.cam);
        std::memcpy(g.f, in.f, sizeof(g.f));
        std::memcpy(g.k, in.k, sizeof(g.k));
        // The hand's brightness decides the exposure (measured over its joints, but the fingertips), eased over pictures so
        // it doesn't flicker.
        float sum = 0;
        int count = 0;
        const fht::KB4 lens{in.f[0], in.f[1], in.f[2], in.f[3], {in.k[0], in.k[1], in.k[2], in.k[3]}};
        for (int j = 0; j < 26; ++j) {
            double u, v;
            if (j == 5 || (j >= 10 && j % 5 == 0) || !lens.project(transform(cam, joints_[j]), u, v)) continue;
            const int x = static_cast<int>(std::lround(u)), y = static_cast<int>(std::lround(v));
            if (x < 2 || y < 2 || x >= kSize - 2 || y >= kSize - 2) continue;
            for (int b = -2; b <= 2; ++b)
                for (int a = -2; a <= 2; ++a) sum += in.px[size_t(y + b) * kSize + x + a];
            count += 25;
        }
        if (count) {
            const float mean = std::max(4.0f, sum / static_cast<float>(count));
            level_[n] = level_[n] <= 0 ? mean : level_[n] + (mean - level_[n]) * 0.08f;
        }
        g.look[0] = level_[n] > 0 ? std::clamp(255 * 0.42f * brightness / level_[n], 0.3f, 8.0f) : 1.0f;
        g.look[1] = 1;
    }

    std::unique_ptr<hp::Photo> photo_;
    uint32_t seen_ = 0;
    int64_t capture_ns_ = 0;
    Gpu gpu_{};
    Vec3 joints_[26]{};  // in the picture (head frame)
    Pose head_;          // where the head was then
    bool head_known_ = false;
    std::array<float, kViews> level_{};
};

}  // namespace hand_photo_view
