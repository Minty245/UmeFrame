#include "output/hand_photo_writer.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace fht {

using namespace handphoto;

namespace {
constexpr float kMarginM = 0.03f;     // room around the joints for the flesh and the wrist
constexpr float kMinInside = 0.6f;    // a camera must have this share of the joints in its picture
constexpr float kKeep = 0.08f;        // the camera in use stays until another scores this much better

struct Candidate {
    const CameraFrame* frame;
    const CameraCalibration* camera;
    float score;
    float lo[2], hi[2];  // the hand's box in the camera's pixels
};
}  // namespace

bool HandPhotoWriter::cut(const CameraRig& rig, const BackendInput& in, const HandState& hand, int& primary, Photo& out,
                          float around_m) {
    Vec3 joints[kJoints], center{};
    for (int j = 0; j < kJoints; ++j) {
        joints[j] = hand.joints[j].pose.position;
        center = center + joints[j] * (1.0f / kJoints);
    }
    std::vector<Candidate> found;
    for (const CameraFrame& f : in.frames) {
        if (f.camera_index < 0 || f.camera_index >= static_cast<int>(rig.cameras.size()) || !f.data) continue;
        const CameraCalibration& c = rig.cameras[f.camera_index];
        if (!c.calibrated || !c.kb4.valid()) continue;
        const Pose cam = inverse(c.head_from_camera);
        Candidate k{&f, &c, 0, {1e9f, 1e9f}, {-1e9f, -1e9f}};
        int inside = 0;
        for (const Vec3& p : joints) {
            const Vec3 q = transform(cam, p);
            double u, v;
            if (q.z < 0.03f || !c.kb4.project(q, u, v)) continue;
            if (u >= 0 && v >= 0 && u < f.width && v < f.height) ++inside;
            const float r = static_cast<float>(c.kb4.fx) * (kMarginM + around_m) / length(q);
            const float a[2] = {static_cast<float>(u), static_cast<float>(v)};
            for (int i = 0; i < 2; ++i) k.lo[i] = std::min(k.lo[i], a[i] - r), k.hi[i] = std::max(k.hi[i], a[i] + r);
        }
        if (inside < kMinInside * kJoints) continue;
        // The nearer a camera looks along your own line of sight, the more of what you should see it sees.
        const Vec3 mine = normalize(center, {0, 0, -1}), its = normalize(center - c.head_from_camera.position, {0, 0, -1});
        k.score = static_cast<float>(inside) / kJoints - std::acos(std::clamp(dot(mine, its), -1.0f, 1.0f)) +
                  (f.camera_index == primary ? kKeep : 0.0f);
        found.push_back(k);
    }
    if (found.empty()) return false;
    std::sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    primary = found[0].frame->camera_index;

    for (int j = 0; j < kJoints; ++j) out.joints[j][0] = joints[j].x, out.joints[j][1] = joints[j].y, out.joints[j][2] = joints[j].z;
    out.capture_ns = found[0].frame->timestamp_ns;
    const Pose& h = in.head;
    const float head[7] = {h.position.x, h.position.y, h.position.z, h.orientation.w, h.orientation.x, h.orientation.y, h.orientation.z};
    std::memcpy(out.head, head, sizeof(head));
    out.head_known = in.head_valid;
    for (int n = 0; n < kViews; ++n) {
        View& w = out.view[n];
        w.valid = n < static_cast<int>(found.size());
        if (!w.valid) continue;
        const Candidate& k = found[n];
        const CameraFrame& f = *k.frame;
        const Pose cam = inverse(k.camera->head_from_camera);
        const float pose[7] = {cam.position.x, cam.position.y, cam.position.z, cam.orientation.w,
                               cam.orientation.x, cam.orientation.y, cam.orientation.z};
        std::memcpy(w.camera_from_head, pose, sizeof(pose));
        // A big (near) hand is taken at half or a third of the camera's resolution.
        const float size = std::max(k.hi[0] - k.lo[0], k.hi[1] - k.lo[1]);
        const int step = std::clamp(static_cast<int>(std::ceil(size / kSize)), 1, 4), span = kSize * step;
        int at[2];
        const int dims[2] = {f.width, f.height};
        for (int i = 0; i < 2; ++i)
            at[i] = std::clamp(static_cast<int>(std::lround((k.lo[i] + k.hi[i]) / 2)) - span / 2, std::min(0, dims[i] - span),
                               std::max(0, dims[i] - span));
        const KB4& c = k.camera->kb4;
        w.f[0] = static_cast<float>(c.fx / step);
        w.f[1] = static_cast<float>(c.fy / step);
        w.f[2] = static_cast<float>((c.cx - at[0] + 0.5) / step - 0.5);
        w.f[3] = static_cast<float>((c.cy - at[1] + 0.5) / step - 0.5);
        for (int i = 0; i < 4; ++i) w.k[i] = static_cast<float>(c.k[i]);
        for (int y = 0; y < kSize; ++y) {
            uint8_t* row = w.px + y * kSize;
            const int sy = at[1] + y * step;
            if (sy < 0 || sy + step > f.height) {
                std::memset(row, 0, kSize);
                continue;
            }
            // Columns inside the camera's picture (all of them, unless the crop is larger than the picture).
            const int x0 = std::max(0, (-at[0] + step - 1) / step), x1 = std::clamp((f.width - at[0]) / step, 0, kSize);
            std::memset(row, 0, kSize);
            if (step == 1) {
                if (x1 > x0) std::memcpy(row + x0, f.data + static_cast<size_t>(sy) * f.stride + at[0] + x0, x1 - x0);
                continue;
            }
            for (int x = x0; x < x1; ++x) {
                unsigned sum = 0;
                for (int b = 0; b < step; ++b) {
                    const uint8_t* s = f.data + static_cast<size_t>(sy + b) * f.stride + at[0] + x * step;
                    for (int a = 0; a < step; ++a) sum += s[a];
                }
                row[x] = static_cast<uint8_t>((sum + step * step / 2) / (step * step));
            }
        }
    }
    return true;
}

void HandPhotoWriter::stop() {
#ifndef _WIN32
    if (!shared_) return;
    for (auto& h : shared_->hand) {
        h.newest.store(0, std::memory_order_release);
        for (auto& s : h.slot) {  // as put() writes, so nobody reads half of one
            const uint32_t q = s.seq.load(std::memory_order_relaxed) & ~1u;
            s.seq.store(q + 1, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            std::memset(&s.photo, 0, sizeof(s.photo));
            s.seq.store(q + 2, std::memory_order_release);
        }
    }
    munmap(shared_, sizeof(Shared));
#endif
    shared_ = nullptr;
    primary_ = {-1, -1};
}

bool HandPhotoWriter::write(const CameraRig& rig, const BackendInput& in, const BackendOutput& out, int64_t now_ns) {
#ifdef _WIN32
    (void)rig, (void)in, (void)out, (void)now_ns;
    return false;
#else
    if (!shared_) {
        if (tried_ns_ && now_ns - tried_ns_ < 500'000'000) return false;
        tried_ns_ = now_ns;
        shared_ = map(file_, false);
        if (!shared_) return false;
        if (now_ns - shared_->wanted_ns.load(std::memory_order_relaxed) > kWantedNs) {  // left from before: nothing of ours in it
            munmap(shared_, sizeof(Shared));
            shared_ = nullptr;
            return false;
        }
    }
    if (now_ns - shared_->wanted_ns.load(std::memory_order_relaxed) > kWantedNs) {
        stop();
        return false;
    }
    const float around = static_cast<float>(std::min(shared_->around_mm.load(std::memory_order_relaxed), 300u)) * 0.001f;
    if (!photo_) photo_ = std::make_unique<Photo>();
    for (int s = 0; s < 2; ++s) {
        const HandState& h = out.hands[s];
        // Not a hand guessed ahead without looking: its joints wouldn't be where the picture has them.
        if (!h.tracked || h.predicted) continue;
        if (cut(rig, in, h, primary_[s], *photo_, around)) put(*shared_, s, *photo_);
    }
    return true;
#endif
}

}  // namespace fht
