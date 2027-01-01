#include "common/psvr2_camera.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fht {

namespace {

Quat quat_normalized(Quat q) {
    float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 1e-8f) return {1, 0, 0, 0};
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

bool finite(float v) { return std::isfinite(v); }
bool finite(double v) { return std::isfinite(v); }

Pose pose_from_rotation(const float m[9], const float pos[3]) {
    Vec3 x{m[0], m[3], m[6]}, y{m[1], m[4], m[7]}, z{m[2], m[5], m[8]};
    return {{pos[0], pos[1], pos[2]}, quat_normalized(quat_from_basis(x, y, z))};
}

bool rotation_ok(const float m[9]) {
    for (int i = 0; i < 9; ++i)
        if (!finite(m[i])) return false;
    for (int r = 0; r < 3; ++r) {
        double n = std::sqrt(double(m[r * 3]) * m[r * 3] + double(m[r * 3 + 1]) * m[r * 3 + 1] +
                             double(m[r * 3 + 2]) * m[r * 3 + 2]);
        if (n < 0.8 || n > 1.2) return false;
    }
    return true;
}

}  // namespace

bool parse_psvr2_calibration(const uint8_t* block, size_t len, Psvr2Calibration& out) {
    out = Psvr2Calibration{};
    constexpr size_t kHeader = 0x18;
    constexpr size_t kConfigs = 4 * sizeof(Psvr2CameraConfig);
    constexpr size_t kTransforms = 3 * sizeof(Psvr2CameraTransform);
    if (!block || len < kHeader + kConfigs + kTransforms) return false;
    std::memcpy(out.configs, block + kHeader, kConfigs);
    std::memcpy(out.transforms, block + kHeader + kConfigs, kTransforms);
    for (int i = 0; i < 4; ++i) {
        const Psvr2CameraConfig& c = out.configs[i];
        if (c.cam_id >= 4) continue;
        if (c.width_px < 64 || c.width_px > 4096 || c.height_px < 64 || c.height_px > 4096) continue;
        if (!(c.px_mat[0] > 1.0f) || !(c.px_mat[4] > 1.0f)) continue;
        if (!finite(c.px_mat[0]) || !finite(c.px_mat[2]) || !finite(c.px_mat[4]) || !finite(c.px_mat[5])) continue;
        bool coeffs_ok = true;
        for (double v : c.coeffs) coeffs_ok = coeffs_ok && finite(v);
        if (!coeffs_ok) continue;
        out.has_config[c.cam_id] = true;
    }
    for (int i = 0; i < 3; ++i) {
        const Psvr2CameraTransform& t = out.transforms[i];
        if (t.from_cam_id >= 4 || t.to_cam_id >= 4 || t.from_cam_id == t.to_cam_id) continue;
        if (!rotation_ok(t.mat)) continue;
        bool pos_ok = true;
        for (float v : t.pos) pos_ok = pos_ok && finite(v);
        if (!pos_ok) continue;
        out.has_transform[i] = true;
    }
    out.valid = out.config(0) && out.config(1);
    return out.valid;
}

bool parse_psvr2_rotations(const uint8_t* block, size_t len, float r[2][9]) {
    if (!block || len < 0x800) return false;
    std::memcpy(r[0], block + 0x6f0, 9 * sizeof(float));
    std::memcpy(r[1], block + 0x7dc, 9 * sizeof(float));
    return rotation_ok(r[0]) && rotation_ok(r[1]);
}

Pose psvr2_tracking_pose(const uint8_t tracking[56]) {
    float f[14];
    std::memcpy(f, tracking, sizeof(f));
    Pose base{{f[0], f[1], f[2]}, quat_normalized({f[6], f[3], f[4], f[5]})};  // x, y, z, w
    Pose offset{{f[7], f[8], f[9]}, quat_normalized({f[13], f[10], f[11], f[12]})};
    return base * offset;
}

bool psvr2_camera0_from_camera1(const Psvr2Calibration& cal, Pose& out) {
    Pose poses[4];
    bool have[4] = {false, false, false, false};
    poses[0] = Pose{{0, 0, 0}, {1, 0, 0, 0}};
    have[0] = true;
    for (int round = 0; round < 4; ++round) {
        bool changed = false;
        for (int i = 0; i < 3; ++i) {
            if (!cal.has_transform[i]) continue;
            const Psvr2CameraTransform& t = cal.transforms[i];
            Pose T = pose_from_rotation(t.mat, t.pos);  // maps from_cam_id's frame to to_cam_id's frame
            if (have[t.to_cam_id] && !have[t.from_cam_id]) {
                poses[t.from_cam_id] = poses[t.to_cam_id] * T;
                have[t.from_cam_id] = true;
                changed = true;
            } else if (have[t.from_cam_id] && !have[t.to_cam_id]) {
                poses[t.to_cam_id] = poses[t.from_cam_id] * inverse(T);
                have[t.to_cam_id] = true;
                changed = true;
            }
        }
        if (!changed) break;
    }
    if (!have[1]) return false;
    out = poses[1];
    return true;
}

Pose psvr2_head_from_camera_rotation(const float r_raw[9]) {
    // The PSVR2 Toolkit's driver publishes cameraToHead = Rx(-14.5 deg) * r_raw as Prop_CameraToHeadTransform
    // (SteamVR's camera space: x right, y up, -z forward, as its projection matrix shows). Our camera frame is
    // OpenCV's (x right, y down, z forward), so convert axes with diag(1, -1, -1) on the right.
    const double a = -14.5 * 3.14159265358979323846 / 180.0;
    const double c = std::cos(a), s = std::sin(a);
    const double Rx[9] = {1, 0, 0, 0, c, -s, 0, s, c};
    double G[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            G[i * 3 + j] = Rx[i * 3 + 0] * r_raw[0 * 3 + j] + Rx[i * 3 + 1] * r_raw[1 * 3 + j] +
                           Rx[i * 3 + 2] * r_raw[2 * 3 + j];
    // R = G * diag(1, -1, -1): negate the second and third columns.
    Vec3 x{static_cast<float>(G[0]), static_cast<float>(G[3]), static_cast<float>(G[6])};
    Vec3 y{static_cast<float>(-G[1]), static_cast<float>(-G[4]), static_cast<float>(-G[7])};
    Vec3 z{static_cast<float>(-G[2]), static_cast<float>(-G[5]), static_cast<float>(-G[8])};
    return {{0, 0, 0}, quat_normalized(quat_from_basis(x, y, z))};
}

bool build_psvr2_calibration(const Psvr2Calibration& cal, const Pose& head_from_camera0, FrameCalibration& out,
                             std::string& error) {
    out = FrameCalibration{};
    const Psvr2CameraConfig* c0 = cal.config(0);
    const Psvr2CameraConfig* c1 = cal.config(1);
    if (!c0 || !c1) {
        error = "PSVR2 calibration has no camera 0/1 config";
        return false;
    }
    Pose cam0_from_cam1;
    if (!psvr2_camera0_from_camera1(cal, cam0_from_cam1)) {
        error = "PSVR2 calibration has no camera transform between camera 0 and 1";
        return false;
    }
    auto add = [&](const char* name, const Psvr2CameraConfig& c, const Pose& head_from_camera, const Pose& rel) {
        FrameCamera fc;
        fc.name = name;
        fc.serial = "psvr2";
        fc.width = kPsvr2Width;
        fc.height = kPsvr2Height;
        fc.kb4.fx = c.px_mat[0];
        fc.kb4.fy = c.px_mat[4];
        fc.kb4.cx = c.px_mat[2];
        fc.kb4.cy = c.px_mat[5];
        fc.kb4.psvr2 = true;
        for (int i = 0; i < 20; ++i) fc.kb4.p[i] = c.coeffs[i];
        fc.head_from_camera = head_from_camera;
        fc.cal_from_camera = rel;
        out.cameras.push_back(fc);
    };
    add("psvr2_left", *c0, head_from_camera0, Pose{{0, 0, 0}, {1, 0, 0, 0}});
    add("psvr2_right", *c1, head_from_camera0 * cam0_from_cam1, cam0_from_cam1);
    out.device_serial = "psvr2";
    out.head_source = "PSVR2 Toolkit calibration";
    return true;
}

void psvr2_luma_lut(uint8_t lut[256]) {
    for (int i = 0; i < 256; ++i) {
        float luma = i / 255.0f;
        float processed = (std::pow(luma, 0.75f) * 2.0f) - 0.135f;
        lut[i] = static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, processed)) * 255.0f);
    }
}

void decode_psvr2_bc4(const uint8_t* bc4, uint8_t* out, const uint8_t* lut) {
    const int blocks_x = kPsvr2TextureWidth / 4;
    const int blocks_y = kPsvr2Height / 4;
    for (int by = 0; by < blocks_y; ++by) {
        for (int bx = 0; bx < blocks_x; ++bx) {
            if (bx * 4 >= kPsvr2Width) continue;
            const uint8_t* block = bc4 + (static_cast<size_t>(by) * blocks_x + bx) * 8;
            uint8_t ep[8];
            ep[0] = block[0];
            ep[1] = block[1];
            if (ep[0] > ep[1]) {
                for (int i = 0; i < 6; ++i)
                    ep[i + 2] = static_cast<uint8_t>(((6 - i) * ep[0] + (1 + i) * ep[1]) / 7);
            } else {
                for (int i = 0; i < 4; ++i)
                    ep[i + 2] = static_cast<uint8_t>(((4 - i) * ep[0] + (1 + i) * ep[1]) / 5);
                ep[6] = 0;
                ep[7] = 255;
            }
            if (lut)
                for (int i = 0; i < 8; ++i) ep[i] = lut[ep[i]];
            uint64_t indices = 0;
            std::memcpy(&indices, block + 2, 6);
            for (int ly = 0; ly < 4; ++ly) {
                uint8_t* row = out + static_cast<size_t>(by * 4 + ly) * kPsvr2Width;
                for (int lx = 0; lx < 4; ++lx) {
                    int x = bx * 4 + lx;
                    if (x >= kPsvr2Width) continue;
                    int pixel = ly * 4 + lx;
                    row[x] = ep[(indices >> (pixel * 3)) & 7];
                }
            }
        }
    }
}

Psvr2ImageHeader parse_psvr2_image_header(const uint8_t header[kPsvr2ImageHeaderSize]) {
    Psvr2ImageHeader h;
    h.valid_magic = header[0] == 'V' && header[1] == 'I';
    std::memcpy(&h.timestamp, header + 8, sizeof(h.timestamp));
    std::memcpy(&h.image_type, header + 16, sizeof(h.image_type));
    return h;
}

}  // namespace fht
