#include "backends/body3pt/body3pt_features.h"

#include "backends/body3pt/body3pt.h"

namespace fht {

Mat3 mat_mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}

Mat3 mat_from_quat(const Quat& q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return {{{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
             {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
             {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}}};
}

void body3pt_pose_to_feature(const Pose& pose_m, const Mat3& local_pre, const Quat& q_s, const Vec3& t_s,
                             float out[9]) {
    Quat q_in = pose_m.orientation;
    Mat3 r = mat_from_quat(q_in);
    r = mat_mul(r, local_pre);
    q_in = quat_from_basis({r.m[0][0], r.m[1][0], r.m[2][0]}, {r.m[0][1], r.m[1][1], r.m[2][1]},
                           {r.m[0][2], r.m[1][2], r.m[2][2]});
    float n2 = q_s.w * q_s.w + q_s.x * q_s.x + q_s.y * q_s.y + q_s.z * q_s.z;
    Quat b{q_s.w / n2, -q_s.x / n2, -q_s.y / n2, -q_s.z / n2};
    Quat q_out = q_in * b;
    Vec3 t = pose_m.position * 100.0f;
    t = t - rotate(q_out, t_s);
    body3pt_joint_features(t.x, t.y, t.z, q_out.x, q_out.y, q_out.z, q_out.w, out);
}

void body3pt_raw_pose_to_feature(const Pose& pose_m, float out[9]) {
    const Quat& q = pose_m.orientation;
    body3pt_joint_features(pose_m.position.x * 100.0f, pose_m.position.y * 100.0f, pose_m.position.z * 100.0f, q.x,
                           q.y, q.z, q.w, out);
}

const Mat3 kBody3PTHeadPre = {{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}};
// OpenVR Sense controller -> Meta wrist tracker frame: 180 deg about the tilted yz axis combined with the 39 deg
// IMU pitch offset (fits PSVR2 Toolkit's controller IMU offset).
const Mat3 kBody3PTWristPre = {{{-1.0f, 0.0f, 0.0f},
                                {0.0f, 0.62932039f, -0.77714596f},
                                {0.0f, -0.77714596f, -0.62932039f}}};
const Quat kBody3PTHeadStaticQ{-0.5f, 0.5f, 0.5f, 0.5f};
const Vec3 kBody3PTHeadStaticT{8.5955f, 7.063f, 0.0f};
const Quat kBody3PTRightStaticQ{0.5f, 0.5f, -0.5f, -0.5f};
const Vec3 kBody3PTRightStaticT{-10.0f, -5.0f, 3.0f};
const Quat kBody3PTLeftStaticQ{-0.5f, 0.5f, -0.5f, 0.5f};
const Vec3 kBody3PTLeftStaticT{10.0f, 5.0f, -3.0f};

void body3pt_head_feature(const Pose& hmd_m, float out[9]) {
    body3pt_pose_to_feature(hmd_m, kBody3PTHeadPre, kBody3PTHeadStaticQ, kBody3PTHeadStaticT, out);
}

void body3pt_wrist_feature(const Pose& controller_m, bool right, float out[9]) {
    body3pt_pose_to_feature(controller_m, kBody3PTWristPre, right ? kBody3PTRightStaticQ : kBody3PTLeftStaticQ,
                            right ? kBody3PTRightStaticT : kBody3PTLeftStaticT, out);
}

void body3pt_build_features(const Pose& head_m, const Pose& right_wrist_m, const Pose& left_wrist_m, int n_features,
                            float* out) {
    float feat3[27];
    body3pt_head_feature(head_m, feat3);
    body3pt_wrist_feature(right_wrist_m, true, feat3 + 9);
    body3pt_wrist_feature(left_wrist_m, false, feat3 + 18);
    if (n_features == 27) {
        for (int i = 0; i < 27; ++i) out[i] = feat3[i];
        return;
    }
    for (int i = 0; i < n_features; ++i) out[i] = 0.0f;
    for (int j = 0; j < 9; ++j) {
        out[0 * 9 + j] = feat3[j];
        out[4 * 9 + j] = feat3[9 + j];
        out[8 * 9 + j] = feat3[18 + j];
    }
    for (int side = 0; side < 2; ++side) {
        const int base = side == 0 ? 1 : 5;
        const float* head = out + 0 * 9;
        const float* wrist = out + (side == 0 ? 4 : 8) * 9;
        float sh[3] = {head[0] + (side == 0 ? -17.0f : 17.0f), head[1] - 14.0f, head[2]};
        for (int k = 0; k < 3; ++k) {
            float frac = k == 0 ? 0.0f : (k == 1 ? 0.35f : 0.70f);
            float tx = sh[0] + frac * (wrist[0] - sh[0]);
            float ty = sh[1] + frac * (wrist[1] - sh[1]);
            float tz = sh[2] + frac * (wrist[2] - sh[2]);
            body3pt_joint_features(tx, ty, tz, 0.0f, 0.0f, 0.0f, 1.0f, out + (base + k) * 9);
        }
    }
}

Body3PTUniverse body3pt_universe(const Pose& hmd_standing, const Pose& hmd_raw) {
    Body3PTUniverse u;
    u.q_rs = hmd_raw.orientation * conjugate(hmd_standing.orientation);
    u.t_rs = hmd_raw.position - rotate(u.q_rs, hmd_standing.position);
    u.valid = true;
    return u;
}

Pose body3pt_standing_to_raw(const Body3PTUniverse& u, const Pose& p) {
    return {u.t_rs + rotate(u.q_rs, p.position), u.q_rs * p.orientation};
}

Pose body3pt_raw_to_standing(const Body3PTUniverse& u, const Pose& p) {
    Quat inv = conjugate(u.q_rs);
    return {rotate(inv, p.position - u.t_rs), inv * p.orientation};
}

}  // namespace fht
