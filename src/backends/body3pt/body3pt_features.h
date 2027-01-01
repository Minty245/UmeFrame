// Shared FBS_3PT / FBS_IOBT input features from OpenVR-style HMD/controller poses.
// Used by fht_body3pt and fht-trackerd so the live unified binary feeds the model exactly like the standalone tool.
#pragma once
#include "fht/math.h"

namespace fht {

struct Mat3 {
    float m[3][3];
};

Mat3 mat_mul(const Mat3& a, const Mat3& b);
Mat3 mat_from_quat(const Quat& q);

// Meta's tracker input frame + the service's static tracker-to-skeleton transform:
//   q_out = q_in * conj(q_s), t_out = t_in - R(q_out) * t_s (positions in cm).
void body3pt_pose_to_feature(const Pose& pose_m, const Mat3& local_pre, const Quat& q_s, const Vec3& t_s,
                             float out[9]);

// Raw pose feature (no tracker/skeleton transform), for logging/replay.
void body3pt_raw_pose_to_feature(const Pose& pose_m, float out[9]);

// Feature transforms and static offsets for the head and the two controllers.
extern const Mat3 kBody3PTHeadPre;
extern const Mat3 kBody3PTWristPre;
extern const Quat kBody3PTHeadStaticQ;
extern const Vec3 kBody3PTHeadStaticT;
extern const Quat kBody3PTRightStaticQ;
extern const Vec3 kBody3PTRightStaticT;
extern const Quat kBody3PTLeftStaticQ;
extern const Vec3 kBody3PTLeftStaticT;

void body3pt_head_feature(const Pose& hmd_m, float out[9]);
void body3pt_wrist_feature(const Pose& controller_m, bool right, float out[9]);

// Fills 27 floats (head, right wrist, left wrist) or 81 floats (head, right arm, left arm; intermediate arm
// joints interpolated between an estimated shoulder and the tracked wrist, as fht_body3pt does).
void body3pt_build_features(const Pose& head_m, const Pose& right_wrist_m, const Pose& left_wrist_m, int n_features,
                            float* out);

// SteamVR Standing -> RawAndUncalibrated conversion (the universe server drivers submit poses in).
struct Body3PTUniverse {
    Quat q_rs{1, 0, 0, 0};
    Vec3 t_rs{};
    bool valid = false;
};
Body3PTUniverse body3pt_universe(const Pose& hmd_standing, const Pose& hmd_raw);
Pose body3pt_standing_to_raw(const Body3PTUniverse& u, const Pose& p);
Pose body3pt_raw_to_standing(const Body3PTUniverse& u, const Pose& p);

}  // namespace fht
