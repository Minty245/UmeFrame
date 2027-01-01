#include "daemon/emulation_gate.h"

#include <algorithm>
#include <cmath>

#include "common/synthetic_hand.h"
#include "output/steamvr_skeleton.h"

namespace fht {

Pose controller_to_wrist_pose(const Pose& controller, Side side) {
    const bool left = side == Side::Left;
    const Vec3 lp{left ? -0.034038f : 0.034038f, 0.036503f, 0.164722f};
    const Quat lq = left ? Quat{-0.055147f, -0.078608f, -0.920279f, 0.379296f}
                         : Quat{-0.055147f, -0.078608f, 0.920279f, -0.379296f};
    const Quat to_controller = conjugate(lq);
    Pose offset;
    offset.position = rotate(to_controller, -lp);
    offset.orientation = to_controller;
    Pose origin = controller * inverse(offset);
    SkeletonFix fix = default_skeleton_fix(side);
    return {origin.position, origin.orientation * conjugate(fix.wrist)};
}

bool controller_in_camera_fov(const Pose& controller_head, const CameraRig& rig, float margin) {
    for (const CameraCalibration& c : rig.cameras) {
        if (!c.calibrated || !c.kb4.valid() || c.width <= 0 || c.height <= 0) continue;
        Pose cam_from_head = inverse(c.head_from_camera);
        Vec3 p = transform(cam_from_head, controller_head.position);
        if (p.z <= 0.05f) continue;
        double u = 0, v = 0;
        if (!c.kb4.project(p, u, v)) continue;
        const double mx = margin * c.width, my = margin * c.height;
        if (u >= -mx && u <= c.width + mx && v >= -my && v <= c.height + my) return true;
    }
    return false;
}

bool controller_pose_gate(const Pose& controller_head, const Pose& model_controller_head, float max_offset_m,
                          float max_angle_deg, const char** why) {
    float d = distance(controller_head.position, model_controller_head.position);
    if (d > max_offset_m) {
        if (why) *why = "hand model far from the controller";
        return false;
    }
    float dotq = std::fabs(controller_head.orientation.w * model_controller_head.orientation.w +
                           controller_head.orientation.x * model_controller_head.orientation.x +
                           controller_head.orientation.y * model_controller_head.orientation.y +
                           controller_head.orientation.z * model_controller_head.orientation.z);
    float angle = 2.0f * std::acos(std::clamp(dotq, 0.0f, 1.0f)) * 57.2957795f;
    if (angle > max_angle_deg) {
        if (why) *why = "hand model turned away from the controller";
        return false;
    }
    return true;
}

HandState neutral_hand_at_controller(Side side, const Pose& controller_head, int64_t timestamp_ns) {
    Pose wrist = controller_to_wrist_pose(controller_head, side);
    SyntheticPose p;
    p.pinch = 0.0f;
    p.curl = 0.12f;
    HandState h = make_synthetic_hand(side, wrist, p, timestamp_ns);
    h.confidence = 0.25f;
    h.pose_only = true;
    return h;
}

}  // namespace fht
