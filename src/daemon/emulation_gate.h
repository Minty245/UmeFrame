// Helpers for experimental controller-held finger emulation: seeding a hand from a controller pose, checking that
// the controller is inside a camera's view and that the hand model actually stayed near it, and building a neutral
// fallback hand anchored at the controller.
#pragma once
#include "backends/backend.h"
#include "fht/hand.h"

namespace fht {

// The wrist pose that an Index controller pose implies, inverting index_device_pose (no offsets/turns).
Pose controller_to_wrist_pose(const Pose& controller, Side side);

// True if the controller is inside at least one calibrated camera's image (margin as a fraction of the image).
bool controller_in_camera_fov(const Pose& controller_head, const CameraRig& rig, float margin = 0.10f);

// Checks that the hand model's implied controller pose is reasonably close to the real controller pose.
// `why` gets a short reason when false.
bool controller_pose_gate(const Pose& controller_head, const Pose& model_controller_head, float max_offset_m,
                          float max_angle_deg, const char** why = nullptr);

// Open, relaxed hand placed at the controller pose (fallback when the model can't be trusted).
HandState neutral_hand_at_controller(Side side, const Pose& controller_head, int64_t timestamp_ns);

}  // namespace fht
