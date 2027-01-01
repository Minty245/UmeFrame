// Shared interface for the UmeTrack tracker, hand finder and command-line test sources.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/camera_model.h"
#include "common/config.h"
#include "fht/hand.h"

namespace fht {

// One tracking camera. Intrinsics and placement come from the Frame's factory calibration
// (common/frame_calibration.h); `calibrated` is false if it couldn't be loaded.
struct CameraCalibration {
    std::string name;            // slam_left | slam_right | upper_left | upper_right
    int width = 0, height = 0;
    bool calibrated = false;
    KB4 kb4;                     // Kannala-Brandt, camera frame x right / y down / z forward
    Pose head_from_camera;       // camera frame -> HMD (head) frame
};

// One mono image. Color sources are converted to luma before this point.
struct CameraFrame {
    int camera_index = 0;        // into CameraRig::cameras
    int64_t timestamp_ns = 0;    // middle of exposure, CLOCK_MONOTONIC
    int width = 0, height = 0, stride = 0;
    const uint8_t* data = nullptr;  // 8-bit gray; borrowed during process() unless backed by storage
    std::shared_ptr<const void> storage;

    CameraFrame retain() const {
        if (storage || !data) return *this;
        auto pixels = std::make_shared<const std::vector<uint8_t>>(data, data + static_cast<size_t>(stride) * height);
        CameraFrame frame = *this;
        frame.data = pixels->data();
        frame.storage = std::move(pixels);
        return frame;
    }
};

struct CameraRig {
    std::vector<CameraCalibration> cameras;
};

struct BackendInput {
    bool motion_valid = false;
    std::vector<CameraFrame> frames;  // frames captured together (one per camera, may be a subset)
    Pose head;                        // HMD pose at the frames' timestamp, tracking space (world from head)
    bool head_valid = false;          // false: no head poses (head is identity; work head-relative)
    uint8_t paused = 0;               // bit 0 left, bit 1 right: holding a controller, so don't track or look for it
    uint8_t held = 0;                 // the same, including a controller resting in the hand (paused or not)
    // Positions (tracking space, like head) of the controllers in paused hands, when known: finds there are the
    // hand holding it, often labeled as the other side.
    uint8_t controller_valid = 0;
    Vec3 controller[2]{};
    // Experimental controller-held finger emulation: controller pose (same space as `head`/controller positions)
    // for sides seeded from the controller instead of the detector. Only the bits in controller_pose_valid apply.
    uint8_t controller_pose_valid = 0;
    Quat controller_rot[2]{};
    bool finger_emulation = false;  // track controller-seeded hands for finger bones; inputs stay with the controller
    bool verify_detector_seeds = false;  // internal finder pass: use landmarks instead of a guessed hand pose
    int missing_side = -1;               // directed search: 0 left, 1 right, -1 normal two-hand search
    Vec3 followed_wrist{};               // other wrist at search time, in head coordinates
    bool keep_recovery_candidates = false;  // return other detections for the same missing side
    // A calibrated region for the public landmark finder to check on this image.
    // MediaPipe joint order, in head space. Never used as a returned pose.
    std::optional<std::array<Vec3, 21>> search_hint;
};

struct BackendMotionSample {
    std::array<JointPose, kJointCount> joints_head;
    Pose root_room;
    Vec3 v_room, w_room;
    std::array<Vec3, kJointCount> joint_rates_local;
    std::array<uint8_t, kJointCount> tau_ms;
    uint8_t preset;
    bool restart;
};

struct BackendOutput {
    std::array<bool, 2> held_sample{};
    std::array<std::optional<BackendMotionSample>, 2> motion;
    std::array<bool, 2> at_surface{};  // the hand is typing or pointing on the desk: no laser, no pinches from it
    std::array<bool, 2> emulated{};    // controller-seeded finger bones (no gesture/input meaning)
    std::array<HandState, 2> hands;   // [0] left, [1] right, joints in the HMD frame
    std::vector<HandState> recovery_candidates;  // internal finder results, in rank order
    // Direct finder boxes whose landmark check failed. The pose model must still confirm them.
    std::vector<HandState> recovery_detector_fallbacks;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string name() const = 0;
    // Load models; false + message on failure (e.g. model files missing).
    virtual bool init(const CameraRig& rig, const Config& config, std::string& error) = 0;
    virtual BackendOutput process(const BackendInput& in) = 0;
    // The cameras have stopped (SteamVR restarting, the headset asleep): let go of anything held down for the user.
    virtual void no_frames() {}
    // Hint for the power plan: true when no hand is being tracked (daemon lowers the frame rate).
    virtual bool idle() const = 0;
};

std::unique_ptr<Backend> make_tracker();
std::unique_ptr<Backend> make_test_tracker(bool synthetic);

// Resolve auto, meta or umetrack into concrete model and finder settings. True for Quest models.
bool select_tracking_model(const std::string& choice, Config& cfg);

}  // namespace fht
