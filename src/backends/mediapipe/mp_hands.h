// MediaPipe's hand pipeline for one camera image: palm detection, rotated hand crops, 21 landmarks.
// Models: Google's hand_landmarker.task (hand_detector + hand_landmarks_detector, Apache-2.0), converted to ONNX
// (models/mediapipe/). Decoding follows MediaPipe's graphs (palm_detection_full, hand_landmark_full):
//   palm detector 192x192 RGB [0,1], 2016 SSD anchors (strides 8,16,16,16), 18 values: box + 7 keypoints
//   landmark model 224x224 RGB [0,1] on a crop turned so the hand points up; 21 x (x, y, z) in crop pixels,
//   hand presence, handedness, 21 metric "world" landmarks around the hand's center.
// Frame images are gray; the models get the gray value in all three channels.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "backends/ncnn_net.h"
#include "backends/ort_session.h"
#include "fht/math.h"

namespace fht::mediapipe {

constexpr int kLandmarks = 21;  // MediaPipe order: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20

struct Image {
    const uint8_t* data = nullptr;
    int width = 0, height = 0, stride = 0;
};

// A square region turned by `rotation` (radians, image coordinates, MediaPipe convention).
struct HandRect {
    float cx = 0, cy = 0, size = 0, rotation = 0;
};

struct Palm {
    float score = 0;
    float cx = 0, cy = 0, w = 0, h = 0;      // box in image pixels
    std::array<float, 14> keypoints{};       // 7 x (x, y) in image pixels: 0 wrist, 2 middle-finger base, ...
};

struct HandLandmarks {
    bool valid = false;
    float presence = 0;                        // hand presence score (0-1)
    float right_score = 0;                     // raw handedness output (see is_right)
    std::array<float, 2 * kLandmarks> px{};    // image pixels
    std::array<float, kLandmarks> rel_z{};     // relative depth (crop pixels scaled like x)
    std::array<Vec3, kLandmarks> world{};      // meters, hand-centered, image axes (x right, y down, z away)
    // On the Frame's (unmirrored) cameras the raw score reads directly as "right hand": hands reaching in from
    // the right shoulder in slam_right score 0.73-0.99; a raised left hand in slam_left 0.20. Hands at the fisheye's
    // edge can be uncertain (0.4-0.6), so the fusion falls back to which side of the head the hand is on.
    bool is_right() const { return right_score >= 0.5f; }
};

class HandModels {
public:
    // `lite`: MediaPipe's smaller models (palm_detection_lite / hand_landmark_lite: landmarks ~40% faster).
    // `engine` (mediapipe_engine): "ncnn" runs them in ncnn when their .ncnn files are there and the tracker has
    // ncnn, otherwise in ONNX Runtime (engine_note() says why); "onnx" always in ONNX Runtime.
    bool load(const std::string& dir, bool lite, int threads, std::string& error, const std::string& engine = "ncnn");
    bool in_ncnn() const { return ncnn_; }
    // How load() went for the engine, for the log: "ncnn", or "ONNX Runtime (<why>)".
    const std::string& engine_note() const { return engine_note_; }

    // Palms in the whole image. `quarter_turns` (0-3) turns the image before detection (the slam cameras are
    // rolled ~135 degrees; hands at some angles are only found after a turn). Results are in image pixels.
    // A square part of the image to look in (pixels), e.g. around where Meta's hand detector saw a hand.
    struct Region {
        float cx = 0, cy = 0, side = 0;
    };
    std::vector<Palm> detect_palms(const Image& img, int quarter_turns, float min_score, const Region* region = nullptr);
    // Landmarks inside a hand crop. Two slots (0, 1) may run at the same time from different threads.
    // `equalize`: spread the crop's contrast locally first (crop_equalize.h; for the presence check on a low-contrast hand).
    HandLandmarks landmarks(const Image& img, const HandRect& r, int slot = 0, bool equalize = false);

    float last_detect_ms = 0;
    float slot_ms[2] = {0, 0};

private:
    OrtSession detector_, landmarker_;
    NcnnNet detector_ncnn_, landmarker_ncnn_;  // mediapipe_engine = ncnn
    bool ncnn_ = false;
    std::string engine_note_;
    Tensor det_in_, det_out_[2], lm_in_[2], lm_out_[2][4];
    std::vector<std::array<float, 2>> anchors_;
};

// MediaPipe's rect rules: palm -> hand crop (center shifted 0.5 towards the fingers, x2.6, square) and
// landmarks -> next frame's crop (x2.0, shifted 0.1).
HandRect rect_from_palm(const Palm& p);
HandRect rect_from_landmarks(const HandLandmarks& lm);

// Intersection over union of two palm boxes (for merging detections).
float box_iou(const Palm& a, const Palm& b);

}  // namespace fht::mediapipe
