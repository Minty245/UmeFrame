// PSVR2 camera helpers: the PSVR2 Toolkit's shared-memory layout ("SHARE_VRT2_WIN"), its camera calibration, and the
// BC4 image format the two tracking (passthrough) cameras come in. Pure code, so it is unit tested.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "common/camera_model.h"
#include "common/frame_calibration.h"

namespace fht {

constexpr int kPsvr2Width = 1016;
constexpr int kPsvr2Height = 1016;
constexpr int kPsvr2TextureWidth = 1024;
constexpr size_t kPsvr2Bc4Size = (static_cast<size_t>(kPsvr2TextureWidth) * kPsvr2Height) / 2;  // 0x7f000

// Offsets inside the PSVR2 Toolkit's shared memory (32 MB). They match the toolkit's share_manager.h and the PSVR2
// Unity play-area setup's PSVR2SharedMemory.cs.
constexpr size_t kPsvr2ShmSize = 0x2000000;
constexpr size_t kPsvr2ImageMetaOffset = 0x3C10;     // ImageSlotMeta[8], 0x878 bytes each
constexpr size_t kPsvr2ImageMetaStride = 0x878;
constexpr size_t kPsvr2ImageSlots = 8;
constexpr size_t kPsvr2ImageDataOffset = 0x10BA00;   // ImageSlotData[8], 0x200100 bytes each
constexpr size_t kPsvr2ImageDataStride = 0x200100;
constexpr size_t kPsvr2ImageHeaderSize = 0x100;      // image header at the slot start; payload follows
constexpr size_t kPsvr2ImagePayloadOffset = 0x100;
constexpr size_t kPsvr2CommonKeepaliveOffset = 0x9DD1;  // byte the toolkit's camera monitor watches for play-area use
constexpr size_t kPsvr2Calib50cOffset = 0x50C;       // calibration block: header 0x18 + 4 configs + 3 transforms
constexpr size_t kPsvr2CalibD0cOffset = 0xD0C;       // calibration block with the camera rotation matrices
constexpr size_t kPsvr2CalibBlockSize = 0x800;
constexpr size_t kPsvr2Ctr50cOffset = 0x68;          // ctr_50c: non-zero once the 0x50c block is filled
constexpr size_t kPsvr2CtrD0cOffset = 0x6C;          // ctr_d0c: non-zero once the 0xd0c block is filled

#pragma pack(push, 1)
// CameraConfig at 0x50c + 0x18 (the first 0x18 bytes are a header the driver skips).
struct Psvr2CameraConfig {
    uint32_t cam_id = 0;
    uint16_t width_px = 0;
    uint16_t height_px = 0;
    float px_mat[9] = {};    // row-major [fx 0 cx; 0 fy cy; 0 0 1]
    double coeffs[20] = {};  // PSVR2 lens model (KB4::psvr2_distort)
    uint32_t zeros[6] = {};
};
static_assert(sizeof(Psvr2CameraConfig) == 0xE4, "PSVR2 CameraConfig size");

// CameraTransform right after the four CameraConfigs: `mat` and `pos` map points in `from_cam_id`'s frame into
// `to_cam_id`'s frame (as the toolkit's Unity setup uses it).
struct Psvr2CameraTransform {
    uint8_t from_cam_id = 0;
    uint8_t to_cam_id = 0;
    uint8_t pad[2] = {};
    float mat[9] = {};  // row-major rotation
    float pos[3] = {};
};
static_assert(sizeof(Psvr2CameraTransform) == 0x34, "PSVR2 CameraTransform size");
#pragma pack(pop)

struct Psvr2Calibration {
    Psvr2CameraConfig configs[4];
    Psvr2CameraTransform transforms[3];
    bool has_config[4] = {};
    bool has_transform[3] = {};
    bool valid = false;  // cameras 0 and 1 have usable intrinsics
    const Psvr2CameraConfig* config(uint32_t cam_id) const {
        for (size_t i = 0; i < 4; ++i)
            if (has_config[i] && configs[i].cam_id == cam_id) return &configs[i];
        return nullptr;
    }
};

// The 0x50c calibration block (header 0x18, four CameraConfigs, three CameraTransforms).
bool parse_psvr2_calibration(const uint8_t* block, size_t len, Psvr2Calibration& out);
// The 0xd0c calibration block: r0_raw at +0x6f0 and r1_raw at +0x7dc (3x3 camera rotations, row-major).
bool parse_psvr2_rotations(const uint8_t* block, size_t len, float r[2][9]);
// A camera 0 pose from an image slot's trackingData (56 bytes): base pose composed with the dynamic offset.
Pose psvr2_tracking_pose(const uint8_t tracking[56]);
// Camera 0's pose relative to camera 1's from the calibration's camera transform tree; false if disconnected.
bool psvr2_camera0_from_camera1(const Psvr2Calibration& cal, Pose& out);
// Head-from-camera rotation from a 0xd0c rotation matrix, as the PSVR2 Toolkit's driver sets cameraToHead.
Pose psvr2_head_from_camera_rotation(const float r_raw[9]);
// Builds the tracker's rig calibration for cameras 0 ("psvr2_left") and 1 ("psvr2_right"). `head_from_camera0` is the
// camera 0 pose in the head frame; camera 1 is placed relative to it with the calibration's camera transform.
bool build_psvr2_calibration(const Psvr2Calibration& cal, const Pose& head_from_camera0, FrameCalibration& out,
                             std::string& error);
// The luma curve the PSVR2 Toolkit applies when it turns BC4 into NV12 (for display and passthrough).
void psvr2_luma_lut(uint8_t lut[256]);
// BC4 texture (1024x1016, right 8 columns cropped) -> 1016x1016 8-bit luma.
void decode_psvr2_bc4(const uint8_t* bc4, uint8_t* out, const uint8_t* lut = nullptr);
// The image header at the start of an image slot (the driver's image_data header, 256 bytes).
struct Psvr2ImageHeader {
    uint32_t timestamp = 0;  // camera/device timestamp (us), the driver's image_data.timestamp
    uint16_t image_type = 0;
    bool valid_magic = false;
};
Psvr2ImageHeader parse_psvr2_image_header(const uint8_t header[kPsvr2ImageHeaderSize]);

}  // namespace fht
