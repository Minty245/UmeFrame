// Common camera source interface for fht-trackerd: the Frame's camtap stream or the PSVR2 Toolkit's shared memory.
#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "fht/math.h"

namespace fht {

// One camera frame as a source hands it over. `luma` is only valid inside the callback.
struct TapFrame {
    int node = -1;              // camtap: N of /dev/videoN; psvr2: 0 (left camera) or 1 (right camera)
    uint32_t sequence = 0;
    int64_t timestamp_ns = 0;   // CLOCK_MONOTONIC, middle of exposure
    int width = 0, height = 0;
    int stride = 0;             // real row stride (camtap::luma_stride)
    uint32_t pixelformat = 0;
    const uint8_t* luma = nullptr;  // 8-bit luma rows; valid only inside the callback (the source reuses buffers)
    bool always_scene = false;      // the source has no dark cadence: every frame is a scene frame
    bool pose_valid = false;        // tracking-space pose of the frame's camera (PSVR2 camera 0), if the source knows it
    Pose pose{};
};

class CameraSource {
public:
    virtual ~CameraSource() = default;
    // Waits up to `timeout_ms` for data and hands over pending frames through `on_frame`. Returns false only on a
    // fatal error.
    virtual bool poll(int timeout_ms, const std::function<void(const TapFrame&)>& on_frame) = 0;
    virtual bool connected() const = 0;
    virtual uint64_t connection_generation() const = 0;
    // Which clock the camera timestamps turned out to use ("" until the first frame). Timestamps handed out are
    // always CLOCK_MONOTONIC.
    virtual const std::string& camera_clock() const = 0;
    virtual std::string clock_report() = 0;
    virtual int clock_realigns() const = 0;
    virtual void reset_alignment() = 0;
};

}  // namespace fht
