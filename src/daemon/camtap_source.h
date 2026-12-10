// Receives camera frames from the camtap shim in XRService (docs/CAMTAP.md). Listens on the camtap socket, accepts
// XRService's connection (again after a SteamVR restart), maps the shared buffers read-only, and reports each frame.
// Only one program can listen at a time: stop fht-trackerd before running fht_camtap_dump.
#pragma once
#include <cstdint>
#include <functional>
#include <atomic>
#include <map>
#include <string>

#include "camtap/camtap_protocol.h"

namespace fht {

struct TapFrame {
    int node = -1;              // N of /dev/videoN
    uint32_t sequence = 0;
    int64_t timestamp_ns = 0;   // V4L2 timestamp, CLOCK_MONOTONIC
    int width = 0, height = 0;
    int stride = 0;             // real row stride (camtap::luma_stride)
    uint32_t pixelformat = 0;
    const uint8_t* luma = nullptr;  // 8-bit luma rows; valid only inside the callback (XRService reuses the buffer)
};

class CamtapSource {
public:
    CamtapSource() = default;
    ~CamtapSource();
    CamtapSource(const CamtapSource&) = delete;
    CamtapSource& operator=(const CamtapSource&) = delete;

    bool listen(std::string& error);
    // Waits up to `timeout_ms` for data and handles everything pending. Calls `on_frame` for 8-bit luma frames
    // (GREY, NV12, NV21); other formats are counted in skipped_formats(). Returns false only on a fatal error.
    bool poll(int timeout_ms, const std::function<void(const TapFrame&)>& on_frame);
    bool connected() const { return conn_ >= 0; }
    uint64_t connection_generation() const { return generation_; }
    uint64_t skipped_formats() const { return skipped_; }
    // Which clock the camera timestamps turned out to use ("" until the first frame). Timestamps handed out are
    // always converted to CLOCK_MONOTONIC.
    const std::string& camera_clock() const { return clock_name_; }

private:
    struct Mapped {
        camtap::BufferMsg info{};
        const uint8_t* plane0 = nullptr;
        size_t len = 0;
    };
    void drop_connection();
    void unmap(Mapped& m);

    int listen_fd_ = -1, conn_ = -1, lock_fd_ = -1;
    bool bound_ = false;
    std::string path_;
    std::map<uint64_t, Mapped> bufs_;  // node << 32 | index
    uint64_t skipped_ = 0;
    uint64_t generation_ = 0;
    int64_t to_monotonic(int64_t ts, int node);
public:
    // Times a camera's timestamps jumped (e.g. its clock stopped while the headset slept) and were re-aligned.
    int clock_realigns() const { return realigns_; }
    // Take the timestamp alignment afresh from the next frame.
    void reset_alignment() { node_clk_.clear(); }
    // Per camera since the last call: how long after its timestamp each frame arrived, and whether the stamps were
    // off and aligned to arrival instead. "" if no frames.
    std::string clock_report();
private:
    int clock_kind_ = -1;          // -1 unknown yet, 0 monotonic, 1 boottime, 2 realtime, 3 unrecognized
    struct NodeClock {
        int64_t min = 0, cur = 0, prev = 0, block = 0;  // quickest delivery (our time - stamp), recent blocks
        int64_t sum = 0;
        int n = 0;
        bool have = false, fixing = false;
    };
    std::map<int, NodeClock> node_clk_;
    std::atomic<int> realigns_{0};
    std::string clock_name_;
};

}  // namespace fht
