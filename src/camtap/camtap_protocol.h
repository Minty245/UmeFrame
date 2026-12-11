// camtap: messages from the XRService-side shim to our daemon, over a SOCK_SEQPACKET Unix socket.
// Buffer messages carry the camera buffers' dma-buf fds (SCM_RIGHTS) once per connection; frame messages are small
// "buffer N of /dev/videoX now holds frame S" notices. The daemon maps the dma-bufs read-only.
#pragma once
#include <cstdint>
#include <cstdio>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace fht::camtap {

constexpr uint32_t kMagic = 0x50415443;  // "CTAP"
constexpr uint32_t kMaxPlanes = 4;

enum MsgType : uint32_t { kBuffer = 1, kFrame = 2 };

struct BufferMsg {           // + one dma-buf fd per plane in SCM_RIGHTS
    uint32_t magic, type;    // kMagic, kBuffer
    uint32_t node;           // N of /dev/videoN
    uint32_t index;          // V4L2 buffer index
    uint32_t num_planes;
    uint32_t width, height, pixelformat;  // V4L2 fourcc
    uint32_t bytesperline[kMaxPlanes];
    uint32_t length[kMaxPlanes];          // bytes to map per plane
    uint32_t data_offset[kMaxPlanes];     // offset of the plane inside its dma-buf
};

struct FrameMsg {
    uint32_t magic, type;    // kMagic, kFrame
    uint32_t node, index;
    uint32_t sequence;       // V4L2 sequence number
    uint32_t reserved;
    int64_t timestamp_ns;    // V4L2 buffer timestamp (CLOCK_MONOTONIC, start of exposure/readout)
    uint32_t bytesused[kMaxPlanes];
};

// Real row stride of plane 0. The Frame's full VFEs (video0-5) write 128-byte aligned rows (1056 -> 1152) while
// the node reports bytesperline = width for NV12. Plane 0 of an NV12/NV21 buffer holds Y and UV together
// (stride * height * 3/2 bytes), so the stride can be recovered from its length. That holds with or without the
// second plane some XRService builds add (frame metadata, not UV): a tester's headset (2026-12-07) delivered NV12 with
// 2 planes and 1152-byte rows, and reading it at 1056 left the tracker with striped pictures and no hands.
// Other formats trust bytesperline.
inline uint32_t luma_stride(const BufferMsg& b) {
    uint32_t bpl = b.bytesperline[0] ? b.bytesperline[0] : b.width;
    bool nv = b.pixelformat == 0x3231564e /* NV12 */ || b.pixelformat == 0x3132564e /* NV21 */;
    if (nv && b.num_planes >= 1 && b.height && b.length[0]) {
        uint64_t len = b.length[0], rows = (uint64_t)b.height * 3 / 2;
        if (len % rows == 0 && len / rows > bpl) bpl = (uint32_t)(len / rows);
    }
    return bpl;
}

// Socket path: fixed per user so it doesn't depend on XRService's environment.
#ifndef _WIN32  // (the tests include this header on Windows too)
inline void socket_path(char* out, size_t n) { std::snprintf(out, n, "/run/user/%u/fht-camtap.sock", (unsigned)getuid()); }
#endif

}  // namespace fht::camtap
