// UDP wire format for virtual body trackers sent by fht_body3pt to driver_fht_trackers.
#pragma once
#include <cstdint>

namespace fht {

constexpr uint16_t kBodyTrackerUdpPort = 27872;
constexpr uint32_t kBodyTrackerMagic = 0x54424654u;  // "TFBT"

enum BodyTrackerSlot : int {
    kTrackerWaist = 0,
    kTrackerChest = 1,
    kTrackerLeftFoot = 2,
    kTrackerRightFoot = 3,
    kTrackerLeftKnee = 4,
    kTrackerRightKnee = 5,
    kTrackerLeftElbow = 6,
    kTrackerRightElbow = 7,
    kTrackerCount = 8,
};

struct BodyTrackerPoseNet {
    float pos[3];   // metres, SteamVR standing universe
    float quat[4];  // w, x, y, z
};

struct BodyTrackerPacket {
    uint32_t magic;
    uint32_t seq;
    uint64_t time_us;
    BodyTrackerPoseNet pose[kTrackerCount];
};

static_assert(sizeof(BodyTrackerPacket) == 16 + kTrackerCount * 28, "packet layout");

}  // namespace fht
