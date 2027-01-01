// Frame -> PC hand packet (UDP). One packet carries both hands, in the compact little-endian encoding of
// output/packet.cpp (kCompactVersion); Packet and Hand below are its decoded form. HeadPose and Hello go on the wire
// as they are (packed).
// Poses are in the HMD (head) frame (+X right, +Y up, -Z forward, meters) and the driver attaches them to the HMD's
// pose; or, with kRoomSpace set, already in the room, placed with the Frame's own head pose at capture time.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace fht::wire {

constexpr uint32_t kMagic = 0x31544846;  // "FHT1"
// The compact wire form fits in one datagram (see output/packet.h). Version 5 adds upsampler samples.
constexpr uint16_t kCompactVersion = 5;
constexpr uint16_t kDefaultPort = 27870;
constexpr int kHandJoints = 26;

inline bool sequence_after(uint32_t received, uint32_t previous) {
    uint32_t advance = received - previous;
    return advance != 0 && advance < (1u << 31);
}

enum Buttons : uint8_t {
    kIndexPinch = 1 << 0,
    kMiddlePinch = 1 << 1,
    kRingPinch = 1 << 2,
    kPinkyPinch = 1 << 3,
    kSystem = 1 << 4,          // dashboard gesture fired (held for one packet run)
    kDashboardArmed = 1 << 5,  // palm facing the eyes: hide the laser, show a hint
    kGrip = 1 << 6,
    kPassthrough = 1 << 7,  // both index fingers pinched together (right hand's packet only): toggle passthrough
};

// Meta's microgestures, held for a moment (~150 ms) after each one so the driver can turn them into button presses
// and thumbstick flicks. Directions are already sorted out on the Frame (settings swipe_to_tip etc.).
enum Gestures : uint8_t {
    kThumbTap = 1 << 0,
    kSwipeUp = 1 << 1,
    kSwipeDown = 1 << 2,
    kSwipeLeft = 1 << 3,
    kSwipeRight = 1 << 4,
    // 1 << 5 was the pointing pose (up to 1.2.0)
    kRecenterHeld = 1 << 6,  // the dashboard gesture's pinch still held: SteamVR's quick recenter (1 s long press)
};

enum PacketFlags : uint32_t {
    kRoomView = 1u << 4,  // bits 8-15 (left) and 16-23 (right) carry compositor-only input
    kRoomSpace = 1u << 0,  // joints and aim are in the room (tracking universe), placed with the Frame's head pose at
                           // capture; the driver uses them as they are (the PC shares the Frame's tracking space)
    // 1u << 1: unused (was "a PC is streaming", for an old Steam Link workaround)
    kPcStreaming = 1u << 3,  // the Frame is streaming to a PC running our driver (its head poses are arriving). The
                             // Frame's driver then keeps its hands out of a hand role until the PC has that side's
                             // controller (kPcHasController): Steam Link builds each PC controller once, from whatever
                             // holds the role on the Frame when it first looks, and refuses our hands.
    // Bit 2 is reserved.
};

enum HandFlags : uint8_t {
    kControllerHeld = 1 << 0,  // a controller is in this hand (seen by the Frame's driver): leave the side to it
    kPcHasController = 1 << 1,  // the PC has a controller for this hand (Steam Link's copy of the Frame's)
    kHeldSample = 1 << 2,       // intentional half-rate skip, keep the last measured motion segment
    kUpsampled = 1 << 3,        // filtered joints and a valid sample payload in a room-space packet
    kUpsamplerRestart = 1 << 4,
    kUpsamplerPresetMask = 3 << 5,
    kFingerEmulation = 1 << 7,  // joints are controller-seeded finger bones for Knuckles emulation (not a hand device)
};
constexpr unsigned kUpsamplerPresetShift = 5; // 0 vr, 1 reserved, 2 fmm, 3 reserved

#pragma pack(push, 1)
struct Pose {
    float px, py, pz;
    float qw, qx, qy, qz;
};

struct Joint {
    Pose pose;
    float radius;
};

struct Hand {
    uint8_t tracked;   // 0/1
    uint8_t side;      // 0 left, 1 right
    uint8_t buttons;   // Buttons bits
    uint8_t flags;     // HandFlags bits
    float confidence;  // 0-1
    float pinch[4];    // index, middle, ring, pinky strength 0-1
    float grip;        // 0-1 (fist)
    Pose aim;          // laser pointer: position = origin, -Z = direction
    Joint joints[kHandJoints];  // OpenXR XR_EXT_hand_tracking order
    uint8_t gestures;  // Gestures bits
};

struct Packet {
    uint32_t magic;
    uint16_t version;
    uint16_t size;          // encoded size in bytes
    uint32_t sequence;
    uint32_t flags;         // PacketFlags bits
    int64_t timestamp_ns;   // sender's CLOCK_MONOTONIC at capture
    Hand hands[2];          // [0] left, [1] right
};
#pragma pack(pop)

// Motion data is decoded only by consumers that use it.
struct UpsamplerHand {
    Pose root{};
    std::array<float, 3> velocity{};          // room space, m/s
    std::array<float, 3> angular_velocity{};  // room space, rad/s
    std::array<std::array<float, 3>, kHandJoints> joint_rates{};  // joint-local, rad/s
    std::array<uint8_t, kHandJoints> time_to_limit_ms{};         // 255 = no limit
};

struct UpsamplerPacket {
    int64_t send_ns = 0;  // sender's monotonic clock immediately before encoding
    std::array<UpsamplerHand, 2> hands{};
};

// Head pose, SteamVR driver on the Frame -> fht-trackerd (UDP, localhost), every RunFrame. Lets the tracker work in
// room space (tracking universe). timestamp_ns: CLOCK_MONOTONIC when the pose was read.
constexpr uint32_t kHeadMagic = 0x48544846;  // "FHTH"
constexpr uint16_t kDefaultHeadPort = 27871;
constexpr uint8_t kHeldLookShift = 2;  // HeadPose::controller_held: the "look for this hand" bits
struct HeadPose {
    uint32_t magic;
    uint16_t version;
    uint16_t size;
    int64_t timestamp_ns;
    Pose pose;          // world (tracking universe) from head
    uint8_t valid;
    uint8_t controller_held;  // bit 0 left, bit 1 right: the Frame's driver sees a controller in that hand;
                              // bit 2 left, bit 3 right: it's resting there, so look for that hand
    uint8_t controller_pos_valid;  // (version 2) bit 0 left, bit 1 right: controller_pos is set
    uint8_t pc_controllers;  // (was reserved, 0) from the PC's driver: bit 0 left, bit 1 right, it has a controller there
    float controller_pos[2][3];    // (version 2) the controllers' positions, world (tracking universe), meters
};
constexpr size_t kHeadPoseV1Size = 48;  // up to controller_pos: what older drivers send

// The PC's driver announces itself on the local network (broadcast to the head-pose port every 2 s), so fht-trackerd
// on the Frame finds the PC without an address in its config (pc_host = auto).
constexpr uint32_t kHelloMagic = 0x50544846;  // "FHTP"
struct Hello {
    uint32_t magic;
    uint16_t version;  // the hand packet version this PC's driver reads (kCompactVersion); 1 from drivers before v5
    uint16_t size;
};

// Controller-held finger emulation: the real controller's inputs forwarded to the virtual Knuckles-style pad device
// in driver_fht (UDP, same port as hand packets). The pad device owns the hand role while these are fresh; its
// skeleton comes from the hand packet's kFingerEmulation joints.
enum PadButtons : uint8_t {
    kPadA = 1 << 0,
    kPadB = 1 << 1,
    kPadSystem = 1 << 2,
    kPadGripClick = 1 << 3,
    kPadStickClick = 1 << 4,
    kPadTriggerClick = 1 << 5,
    kPadTrackpadClick = 1 << 6,
};
enum PadTouches : uint8_t {
    kPadTouchA = 1 << 0,
    kPadTouchB = 1 << 1,
    kPadTouchSystem = 1 << 2,
    kPadTouchGrip = 1 << 3,
    kPadTouchStick = 1 << 4,
    kPadTouchTrigger = 1 << 5,
    kPadTouchTrackpad = 1 << 6,
};
constexpr uint32_t kPadInputMagic = 0x44504846;  // "FHPD"
constexpr uint16_t kPadInputVersion = 1;
#pragma pack(push, 1)
struct PadInputHand {
    uint8_t valid;
    uint8_t buttons;  // PadButtons
    uint8_t touch;    // PadTouches
    uint8_t reserved;
    float trigger, grip;      // 0-1
    float stick_x, stick_y;   // -1..1
    float trackpad_x, trackpad_y;  // -1..1
};
struct PadInputPacket {
    uint32_t magic;
    uint16_t version;
    uint16_t size;
    uint32_t sequence;
    int64_t timestamp_ns;  // sender's CLOCK_MONOTONIC
    PadInputHand hands[2];  // [0] left, [1] right
};
#pragma pack(pop)
static_assert(sizeof(PadInputHand) == 28, "pad input layout");
static_assert(sizeof(PadInputPacket) == 76, "pad input layout");

static_assert(sizeof(Joint) == 32, "wire layout");
static_assert(sizeof(Hello) == 8, "wire layout");
static_assert(offsetof(HeadPose, controller_pos) == kHeadPoseV1Size && sizeof(HeadPose) == kHeadPoseV1Size + 24, "wire layout");
static_assert(sizeof(Hand) == 4 + 4 + 16 + 4 + 28 + 26 * 32 + 1, "wire layout");

}  // namespace fht::wire
