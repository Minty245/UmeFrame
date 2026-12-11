// Builds and reads wire packets. The Frame daemon (and the fake-hand tool) fill a HandFrame per hand.
#pragma once
#include "fht/hand.h"
#include "fht/protocol.h"

namespace fht {

struct HandFrame {
    HandState hand;
    Pose aim;
    float pinch[4] = {0, 0, 0, 0};  // index, middle, ring, pinky
    float grip = 0;
    uint8_t buttons = 0;            // wire::Buttons
    uint8_t gestures = 0;           // wire::Gestures
    bool recenter = false;
    bool recenter_release = false;
    bool fist_scroll = false;
    bool fist_measured = false;
};

wire::Packet make_packet(const HandFrame& left, const HandFrame& right, uint32_t sequence, int64_t timestamp_ns);

// The packet as it goes on the network (wire::kCompactVersion): 930 bytes, one network packet. Joint positions are
// sent relative to the palm in 0.02 mm steps (within 65 cm of it), rotations as 16-bit quaternions (~0.004 deg),
// radii in 0.01 mm, pinch / grip / confidence in 1/255 steps; the palm, aim and timestamps exactly. Returns the
// byte count written to `out` (kWireBytes).
constexpr int kWireBytes = 930;
int encode_packet(const wire::Packet& p, uint8_t* out);

// Reads either form (compact, or the raw wire::Packet older senders send). Returns false for anything else (wrong
// program, wrong version or size).
bool read_packet(const void* data, int size, wire::Packet& out);

// Unpack one wire hand back into our types.
HandState to_hand_state(const wire::Hand& h);
Pose to_pose(const wire::Pose& p);

}  // namespace fht
