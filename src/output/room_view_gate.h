#pragma once

#include <algorithm>

#include "fht/protocol.h"

namespace fht {

// One byte per hand in the packet's reserved bits. Old receivers still see released game controls.
constexpr uint8_t kUiPrimary = 0x40, kUiSecondary = 0x80;
constexpr uint8_t kUiGestures = wire::kSwipeLeft | wire::kSwipeRight | wire::kSwipeUp | wire::kSwipeDown | wire::kIndexPoint;
inline uint8_t dashboard_input(const wire::Hand& h, uint32_t flags, int side) {
    if (!h.tracked) return 0;
    if (flags & wire::kRoomView) return static_cast<uint8_t>(flags >> (8 + 8 * side));
    return ((h.buttons & wire::kIndexPinch) ? kUiPrimary : 0) |
           ((h.buttons & wire::kPinkyPinch) ? kUiSecondary : 0) | (h.gestures & kUiGestures);
}

// Keep the headset's dashboard / Room View gestures available. Game actions stay released until each
// hand has relaxed after leaving Room View, including if it was out of view during the transition.
class RoomViewGate {
public:
    wire::Packet filter(wire::Packet packet, uint8_t measured_sides) {
        const bool room = (packet.flags & wire::kRoomView) != 0;
        const bool real = (packet.flags & wire::kAhead) == 0;
        constexpr uint8_t system = wire::kSystem | wire::kDashboardArmed | wire::kPassthrough;
        packet.flags &= ~0x00ffff00u;
        for (int s = 0; s < 2; ++s) {
            auto& h = packet.hands[s];
            if (room) {
                packet.flags |= uint32_t(dashboard_input(h, 0, s)) << (8 + 8 * s);
                blocked_[s] = true;
            }
            if (!blocked_[s]) continue;
            if (!room && real && (measured_sides & (1u << s)) && h.tracked && !(h.buttons & ~system) && !h.gestures &&
                h.grip <= 0.45f && std::all_of(h.pinch, h.pinch + 4, [](float v) { return v <= 0.15f; })) {
                blocked_[s] = false;
            }
            h.buttons &= system;
            h.gestures &= wire::kRecenterHeld;
            h.grip = 0;
            for (float& strength : h.pinch) strength = 0;
        }
        return packet;
    }

private:
    bool blocked_[2] = {};
};

}  // namespace fht
