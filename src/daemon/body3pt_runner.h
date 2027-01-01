// Unified tracker helper: one OpenVR polling thread (HMD/controller poses, controller inputs for Knuckles
// emulation) plus one 3pt body model thread (FBS_3PT/FBS_IOBT -> FK -> 8 virtual trackers over UDP 27872).
// Wrist inputs come from the controllers while held and from hand tracking when controllers are put down.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "common/config.h"
#include "fht/math.h"
#include "fht/protocol.h"

namespace fht {

class Body3PTRunner {
public:
    using SendPadInput = std::function<void(const wire::PadInputPacket&)>;
    using HeldSides = std::function<uint8_t()>;
    using HandSource = std::function<bool(int side, Pose& hand_device_raw)>;
    using PcIp = std::function<uint32_t()>;

    Body3PTRunner();
    ~Body3PTRunner();
    Body3PTRunner(const Body3PTRunner&) = delete;
    Body3PTRunner& operator=(const Body3PTRunner&) = delete;

    // Starts the OpenVR poll thread and the 3pt thread (if enabled in config). Returns false only if nothing
    // could be started. Missing models or no OpenVR are logged and simply leave that part idle.
    bool start(const Config& cfg, SendPadInput send_pad, HeldSides held_sides, HandSource hand_source, PcIp pc_ip,
               std::string& error);
    void stop();

    // Latest OpenVR snapshot (thread-safe).
    bool hmd_raw(Pose& out) const;
    bool controller_raw(int side, Pose& out) const;
    bool controller_standing(int side, Pose& out) const;
    double display_hz() const;
    std::string status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fht
