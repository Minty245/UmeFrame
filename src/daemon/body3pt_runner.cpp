#include "daemon/body3pt_runner.h"

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "backends/body3pt/body3pt.h"
#include "backends/body3pt/body3pt_features.h"
#include "backends/body3pt/body3pt_fk.h"
#include "common/body_tracker_net.h"
#include "common/udp.h"

#if defined(FHT_WITH_OPENVR)
#include <openvr.h>
#endif

namespace fht {

namespace {

using Clock = std::chrono::steady_clock;

int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

void logline(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "fht-trackerd: body3pt: %s\n", buf);
    std::fflush(stderr);
}

}  // namespace

struct Body3PTRunner::Impl {
    struct Snapshot {
        bool hmd_standing_valid = false, hmd_raw_valid = false;
        Pose hmd_standing{}, hmd_raw{};
        bool ctl_standing_valid[2] = {false, false}, ctl_raw_valid[2] = {false, false};
        Pose ctl_standing[2]{}, ctl_raw[2]{};
        double display_hz = 0;
    };
    mutable std::mutex m;
    Snapshot snap;

    bool body3pt = true, pad_forward = false;
    int stride_cfg = 0;
    uint16_t tracker_port = kBodyTrackerUdpPort;
    bool send_pc = true;
    double log_interval_s = 10.0;
    std::string model_path, skel_path;
    std::string status = "off";

    SendPadInput send_pad;
    HeldSides held_sides;
    HandSource hand_source;
    PcIp pc_ip;

    std::atomic<bool> stop{false};
    std::thread poll_thread, model_thread;

    // Model state (model thread only).
    Body3PTModel model;
    Body3PTSkeleton skeleton;
    Body3PTTracker tracker;
    Body3PTExtrapolator extrap;
    bool model_loaded = false;
    int nfeat = 0;
    UdpSocket udp;
    uint32_t tracker_seq = 0;
    uint64_t tracker_sent = 0, tracker_fail = 0;
    uint64_t model_runs = 0, emit_count = 0;
    double model_ms_sum = 0, model_ms_max = 0;
    int last_src[2] = {-1, -1};

#if defined(FHT_WITH_OPENVR)
    struct CtlInfo {
        int idx = -1;
        int trigger_axis = -1, grip_axis = -1, stick_axis = -1, trackpad_axis = -1;
        bool axis_info = false;
    };
    CtlInfo ctl[2];
    vr::IVRSystem* sys = nullptr;

    static Pose pose_from_matrix(const vr::HmdMatrix34_t& m) {
        Quat q = quat_from_basis({m.m[0][0], m.m[1][0], m.m[2][0]}, {m.m[0][1], m.m[1][1], m.m[2][1]},
                                 {m.m[0][2], m.m[1][2], m.m[2][2]});
        float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
        if (n > 1e-6f) q = {q.w / n, q.x / n, q.y / n, q.z / n};
        return {{m.m[0][3], m.m[1][3], m.m[2][3]}, q};
    }

    void scan_controllers() {
        int found[2] = {-1, -1};
        for (uint32_t i = 1; i < vr::k_unMaxTrackedDeviceCount; ++i) {
            if (sys->GetTrackedDeviceClass(i) != vr::TrackedDeviceClass_Controller) continue;
            char serial[96] = "";
            sys->GetStringTrackedDeviceProperty(i, vr::Prop_SerialNumber_String, serial, sizeof(serial));
            if (std::strncmp(serial, "FHT-HAND", 8) == 0 || std::strncmp(serial, "FHT-PAD", 7) == 0 ||
                std::strncmp(serial, "FHT-BODY", 8) == 0)
                continue;
            int side = -1;
            int role = static_cast<int>(sys->GetControllerRoleForTrackedDeviceIndex(i));
            if (role == vr::TrackedControllerRole_LeftHand) side = 0;
            else if (role == vr::TrackedControllerRole_RightHand) side = 1;
            if (side < 0) {
                vr::ETrackedPropertyError pe = vr::TrackedProp_Success;
                int hint = sys->GetInt32TrackedDeviceProperty(i, vr::Prop_ControllerRoleHint_Int32, &pe);
                if (pe == vr::TrackedProp_Success) {
                    if (hint == vr::TrackedControllerRole_LeftHand) side = 0;
                    else if (hint == vr::TrackedControllerRole_RightHand) side = 1;
                }
            }
            if (side < 0) {
                char type[96] = "", model[96] = "";
                sys->GetStringTrackedDeviceProperty(i, vr::Prop_ControllerType_String, type, sizeof(type));
                sys->GetStringTrackedDeviceProperty(i, vr::Prop_ModelNumber_String, model, sizeof(model));
                std::string n = std::string(type) + " " + model + " " + serial;
                for (auto& ch : n) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if (n.find("left") != std::string::npos) side = 0;
                else if (n.find("right") != std::string::npos) side = 1;
            }
            if (side >= 0 && found[side] < 0) found[side] = static_cast<int>(i);
        }
        for (int s = 0; s < 2; ++s) {
            if (found[s] == ctl[s].idx) continue;
            ctl[s] = CtlInfo{};
            ctl[s].idx = found[s];
            if (found[s] < 0) continue;
            auto idx = static_cast<vr::TrackedDeviceIndex_t>(found[s]);
            char name[128] = "";
            sys->GetStringTrackedDeviceProperty(idx, vr::Prop_ModelNumber_String, name, sizeof(name));
            logline("%s controller found: device %d (%s)", s ? "right" : "left", found[s], name);
            for (int a = 0; a < 5; ++a) {
                vr::ETrackedPropertyError e = vr::TrackedProp_Success;
                int32_t type = sys->GetInt32TrackedDeviceProperty(
                    idx, static_cast<vr::TrackedDeviceProperty>(vr::Prop_Axis0Type_Int32 + a), &e);
                if (e != vr::TrackedProp_Success) continue;
                ctl[s].axis_info = true;
                if (type == vr::k_eControllerAxis_Trigger) {
                    if (ctl[s].trigger_axis < 0) ctl[s].trigger_axis = a;
                    else if (ctl[s].grip_axis < 0) ctl[s].grip_axis = a;
                } else if (type == vr::k_eControllerAxis_Joystick) {
                    if (ctl[s].stick_axis < 0) ctl[s].stick_axis = a;
                } else if (type == vr::k_eControllerAxis_TrackPad) {
                    if (ctl[s].trackpad_axis < 0) ctl[s].trackpad_axis = a;
                }
            }
            if (ctl[s].trigger_axis < 0) ctl[s].trigger_axis = 1;
            if (ctl[s].stick_axis < 0 && ctl[s].trackpad_axis < 0) ctl[s].stick_axis = 0;
        }
    }

    void read_controller_input(int side, vr::TrackedDeviceIndex_t idx, wire::PadInputHand& h) {
        std::memset(&h, 0, sizeof(h));
        if (idx == vr::k_unTrackedDeviceIndexInvalid) return;
        vr::VRControllerState_t st{};
        if (!sys->GetControllerState(idx, &st, sizeof(st))) return;
        const CtlInfo& ci = ctl[side];
        auto pressed = [&](int id) { return (st.ulButtonPressed & (1ull << id)) != 0; };
        auto touched = [&](int id) { return (st.ulButtonTouched & (1ull << id)) != 0; };
        uint8_t buttons = 0, touch = 0;
        if (pressed(vr::k_EButton_A)) buttons |= wire::kPadA;
        if (touched(vr::k_EButton_A)) touch |= wire::kPadTouchA;
        if (pressed(vr::k_EButton_ApplicationMenu)) buttons |= wire::kPadB;
        if (touched(vr::k_EButton_ApplicationMenu)) touch |= wire::kPadTouchB;
        if (pressed(vr::k_EButton_System)) buttons |= wire::kPadSystem;
        if (touched(vr::k_EButton_System)) touch |= wire::kPadTouchSystem;
        if (pressed(vr::k_EButton_Grip)) buttons |= wire::kPadGripClick;
        if (touched(vr::k_EButton_Grip)) touch |= wire::kPadTouchGrip;
        h.trigger = 0;
        if (ci.trigger_axis >= 0) {
            h.trigger = std::clamp(st.rAxis[ci.trigger_axis].x, 0.0f, 1.0f);
            int id = 32 + ci.trigger_axis;
            if (pressed(id)) buttons |= wire::kPadTriggerClick;
            if (touched(id)) touch |= wire::kPadTouchTrigger;
        }
        h.grip = 0;
        if (ci.grip_axis >= 0) {
            h.grip = std::clamp(st.rAxis[ci.grip_axis].x, 0.0f, 1.0f);
            if (pressed(32 + ci.grip_axis)) buttons |= wire::kPadGripClick;
        } else if (buttons & wire::kPadGripClick) {
            h.grip = 1.0f;
        }
        if (ci.stick_axis >= 0) {
            h.stick_x = std::clamp(st.rAxis[ci.stick_axis].x, -1.0f, 1.0f);
            h.stick_y = std::clamp(st.rAxis[ci.stick_axis].y, -1.0f, 1.0f);
            int id = 32 + ci.stick_axis;
            if (pressed(id)) buttons |= wire::kPadStickClick;
            if (touched(id)) touch |= wire::kPadTouchStick;
        }
        if (ci.trackpad_axis >= 0) {
            h.trackpad_x = std::clamp(st.rAxis[ci.trackpad_axis].x, -1.0f, 1.0f);
            h.trackpad_y = std::clamp(st.rAxis[ci.trackpad_axis].y, -1.0f, 1.0f);
            int id = 32 + ci.trackpad_axis;
            if (pressed(id)) buttons |= wire::kPadTrackpadClick;
            if (touched(id)) touch |= wire::kPadTouchTrackpad;
        }
        if (ci.stick_axis < 0 && ci.trackpad_axis >= 0) {
            h.stick_x = h.trackpad_x;
            h.stick_y = h.trackpad_y;
            if (buttons & wire::kPadTrackpadClick) buttons |= wire::kPadStickClick;
            if (touch & wire::kPadTouchTrackpad) touch |= wire::kPadTouchStick;
        }
        h.buttons = buttons;
        h.touch = touch;
        h.valid = 1;
    }

    void poll_loop() {
        bool said_wait = false;
        auto next_scan = Clock::time_point{};
        Clock::time_point next_tick{};
        uint32_t pad_seq = 0;
        while (!stop.load()) {
            if (!sys) {
                vr::EVRInitError e = vr::VRInitError_None;
                sys = vr::VR_Init(&e, vr::VRApplication_Background);
                if (!sys) {
                    if (!said_wait) {
                        said_wait = true;
                        logline("waiting for SteamVR (%s)", vr::VR_GetVRInitErrorAsEnglishDescription(e));
                    }
                    for (int i = 0; i < 20 && !stop.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    continue;
                }
                said_wait = false;
                vr::ETrackedPropertyError pe = vr::TrackedProp_Success;
                float hz = sys->GetFloatTrackedDeviceProperty(vr::k_unTrackedDeviceIndex_Hmd, vr::Prop_DisplayFrequency_Float, &pe);
                if (pe != vr::TrackedProp_Success || !(hz >= 20.0f && hz <= 240.0f)) hz = 90.0f;
                {
                    std::lock_guard<std::mutex> l(m);
                    snap.display_hz = hz;
                }
                char model[128] = "", mfg[128] = "";
                sys->GetStringTrackedDeviceProperty(vr::k_unTrackedDeviceIndex_Hmd, vr::Prop_ModelNumber_String, model, sizeof(model));
                sys->GetStringTrackedDeviceProperty(vr::k_unTrackedDeviceIndex_Hmd, vr::Prop_ManufacturerName_String, mfg, sizeof(mfg));
                logline("SteamVR connected: HMD '%s' by '%s', %.1f Hz", model, mfg, hz);
                scan_controllers();
                next_scan = Clock::now() + std::chrono::seconds(2);
                next_tick = Clock::now();
            }
            auto now = Clock::now();
            if (now < next_tick) {
                auto left = std::chrono::duration_cast<std::chrono::milliseconds>(next_tick - now);
                int ms = static_cast<int>(std::clamp<long long>(left.count(), 1, 10));
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                continue;
            }
            double hz = 90.0;
            {
                std::lock_guard<std::mutex> l(m);
                if (snap.display_hz >= 20.0) hz = snap.display_hz;
            }
            const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / hz));
            next_tick += period;
            if (next_tick < now) next_tick = now + period;
            if (now >= next_scan) {
                scan_controllers();
                next_scan = now + std::chrono::seconds(2);
            }
            std::vector<vr::TrackedDevicePose_t> ps(vr::k_unMaxTrackedDeviceCount), pr(vr::k_unMaxTrackedDeviceCount);
            sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0.0f, ps.data(), ps.size());
            sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseRawAndUncalibrated, 0.0f, pr.data(), pr.size());
            Snapshot n;
            n.display_hz = hz;
            if (ps[vr::k_unTrackedDeviceIndex_Hmd].bPoseIsValid) {
                n.hmd_standing_valid = true;
                n.hmd_standing = pose_from_matrix(ps[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
            }
            if (pr[vr::k_unTrackedDeviceIndex_Hmd].bPoseIsValid) {
                n.hmd_raw_valid = true;
                n.hmd_raw = pose_from_matrix(pr[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
            }
            for (int s = 0; s < 2; ++s) {
                int idx = ctl[s].idx;
                if (idx < 0 || idx >= static_cast<int>(vr::k_unMaxTrackedDeviceCount)) continue;
                if (ps[idx].bPoseIsValid && ps[idx].bDeviceIsConnected) {
                    n.ctl_standing_valid[s] = true;
                    n.ctl_standing[s] = pose_from_matrix(ps[idx].mDeviceToAbsoluteTracking);
                }
                if (pr[idx].bPoseIsValid && pr[idx].bDeviceIsConnected) {
                    n.ctl_raw_valid[s] = true;
                    n.ctl_raw[s] = pose_from_matrix(pr[idx].mDeviceToAbsoluteTracking);
                }
            }
            {
                std::lock_guard<std::mutex> l(m);
                snap = n;
            }
            if (pad_forward && send_pad) {
                uint8_t held = held_sides ? held_sides() : 0;
                wire::PadInputPacket pk{};
                pk.magic = wire::kPadInputMagic;
                pk.version = wire::kPadInputVersion;
                pk.size = sizeof(pk);
                pk.sequence = ++pad_seq;
                pk.timestamp_ns = steady_ns();
                for (int s = 0; s < 2; ++s) {
                    if (!(held & (1u << s))) continue;
                    int idx = ctl[s].idx;
                    if (idx < 0) continue;
                    bool valid = (s == 0 ? n.ctl_raw_valid[0] : n.ctl_raw_valid[1]);
                    if (!valid) continue;
                    read_controller_input(s, static_cast<vr::TrackedDeviceIndex_t>(idx), pk.hands[s]);
                }
                send_pad(pk);
            }
        }
        if (sys) {
            vr::VR_Shutdown();
            sys = nullptr;
        }
    }
#else
    void poll_loop() {
        while (!stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#endif

    void model_loop() {
        if (!model_loaded) return;
        int stride = stride_cfg;
        while (!stop.load()) {
            Snapshot s;
            {
                std::lock_guard<std::mutex> l(m);
                s = snap;
            }
            if (s.display_hz >= 20.0) {
                if (stride <= 0) {
                    int skip = static_cast<int>(std::floor(s.display_hz / 36.0 - 0.3));
                    stride = 1 + std::max(0, skip);
                }
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (stop.load()) return;
        if (stride <= 0) stride = 2;
        tracker.init(&model, stride);
        logline("model %s, %d features, stride %d (%.1f Hz display, %.1f Hz model)", model_path.c_str(), nfeat, stride,
                snap.display_hz, snap.display_hz / stride);
        std::vector<float> feat(static_cast<size_t>(nfeat));
        auto start = Clock::now();
        auto next = start;
        auto last_log = start;
        int misses = 0;
        double last_model_t = -1;
        while (!stop.load()) {
            auto now = Clock::now();
            if (now < next) {
                auto left = std::chrono::duration_cast<std::chrono::milliseconds>(next - now);
                if (left.count() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(std::min<long long>(left.count(), 5)));
                continue;
            }
            double hz = 90.0;
            {
                std::lock_guard<std::mutex> l(m);
                if (snap.display_hz >= 20.0) hz = snap.display_hz;
            }
            const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / hz));
            next += period;
            if (next < now) next = now + period;
            Snapshot st;
            {
                std::lock_guard<std::mutex> l(m);
                st = snap;
            }
            bool have_head = st.hmd_standing_valid && st.hmd_raw_valid;
            Body3PTUniverse uni;
            if (have_head) uni = body3pt_universe(st.hmd_standing, st.hmd_raw);
            uint8_t held = held_sides ? held_sides() : 0;
            Pose wrist[2];
            int src[2] = {-1, -1};
            bool ok = have_head;
            for (int side = 0; side < 2 && ok; ++side) {
                bool is_held = (held & (1u << side)) != 0;
                Pose hp{};
                bool have_hand = hand_source && hand_source(side, hp);
                if (is_held) {
                    if (st.ctl_standing_valid[side]) {
                        wrist[side] = st.ctl_standing[side];
                        src[side] = 0;
                    } else if (have_hand) {
                        wrist[side] = body3pt_raw_to_standing(uni, hp);
                        src[side] = 1;
                    } else ok = false;
                } else {
                    if (have_hand) {
                        wrist[side] = body3pt_raw_to_standing(uni, hp);
                        src[side] = 1;
                    } else if (st.ctl_standing_valid[side]) {
                        wrist[side] = st.ctl_standing[side];
                        src[side] = 0;
                    } else ok = false;
                }
            }
            if (!ok) {
                ++misses;
                if (misses % 60 == 1) logline("waiting for HMD and wrists (head %d, controller L/R %d/%d, hands L/R %d/%d)",
                                              have_head ? 1 : 0, st.ctl_standing_valid[0] ? 1 : 0,
                                              st.ctl_standing_valid[1] ? 1 : 0, hand_source ? 1 : 0,
                                              hand_source ? 1 : 0);
                continue;
            }
            for (int side = 0; side < 2; ++side)
                if (src[side] != last_src[side]) {
                    last_src[side] = src[side];
                    logline("%s 3pt wrist input: %s", side ? "right" : "left", src[side] == 1 ? "hand tracking (controller down)" : "controller");
                }
            body3pt_build_features(st.hmd_standing, wrist[1], wrist[0], nfeat, feat.data());
            double t = std::chrono::duration<double>(now - start).count();
            Body3PTResult out;
            std::string err;
            auto t0 = Clock::now();
            bool ran = tracker.push(feat.data(), out, err);
            if (!err.empty()) {
                static double last_err_log = -100;
                if (t - last_err_log > 10) {
                    last_err_log = t;
                    logline("model error: %s", err.c_str());
                }
                continue;
            }
            if (ran) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                ++model_runs;
                model_ms_sum += ms;
                model_ms_max = std::max(model_ms_max, ms);
                extrap.push(t, out);
                last_model_t = t;
            }
            if (tracker.has_output() && extrap.has_output() && last_model_t >= 0 && t - last_model_t < 0.35) {
                Body3PTResult pred = extrap.predict(t);
                Body3PTTrackerPose tp[8];
                std::string ferr;
                if (!skeleton.tracker_poses(pred.pose, feat[0], feat[2], tp, ferr)) {
                    static double last_fk_log = -100;
                    if (t - last_fk_log > 10) {
                        last_fk_log = t;
                        logline("FK error: %s", ferr.c_str());
                    }
                } else {
                    BodyTrackerPacket pkt{};
                    pkt.magic = kBodyTrackerMagic;
                    pkt.seq = tracker_seq++;
                    pkt.time_us = static_cast<uint64_t>(steady_ns() / 1000);
                    for (int ti = 0; ti < kTrackerCount; ++ti) {
                        Pose raw = body3pt_standing_to_raw(
                            uni, {{tp[ti].pos[0], tp[ti].pos[1], tp[ti].pos[2]},
                                  {tp[ti].quat[0], tp[ti].quat[1], tp[ti].quat[2], tp[ti].quat[3]}});
                        pkt.pose[ti].pos[0] = raw.position.x;
                        pkt.pose[ti].pos[1] = raw.position.y;
                        pkt.pose[ti].pos[2] = raw.position.z;
                        pkt.pose[ti].quat[0] = raw.orientation.w;
                        pkt.pose[ti].quat[1] = raw.orientation.x;
                        pkt.pose[ti].quat[2] = raw.orientation.y;
                        pkt.pose[ti].quat[3] = raw.orientation.z;
                    }
                    bool sent = udp.send_to(&pkt, sizeof(pkt), 0x7F000001u, tracker_port);
                    if (send_pc && pc_ip) {
                        uint32_t ip = pc_ip();
                        if (ip && (ip >> 24) != 127) sent = udp.send_to(&pkt, sizeof(pkt), ip, tracker_port) || sent;
                    }
                    if (sent) {
                        ++tracker_sent;
                        ++emit_count;
                    } else {
                        ++tracker_fail;
                    }
                }
            }
            if (std::chrono::duration<double>(now - last_log).count() >= log_interval_s) {
                double secs = std::chrono::duration<double>(now - last_log).count();
                last_log = now;
                logline("%.0f Hz display, stride %d, %.1f model runs/s (%.1f ms avg / %.1f max), %llu tracker packets sent, "
                        "%llu send failures, wrist inputs %s/%s",
                        hz, stride, model_runs / std::max(secs, 1e-6), model_runs ? model_ms_sum / model_runs : 0.0,
                        model_ms_max, static_cast<unsigned long long>(tracker_sent),
                        static_cast<unsigned long long>(tracker_fail),
                        last_src[0] == 1 ? "hand" : last_src[0] == 0 ? "controller" : "none",
                        last_src[1] == 1 ? "hand" : last_src[1] == 0 ? "controller" : "none");
                model_runs = 0;
                model_ms_sum = model_ms_max = 0;
                tracker_sent = tracker_fail = 0;
            }
        }
    }
};

Body3PTRunner::Body3PTRunner() : impl_(std::make_unique<Impl>()) {}
Body3PTRunner::~Body3PTRunner() { stop(); }

bool Body3PTRunner::start(const Config& cfg, SendPadInput send_pad, HeldSides held_sides, HandSource hand_source,
                          PcIp pc_ip, std::string& error) {
    Impl& d = *impl_;
    d.body3pt = cfg.get_bool("body3pt", true);
    d.pad_forward = cfg.get_bool("finger_emulation", false);
    d.stride_cfg = cfg.get_int("body3pt_stride", 0);
    d.tracker_port = static_cast<uint16_t>(cfg.get_int("body3pt_tracker_port", kBodyTrackerUdpPort));
    d.send_pc = cfg.get_bool("body3pt_send_pc", true);
    d.log_interval_s = std::max(1.0, cfg.get_double("body3pt_log_interval_s", 10.0));
    const std::string model_cfg = cfg.get_string("body3pt_model", "body_3pt");
    const std::string skel_cfg = cfg.get_string("body3pt_skel", "");
    if (!d.body3pt && !d.pad_forward) {
        error = "body3pt and finger_emulation are both off";
        return false;
    }
    d.send_pad = std::move(send_pad);
    d.held_sides = std::move(held_sides);
    d.hand_source = std::move(hand_source);
    d.pc_ip = std::move(pc_ip);

    if (d.body3pt) {
        std::string root = cfg.get_path("models_dir", "~/.local/share/frame-hand-tracking/models");
        std::string dir = root + "/body3pt";
        std::string name = model_cfg;
        if (name.find('/') != std::string::npos) d.model_path = name;
        else if (name.size() > 5 && name.substr(name.size() - 5) == ".ufb3") d.model_path = dir + "/" + name;
        else d.model_path = dir + "/" + name + ".ufb3";
        d.skel_path = skel_cfg;
        if (d.skel_path.empty()) {
            d.skel_path = dir + "/body_3pt.skel.json";
            std::string alt = d.model_path;
            if (alt.size() > 5 && alt.substr(alt.size() - 5) == ".ufb3") alt = alt.substr(0, alt.size() - 5) + ".skel.json";
            FILE* f = std::fopen(alt.c_str(), "rb");
            if (f) {
                std::fclose(f);
                d.skel_path = alt;
            }
        }
        std::string e;
        if (!d.model.load(d.model_path, e)) {
            logline("3pt model off: %s", e.c_str());
            d.body3pt = false;
        } else if (!d.skeleton.load(d.skel_path, e)) {
            logline("3pt skeleton off (%s): %s", d.skel_path.c_str(), e.c_str());
            d.body3pt = false;
        } else {
            d.nfeat = d.model.n_features();
            if (d.nfeat != 27 && d.nfeat != 81) {
                logline("3pt model off: unsupported feature count %d", d.nfeat);
                d.body3pt = false;
            } else {
                d.model_loaded = true;
            }
        }
    }
    if (!d.body3pt && !d.pad_forward) {
        error = "3pt model unavailable and finger_emulation is off";
        return false;
    }
#if !defined(FHT_WITH_OPENVR)
    error = "this build has no OpenVR client library";
    return false;
#else
    d.status = d.body3pt ? "3pt + OpenVR" : "OpenVR";
    d.stop = false;
    d.poll_thread = std::thread([&d] { d.poll_loop(); });
    if (d.model_loaded) d.model_thread = std::thread([&d] { d.model_loop(); });
    return true;
#endif
}

void Body3PTRunner::stop() {
    Impl& d = *impl_;
    if (!d.stop.exchange(true)) {
        if (d.model_thread.joinable()) d.model_thread.join();
        if (d.poll_thread.joinable()) d.poll_thread.join();
    }
}

bool Body3PTRunner::hmd_raw(Pose& out) const {
    std::lock_guard<std::mutex> l(impl_->m);
    if (!impl_->snap.hmd_raw_valid) return false;
    out = impl_->snap.hmd_raw;
    return true;
}

bool Body3PTRunner::controller_raw(int side, Pose& out) const {
    if (side < 0 || side > 1) return false;
    std::lock_guard<std::mutex> l(impl_->m);
    if (!impl_->snap.ctl_raw_valid[side]) return false;
    out = impl_->snap.ctl_raw[side];
    return true;
}

bool Body3PTRunner::controller_standing(int side, Pose& out) const {
    if (side < 0 || side > 1) return false;
    std::lock_guard<std::mutex> l(impl_->m);
    if (!impl_->snap.ctl_standing_valid[side]) return false;
    out = impl_->snap.ctl_standing[side];
    return true;
}

double Body3PTRunner::display_hz() const {
    std::lock_guard<std::mutex> l(impl_->m);
    return impl_->snap.display_hz;
}

std::string Body3PTRunner::status() const { return impl_->status; }

}  // namespace fht
