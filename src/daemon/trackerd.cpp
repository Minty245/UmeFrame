// fht-trackerd: the hand tracking daemon on the Frame.
//
//   camtap frames (XRService) -> keep scene frames -> group the cameras' frames per moment -> backend
//   -> HandProcessor (pinch, aim, dashboard) -> UDP packets to the Frame's own driver and/or the PC driver
//
// Usage: fht-trackerd [--config <file>] [--backend <name>] [--seconds N]
// Config: ~/.config/frame-hand-tracking/handtracking.conf (reloaded live; backend changes need a restart).
#include <signal.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/backend.h"
#include "common/active_model.h"
#include "common/config.h"
#include "common/frame_calibration.h"
#include "common/pacing.h"
#include "common/cpu_place.h"
#include "common/cpu_watch.h"
#include "common/udp.h"
#include "common/psvr2_camera.h"
#include "daemon/auto_camera_rate.h"
#include "daemon/playtime_profile.h"
#include "daemon/body3pt_runner.h"
#include "daemon/camera_source.h"
#include "daemon/emulation_gate.h"
#include "daemon/camtap_source.h"
#include "daemon/psvr2_source.h"
#include "output/hand_photo_writer.h"
#include "daemon/frame_sets.h"
#include "daemon/clip_file.h"
#include "daemon/det_recorder.h"
#include "daemon/head_feed.h"
#include "daemon/media_topology.h"
#include "output/hand_processor.h"
#include "output/steamvr_skeleton.h"
#include "output/packet.h"
#include "output/room_view_gate.h"
#include "daemon/room_view.h"
#include "gestures/velocity_one_euro.h"
#ifdef FHT_WITH_ORT
#include "backends/ort_session.h"
#endif

using namespace fht;
using Clock = std::chrono::steady_clock;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

bool auto_camera_rate_selected(const std::string& choice) {
    std::string word;
    return (std::ifstream(choice) >> word) && word == "auto";
}

bool request_auto_camera_rate(const std::string& choice, const std::string& fifo, AutoCameraRate::Rate rate) {
    const std::string lock_path = choice + ".lock";
    const int lock = open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock < 0) return false;
    bool sent = false;
    // fast_hands.sh uses the same lock when changing the preference.
    if (flock(lock, LOCK_EX | LOCK_NB) == 0 && auto_camera_rate_selected(choice)) {
        const int ctl = open(fifo.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
        if (ctl >= 0) {
            struct stat st {};
            const char* cmd = rate == AutoCameraRate::Rate::Sixty ? "fast 60\n" : "fast off\n";
            if (fstat(ctl, &st) == 0 && S_ISFIFO(st.st_mode) && st.st_uid == getuid()) {
                const auto n = std::strlen(cmd);
                sent = write(ctl, cmd, n) == static_cast<ssize_t>(n);
            }
            close(ctl);
        }
    }
    close(lock);
    return sent;
}

void log(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fprintf(stdout, "fht-trackerd: %s\n", buf);
    std::fflush(stdout);
}

// Camera order in the rig. Unknown sensors are appended after these.
const char* const kRoleOrder[] = {"slam_left", "slam_right", "upper_left", "upper_right"};

// One copied camera image. Pooled: a buffer is free again when only the pool holds it.
struct Image {
    int camera = 0;
    int64_t timestamp_ns = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> pixels;  // tightly packed, stride = width
    Pose camera_pose{};
    bool camera_pose_valid = false;
};
using ImagePtr = std::shared_ptr<Image>;

class ImagePool {
public:
    ImagePtr take() {
        for (auto& p : pool_)
            if (p.use_count() == 1) return p;
        pool_.push_back(std::make_shared<Image>());
        return pool_.back();
    }
    size_t size() const { return pool_.size(); }

private:
    std::vector<ImagePtr> pool_;
};

// Hand-off from the camera thread to the tracking thread: only the newest set matters.
struct Mailbox {
    std::mutex m;
    std::condition_variable cv;
    std::vector<ImagePtr> set;
    std::vector<std::string> roles;  // rig index -> camera name, as of this set
    std::vector<std::pair<int, int>> dimensions;  // observed before the backend starts
    bool fresh = false;
    uint64_t replaced = 0;  // sets dropped because tracking was still busy
    std::string last_levels;  // per-camera mean brightness of the last tracked set (for the stats line)
    Pose camera_pose{};       // camera 0 pose in tracking space of the set (PSVR2), for head poses without a driver
    bool camera_pose_valid = false;
};

struct Outputs {
    std::mutex m;
    UdpSocket local, pc;
    bool local_on = false, pc_on = false;
    std::string pc_target;
    uint32_t last_found = 0;
    unsigned pc_send_failures = 0;
    Clock::time_point report_send_failures{};

    // found_pc: the PC heard on the network (HeadFeed::pc_address), used when pc_host = auto.
    void configure(const Config& cfg, uint32_t found_pc = 0) {
        std::lock_guard<std::mutex> l(m);
        std::string err;
        int port = cfg.get_int("pc_driver_port", wire::kDefaultPort);
        bool want_local = cfg.get_bool("local_driver", true);
        if (want_local && !local_on) {
            local_on = local.connect("127.0.0.1", static_cast<uint16_t>(port), err);
            if (!local_on) log("local driver output: %s", err.c_str());
        } else if (!want_local && local_on) {
            local.close();
            local_on = false;
        }
        // pc_host: auto (default; empty means the same) = the PC whose driver announces itself on the network;
        // off = Frame only; or an address. A found PC is kept until another one is heard (if it goes quiet, the
        // packets just go nowhere).
        std::string host = cfg.get_string("pc_host", "auto");
        if (host == "off" || host == "none") {
            host.clear();
        } else if (host == "auto" || host.empty()) {
            host.clear();
            if (found_pc) last_found = found_pc;
            if (last_found)
                host = std::to_string(last_found >> 24) + "." + std::to_string((last_found >> 16) & 255) + "." +
                       std::to_string((last_found >> 8) & 255) + "." + std::to_string(last_found & 255);
        }
        std::string target = host.empty() ? "" : host + ":" + std::to_string(port);
        if (target != pc_target) {
            pc.close();
            pc_on = false;
            pc_target = target;
            if (!host.empty()) {
                pc_on = pc.connect(host, static_cast<uint16_t>(port), err);
                bool found = cfg.get_string("pc_host", "auto") == "auto" || cfg.get_string("pc_host", "auto").empty();
                if (pc_on)
                    log("sending to PC at %s%s", target.c_str(), found ? " (found on the network: its driver announced itself)" : "");
                else
                    log("PC output %s: %s", target.c_str(), err.c_str());
            }
        }
    }
    void send_pad(const wire::PadInputPacket& p) {
        std::lock_guard<std::mutex> l(m);
        if (local_on) local.send(&p, sizeof(p));
        if (pc_on) pc.send(&p, sizeof(p));
    }
    void send(const wire::Packet& p, wire::UpsamplerPacket& upsampler) {
        uint8_t buf[kWireBytes];
        std::lock_guard<std::mutex> l(m);
        timespec sent{};
        clock_gettime(CLOCK_MONOTONIC, &sent);
        upsampler.send_ns = int64_t(sent.tv_sec) * 1'000'000'000 + sent.tv_nsec;
        int n = encode_packet(p, buf, upsampler);
        if (local_on) local.send(buf, n);
        if (pc_on && !pc.send(buf, n)) {
            ++pc_send_failures;
            const auto now = Clock::now();
            if (now >= report_send_failures) {
                log("PC output: skipped %u packets to %s (send failed or busy), local tracking continues",
                    pc_send_failures, pc_target.c_str());
                pc_send_failures = 0;
                report_send_failures = now + std::chrono::seconds(10);
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string config_path, backend_override, source_override, headset_override;
    double run_seconds = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--config") && i + 1 < argc) config_path = argv[++i];
        else if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend_override = argv[++i];
        else if (!std::strcmp(argv[i], "--source") && i + 1 < argc) source_override = argv[++i];
        else if (!std::strcmp(argv[i], "--headset") && i + 1 < argc) headset_override = argv[++i];
        else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) run_seconds = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "usage: fht-trackerd [--config file] [--backend name] [--source camtap|psvr2|none] [--headset auto|steam_frame|psvr2|generic] [--seconds N]\n");
            return 2;
        }
    }
    if (config_path.empty()) {
        const char* home = std::getenv("HOME");
        config_path = std::string(home ? home : ".") + "/.config/frame-hand-tracking/handtracking.conf";
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    Config cfg;
    if (!cfg.load(config_path)) log("no config at %s, using defaults", config_path.c_str());
#ifdef FHT_WITH_ORT
    OrtSession::set_default_execution_provider(cfg.get_string("ort_provider", "cpu"));
#endif
    const bool test_source = backend_override == "synthetic" || backend_override == "null";
    std::string headset_cfg = headset_override.empty() ? cfg.get_string("headset", "auto") : headset_override;
    if (headset_cfg == "frame" || headset_cfg == "steamframe") headset_cfg = "steam_frame";
    if (headset_cfg == "auto" || headset_cfg == "steam_frame" || headset_cfg == "psvr2" || headset_cfg == "generic") {
    } else {
        log("unknown headset \"%s\" (auto | steam_frame | psvr2 | generic)", headset_cfg.c_str());
        return 2;
    }
    std::string source_name;
    if (!source_override.empty()) {
        source_name = source_override;
    } else if (headset_cfg != "auto") {
        source_name = headset_cfg == "steam_frame" ? "camtap" : headset_cfg == "psvr2" ? "psvr2" : "none";
    } else if (cfg.has("camera_source")) {
        source_name = cfg.get_string("camera_source", "auto");
    } else {
        source_name = "auto";
    }
    if (source_name == "frame" || source_name == "steam_frame") source_name = "camtap";
    if (source_name == "generic") source_name = "none";
    if (source_name == "auto") {
        if (test_source) {
            source_name = "camtap";
        } else {
            std::string cal_path = cfg.get_path("calibration_file", "/persist/xrservice.json");
            if (access(cal_path.c_str(), R_OK) == 0) {
                source_name = "camtap";
            } else {
                Psvr2Source probe;
                std::string e;
                source_name = probe.try_attach(e) ? "psvr2" : "none";
            }
        }
    }
    if (source_name != "camtap" && source_name != "psvr2" && source_name != "none") {
        log("unknown camera_source \"%s\" (auto | camtap | psvr2 | none)", source_name.c_str());
        return 2;
    }
    const bool psvr2 = source_name == "psvr2";
    const bool generic = source_name == "none";
    if (generic) log("headset profile: generic HMD (3pt body tracking only; no camera or hand tracking)");
    else if (psvr2) log("headset profile: PSVR2 (camera hand tracking + 3pt body tracking)");
    else log("headset profile: Steam Frame (camera hand tracking + 3pt body tracking)");
    const bool suppress_in_room_view = cfg.get_bool("suppress_game_input_in_room_view", false);
    RoomViewLog room_view_log(cfg.get_path("steamvr_room_view_log", "~/.local/share/Steam/logs/vrserver.txt"));
    // enabled = 0 disarms tracking (live): no hands are sent, so controllers take over; 1 arms it again.
    bool armed = cfg.get_bool("enabled", true);
    if (!armed) log("disarmed in config (enabled = 0): no hands until enabled = 1");

    log("CPU: %s", CpuWatch::describe().c_str());

    auto backend = test_source ? make_test_tracker(backend_override == "synthetic") : make_tracker();
    clear_active_model();
    write_pc_mismatch("");
    if (!backend) {
        log("No ONNX Runtime in this build. Running without hands.");
        backend = make_test_tracker(false);
    }

    // Factory camera calibration (lens + placement on the head).
    FrameCalibration calib;
    std::mutex calib_m;  // guards `calib` between the camera thread (PSVR2 live extrinsics) and the tracking thread
    std::unique_ptr<Psvr2Source> psvr2_source;
    Pose psvr2_H{};  // head_from_td: the head pose relative to the image slot's trackingData pose
    Pose psvr2_F0_cam0{};  // camera 0's rotation on the head, from the calibration (or psvr2_cam0_rot_deg)
    std::vector<Pose> psvr2_base_poses;  // cameras' poses relative to camera 0, from the Toolkit's transform tree
    // The trackingData pose is a camera frame rotated from the physical camera by the same -15 deg X, -15 deg Y the
    // PSVR2 Toolkit's Unity setup applies (measured on a PSVR2: within 1.5 deg of the 0xd0c calibration rotation).
    const float mh = static_cast<float>(7.5 * 3.14159265358979 / 180.0);
    Pose psvr2_td_fix{{0, 0, 0}, Quat{std::cos(mh), -std::sin(mh), 0, 0} * Quat{std::cos(mh), 0, -std::sin(mh), 0}};
    bool psvr2_rot_from_calib = false;
    bool psvr2_have_H = false;
    bool psvr2_H_fallback = false;
    Clock::time_point psvr2_H_last{};
    int psvr2_H_samples = 0;
    Vec3 psvr2_H_pos_sum{};
    Quat psvr2_H_q_sum{0, 0, 0, 0}, psvr2_H_q0{1, 0, 0, 0};
    bool psvr2_live_extrinsics = cfg.get_bool("psvr2_live_extrinsics", true);
    Pose rig_fix{{0, 0, 0}, {1, 0, 0, 0}};
    auto apply_rig_correction = [&]() {
        // Small hand-tuned correction of how the camera rig sits on the head, for when the hands drift up or
        // down as you turn your head (a tilt between the factory calibration and SteamVR's head frame).
        // Head frame: x right, y up, z back. roll > 0 lifts hands on your left and lowers them on your right;
        // pitch > 0 lifts hands in front of you; yaw > 0 moves them to your left.
        double roll = cfg.get_double("camera_rig_roll_deg", 0), pitch = cfg.get_double("camera_rig_pitch_deg", 0),
               yaw = cfg.get_double("camera_rig_yaw_deg", 0);
        if (roll != 0 || pitch != 0 || yaw != 0) {
            auto axis = [](Vec3 a, double deg) {
                float h = static_cast<float>(deg * 3.14159265358979 / 360.0);
                return Quat{std::cos(h), a.x * std::sin(h), a.y * std::sin(h), a.z * std::sin(h)};
            };
            rig_fix = Pose{{0, 0, 0}, axis({0, 1, 0}, yaw) * axis({1, 0, 0}, pitch) * axis({0, 0, 1}, -roll)};
            for (auto& c : calib.cameras) c.head_from_camera = rig_fix * c.head_from_camera;
            log("camera rig corrected by roll %+.1f, pitch %+.1f, yaw %+.1f deg", roll, pitch, yaw);
        }
    };
    auto log_calibration = [&](const char* from) {
        log("calibration: %zu cameras from %s (head placement: %s)", calib.cameras.size(), from,
            calib.head_source.c_str());
        for (auto& c : calib.cameras) {
            Vec3 p = c.head_from_camera.position;
            log("  %-11s %dx%d fx %.1f fy %.1f cx %.1f cy %.1f at (%+.3f %+.3f %+.3f) m%s", c.name.c_str(), c.width,
                c.height, c.kb4.fx, c.kb4.fy, c.kb4.cx, c.kb4.cy, p.x, p.y, p.z, c.kb4.psvr2 ? " (PSVR2 lens)" : "");
        }
    };
    auto parse3 = [](const std::string& s, float out[3]) {
        float a = 0, b = 0, c = 0;
        if (std::sscanf(s.c_str(), "%f , %f , %f", &a, &b, &c) == 3 || std::sscanf(s.c_str(), "%f %f %f", &a, &b, &c) == 3) {
            out[0] = a;
            out[1] = b;
            out[2] = c;
            return true;
        }
        return false;
    };
    float psvr2_default_pos[3] = {-0.041f, -0.032f, -0.094f};  // meters, left camera in the head frame (fallback)
    if (std::string s = cfg.get_string("psvr2_cam0_pos_mm", ""); !s.empty()) {
        float mm[3];
        if (parse3(s, mm)) {
            psvr2_default_pos[0] = mm[0] * 0.001f;
            psvr2_default_pos[1] = mm[1] * 0.001f;
            psvr2_default_pos[2] = mm[2] * 0.001f;
        } else {
            log("psvr2_cam0_pos_mm: \"%s\" isn't three numbers in mm", s.c_str());
        }
    }
    if (psvr2) {
        psvr2_source = std::make_unique<Psvr2Source>();
        log("PSVR2 camera source: waiting for the PSVR2 Toolkit shared memory (SteamVR with the PS VR2 App running)");
        Psvr2Calibration pcal;
        float r_raw[2][9] = {};
        bool have_r_raw = false;
        bool said_wait = false;
        while (!g_stop) {
            std::string e;
            if (!psvr2_source->attached()) {
                if (!psvr2_source->try_attach(e)) {
                    if (!said_wait) {
                        said_wait = true;
                        log("waiting for the PSVR2 Toolkit shared memory (%s)", e.c_str());
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    continue;
                }
                said_wait = false;
                log("attached to the PSVR2 Toolkit shared memory");
            }
            if (psvr2_source->load_calibration(pcal, r_raw, have_r_raw, e)) break;
            if (!said_wait) {
                said_wait = true;
                log("PSVR2 camera calibration not ready yet (%s)", e.c_str());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        if (g_stop) return 0;
        Pose cam0;
        if (have_r_raw) {
            cam0 = psvr2_head_from_camera_rotation(r_raw[0]);
            psvr2_rot_from_calib = true;
        } else {
            const float oh = static_cast<float>(82.5 * 3.14159265358979 / 180.0);  // looking ahead, 15 deg down
            cam0.orientation = Quat{std::cos(oh), std::sin(oh), 0, 0};
            log("PSVR2 calibration has no camera rotation matrices (0xd0c block); assuming the camera looks straight "
                "ahead (15 deg down) until psvr2_cam0_rot_deg or the live head poses say otherwise");
        }
        if (std::string s = cfg.get_string("psvr2_cam0_rot_deg", ""); !s.empty()) {
            float deg[3];
            if (parse3(s, deg)) {
                auto axis = [](Vec3 a, double d) {
                    float h = static_cast<float>(d * 3.14159265358979 / 360.0);
                    return Quat{std::cos(h), a.x * std::sin(h), a.y * std::sin(h), a.z * std::sin(h)};
                };
                cam0.orientation = axis({1, 0, 0}, deg[0]) * axis({0, 1, 0}, deg[1]) * axis({0, 0, 1}, deg[2]);
                psvr2_rot_from_calib = true;
                log("PSVR2 camera 0 rotation overridden by psvr2_cam0_rot_deg (%+.1f %+.1f %+.1f deg)", deg[0], deg[1],
                    deg[2]);
            } else {
                log("psvr2_cam0_rot_deg: \"%s\" isn't three numbers in degrees", s.c_str());
            }
        }
        psvr2_F0_cam0 = cam0;
        std::string e;
        if (!build_psvr2_calibration(pcal, cam0, calib, e)) {
            log("PSVR2 calibration: %s", e.c_str());
            return 1;
        }
        psvr2_base_poses.reserve(calib.cameras.size());
        for (auto& c : calib.cameras) psvr2_base_poses.push_back(c.head_from_camera);
        for (int i = 0; i < 4; ++i) {
            if (!pcal.has_config[i]) continue;
            const Psvr2CameraConfig& c = pcal.configs[i];
            log("PSVR2 camera %u: %ux%u config, fx %.2f fy %.2f cx %.2f cy %.2f", c.cam_id, c.width_px, c.height_px,
                c.px_mat[0], c.px_mat[4], c.px_mat[2], c.px_mat[5]);
        }
        for (int i = 0; i < 3; ++i) {
            if (!pcal.has_transform[i]) continue;
            const Psvr2CameraTransform& t = pcal.transforms[i];
            log("PSVR2 camera transform %u -> %u: pos (%+.4f %+.4f %+.4f) m", t.from_cam_id, t.to_cam_id, t.pos[0],
                t.pos[1], t.pos[2]);
        }
        if (!psvr2_live_extrinsics) {
            Pose phys0{{psvr2_default_pos[0], psvr2_default_pos[1], psvr2_default_pos[2]}, psvr2_F0_cam0.orientation};
            {
                std::lock_guard<std::mutex> l(calib_m);
                psvr2_H = phys0 * inverse(psvr2_td_fix);
                psvr2_have_H = true;
                for (size_t i = 0; i < calib.cameras.size() && i < psvr2_base_poses.size(); ++i)
                    calib.cameras[i].head_from_camera = (phys0 * inverse(psvr2_F0_cam0)) * psvr2_base_poses[i];
            }
        }
        apply_rig_correction();
        log_calibration("the PSVR2 Toolkit");
    } else if (!generic) {
        std::string cal_path = cfg.get_path("calibration_file", "/persist/xrservice.json");
        std::string dev_cfg = cfg.get_path("device_config", "");
        std::string e;
        if (load_frame_calibration(cal_path, dev_cfg, calib, e)) {
            apply_rig_correction();
            log_calibration(cal_path.c_str());
        } else {
            log("no camera calibration (%s); backends that need 3D won't work", e.c_str());
        }
    }

    std::unique_ptr<CamtapSource> camtap_source;
    CameraSource* source = nullptr;
    if (psvr2) {
        source = psvr2_source.get();
        log("backend %s, PSVR2 camera source", backend->name().c_str());
    } else if (!generic) {
        camtap_source = std::make_unique<CamtapSource>();
        std::string err;
        if (!camtap_source->listen(err)) {
            log("can't listen for camera frames: %s (is fht_camtap_dump running?)", err.c_str());
            return 1;
        }
        source = camtap_source.get();
        log("backend %s, waiting for XRService (camtap must be on: frame_install.sh camtap-on)", backend->name().c_str());
    }

    // ---- Camera mapping (node -> rig index), refreshed when an unknown node shows up.
    bool clock_logged = false;
    std::map<int, int> node_camera;   // video node -> rig index (-1 = ignore: duplicate or not a tracking camera)
    std::vector<std::string> roles;   // rig index -> role / sensor name
    if (psvr2) {
        roles = {"psvr2_left", "psvr2_right"};
        node_camera[0] = 0;
        node_camera[1] = 1;
    }
    auto camera_index = [&](const std::string& name) {
        auto known = std::find(roles.begin(), roles.end(), name);
        if (known != roles.end()) return static_cast<int>(known - roles.begin());
        roles.push_back(name);
        return static_cast<int>(roles.size()) - 1;
    };
    bool media_ok = true;
    auto refresh_mapping = [&]() {
        const bool first_mapping = roles.empty();
        std::map<int, NodeSource> src;
        std::string e;
        if (!read_media_sources("/dev/media0", src, e)) {
            if (media_ok) log("media graph: %s; using video node numbers as camera names", e.c_str());
            media_ok = false;
            return;
        }
        media_ok = true;
        std::set<std::string> taken;
        for (auto& [node, s] : src) {
            std::string name = s.role.empty() ? s.sensor : s.role;
            bool tracking = s.sensor.rfind("og0", 0) == 0;  // og01a1b / og0ve10: the mono tracking sensors
            if (!tracking || taken.count(name)) {
                node_camera[node] = -1;  // passthrough camera, or a second copy of the same sensor
                continue;
            }
            taken.insert(name);
            node_camera[node] = camera_index(name);
        }
        // Newly discovered cameras append to the rig. Never renumber an index already in use.
        if (!first_mapping) return;
        // Stable rig order: known roles first.
        std::vector<std::string> ordered;
        for (const char* r : kRoleOrder)
            for (auto& x : roles)
                if (x == r) ordered.push_back(x);
        for (auto& x : roles) {
            bool known = false;
            for (const char* r : kRoleOrder) known |= x == r;
            if (!known) ordered.push_back(x);
        }
        if (ordered != roles) {
            for (auto& [node, idx] : node_camera)
                if (idx >= 0) {
                    std::string name = roles[idx];
                    for (size_t i = 0; i < ordered.size(); ++i)
                        if (ordered[i] == name) idx = static_cast<int>(i);
                }
            roles = ordered;
        }
        std::string desc;
        for (auto& [node, idx] : node_camera)
            desc += " video" + std::to_string(node) + "=" + (idx >= 0 ? roles[idx] : std::string("(ignored)"));
        log("cameras:%s", desc.c_str());
    };

    // ---- Tracking thread.
    Mailbox box;
    Outputs out;
    out.configure(cfg);
    std::atomic<uint64_t> processed{0};
    HeadFeed head_feed;  // head poses from the SteamVR driver on this Frame (room-space tracking)
    {
        std::string herr;
        int hp = cfg.get_int("head_pose_port", wire::kDefaultHeadPort);
        if (hp > 0 && !head_feed.start(static_cast<uint16_t>(hp), herr)) log("head pose feed off: %s", herr.c_str());
    }
    // Unified binary: OpenVR poll (poses/controller inputs) + 3pt body model -> virtual trackers (UDP 27872).
    struct HandSnap {
        std::mutex m;
        bool valid[2] = {false, false};
        Pose device_raw[2]{};
        Clock::time_point at[2]{};
    };
    HandSnap hand_snap;
    Body3PTRunner body3pt_runner;
    {
        std::string b3err;
        const bool want_body3pt = cfg.get_bool("body3pt", true);
        const bool want_emu = cfg.get_bool("finger_emulation", false);
        if (want_body3pt || want_emu) {
            bool ok = body3pt_runner.start(
                cfg, [&out](const wire::PadInputPacket& p) { out.send_pad(p); },
                [&head_feed]() { return static_cast<uint8_t>(head_feed.controller_held() & 3); },
                [&hand_snap](int side, Pose& p) {
                    std::lock_guard<std::mutex> l(hand_snap.m);
                    if (!hand_snap.valid[side] || Clock::now() - hand_snap.at[side] > std::chrono::milliseconds(300))
                        return false;
                    p = hand_snap.device_raw[side];
                    return true;
                },
                [&head_feed]() { return head_feed.pc_address(); }, b3err);
            if (ok) log("%s: %s", want_body3pt ? "body3pt" : "finger emulation", body3pt_runner.status().c_str());
            else log("body3pt / finger emulation off: %s", b3err.c_str());
        }
    }
    std::atomic<uint64_t> head_hits{0}, head_misses{0}, head_held{0}, head_from_camera{0};
    Pose last_head{};
    Clock::time_point last_head_at{};
    std::mutex proc_cfg_m;          // config edits for the gesture settings (pinch, aim, dashboard) while running
    Config proc_cfg = cfg;
    std::atomic<bool> proc_cfg_changed{false};
    std::atomic<int64_t> backend_us_total{0}, backend_us_max{0};
    std::atomic<int64_t> latency_us_total{0}, latency_us_max{0}, arrive_us_total{0};
    std::atomic<bool> backend_ready{false};
    std::atomic<Clock::duration::rep> last_hand_measurement[2]{};
    CameraRig rig_used;
    HandPhotoWriter photos(handphoto::path());  // hand_model = passthrough (tracking thread only)
    bool photos_wanted = false;
    std::set<int> mismatched_cameras;
    DetRecorder det_rec;
    ClipRecorder clip_rec;
    Clock::time_point first_partial{};
    // Choppiness check: how evenly packets go out, and how evenly spaced the camera captures behind them are.
    std::mutex pace_m;
    Pacing pace_send, pace_capture;
    CpuWatch cpu_watch;   // under pace_m: core and clock of each tracking frame
    BatteryWatch battery;
    const bool finger_emu = cfg.get_bool("finger_emulation", false);
    const std::string emu_fallback = cfg.get_string("finger_emulation_fallback", "neutral");
    const float emu_max_offset = static_cast<float>(cfg.get_double("finger_emulation_max_offset_m", 0.15));
    const float emu_max_angle = static_cast<float>(cfg.get_double("finger_emulation_max_angle_deg", 75.0));
    const bool emu_require_fov = cfg.get_bool("finger_emulation_require_fov", true);
    std::thread worker;
    if (!generic) worker = std::thread([&] {
        // Tracking on the fast cores (tracker_cpus); the model's threads, made when the backend starts, stay with it.
        log("tracking runs on %s", place_tracking_thread(cfg.get_string("tracker_cpus", "auto")).c_str());
        HandProcessor proc[2] = {HandProcessor(Side::Left), HandProcessor(Side::Right)};
        proc[0].configure(cfg);
        proc[1].configure(cfg);
        // Both hands' open-palm pinches (the dashboard's pinch) together: passthrough. Sent on the right hand's packet for a moment; the Frame's
        // driver presses the hand's passthrough input (mapped to SteamVR's ToggleRoomView).
        TwoHandPinch passthrough(TwoHandPinchSettings::from(cfg));
        int64_t passthrough_until = 0;
        uint32_t seq = 0;
        auto last_gesture_log = Clock::now();
        // Which head pose goes with a camera frame: the one at the frame's stamp plus head_time_offset_ms. If the
        // stamps sit off the real exposure, hands held still swing when you turn your head; this lines them up.
        int64_t head_off_ns = static_cast<int64_t>(cfg.get_double("head_time_offset_ms", 0) * 1e6);
        // Head timing check: during head turns, place the wrist with head poses 40 ms earlier .. 40 ms later than
        // used, and log which one keeps it stillest in the room (a wrongly timed head pose drags the hand along).
        constexpr int kTimingN = 9;
        constexpr int64_t kTimingStep = 10'000'000;
        Vec3 timing_prev[2][kTimingN]{};
        bool timing_prev_ok[2] = {false, false};
        Pose timing_prev_head{};
        int64_t timing_prev_ts = 0;
        double timing_sum[kTimingN] = {};
        int timing_frames = 0;
        auto last_timing_log = Clock::now();
        // Dropout watch: log every gap in what we send (a hand missing from the packets, or no packets at all)
        // longer than 200 ms, so a dropout seen in SteamVR can be matched to the tracker or ruled out.
        Clock::time_point last_send{}, hand_lost[2]{}, hand_seen[2]{};
        int64_t last_capture_ns = 0;
        bool hand_was[2] = {false, false};
        uint8_t held_seen = 0, pc_ctl_seen = 0;
        int emu_logged[2] = {0, 0};
        bool streaming_seen = false;
        RoomViewGate game_input;
        bool at_surface[2] = {false, false};
        bool room_view = false;
        auto poll_room_view = [&](bool idle) {
            bool active = suppress_in_room_view && room_view_log.poll();
            if (active != room_view) {
                room_view = active;
                log("Room View %s", room_view ? "on: hand input to games suspended" : "off: release gestures to resume hand input");
                if (idle && room_view) {
                    // Stop using the last hand packet even when a camera mode change temporarily stops all frames.
                    int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
                    auto release = make_packet({}, {}, seq++, now);
                    release.flags = wire::kRoomView | (streaming_seen ? uint32_t(wire::kPcStreaming) : 0u);
                    for (int k = 0; k < 2; ++k) {
                        if (held_seen & (1 << k)) release.hands[k].flags |= wire::kControllerHeld;
                        if (pc_ctl_seen & (1 << k)) release.hands[k].flags |= wire::kPcHasController;
                    }
                    game_input.filter(release);
                    wire::UpsamplerPacket release_upsampler{};
                    out.send(release, release_upsampler);
                }
            }
        };
        const bool pause_held = cfg.get_bool("pause_when_controllers_active", true);
        VelocityOneEuroVec3 aim_positions[2]{VelocityOneEuroVec3(kPointerPosition), VelocityOneEuroVec3(kPointerPosition)};
        VelocityOneEuroQuat aim_rotations[2]{VelocityOneEuroQuat(kPointerRotation), VelocityOneEuroQuat(kPointerRotation)};
        std::vector<ImagePtr> set;
        std::vector<std::string> set_roles;
        std::vector<std::pair<int, int>> set_dimensions;
        Pose set_camera_pose{};
        bool set_camera_pose_valid = false;
        Clock::time_point frames_at = Clock::now();
        bool frames_stopped = false;
        while (!g_stop) {
            if (proc_cfg_changed.exchange(false)) {
                std::lock_guard<std::mutex> l(proc_cfg_m);
                proc[0].configure(proc_cfg);
                proc[1].configure(proc_cfg);
                passthrough.set_settings(TwoHandPinchSettings::from(proc_cfg));
                int64_t ho = static_cast<int64_t>(proc_cfg.get_double("head_time_offset_ms", 0) * 1e6);
                if (ho != head_off_ns) {
                    head_off_ns = ho;
                    log("head poses now matched %+.0f ms from the camera stamps (head_time_offset_ms)", ho * 1e-6);
                }
            }
            {
                std::unique_lock<std::mutex> lk(box.m);
                box.cv.wait_for(lk, std::chrono::milliseconds(suppress_in_room_view ? 50 : 200), [&] { return box.fresh || g_stop.load(); });
                if (!box.fresh) {
                    lk.unlock();
                    if (!g_stop) poll_room_view(true);
                    if (backend_ready && !frames_stopped && Clock::now() - frames_at > std::chrono::milliseconds(300)) {
                        frames_stopped = true;
                        backend->no_frames();
                    }
                    continue;
                }
                set.swap(box.set);
                set_camera_pose = box.camera_pose;
                set_camera_pose_valid = box.camera_pose_valid;
                if (!backend_ready) {
                    set_roles.swap(box.roles);
                    set_dimensions.swap(box.dimensions);
                }
                box.fresh = false;
                frames_at = Clock::now();
                frames_stopped = false;
            }
            if (!backend_ready) {
                CameraRig r;
                std::lock_guard<std::mutex> cl(calib_m);
                for (auto& name : set_roles) {
                    CameraCalibration c;
                    c.name = name;
                    if (const FrameCamera* fc = calib.find(name)) {
                        c.calibrated = true;
                        c.width = fc->width;
                        c.height = fc->height;
                        c.kb4 = fc->kb4;
                        c.head_from_camera = fc->head_from_camera;
                    }
                    r.cameras.push_back(c);
                }
                for (size_t i = 0; i < std::min(set_dimensions.size(), r.cameras.size()); ++i) {
                    auto [width, height] = set_dimensions[i];
                    if (!width || !height) continue;
                    auto& c = r.cameras[i];
                    if (c.calibrated && (c.width != width || c.height != height)) {
                        log("%s: calibration is for %dx%d but frames are %dx%d; not using it", c.name.c_str(),
                            c.width, c.height, width, height);
                        c.calibrated = false;
                    }
                    c.width = width;
                    c.height = height;
                }
                // Factory dimensions let calibrated cameras join later. Wait briefly only for unknown dimensions.
                bool unknown_size = false;
                for (const auto& c : r.cameras) unknown_size |= c.width <= 0 || c.height <= 0;
                if (unknown_size) {
                    if (first_partial == Clock::time_point{}) first_partial = Clock::now();
                    if (Clock::now() - first_partial < std::chrono::seconds(3)) continue;
                    log("not every camera has a known image size; starting with %zu sending frames", set.size());
                }
                std::string e;
                Config bcfg = cfg;
                if (psvr2 && !bcfg.has("mediapipe_search_cameras"))
                    bcfg.set("mediapipe_search_cameras", "psvr2_left,psvr2_right");
                const auto choice = backend_override.empty() ? cfg.get_string("backend", "auto") : backend_override;
                const bool meta = backend->name() == "umetrack" && select_tracking_model(choice, bcfg);
                bool started = backend->init(r, bcfg, e);
                cfg.note_requested(bcfg);
                if (!started && meta) {
                    log("Quest models failed (%s), trying public UmeTrack", e.c_str());
                    backend = make_tracker();
                    bcfg = cfg;
                    bcfg.set("umetrack_model", "int8");
                    select_tracking_model("umetrack", bcfg);
                    e.clear();
                    started = backend->init(r, bcfg, e);
                    cfg.note_requested(bcfg);
                }
                if (!started) {
                    log("backend %s failed to start: %s", backend->name().c_str(), e.c_str());
                    g_stop = true;
                    break;
                }
                std::string names;
                for (auto& c : r.cameras)
                    names += " " + c.name + "(" + std::to_string(c.width) + "x" + std::to_string(c.height) +
                             (c.calibrated ? "" : ", uncalibrated") + ")";
                log("backend %s started with cameras:%s", backend->name().c_str(), names.c_str());
                {  // for the settings page's "Active model" (Meta's models run in the umetrack backend)
                    std::string bn = backend->name(), m = bcfg.get_string("umetrack_model", "");
                    write_active_model(bn == "umetrack" && m.rfind("meta", 0) == 0 ? "meta" : bn);
                }
                backend_ready = true;
                rig_used = r;
                std::string rm;
                if (det_rec.start(cfg.get_string("record_det_dir", ""), cfg.get_int("record_det_sets", 300),
                                  cfg.get_int("record_det_every", 3), rm) || !rm.empty())
                    log("%s", rm.c_str());
            }
            BackendInput in;
            if (processed % 30 == 0) {
                std::string lv;
                for (auto& img : set) {
                    uint64_t sum = 0, n = 0;
                    for (size_t i = 0; i < img->pixels.size(); i += 61) { sum += img->pixels[i]; ++n; }
                    char b[64];
                    std::snprintf(b, sizeof(b), " %s=%.0f",
                                  img->camera < static_cast<int>(set_roles.size()) ? set_roles[img->camera].c_str() : "?",
                                  n ? double(sum) / n : 0.0);
                    lv += b;
                }
                std::lock_guard<std::mutex> lk(box.m);
                box.last_levels = lv;
            }
            in.frames.reserve(set.size());
            for (auto& img : set) {
                if (img->camera >= static_cast<int>(rig_used.cameras.size())) continue;
                const auto& c = rig_used.cameras[img->camera];
                if (c.calibrated && (img->width != c.width || img->height != c.height)) {
                    if (mismatched_cameras.insert(img->camera).second)
                        log("%s: ignoring %dx%d frames because calibration is for %dx%d", c.name.c_str(),
                            img->width, img->height, c.width, c.height);
                    continue;
                }
                CameraFrame f;
                f.camera_index = img->camera;
                f.timestamp_ns = img->timestamp_ns;
                f.width = img->width;
                f.height = img->height;
                f.stride = img->width;
                f.data = img->pixels.data();
                f.storage = std::move(img);  // keep the pooled buffer alive for asynchronous detector jobs
                in.frames.push_back(std::move(f));
            }
            if (in.frames.empty()) { set.clear(); continue; }
            // Experimental controller-held finger emulation: held controllers with a valid OpenVR pose seed the hand
            // model instead of pausing that side.
            uint8_t emu_sides = 0;
            Pose emu_ctl_raw[2]{};
            if (finger_emu) {
                uint8_t hb = static_cast<uint8_t>(head_feed.controller_held() & 3);
                for (int k = 0; k < 2; ++k)
                    if ((hb & (1u << k)) && body3pt_runner.controller_raw(k, emu_ctl_raw[k]))
                        emu_sides |= static_cast<uint8_t>(1u << k);
            }
            // A hand holding a controller isn't tracked or searched for (pause_when_controllers_active): saves the
            // tracking runs, and no half-tracked hand shows up around the controller.
            {
                uint8_t h = head_feed.controller_held();  // held, minus the hands to look for (controller resting)
                in.paused = pause_held ? static_cast<uint8_t>((h & 3 & ~(h >> wire::kHeldLookShift)) & ~emu_sides) : 0;
                in.held = pause_held ? static_cast<uint8_t>(h & 3) : 0;
            }
            in.controller_valid = 0;
            for (int k = 0; k < 2; ++k)
                if ((in.paused & (1 << k)) && head_feed.controller_pos(k, in.controller[k]))
                    in.controller_valid |= static_cast<uint8_t>(1 << k);
            if (!in.frames.empty()) {
                in.head_valid = head_feed.at(in.frames[0].timestamp_ns + head_off_ns, in.head);
                if (!in.head_valid && psvr2 && set_camera_pose_valid) {
                    // No head poses from a SteamVR driver: the PSVR2 camera 0 pose is in tracking space too, so the
                    // head pose is the camera pose pulled back through the camera's pose on the head.
                    std::lock_guard<std::mutex> cl(calib_m);
                    if (psvr2_have_H) {
                        in.head = set_camera_pose * inverse(psvr2_H);
                        in.head_valid = true;
                        ++head_from_camera;
                    }
                }
                in.motion_valid = in.head_valid;
                ++(in.head_valid ? head_hits : head_misses);
                // A missed head pose now and then (a late pose, a timing hiccup) keeps the last one for up to 300 ms
                // instead of switching to head-relative tracking, which drops and re-finds both hands.
                auto hnow = Clock::now();
                if (in.head_valid) {
                    last_head = in.head;
                    last_head_at = hnow;
                } else if (last_head_at != Clock::time_point{} && hnow - last_head_at < std::chrono::milliseconds(300)) {
                    in.head = last_head;
                    in.head_valid = true;
                    ++head_held;
                }
            }
            if (emu_sides) {
                uint8_t ok = 0;
                Pose hraw;
                bool have_hraw = body3pt_runner.hmd_raw(hraw);
                for (int k = 0; k < 2; ++k) {
                    if (!(emu_sides & (1u << k))) continue;
                    Pose ctl = emu_ctl_raw[k];
                    if (!in.head_valid) {
                        if (!have_hraw) continue;
                        ctl = inverse(hraw) * ctl;
                    }
                    in.controller_pose_valid |= static_cast<uint8_t>(1u << k);
                    in.controller[k] = ctl.position;
                    in.controller_rot[k] = ctl.orientation;
                    ok |= static_cast<uint8_t>(1u << k);
                }
                in.finger_emulation = ok != 0;
                emu_sides = ok;
            }
            auto t0 = Clock::now();
            if (!in.frames.empty()) {  // camera exposure -> this set reached the tracker (both CLOCK_MONOTONIC)
                int64_t a = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count() - in.frames[0].timestamp_ns / 1000;
                if (a > 0 && a < 2'000'000) arrive_us_total += a;
            }
            if (std::string cl = clip_rec.add(rig_used, in); !cl.empty()) log("%s", cl.c_str());
            cpu_watch.start();
            BackendOutput o = backend->process(in);
            for (int k = 0; k < 2; ++k)
                if (in.paused & (1 << k)) o.hands[k].tracked = false;  // every backend, even ones that ignore it
            // Hand device pose in raw world for 3pt controller-down wrist fallback.
            for (int k = 0; k < 2; ++k) {
                bool valid = o.hands[k].tracked && !(emu_sides & (1u << k)) && in.head_valid;
                Pose raw{};
                if (valid) {
                    DevicePose dp = index_device_pose(o.hands[k], default_skeleton_fix(k ? Side::Right : Side::Left));
                    raw = in.head * dp.composed();
                }
                std::lock_guard<std::mutex> l(hand_snap.m);
                hand_snap.valid[k] = valid;
                if (valid) {
                    hand_snap.device_raw[k] = raw;
                    hand_snap.at[k] = Clock::now();
                }
            }
            uint8_t emu_send = 0;
            if (emu_sides) {
                const int64_t fts = in.frames.empty() ? 0 : in.frames[0].timestamp_ns;
                for (int k = 0; k < 2; ++k) {
                    if (!(emu_sides & (1u << k))) continue;
                    const Side side = k ? Side::Right : Side::Left;
                    Pose ctl_head = in.head_valid ? inverse(in.head) * emu_ctl_raw[k]
                                                  : Pose{in.controller[k], in.controller_rot[k]};
                    bool in_fov = !emu_require_fov || controller_in_camera_fov(ctl_head, rig_used, 0.10f);
                    const char* why = nullptr;
                    bool near = false;
                    if (o.hands[k].tracked && !o.hands[k].pose_only) {
                        DevicePose dp = index_device_pose(o.hands[k], default_skeleton_fix(side));
                        near = controller_pose_gate(ctl_head, dp.composed(), emu_max_offset, emu_max_angle, &why);
                    } else {
                        why = "hand model not tracking";
                    }
                    int state = 0;
                    const char* reason = nullptr;
                    if (!in_fov) {
                        state = 2;
                        reason = "controller outside camera FOV";
                    } else if (o.hands[k].tracked && !o.hands[k].pose_only && near) {
                        state = 1;
                    } else {
                        reason = why ? why : "hand model not tracking";
                        state = emu_fallback == "off" ? 3 : 2;
                    }
                    if (state == 1) {
                        emu_send |= static_cast<uint8_t>(1u << k);
                    } else if (state == 3) {
                        o.hands[k].tracked = false;
                    } else {
                        o.hands[k] = neutral_hand_at_controller(side, ctl_head, fts);
                        emu_send |= static_cast<uint8_t>(1u << k);
                    }
                    if (state != emu_logged[k]) {
                        emu_logged[k] = state;
                        std::string r = reason ? std::string(" (") + reason + ")" : "";
                        log("finger emulation %s: %s%s", k ? "right" : "left",
                            state == 1 ? "tracking" : state == 3 ? "no skeletal data (fallback off)" : "neutral fallback",
                            r.c_str());
                    }
                }
            }
            {  // hand_model = passthrough: fht_handview draws your hands from these very pictures
                const bool wanted = photos.write(rig_used, in, o, std::chrono::steady_clock::now().time_since_epoch().count());
                if (wanted != photos_wanted) log(wanted ? "passthrough hands: giving the hand view pictures of your hands"
                                                        : "passthrough hands: off, pictures wiped");
                photos_wanted = wanted;
            }
            const auto measured_at = t0.time_since_epoch().count();
            for (int k = 0; k < 2; ++k) {
                const auto& hand = o.hands[k];
                if (!hand.tracked || !hand.predicted)
                    last_hand_measurement[k].store(hand.tracked ? measured_at : 0, std::memory_order_relaxed);
            }
            {
                std::lock_guard<std::mutex> pl(pace_m);
                cpu_watch.end();
            }
            if (det_rec.active() && det_rec.add(rig_used, in, o))
                log("hand detector check: recorded %d frame sets; copy the folder to the PC", det_rec.sets_written());
            int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count();
            backend_us_total += us;
            if (us > backend_us_max) backend_us_max = us;
            const Pose head{};  // joints are head-relative
            int64_t ts = in.frames.empty() ? 0 : in.frames[0].timestamp_ns;
            // Place the hands in the room here, with the head pose at the moment of capture, so no driver has to match
            // a head pose to the hand data later (over Steam Link that matching wobbles on head turns).
            auto to_room = [&](wire::Packet& pk) {
                if (!in.head_valid) return;
                auto place = [&](wire::Pose& w) {
                    Pose q{{w.px, w.py, w.pz}, {w.qw, w.qx, w.qy, w.qz}};
                    q = in.head * q;
                    w = {q.position.x, q.position.y, q.position.z, q.orientation.w, q.orientation.x, q.orientation.y,
                         q.orientation.z};
                };
                for (auto& h : pk.hands) {
                    if (!h.tracked) continue;
                    place(h.aim);
                    for (auto& j : h.joints) place(j.pose);
                }
                pk.flags |= wire::kRoomSpace;
            };
            for (auto& pr : proc) pr.set_room_head(in.head_valid, in.head);
            if (in.head_valid && ts) {
                bool turning = false;
                if (timing_prev_ts && ts > timing_prev_ts && ts - timing_prev_ts < 100'000'000) {
                    Quat a = in.head.orientation, b = timing_prev_head.orientation;
                    float d = std::fabs(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z);
                    float deg = 2.0f * std::acos(std::min(1.0f, d)) * 57.2958f;
                    turning = deg / ((ts - timing_prev_ts) * 1e-9) > 40.0f;  // turning faster than 40 deg/s
                }
                Pose hd[kTimingN];
                bool all = true;
                for (int i = 0; i < kTimingN && all; ++i)
                    all = head_feed.at(ts + head_off_ns + (i - kTimingN / 2) * kTimingStep, hd[i]);
                bool counted = false;
                for (int k = 0; k < 2; ++k) {
                    bool ok = all && o.hands[k].tracked;
                    for (int i = 0; ok && i < kTimingN; ++i) {
                        Vec3 w = transform(hd[i], o.hands[k].pos(Joint::Wrist));
                        if (turning && timing_prev_ok[k]) {
                            Vec3 dv = w - timing_prev[k][i];
                            timing_sum[i] += dot(dv, dv);
                            counted = true;
                        }
                        timing_prev[k][i] = w;
                    }
                    timing_prev_ok[k] = ok;
                }
                if (counted) ++timing_frames;
                timing_prev_head = in.head;
                timing_prev_ts = ts;
            }
            if (Clock::now() - last_timing_log > std::chrono::seconds(10)) {
                last_timing_log = Clock::now();
                if (timing_frames >= 30) {
                    int best = 0;
                    for (int i = 1; i < kTimingN; ++i)
                        if (timing_sum[i] < timing_sum[best]) best = i;
                    auto mm = [&](int i) { return std::sqrt(timing_sum[i] / timing_frames) * 1000.0; };
                    // Under 10% stiller is the hand's own movement, not timing: then the offset in use is right.
                    if (mm(best) < 0.9 * mm(kTimingN / 2))
                        log("head timing: during head turns (%d frames) the hands stayed stillest with head poses %+.0f "
                            "ms from the camera stamps (in use: %+.0f ms; wrist moved %.1f mm/frame there vs %.1f in use)",
                            timing_frames, (head_off_ns + (best - kTimingN / 2) * kTimingStep) * 1e-6,
                            head_off_ns * 1e-6, mm(best), mm(kTimingN / 2));
                    else
                        log("head timing: OK during head turns (%d frames): the offset in use (%+.0f ms) is right",
                            timing_frames, head_off_ns * 1e-6);
                }
                timing_frames = 0;
                for (double& v : timing_sum) v = 0;
            }
            proc[0].block_dashboard(passthrough.engaged());  // decided on the last frame: within the 150 ms window,
            proc[1].block_dashboard(passthrough.engaged());  // before a held dashboard pinch is let go (palm_pinch_recenter)
            const HandFrame measured[2] = {proc[0].process(o.hands[0], head), proc[1].process(o.hands[1], head)};
            wire::Packet p = make_packet(measured[0], measured[1], seq++, ts);
            for (int k = 0; k < 2; ++k) {
                if (!(emu_sides & (1u << k))) continue;
                if (emu_send & (1u << k)) {
                    p.hands[k].tracked = 1;
                    p.hands[k].flags |= wire::kFingerEmulation;
                }
                p.hands[k].buttons = 0;
                p.hands[k].gestures = 0;
                std::memset(p.hands[k].pinch, 0, sizeof(p.hands[k].pinch));
                p.hands[k].grip = 0;
            }
            {
                auto pinching = [&](int k) { return !(in.controller_pose_valid & (1u << k)) && p.hands[k].tracked && !o.hands[k].pose_only && !o.hands[k].predicted && proc[k].palm_pinch(); };
                auto wrist = [&](int k) {
                    const wire::Pose& w = p.hands[k].joints[1].pose;  // head space here (before to_room)
                    return Vec3{w.px, w.py, w.pz};
                };
                if (passthrough.update(ts, pinching(0), wrist(0), pinching(1), wrist(1))) {
                    passthrough_until = ts + 200'000'000;
                    log("passthrough gesture (both hands' open-palm pinches together)");
                }
                // A zero-delay dashboard pinch can fire on the same sample as the two-hand chord.
                // Keep the remaining pinch reserved through a staggered release.
                if (passthrough.blocks_dashboard() || ts < passthrough_until) {
                    for (auto& hand : p.hands) {
                        hand.buttons &= ~wire::kSystem;
                        hand.gestures &= ~wire::kRecenterHeld;
                    }
                }
                if (ts < passthrough_until) p.hands[1].buttons |= wire::kPassthrough;
            }
            for (int k = 0; k < 2; ++k) {
                if (emu_sides & (1u << k)) continue;  // controller inputs, not the emulated hand model
                for (const char* n : proc[k].notes)
                    std::fprintf(stderr, "fht-trackerd: input: %s hand, %s\n", k ? "right" : "left", n);
            }
            wire::UpsamplerPacket upsampler{};
            auto to_wire = [](const Pose& q) -> wire::Pose {
                return {q.position.x, q.position.y, q.position.z, q.orientation.w,
                        q.orientation.x, q.orientation.y, q.orientation.z};
            };
            auto vector = [](Vec3 v) -> std::array<float, 3> { return {v.x, v.y, v.z}; };
            for (int k = 0; k < 2; ++k) {
                const auto& sample = o.motion[k];
                auto& hand = p.hands[k];
                if (hand.tracked && o.held_sample[k]) hand.flags |= wire::kHeldSample;
                if (!sample || !hand.tracked) continue;
                auto& data = upsampler.hands[k];
                data.root = to_wire(sample->root_room);
                data.velocity = vector(sample->v_room);
                data.angular_velocity = vector(sample->w_room);
                data.time_to_limit_ms = sample->tau_ms;
                for (int joint = 0; joint < kJointCount; ++joint) {
                    hand.joints[joint].pose = to_wire(sample->joints_head[joint].pose);
                    data.joint_rates[joint] = vector(sample->joint_rates_local[joint]);
                }
                hand.flags |= wire::kUpsampled | (sample->preset << wire::kUpsamplerPresetShift);
                if (sample->restart) hand.flags |= wire::kUpsamplerRestart;
            }
            to_room(p);
            for (int k = 0; k < 2; ++k) {
                auto& hand = p.hands[k];
                if (hand.flags & wire::kHeldSample) continue;
                const bool marked = (hand.flags & wire::kUpsampled) != 0;
                if (!marked || (hand.flags & wire::kUpsamplerRestart)) {
                    aim_positions[k].reset();
                    aim_rotations[k].reset();
                }
                if (marked) {
                    const auto aim = hand.aim;
                    hand.aim = to_wire({aim_positions[k].filter({aim.px, aim.py, aim.pz}, ts),
                                        aim_rotations[k].filter({aim.qw, aim.qx, aim.qy, aim.qz}, ts)});
                }
            }
            {  // pass on which hands hold a controller (the Frame's driver sees the controllers; the PC can't)
                uint8_t held = head_feed.controller_held() & 3;
                if (held != held_seen) {
                    log("Frame driver: controller in hand: left %s, right %s (passed on to the PC)", held & 1 ? "yes" : "no",
                        held & 2 ? "yes" : "no");
                    held_seen = held;
                }
                for (int k = 0; k < 2; ++k)
                    if (held & (1 << k)) p.hands[k].flags |= wire::kControllerHeld;
                // And the other way: streaming to a PC, and which controllers it has (for the Frame's driver).
                bool streaming = head_feed.pc_streaming();
                uint8_t pc_ctl = head_feed.pc_controllers();
                if (streaming != streaming_seen || pc_ctl != pc_ctl_seen) {
                    log(streaming ? "streaming to the PC; it has the left controller: %s, the right: %s"
                                  : "not streaming to a PC%s%s",
                        streaming ? (pc_ctl & 1 ? "yes" : "no") : "", streaming ? (pc_ctl & 2 ? "yes" : "no") : "");
                    streaming_seen = streaming;
                    pc_ctl_seen = pc_ctl;
                }
                if (streaming) p.flags |= wire::kPcStreaming;
                for (int k = 0; k < 2; ++k)
                    if (pc_ctl & (1 << k)) p.hands[k].flags |= wire::kPcHasController;
            }
            poll_room_view(false);
            if (room_view) p.flags |= wire::kRoomView;
            const uint8_t measured_sides = (o.hands[0].predicted ? 0 : 1) | (o.hands[1].predicted ? 0 : 2);
            game_input.filter(p, measured_sides);
            for (int k = 0; k < 2; ++k) {
                if (o.at_surface[k] != at_surface[k]) {
                    at_surface[k] = o.at_surface[k];
                    log("%s hand %s", k ? "right" : "left",
                        at_surface[k] ? "at the surface keyboard: its laser and pinches are off" : "off the surface keyboard");
                }
                if (at_surface[k] && in.head_valid && p.hands[k].tracked) quiet_hand(p.hands[k]);
            }
            out.send(p, upsampler);
            ++processed;
            {
                auto sent = Clock::now();
                if (last_send != Clock::time_point{}) {
                    double gap = std::chrono::duration<double, std::milli>(sent - last_send).count();
                    {
                        std::lock_guard<std::mutex> pl(pace_m);
                        pace_send.add(gap);
                        if (last_capture_ns) pace_capture.add((ts - last_capture_ns) * 1e-6);
                    }
                    if (gap > 200) log("dropout watch: no hand packets sent for %.0f ms (tracker busy or no camera sets)", gap);
                }
                last_capture_ns = ts;
                last_send = sent;
                for (int k = 0; k < 2; ++k) {
                    bool on = p.hands[k].tracked != 0;
                    if (on && !hand_was[k] && hand_lost[k] != Clock::time_point{} && hand_seen[k] != Clock::time_point{}) {
                        double gap = std::chrono::duration<double, std::milli>(sent - hand_lost[k]).count();
                        if (gap > 200 && gap < 30000)
                            log("dropout watch: %s hand was missing from the packets for %.0f ms", k ? "right" : "left", gap);
                    }
                    if (!on && hand_was[k]) hand_lost[k] = sent;
                    if (on) hand_seen[k] = sent;
                    hand_was[k] = on;
                }
            }
            if (Clock::now() - last_gesture_log > std::chrono::seconds(10)) {
                last_gesture_log = Clock::now();
                std::string g;
                for (int k = 0; k < 2; ++k) {
                    auto& st = proc[k].stats;
                    char b[160];
                    std::snprintf(b, sizeof(b), "%s%s %d pinch clicks, dashboard pose %d%% of the time", k ? " | " : "",
                                  k ? "right" : "left", st.clicks, st.frames ? st.armed_frames * 100 / st.frames : 0);
                    g += b;
                    st = {};
                }
                log("gestures: %s", g.c_str());
            }
            if (ts > 0) {  // camera exposure -> packet sent (both CLOCK_MONOTONIC)
                int64_t lat = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch()).count() - ts / 1000;
                if (lat > 0 && lat < 2'000'000) {
                    latency_us_total += lat;
                    if (lat > latency_us_max) latency_us_max = lat;
                }
            }
            set.clear();  // release the images back to the pool
        }
    });

    // ---- Camera thread (this one).
    ImagePool pool;
    ExposureClassifier classifier;
    FrameSetBuilder builder(1);
    std::map<uint64_t, ImagePtr> pending;   // builder token -> image
    std::map<int, Clock::time_point> last_seen;
    struct CamCount { int n[3] = {0, 0, 0}; double bright[3] = {0, 0, 0}; int seq_gaps = 0, seq_odd = 0; };
    // Swap diagnostics (2026-11-30: a tester's headset swapped its normal and dark frames every 20-40 s; is it a
    // skipped frame, the IR light switching, or something else?). Each camera's last frames, printed when it swaps.
    struct RecentFrame { uint32_t seq; int64_t ts; float mean; char kind; };
    struct CamRecent {
        RecentFrame f[12]{};
        int n = 0;
        bool have_seq = false;
        uint32_t last_seq = 0;
        int frames_since_gap = -1;  // -1: no gap seen yet
        int last_gap = 0;
        Clock::time_point last_report{};
        int unreported = 0;  // swaps since the last report (at most one report per camera every 5 s)
        bool steady = false;  // fast camera mode, as last logged
    };
    std::map<int, CamRecent> cam_recent;
    // The IR illuminator (XRService turns it on in the dark; we only read it). -1: can't read.
    auto read_ir = [] {
        FILE* f = std::fopen("/sys/class/leds/mp3317-scene-illum-ir/brightness", "r");
        if (!f) return -1;
        int v = -1;
        if (std::fscanf(f, "%d", &v) != 1) v = -1;
        std::fclose(f);
        return v;
    };
    int ir_level = read_ir();
    auto last_ir_check = Clock::now();
    auto swap_report = [&](int cam, const char* what) {
        auto& r = cam_recent[cam];
        std::string seq;
        char b[96];
        int count = std::min(r.n, 12);
        for (int i = count; i >= 1; --i) {
            const RecentFrame& x = r.f[(r.n - i) % 12];
            const RecentFrame* prev = i < count ? &r.f[(r.n - i - 1) % 12] : nullptr;
            std::snprintf(b, sizeof(b), "%s#%u%s %c%.0f", seq.empty() ? "" : " ", x.seq,
                          prev ? ("+" + std::to_string((x.ts - prev->ts + 500'000) / 1'000'000) + "ms").c_str() : "",
                          x.kind, x.mean);
            seq += b;
        }
        std::string gap = r.frames_since_gap < 0 ? "none seen"
                        : "jump of " + std::to_string(r.last_gap) + " " + std::to_string(r.frames_since_gap) +
                              " frames ago";
        log("camera %s: %s | IR light %s | last frame-number gap: %s | last frames (number, +time, S/D/? brightness): "
            "%s", roles[cam].c_str(), what, ir_level < 0 ? "unreadable" : ir_level ? ("on " + std::to_string(ir_level)).c_str() : "off",
            gap.c_str(), seq.c_str());
    };
    std::map<int, CamCount> cam_counts;
    float sum_last = 0;
    auto last_timing_check = Clock::now();
    uint64_t tc_full = 0, tc_expired = 0, camera_generation = 0;
    int timing_bad = 0, head_resumes_seen = 0;  // rig index -> last frame
    uint64_t token = 0, frames = 0, scene = 0, dark = 0;
    auto start = Clock::now(), last_stats = start, last_reload = start;
    std::string pc_note;  // the PC's UmeFrame doesn't match (fht-trackerd.pc, for the settings page)
    Clock::time_point ready_at{};  // when the backend started (the settings check waits for it to read its own)
    // Settings read only when the backend starts: changing them live does nothing until the tracker restarts.
    const char* restart_keys[] = {"backend", "umetrack_model", "umetrack_threads", "umetrack_hand_scale",
                                 "umetrack_thumb_scale", "tracker_cpus", "umetrack_backbone",
                                 "umetrack_backbone_check", "mediapipe_engine", "mediapipe_model",
                                 "ort_provider", "headset", "camera_source", "body3pt", "body3pt_model",
                                 "body3pt_skel", "body3pt_stride", "finger_emulation", "finger_emulation_fallback",
                                 "finger_emulation_max_offset_m", "finger_emulation_max_angle_deg",
                                 "finger_emulation_require_fov"};
    constexpr int kRestartKeys = sizeof(restart_keys) / sizeof(restart_keys[0]);
    std::string restart_vals[kRestartKeys];
    for (int i = 0; i < kRestartKeys; ++i) restart_vals[i] = cfg.get_string(restart_keys[i], "");
    bool was_connected = false;

    Clock::time_point first_frame{};
    // fast_hands_max_rate: in fast camera mode (no dark frames), track at most this many sets a second (0 = every
    // one). Saves battery when the cameras run faster than wanted. Read live.
    int fast_cap = cfg.get_int("fast_hands_max_rate", 0);
    const std::string fast_choice = (std::filesystem::path(config_path).parent_path() / "fast_hands").string();
    const std::string modeswitch = "/run/user/" + std::to_string(getuid()) + "/fht-camtap.ctl";
    const bool camera_rate_available = !test_source && !psvr2;
    AutoCameraRate auto_rate;
    PlaytimeProfile power_profile;
    bool playtime = false;
    Clock::time_point next_auto_poll{}, next_auto_command{};
    ino_t modeswitch_inode = 0;
    bool auto_rate_on = false, auto_rate_error = false;
    Clock::time_point next_choice_check{};
    int64_t last_emit_ts = 0;
    uint64_t capped = 0;
    std::vector<std::pair<int, int>> dimensions;
    auto reset_camera_timing = [&] {
        classifier.reset();
        builder.reset_pending();
        pending.clear();
        last_seen.clear();
        cam_recent.clear();
        last_emit_ts = 0;
        std::lock_guard<std::mutex> lk(box.m);
        box.set.clear();
        box.fresh = false;
    };
    std::vector<ImagePtr> imgs;
    const std::function<void(const FrameSet&)> emit = [&](const FrameSet& s) {
        // Let every camera show up before the first set, so the backend starts with the whole rig. Disarmed: drop it.
        bool drop = !armed || Clock::now() - first_frame < std::chrono::milliseconds(500);
        if (!drop && fast_cap > 0 && !s.members.empty() && classifier.steady(s.members.front().camera)) {
            // A set counts towards the rate by its time; 2 ms early is fine (camera timing wobbles).
            int64_t step = 1'000'000'000LL / fast_cap;
            if (last_emit_ts && s.timestamp_ns > last_emit_ts && s.timestamp_ns - last_emit_ts < step - 2'000'000) {
                drop = true;
                ++capped;
            }
        }
        if (drop) {
            for (auto& m : s.members) pending.erase(m.token);
            return;
        }
        last_emit_ts = s.timestamp_ns;
        imgs.reserve(s.members.size());
        for (auto& m : s.members) {
            auto it = pending.find(m.token);
            if (it != pending.end()) {
                imgs.push_back(std::move(it->second));
                pending.erase(it);
            }
        }
        if (imgs.empty()) return;
        {
            std::lock_guard<std::mutex> lk(box.m);
            if (box.fresh) ++box.replaced;
            box.set.swap(imgs);
            box.camera_pose_valid = false;
            for (const auto& img : box.set)
                if (img->camera_pose_valid) {
                    box.camera_pose = img->camera_pose;
                    box.camera_pose_valid = true;
                    break;
                }
            if (!backend_ready) {
                box.roles = roles;
                box.dimensions = dimensions;
            }
            box.fresh = true;
        }
        box.cv.notify_one();
        imgs.clear();  // return any replaced set to the pool off the mailbox lock
    };

    if (generic) {
        auto start = Clock::now();
        auto last_reload = start;
        while (!g_stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            auto now = Clock::now();
            if (now - last_reload > std::chrono::seconds(1)) {
                last_reload = now;
                if (uint32_t pc = head_feed.pc_address(); pc && pc != out.last_found) out.configure(cfg, pc);
                if (cfg.reload_if_changed()) {
                    log("config reloaded");
                    out.configure(cfg, head_feed.pc_address());
                }
            }
            if (run_seconds > 0 && std::chrono::duration<double>(now - start).count() > run_seconds) g_stop = true;
        }
    } else {
    while (!g_stop) {
        if (!clock_logged && !source->camera_clock().empty()) {
            clock_logged = true;
            log("camera timestamps: %s", source->camera_clock().c_str());
        }
        source->poll(100, [&](const TapFrame& t) {
            // Start of the camera stream (startup or reconnect). Not tied to the 10-s stats counters, which reset.
            if (first_frame == Clock::time_point{}) first_frame = Clock::now();
            ++frames;
            if (psvr2 && t.pose_valid && (!psvr2_have_H || psvr2_H_fallback)) {
                const int64_t off = static_cast<int64_t>(cfg.get_double("head_time_offset_ms", 0) * 1e6);
                Pose hp;
                bool have_hp = head_feed.at(t.timestamp_ns + off, hp);
                bool good = false;
                Pose H{};
                if (have_hp) {
                    // The tracking pose moves rigidly with the head (same tracking space as SteamVR's raw head pose):
                    // its pose relative to the head is the head's placement over it, measured over a few frames.
                    H = inverse(hp) * t.pose;
                    Quat live_rot = H.orientation * psvr2_td_fix.orientation;
                    float ln = std::sqrt(live_rot.w * live_rot.w + live_rot.x * live_rot.x + live_rot.y * live_rot.y +
                                         live_rot.z * live_rot.z);
                    live_rot = {live_rot.w / ln, live_rot.x / ln, live_rot.y / ln, live_rot.z / ln};
                    float diff = 2.0f *
                                 std::acos(std::min(1.0f, std::fabs(psvr2_F0_cam0.orientation.w * live_rot.w +
                                                                    psvr2_F0_cam0.orientation.x * live_rot.x +
                                                                    psvr2_F0_cam0.orientation.y * live_rot.y +
                                                                    psvr2_F0_cam0.orientation.z * live_rot.z))) *
                                 57.2958f;
                    bool plausible = H.position.z < 0.0f && H.position.z > -0.25f && std::fabs(H.position.x) < 0.2f &&
                                     std::fabs(H.position.y) < 0.2f;
                    // When the headset drops to 3DoF or its tracking map jumps, the SteamVR head pose and the camera
                    // tracking pose don't agree: skip those samples until they do.
                    good = plausible && (!psvr2_rot_from_calib || diff < 8.0f);
                }
                if (good) {
                    const auto now = Clock::now();
                    if (psvr2_H_samples > 0 && now - psvr2_H_last > std::chrono::seconds(1)) psvr2_H_samples = 0;
                    psvr2_H_last = now;
                    if (psvr2_H_samples == 0) {
                        psvr2_H_pos_sum = H.position;
                        psvr2_H_q0 = H.orientation;
                        psvr2_H_q_sum = H.orientation;
                    } else {
                        psvr2_H_pos_sum = psvr2_H_pos_sum + H.position;
                        Quat q = H.orientation;
                        if (q.w * psvr2_H_q0.w + q.x * psvr2_H_q0.x + q.y * psvr2_H_q0.y + q.z * psvr2_H_q0.z < 0)
                            q = {-q.w, -q.x, -q.y, -q.z};
                        psvr2_H_q_sum = {psvr2_H_q_sum.w + q.w, psvr2_H_q_sum.x + q.x, psvr2_H_q_sum.y + q.y,
                                         psvr2_H_q_sum.z + q.z};
                    }
                    if (++psvr2_H_samples >= 12) {
                        const float inv = 1.0f / psvr2_H_samples;
                        Pose H_avg;
                        H_avg.position = psvr2_H_pos_sum * inv;
                        Quat q = psvr2_H_q_sum;
                        float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
                        H_avg.orientation = {q.w / n, q.x / n, q.y / n, q.z / n};
                        // The tracking pose is a camera frame rotated from the physical camera by psvr2_td_fix; the
                        // camera's rotation on the head is the calibration's (or the corrected live one).
                        Quat live_rot = H_avg.orientation * psvr2_td_fix.orientation;
                        float ln = std::sqrt(live_rot.w * live_rot.w + live_rot.x * live_rot.x +
                                             live_rot.y * live_rot.y + live_rot.z * live_rot.z);
                        live_rot = {live_rot.w / ln, live_rot.x / ln, live_rot.y / ln, live_rot.z / ln};
                        Pose phys0 = H_avg;
                        phys0.orientation = psvr2_rot_from_calib ? psvr2_F0_cam0.orientation : live_rot;
                        float diff = 2.0f * std::acos(std::min(1.0f, std::fabs(psvr2_F0_cam0.orientation.w * live_rot.w +
                                                                                psvr2_F0_cam0.orientation.x * live_rot.x +
                                                                                psvr2_F0_cam0.orientation.y * live_rot.y +
                                                                                psvr2_F0_cam0.orientation.z * live_rot.z))) *
                                     57.2958f;
                        std::lock_guard<std::mutex> l(calib_m);
                        psvr2_H = H_avg;
                        psvr2_have_H = true;
                        psvr2_H_fallback = false;
                        for (size_t i = 0; i < calib.cameras.size() && i < psvr2_base_poses.size(); ++i)
                            calib.cameras[i].head_from_camera =
                                rig_fix * (phys0 * inverse(psvr2_F0_cam0)) * psvr2_base_poses[i];
                        log("PSVR2: camera 0 sits at (%+.1f %+.1f %+.1f) mm in the head frame; rotation from %s "
                            "(the live-corrected rotation differs by %.1f deg)", phys0.position.x * 1000,
                            phys0.position.y * 1000, phys0.position.z * 1000,
                            psvr2_rot_from_calib ? "the calibration" : "the live head pose", diff);
                        for (auto& c : calib.cameras) {
                            Vec3 p = c.head_from_camera.position;
                            Vec3 ax = rotate(c.head_from_camera.orientation, {0, 0, 1});
                            log("  %-11s at (%+.3f %+.3f %+.3f) m, optical axis (%+.2f %+.2f %+.2f)", c.name.c_str(),
                                p.x, p.y, p.z, ax.x, ax.y, ax.z);
                        }
                        psvr2_H_samples = 0;
                    }
                } else if (Clock::now() - first_frame > std::chrono::seconds(2) &&
                           (psvr2_H_samples == 0 || Clock::now() - psvr2_H_last > std::chrono::seconds(1))) {
                    // No usable head poses yet (no SteamVR driver, or the headset is in 3DoF / lost tracking): place
                    // camera 0 at the configured offset with the calibration's rotation. Good poses replace it later.
                    Pose phys0{{psvr2_default_pos[0], psvr2_default_pos[1], psvr2_default_pos[2]},
                               psvr2_F0_cam0.orientation};
                    bool first = !psvr2_have_H;
                    std::lock_guard<std::mutex> l(calib_m);
                    psvr2_H = phys0 * inverse(psvr2_td_fix);
                    psvr2_have_H = true;
                    psvr2_H_fallback = true;
                    for (size_t i = 0; i < calib.cameras.size() && i < psvr2_base_poses.size(); ++i)
                        calib.cameras[i].head_from_camera =
                            rig_fix * (phys0 * inverse(psvr2_F0_cam0)) * psvr2_base_poses[i];
                    if (first)
                        log("PSVR2: %s; placing camera 0 at (%+.1f %+.1f %+.1f) mm (psvr2_cam0_pos_mm) until good "
                            "head poses arrive", have_hp ? "head poses don't match the camera calibration"
                                                         : "no head poses from a SteamVR driver yet",
                            phys0.position.x * 1000, phys0.position.y * 1000, phys0.position.z * 1000);
                }
            }
            auto it = node_camera.find(t.node);
            if (it == node_camera.end()) {
                if (!psvr2) refresh_mapping();
                it = node_camera.find(t.node);
                if (it == node_camera.end()) {
                    int idx = -1;  // no sensor behind this node
                    if (!media_ok && !psvr2) {  // no media graph: every node is its own camera
                        idx = camera_index("video" + std::to_string(t.node));
                        log("camera %s", roles[idx].c_str());
                    }
                    it = node_camera.emplace(t.node, idx).first;
                }
            }
            int cam = it->second;
            if (cam < 0) return;
            // Learn sizes from every camera, even when scene frames arrive in different sets.
            if (!backend_ready) {
                if (dimensions.size() < roles.size()) dimensions.resize(roles.size());
                dimensions[cam] = {t.width, t.height};
            }
            FrameKind k = FrameKind::Scene;
            {  // brightness sample (16x16 grid): sorts the frame into scene / dark the moment it arrives
                uint32_t sum = 0;
                for (int gy = 0; gy < 16; ++gy)
                    for (int gx = 0; gx < 16; ++gx)
                        sum += t.luma[static_cast<size_t>((gy * 2 + 1) * t.height / 32) * t.stride + (gx * 2 + 1) * t.width / 32];
                sum_last = sum / 256.0f;
                if (t.always_scene) {
                    // No alternating dark frames (PSVR2): every frame is tracked.
                } else {
                int swaps_before = classifier.swaps();
                k = classifier.classify(cam, t.timestamp_ns, sum_last);
                {  // this frame into the camera's recent list; frame-number gaps (a skipped or inserted frame)
                    auto& r = cam_recent[cam];
                    if (r.have_seq) {
                        int jump = static_cast<int>(t.sequence - r.last_seq);
                        if (r.frames_since_gap >= 0) ++r.frames_since_gap;
                        if (jump != 1) {
                            r.last_gap = jump;
                            r.frames_since_gap = 0;
                            auto& cc = cam_counts[cam];
                            ++cc.seq_gaps;
                            if (jump % 2 != 0) ++cc.seq_odd;
                        }
                    }
                    r.have_seq = true;
                    r.last_seq = t.sequence;
                    r.f[r.n % 12] = {t.sequence, t.timestamp_ns, sum_last,
                                     k == FrameKind::Scene ? 'S' : k == FrameKind::Dark ? 'D' : '?'};
                    ++r.n;
                }
                {  // fast camera mode (no dark frames) starting or ending on this camera
                    auto& r = cam_recent[cam];
                    bool st = classifier.steady(cam);
                    if (st != r.steady) {
                        r.steady = st;
                        double ms = r.n >= 2 ? (r.f[(r.n - 1) % 12].ts - r.f[(r.n - 2) % 12].ts) / 1e6 : 0;
                        if (st)
                            log("camera %s: no dark frames, evenly every %.1f ms (%.0f a second): fast camera mode, "
                                "every frame is tracked", roles[cam].c_str(), ms, ms > 0 ? 1000 / ms : 0.0);
                        else
                            log("camera %s: dark frames are back (or the rhythm changed): sorting scene / dark frames "
                                "again", roles[cam].c_str());
                    }
                }
                if (classifier.swaps() != swaps_before) {
                    auto& r = cam_recent[cam];
                    ++r.unreported;
                    if (Clock::now() - r.last_report > std::chrono::seconds(5)) {
                        r.last_report = Clock::now();
                        std::string what = "the camera swapped its normal and dark frames (sorting followed at once)";
                        if (r.unreported > 1) what += "; " + std::to_string(r.unreported) + " swaps since the last report";
                        r.unreported = 0;
                        swap_report(cam, what.c_str());
                    }
                }
                }
            }
            {  // per-camera picture for the log: how frames got sorted, and how bright each kind was
                auto& cc = cam_counts[cam];
                int kind = k == FrameKind::Scene ? 0 : k == FrameKind::Dark ? 1 : 2;
                ++cc.n[kind];
                cc.bright[kind] += sum_last;
            }
            if (k == FrameKind::Dark) ++dark;
            if (k != FrameKind::Scene) {
                // Nothing from this camera at this moment: a set taken now needn't wait for it.
                builder.absent(cam, t.timestamp_ns, emit);
                return;
            }
            ++scene;
            const auto arrived = Clock::now();
            last_seen[cam] = arrived;
            // Copy now: XRService reuses the buffer as soon as it re-queues it.
            ImagePtr img = pool.take();
            img->camera = cam;
            img->timestamp_ns = t.timestamp_ns;
            img->width = t.width;
            img->height = t.height;
            img->camera_pose = t.pose;
            img->camera_pose_valid = t.pose_valid;
            img->pixels.resize(static_cast<size_t>(t.width) * t.height);
            if (t.stride == t.width) {
                std::memcpy(img->pixels.data(), t.luma, img->pixels.size());
            } else {
                for (int y = 0; y < t.height; ++y)
                    std::memcpy(img->pixels.data() + static_cast<size_t>(y) * t.width,
                                t.luma + static_cast<size_t>(y) * t.stride, t.width);
            }
            uint64_t tok = ++token;
            pending.emplace(tok, std::move(img));
            int active = 0;
            for (auto& [c, when] : last_seen) active += arrived - when < std::chrono::seconds(1);
            builder.set_expected(active > 0 ? active : 1);
            builder.add(SetMember{cam, t.timestamp_ns, tok}, emit);
            // Drop anything the builder will never emit (shouldn't happen; bounds memory if it does).
            while (pending.size() > 32) pending.erase(pending.begin());
        });
        if (auto generation = source->connection_generation(); generation != camera_generation) {
            camera_generation = generation;
            reset_camera_timing();
            node_camera.clear();  // routing may have changed, including when one live connection replaces another
            if (psvr2) {
                node_camera[0] = 0;
                node_camera[1] = 1;
            }
            dimensions.clear();
            first_frame = {};
        }

        if (source->connected() != was_connected) {
            was_connected = source->connected();
            log(psvr2 ? (was_connected ? "PSVR2 Toolkit shared memory attached" : "PSVR2 Toolkit shared memory gone; waiting")
                      : (was_connected ? "XRService connected" : "XRService disconnected; waiting"));
            clock_logged = false;
        }
        auto now = Clock::now();
        if (camera_rate_available && now >= next_auto_poll) {
            // Only sample the preference at the normal config cadence. A command rechecks it under lock.
            bool selected = auto_rate_on;
            if (now >= next_choice_check) {
                selected = auto_camera_rate_selected(fast_choice);
                next_choice_check = now + std::chrono::seconds(1);
            }
            next_auto_poll = selected ? now + std::chrono::milliseconds(50) : next_choice_check;
            if (auto_rate_on != selected) {
                auto_rate = {};
                auto_rate_on = selected;
                auto_rate_error = false;
                next_auto_command = {};
                log("Tracking frequency Auto %s", selected ? "enabled" : "disabled");
            }
            if (selected) {
                if (const bool current = power_profile.poll(now); current != playtime) {
                    playtime = current;
                    next_auto_command = {};
                    log("Tracking frequency Auto: %s", playtime ? "Playtime profile, keeping cameras at the normal rate"
                                                       : "left Playtime profile");
                }
                struct stat st {};
                const ino_t inode = lstat(modeswitch.c_str(), &st) == 0 && S_ISFIFO(st.st_mode) ? st.st_ino : 0;
                if (modeswitch_inode != inode) {
                    auto_rate = {};
                    modeswitch_inode = inode;
                    next_auto_command = {};
                }
                auto fresh = [&](int side) {
                    const auto stamp = last_hand_measurement[side].load(std::memory_order_relaxed);
                    return stamp && now - Clock::time_point(Clock::duration(stamp)) < std::chrono::milliseconds(150);
                };
                const bool running = armed && was_connected;
                const bool left = running && fresh(0);
                const bool right = running && fresh(1);
                const auto want = auto_rate.update(now, left && right, left || right, playtime);
                if (want != AutoCameraRate::Rate::Unknown && now >= next_auto_command) {
                    if (request_auto_camera_rate(fast_choice, modeswitch, want)) {
                        auto_rate.applied(now, want);
                        auto_rate_error = false;
                        log("Tracking frequency Auto requested %s", want == AutoCameraRate::Rate::Sixty ? "60 Hz" : "Off");
                    } else if (!auto_rate_error) {
                        auto_rate_error = true;
                        log("Tracking frequency Auto waiting for live camera switching");
                    }
                    next_auto_command = now + std::chrono::seconds(1);
                }
            }
        }
        if (now - last_reload > std::chrono::seconds(1)) {
            last_reload = now;
            if (uint32_t pc = head_feed.pc_address(); pc && pc != out.last_found) out.configure(cfg, pc);
            if (std::string n = pc_mismatch(head_feed.pc_version(), wire::kCompactVersion); n != pc_note) {
                pc_note = n;
                write_pc_mismatch(n);
                if (!n.empty())
                    log("the PC's UmeFrame driver reads version %u hand packets and this Frame sends %u: install the same "
                        "UmeFrame version on both (no hands over Steam Link until then)",
                        (unsigned)head_feed.pc_version(), (unsigned)wire::kCompactVersion);
            }
            if (cfg.reload_if_changed()) {
                log("config reloaded");
                for (int i = 0; i < kRestartKeys; ++i)
                    if (std::string v = cfg.get_string(restart_keys[i], ""); v != restart_vals[i]) {
                        restart_vals[i] = v;
                        log("%s changed: it takes effect when the tracker restarts (systemctl --user restart fht-trackerd)",
                            restart_keys[i]);
                    }
                if (int c = cfg.get_int("fast_hands_max_rate", 0); c != fast_cap) {
                    fast_cap = c;
                    if (c > 0) log("fast_hands_max_rate: in fast camera mode, at most %d sets a second are tracked", c);
                    else log("fast_hands_max_rate: off (every set is tracked in fast camera mode)");
                }
                bool a = cfg.get_bool("enabled", true);
                if (a != armed) log(a ? "armed (enabled = 1): tracking hands" : "disarmed (enabled = 0): no hands until enabled = 1");
                armed = a;
                out.configure(cfg, head_feed.pc_address());
                {
                    std::lock_guard<std::mutex> l(proc_cfg_m);
                    proc_cfg = cfg;
                }
                proc_cfg_changed = true;
            }
            // Settings nothing here reads: usually a typo, or a driver setting (driver.txt) put in this file.
            // Checked from 10 s after the backend starts (it can wait a while for XRService), once models and gestures
            // have read theirs; each problem is logged once.
            if (backend_ready && ready_at == Clock::time_point{}) ready_at = now;
            if (ready_at != Clock::time_point{} && now - ready_at > std::chrono::seconds(10)) {
                {
                    std::lock_guard<std::mutex> l(proc_cfg_m);
                    cfg.note_requested(proc_cfg);
                }
                for (const auto& k : cfg.unreported_unknown_keys())
                    log("settings: \"%s\" in %s isn't read by the tracker, so it does nothing (a typo, a "
                        "planned setting, or a SteamVR driver setting like stand_aside_when_streaming, which goes in "
                        "driver.txt)",
                        k.c_str(), config_path.c_str());
                for (const auto& w : cfg.unreported_warnings()) log("settings: %s: %s", config_path.c_str(), w.c_str());
            }
        }
        // Safety net: if most frames stop lining up into sets for 1 s (camera timing broken, e.g. after the headset
        // slept), start the timestamp alignment and the scene/dark sorting over.
        {
            // Head poses came back after a pause: the headset just woke up (or SteamVR restarted). Camera timing
            // usually breaks on wake, so start it over now instead of waiting for the safety net below.
            int r = head_feed.resumes();
            if (r != head_resumes_seen) {
                head_resumes_seen = r;
                reset_camera_timing();
                source->reset_alignment();
                timing_bad = 0;
                log("head poses are back after a pause (headset woke up?); resetting camera timing and scene/dark sorting");
            }
        }
        if (now - last_timing_check > std::chrono::milliseconds(500)) {
            uint64_t df = builder.full_sets() - tc_full, dp = builder.expired_sets() - tc_expired;
            tc_full = builder.full_sets();
            tc_expired = builder.expired_sets();
            last_timing_check = now;
            timing_bad = (dp > 3 && dp > df) ? timing_bad + 1 : 0;  // ~15 sets per 0.5 s when healthy
            if (timing_bad >= 2) {
                timing_bad = 0;
                reset_camera_timing();
                source->reset_alignment();
                log("camera frames have stopped lining up into sets; resetting camera timing and scene/dark sorting");
            }
        }
        battery.tick(std::chrono::steady_clock::now());
        if (now - last_ir_check > std::chrono::seconds(1)) {  // the IR light switching on or off
            last_ir_check = now;
            int v = read_ir();
            if ((v > 0) != (ir_level > 0) && v >= 0 && ir_level >= 0)
                log("IR light: %s (%d)", v > 0 ? "on" : "off", v);
            ir_level = v;
        }
        if (now - last_stats > std::chrono::seconds(10)) {
            {
                std::string line;
                char b[224];
                for (auto& [c, cc] : cam_counts) {
                    auto avg = [&counts = cc](int k) { return counts.n[k] ? counts.bright[k] / counts.n[k] : 0.0; };
                    std::snprintf(b, sizeof(b), "%s%s%s %d scene / %d dark / %d unsorted (brightness %.0f / %.0f)%s",
                                  line.empty() ? "" : " | ", c < static_cast<int>(roles.size()) ? roles[c].c_str() : "?",
                                  classifier.steady(c) ? " (fast mode)" : "", cc.n[0], cc.n[1], cc.n[2], avg(0), avg(1),
                                  cc.seq_gaps ? (", frame-number gaps " + std::to_string(cc.seq_gaps) + " (" +
                                                 std::to_string(cc.seq_odd) + " odd)").c_str() : "");
                    line += b;
                }
                if (!line.empty())
                    log("cameras (last 10 s): %s | IR light %s", line.c_str(),
                        ir_level < 0 ? "unreadable" : ir_level ? ("on " + std::to_string(ir_level)).c_str() : "off");
                cam_counts.clear();
            }
            double secs = std::chrono::duration<double>(now - last_stats).count();
            uint64_t n = processed.exchange(0);
            int64_t tot = backend_us_total.exchange(0), mx = backend_us_max.exchange(0);
            uint64_t replaced;
            std::string levels;
            {
                std::lock_guard<std::mutex> lk(box.m);
                replaced = box.replaced;
                box.replaced = 0;
                levels = box.last_levels;
            }
            log("%.0f frames/s in (%.0f scene, %.0f dark), %.1f sets/s tracked, backend %.1f ms avg / %.1f max, "
                "%llu sets skipped (busy)%s, sets full/partial %llu/%llu, %zu image buffers",
                frames / secs, scene / secs, dark / secs, n / secs, n ? tot / 1000.0 / n : 0.0, mx / 1000.0,
                static_cast<unsigned long long>(replaced),
                capped ? (", " + std::to_string(capped) + " left out (fast_hands_max_rate " + std::to_string(fast_cap) + ")").c_str() : "",
                static_cast<unsigned long long>(builder.full_sets()),
                static_cast<unsigned long long>(builder.partial_sets()), pool.size());
            capped = 0;
            {
                static uint64_t last_full = 0, last_partial = 0;
                uint64_t df = builder.full_sets() - last_full, dp = builder.partial_sets() - last_partial;
                last_full = builder.full_sets();
                last_partial = builder.partial_sets();
                if (dp > 20 && dp > df)
                    log("warning: most camera frames aren't lining up into sets (%llu partial vs %llu full); tracking "
                        "is running on fewer cameras than it should", static_cast<unsigned long long>(dp),
                        static_cast<unsigned long long>(df));
            }
            if (!levels.empty()) log("brightness:%s", levels.c_str());
            int64_t lt = latency_us_total.exchange(0), lm = latency_us_max.exchange(0), la = arrive_us_total.exchange(0);
            if (n)
                log("latency: camera exposure -> hand packet sent %.0f ms avg / %.0f ms max (frames reach the tracker "
                    "%.0f ms after exposure; the rest is tracking)",
                    lt / 1000.0 / n, lm / 1000.0, la / 1000.0 / n);
            {
                static int realigns_seen = 0;
                std::string ck = source->clock_report();
                if (!ck.empty()) log("camera stamps: %s", ck.c_str());
                int r = source->clock_realigns();
                if (r != realigns_seen) log("camera timestamps jumped %d time(s) (headset slept?); re-aligned", r - realigns_seen);
                realigns_seen = r;
            }
            {
                std::lock_guard<std::mutex> pl(pace_m);
                std::string se = pace_send.take(), ca = pace_capture.take();
                if (!se.empty())
                    log("pacing: packets sent every %s; camera captures behind them every %s", se.c_str(), ca.c_str());
                // Clock at each tracking frame's start -> end, per core: a low start = the clock dozed between frames.
                std::string cl = cpu_watch.take();
                if (!cl.empty()) log("cpu: tracking frames ran on %s", cl.c_str());
            }
            {
                uint64_t hits = head_hits.exchange(0), misses = head_misses.exchange(0), got = head_feed.take_count(),
                         held = head_held.exchange(0), from_cam = head_from_camera.exchange(0);
                std::string clk = got ? " (" + head_feed.clock_note() + ")" : "";
                if (held) clk += "; " + std::to_string(held) + " frames used the last pose";
                if (from_cam) clk += "; " + std::to_string(from_cam) + " frames used the PSVR2 camera pose as the head";
                log("head poses from SteamVR: %.0f/s%s; %s", got / secs, clk.c_str(),
                    got == 0 ? (from_cam ? "none arriving; using the PSVR2 camera pose as the head pose"
                                         : "none arriving (is the updated fht driver loaded? restart SteamVR): tracking relative to the headset") :
                    hits + misses == 0 ? "no frames" :
                    misses == 0 ? "tracking in room space" :
                    hits == 0 ? "none matched the camera frames: tracking relative to the headset" :
                                "some frames without a head pose");
            }
            {
                std::string bw = battery.take();
                if (!bw.empty()) log("battery: %s", bw.c_str());
            }
            frames = scene = dark = 0;
            last_stats = now;
        }
        if (run_seconds > 0 && std::chrono::duration<double>(now - start).count() > run_seconds) g_stop = true;
    }
    }

    box.cv.notify_all();
    if (worker.joinable()) worker.join();
    body3pt_runner.stop();
    if (auto_rate_on) request_auto_camera_rate(fast_choice, modeswitch, AutoCameraRate::Rate::Normal);
    clear_active_model();
    write_pc_mismatch("");
    log("stopped");
    return 0;
}
