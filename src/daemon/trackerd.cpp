// fht-trackerd: the hand tracking daemon on the Frame.
//
//   camtap frames (XRService) -> keep scene frames -> group the cameras' frames per moment -> backend
//   -> HandProcessor (pinch, aim, dashboard) -> UDP packets to the Frame's own driver and/or the PC driver
//
// Usage: fht-trackerd [--config <file>] [--backend <name>] [--seconds N]
// Config: ~/.config/frame-hand-tracking/handtracking.conf (reloaded live; backend changes need a restart).
#include <signal.h>

#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#include "daemon/camtap_source.h"
#include "daemon/frame_sets.h"
#include "daemon/det_recorder.h"
#include "daemon/head_feed.h"
#include "daemon/media_topology.h"
#include "output/hand_processor.h"
#include "output/packet.h"

using namespace fht;
using Clock = std::chrono::steady_clock;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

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
    bool fresh = false;
    uint64_t replaced = 0;  // sets dropped because tracking was still busy
    std::string last_levels;  // per-camera mean brightness of the last tracked set (for the stats line)
};

struct Outputs {
    std::mutex m;  // the in-between-frame sender (motion model upsampling) sends from its own thread
    UdpSocket local, pc;
    bool local_on = false, pc_on = false;
    std::string pc_target;
    uint32_t last_found = 0;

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
    void send(const wire::Packet& p) {
        uint8_t buf[kWireBytes];
        int n = encode_packet(p, buf);  // compact: one network packet (the raw one was split in two)
        std::lock_guard<std::mutex> l(m);
        if (local_on) local.send(buf, n);
        if (pc_on) pc.send(buf, n);
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string config_path, backend_override;
    double run_seconds = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--config") && i + 1 < argc) config_path = argv[++i];
        else if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend_override = argv[++i];
        else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) run_seconds = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "usage: fht-trackerd [--config file] [--backend name] [--seconds N]\n");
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
    // enabled = 0 disarms tracking (live): no hands are sent, so controllers take over; 1 arms it again.
    bool armed = cfg.get_bool("enabled", true);
    if (!armed) log("disarmed in config (enabled = 0): no hands until enabled = 1");

    log("CPU: %s", CpuWatch::describe().c_str());

    // Which models: the backend gets its own copy of the settings at start, with what that choice implies.
    std::string backend_choice = backend_override.empty() ? cfg.get_string("backend", "auto") : backend_override;
    std::string backend_note;
    std::string backend_name;
    {
        Config probe = cfg;
        backend_name = backend_override == "synthetic" || backend_override == "null" ? backend_override : resolve_backend(backend_choice, probe, backend_note);
    }
    if (!backend_note.empty()) log("tracking: %s (backend = %s)", backend_note.c_str(), backend_choice.c_str());
    std::unique_ptr<Backend> backend = make_backend(backend_name);
    clear_active_model();  // the settings page shows "starting" until the models are running
    bool fell_back_from_meta = false;  // Meta's models didn't start: UmeTrack's are used instead
    if (!backend) {
        log("backend '%s' isn't built yet; using 'null' (frames flow, no hands). For test hands: "
            "--backend synthetic", backend_name.c_str());
        backend = make_backend("null");
    }

    // Factory camera calibration (lens + placement on the head).
    FrameCalibration calib;
    {
        std::string cal_path = cfg.get_path("calibration_file", "/persist/xrservice.json");
        std::string dev_cfg = cfg.get_path("device_config", "");
        std::string e;
        if (load_frame_calibration(cal_path, dev_cfg, calib, e)) {
            log("calibration: %zu cameras from %s (head placement: %s)", calib.cameras.size(), cal_path.c_str(),
                calib.head_source.c_str());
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
                Pose fix{{0, 0, 0}, axis({0, 1, 0}, yaw) * axis({1, 0, 0}, pitch) * axis({0, 0, 1}, -roll)};
                for (auto& c : calib.cameras) c.head_from_camera = fix * c.head_from_camera;
                log("camera rig corrected by roll %+.1f, pitch %+.1f, yaw %+.1f deg", roll, pitch, yaw);
            }
            for (auto& c : calib.cameras) {
                Vec3 p = c.head_from_camera.position;
                log("  %-11s %dx%d fx %.1f at (%+.3f %+.3f %+.3f) m", c.name.c_str(), c.width, c.height, c.kb4.fx, p.x,
                    p.y, p.z);
            }
        } else {
            log("no camera calibration (%s); backends that need 3D won't work", e.c_str());
        }
    }

    CamtapSource source;
    std::string err;
    if (!source.listen(err)) {
        log("can't listen for camera frames: %s (is fht_camtap_dump running?)", err.c_str());
        return 1;
    }
    log("backend %s, waiting for XRService (camtap must be on: frame_install.sh camtap-on)", backend->name().c_str());

    // ---- Camera mapping (node -> rig index), refreshed when an unknown node shows up.
    bool clock_logged = false;
    std::map<int, int> node_camera;   // video node -> rig index (-1 = ignore: duplicate or not a tracking camera)
    std::vector<std::string> roles;   // rig index -> role / sensor name
    bool media_ok = true;
    auto refresh_mapping = [&]() {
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
            int idx = -1;
            for (size_t i = 0; i < roles.size(); ++i)
                if (roles[i] == name) idx = static_cast<int>(i);
            if (idx < 0) {
                roles.push_back(name);
                idx = static_cast<int>(roles.size()) - 1;
            }
            node_camera[node] = idx;
        }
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
    std::atomic<uint64_t> head_hits{0}, head_misses{0}, head_held{0};
    Pose last_head{};
    Clock::time_point last_head_at{};
    std::mutex proc_cfg_m;          // config edits for the gesture settings (pinch, aim, dashboard) while running
    Config proc_cfg = cfg;
    std::atomic<bool> proc_cfg_changed{false};
    std::atomic<int64_t> backend_us_total{0}, backend_us_max{0};
    std::atomic<int64_t> latency_us_total{0}, latency_us_max{0}, arrive_us_total{0};
    std::atomic<bool> backend_ready{false};
    CameraRig rig_used;
    DetRecorder det_rec;
    Clock::time_point first_partial{};
    // In-between frames (motion model upsampling): one packet waits here and goes out at `due`, unless the next
    // camera frame's packet goes first.
    // Choppiness check: how evenly packets go out, and how evenly spaced the camera captures behind them are.
    std::mutex pace_m;
    Pacing pace_send, pace_capture;
    CpuWatch cpu_watch;   // under pace_m: core and clock of each tracking frame
    BatteryWatch battery;
    std::thread worker([&] {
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
        bool streaming_seen = false;
        const bool pause_held = cfg.get_bool("pause_when_controllers_active", true);
        const bool room_space_out = cfg.get_bool("send_room_space", true);
        std::vector<ImagePtr> set;
        std::vector<std::string> set_roles;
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
                box.cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return box.fresh || g_stop.load(); });
                if (!box.fresh) continue;
                set.swap(box.set);
                set_roles = box.roles;
                box.fresh = false;
            }
            if (!backend_ready) {
                // The backend learns each camera's image size from the first set, so wait (up to 3 s) for a set
                // from every camera: starting on a partial set left the missing cameras unused for the session.
                if (set.size() < set_roles.size()) {
                    if (first_partial == Clock::time_point{}) first_partial = Clock::now();
                    if (Clock::now() - first_partial < std::chrono::seconds(3)) continue;
                    log("not every camera is sending frames yet; starting with the %zu that are", set.size());
                }
                CameraRig r;
                for (auto& name : set_roles) {
                    CameraCalibration c;
                    c.name = name;
                    if (const FrameCamera* fc = calib.find(name)) {
                        c.calibrated = true;
                        c.kb4 = fc->kb4;
                        c.head_from_camera = fc->head_from_camera;
                    }
                    r.cameras.push_back(c);
                }
                for (auto& img : set)
                    if (img->camera < static_cast<int>(r.cameras.size())) {
                        CameraCalibration& c = r.cameras[img->camera];
                        c.width = img->width;
                        c.height = img->height;
                        const FrameCamera* fc = calib.find(c.name);
                        if (fc && (fc->width != img->width || fc->height != img->height)) {
                            log("%s: calibration is for %dx%d but frames are %dx%d; not using it", c.name.c_str(),
                                fc->width, fc->height, img->width, img->height);
                            c.calibrated = false;
                        }
                    }
                std::string e;
                Config bcfg = cfg;
                if (fell_back_from_meta) bcfg.set("umetrack_model", "int8");
                std::string unused;
                resolve_backend(backend_choice, bcfg, unused);
                bool started = backend->init(r, bcfg, e);
                cfg.note_requested(bcfg);
                // Meta's models missing or broken -> UmeTrack.
                while (!started) {
                    std::string next = fallback_backend(backend->name(), bcfg);
                    std::unique_ptr<Backend> nb = next.empty() ? nullptr : make_backend(next);
                    if (!nb) break;
                    std::string model = bcfg.get_string("umetrack_model", "");
                    log("%s didn't start (%s); falling back to %s", model.rfind("meta", 0) == 0 ? "Meta's models"
                        : backend->name().c_str(), e.c_str(), "UmeTrack");
                    if (next == "umetrack") fell_back_from_meta = true;
                    backend_choice = next;
                    backend = std::move(nb);
                    bcfg = cfg;
                    if (fell_back_from_meta) bcfg.set("umetrack_model", "int8");
                    resolve_backend(backend_choice, bcfg, unused);
                    e.clear();
                    started = backend->init(r, bcfg, e);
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
            for (auto& img : set) {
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
            // A hand holding a controller isn't tracked or searched for (pause_when_controllers_active): saves the
            // tracking runs, and no half-tracked hand shows up around the controller.
            {
                uint8_t h = head_feed.controller_held();  // held, minus the hands to look for (controller resting)
                in.paused = pause_held ? static_cast<uint8_t>(h & 3 & ~(h >> wire::kHeldLookShift)) : 0;
                in.held = pause_held ? static_cast<uint8_t>(h & 3) : 0;
            }
            in.controller_valid = 0;
            for (int k = 0; k < 2; ++k)
                if ((in.paused & (1 << k)) && head_feed.controller_pos(k, in.controller[k]))
                    in.controller_valid |= static_cast<uint8_t>(1 << k);
            if (!in.frames.empty()) {
                in.head_valid = head_feed.at(in.frames[0].timestamp_ns + head_off_ns, in.head);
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
            auto t0 = Clock::now();
            if (!in.frames.empty()) {  // camera exposure -> this set reached the tracker (both CLOCK_MONOTONIC)
                int64_t a = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count() - in.frames[0].timestamp_ns / 1000;
                if (a > 0 && a < 2'000'000) arrive_us_total += a;
            }
            cpu_watch.start();
            BackendOutput o = backend->process(in);
            for (int k = 0; k < 2; ++k)
                if (in.paused & (1 << k)) o.hands[k].tracked = false;  // every backend, even ones that ignore it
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
                if (!(in.head_valid && room_space_out)) return;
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
            proc[1].block_dashboard(passthrough.engaged());  // well before the dashboard's 250 ms hold
            const HandFrame measured[2] = {proc[0].process(o.hands[0], head), proc[1].process(o.hands[1], head)};
            wire::Packet p = make_packet(measured[0], measured[1], seq++, ts);
            {
                auto pinching = [&](int k) { return p.hands[k].tracked && !o.hands[k].pose_only && !o.hands[k].predicted && proc[k].palm_pinch(); };
                auto wrist = [&](int k) {
                    const wire::Pose& w = p.hands[k].joints[1].pose;  // head space here (before to_room)
                    return Vec3{w.px, w.py, w.pz};
                };
                if (passthrough.update(ts, pinching(0), wrist(0), pinching(1), wrist(1))) {
                    passthrough_until = ts + 200'000'000;
                    log("passthrough gesture (both hands' open-palm pinches together)");
                }
                if (ts < passthrough_until) p.hands[1].buttons |= wire::kPassthrough;
            }
            for (int k = 0; k < 2; ++k)
                for (const char* n : proc[k].notes)
                    std::fprintf(stderr, "fht-trackerd: input: %s hand, %s\n", k ? "right" : "left", n);
            to_room(p);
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
            out.send(p);
            // A look-ahead only previews the pose and pointer. Buttons and gestures stay the measured frame's.
            if (o.has_ahead[0] || o.has_ahead[1]) {
                int64_t ats = 0;
                HandFrame projected[2];
                for (int k = 0; k < 2; ++k) {
                    if (!o.has_ahead[k] || !p.hands[k].tracked) continue;
                    ats = std::max(ats, o.ahead[k].timestamp_ns);
                    projected[k] = proc[k].look_ahead(o.ahead[k], head, measured[k].aim);
                }
                wire::Packet pa = make_packet(projected[0], projected[1], p.sequence, ats);
                to_room(pa);
                for (int k = 0; k < 2; ++k) {
                    wire::Hand& h = pa.hands[k];
                    const wire::Hand& r = p.hands[k];
                    h.tracked = r.tracked && o.has_ahead[k];
                    h.buttons = r.buttons;
                    h.flags = r.flags;
                    h.gestures = r.gestures;
                    h.grip = r.grip;
                    std::copy(std::begin(r.pinch), std::end(r.pinch), std::begin(h.pinch));
                }
                pa.flags = p.flags | wire::kAhead;
                if (ats) out.send(pa);
            }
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
    uint64_t tc_full = 0, tc_partial = 0;
    int timing_bad = 0, head_resumes_seen = 0;  // rig index -> last frame
    uint64_t token = 0, frames = 0, scene = 0, dark = 0;
    auto start = Clock::now(), last_stats = start, last_reload = start;
    Clock::time_point ready_at{};  // when the backend started (the settings check waits for it to read its own)
    // Settings read only when the backend starts: changing them live does nothing until the tracker restarts.
    const char* restart_keys[] = {"backend", "umetrack_model", "umetrack_emm", "umetrack_threads", "umetrack_hand_scale",
                                 "umetrack_thumb_scale", "umetrack_emm_third_rate", "tracker_cpus", "umetrack_backbone",
                                 "umetrack_backbone_check", "mediapipe_engine", "mediapipe_model"};
    constexpr int kRestartKeys = 12;
    std::string restart_vals[kRestartKeys];
    for (int i = 0; i < kRestartKeys; ++i) restart_vals[i] = cfg.get_string(restart_keys[i], "");
    bool was_connected = false;

    Clock::time_point first_frame{};
    // fast_hands_max_rate: in fast camera mode (no dark frames), track at most this many sets a second (0 = every
    // one). Saves battery when the cameras run faster than wanted. Read live.
    int fast_cap = cfg.get_int("fast_hands_max_rate", 0);
    int64_t last_emit_ts = 0;
    uint64_t capped = 0;
    auto emit = [&](const FrameSet& s) {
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
        std::vector<ImagePtr> imgs;
        for (auto& m : s.members) {
            auto it = pending.find(m.token);
            if (it != pending.end()) {
                imgs.push_back(it->second);
                pending.erase(it);
            }
        }
        if (imgs.empty()) return;
        std::lock_guard<std::mutex> lk(box.m);
        if (box.fresh) ++box.replaced;
        box.set.swap(imgs);
        box.roles = roles;
        box.fresh = true;
        box.cv.notify_one();
    };

    while (!g_stop) {
        if (!clock_logged && !source.camera_clock().empty()) {
            clock_logged = true;
            log("camera timestamps: %s", source.camera_clock().c_str());
        }
        source.poll(100, [&](const TapFrame& t) {
            // Start of the camera stream (startup or reconnect). Not tied to the 10-s stats counters, which reset.
            if (first_frame == Clock::time_point{}) first_frame = Clock::now();
            ++frames;
            auto it = node_camera.find(t.node);
            if (it == node_camera.end()) {
                refresh_mapping();
                it = node_camera.find(t.node);
                if (it == node_camera.end()) {
                    int idx = -1;  // no sensor behind this node
                    if (!media_ok) {  // no media graph: every node is its own camera
                        roles.push_back("video" + std::to_string(t.node));
                        idx = static_cast<int>(roles.size()) - 1;
                        log("camera %s", roles.back().c_str());
                    }
                    it = node_camera.emplace(t.node, idx).first;
                }
            }
            int cam = it->second;
            if (cam < 0) return;
            FrameKind k;
            {  // brightness sample (16x16 grid): sorts the frame into scene / dark the moment it arrives
                uint32_t sum = 0;
                for (int gy = 0; gy < 16; ++gy)
                    for (int gx = 0; gx < 16; ++gx)
                        sum += t.luma[static_cast<size_t>((gy * 2 + 1) * t.height / 32) * t.stride + (gx * 2 + 1) * t.width / 32];
                sum_last = sum / 256.0f;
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
            last_seen[cam] = Clock::now();
            // Copy now: XRService reuses the buffer as soon as it re-queues it.
            ImagePtr img = pool.take();
            img->camera = cam;
            img->timestamp_ns = t.timestamp_ns;
            img->width = t.width;
            img->height = t.height;
            img->pixels.resize(static_cast<size_t>(t.width) * t.height);
            for (int y = 0; y < t.height; ++y)
                std::memcpy(&img->pixels[static_cast<size_t>(y) * t.width], t.luma + static_cast<size_t>(y) * t.stride, t.width);
            uint64_t tok = ++token;
            pending[tok] = img;
            int active = 0;
            for (auto& [c, when] : last_seen) active += Clock::now() - when < std::chrono::seconds(1);
            builder.set_expected(active > 0 ? active : 1);
            builder.add(SetMember{cam, t.timestamp_ns, tok}, emit);
            // Drop anything the builder will never emit (shouldn't happen; bounds memory if it does).
            while (pending.size() > 32) pending.erase(pending.begin());
        });

        if (source.connected() != was_connected) {
            was_connected = source.connected();
            log(was_connected ? "XRService connected" : "XRService disconnected; waiting");
            clock_logged = false;
            if (was_connected) {
                node_camera.clear();  // routing may have changed (SteamVR restart, new hardware)
                first_frame = {};  // set by the first frame after (re)connecting
            }
        }
        auto now = Clock::now();
        if (now - last_reload > std::chrono::seconds(1)) {
            last_reload = now;
            if (uint32_t pc = head_feed.pc_address(); pc && pc != out.last_found) out.configure(cfg, pc);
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
                classifier.reset();
                source.reset_alignment();
                timing_bad = 0;
                log("head poses are back after a pause (headset woke up?); resetting camera timing and scene/dark sorting");
            }
        }
        if (now - last_timing_check > std::chrono::milliseconds(500)) {
            uint64_t df = builder.full_sets() - tc_full, dp = builder.partial_sets() - tc_partial;
            tc_full = builder.full_sets();
            tc_partial = builder.partial_sets();
            last_timing_check = now;
            timing_bad = (dp > 3 && dp > df) ? timing_bad + 1 : 0;  // ~15 sets per 0.5 s when healthy
            if (timing_bad >= 2) {
                timing_bad = 0;
                classifier.reset();
                source.reset_alignment();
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
                    auto avg = [&](int k) { return cc.n[k] ? cc.bright[k] / cc.n[k] : 0.0; };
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
                std::string ck = source.clock_report();
                if (!ck.empty()) log("camera stamps: %s", ck.c_str());
                int r = source.clock_realigns();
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
                         held = head_held.exchange(0);
                std::string clk = got ? " (" + head_feed.clock_note() + ")" : "";
                if (held) clk += "; " + std::to_string(held) + " frames used the last pose";
                log("head poses from SteamVR: %.0f/s%s; %s", got / secs, clk.c_str(),
                    got == 0 ? "none arriving (is the updated fht driver loaded? restart SteamVR): tracking relative to the headset" :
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

    box.cv.notify_all();
    worker.join();
    clear_active_model();
    log("stopped");
    return 0;
}
