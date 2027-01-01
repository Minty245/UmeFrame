// fht_psvr2_live: streams PSVR2 tracking-camera luma frames + OpenVR head/controller poses to a local client
// (psvr2_live_trackers.py) over TCP, for live camera -> virtual tracker testing.
//
// Run while SteamVR (with PS VR2 App + PSVR2 Toolkit) is running and the headset is worn:
//   fht_psvr2_live [--port 27873] [--hz 10] [--seconds 0]
// The client connects to 127.0.0.1:27873; messages are a packed 112-byte header (little endian)
// followed by cam0 and cam1 1016x1016 uint8 luma frames.
#include <openvr.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/psvr2_camera.h"
#include "daemon/psvr2_source.h"
#include "fht/math.h"

namespace {

constexpr uint32_t kStreamMagic = 0x4C535446u;  // "FTSL" little-endian
constexpr uint32_t kStreamVersion = 2;

#pragma pack(push, 1)
struct StreamHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t seq;
    uint32_t width;
    uint32_t height;
    int64_t timestamp_ns;
    uint32_t head_valid;
    uint32_t raw_valid;
    float head_R[9];   // row-major OpenVR Standing head-local -> world
    float head_t[3];   // metres, Standing
    float q_rs[4];     // wxyz RawAndUncalibrated_from_Standing rotation
    float t_rs[3];     // metres
    uint32_t ctl_valid[2];  // left, right controller Standing pose valid
    float ctl_R[2][9];      // row-major Standing world-from-local
    float ctl_t[2][3];      // metres, Standing
};
#pragma pack(pop)
static_assert(sizeof(StreamHeader) == 216, "stream header layout");

volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

int64_t mono_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<int64_t>(t.tv_sec) * 1'000'000'000LL + t.tv_nsec;
}

fht::Quat quat_normalized(fht::Quat q) {
    float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 1e-8f) return {1, 0, 0, 0};
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

fht::Pose pose_from_matrix(const vr::HmdMatrix34_t& m) {
    fht::Vec3 x{m.m[0][0], m.m[1][0], m.m[2][0]};
    fht::Vec3 y{m.m[0][1], m.m[1][1], m.m[2][1]};
    fht::Vec3 z{m.m[0][2], m.m[1][2], m.m[2][2]};
    return {{m.m[0][3], m.m[1][3], m.m[2][3]}, quat_normalized(fht::quat_from_basis(x, y, z))};
}

void matrix_from_quat(const fht::Quat& q, float R[3][3]) {
    fht::Vec3 x = fht::rotate(q, {1, 0, 0});
    fht::Vec3 y = fht::rotate(q, {0, 1, 0});
    fht::Vec3 z = fht::rotate(q, {0, 0, 1});
    R[0][0] = x.x; R[0][1] = y.x; R[0][2] = z.x;
    R[1][0] = x.y; R[1][1] = y.y; R[1][2] = z.y;
    R[2][0] = x.z; R[2][1] = y.z; R[2][2] = z.z;
}

struct Controllers {
    vr::TrackedDeviceIndex_t left = vr::k_unTrackedDeviceIndexInvalid;
    vr::TrackedDeviceIndex_t right = vr::k_unTrackedDeviceIndexInvalid;
};

Controllers find_controllers(vr::IVRSystem* sys) {
    Controllers c;
    for (vr::TrackedDeviceIndex_t i = 1; i < vr::k_unMaxTrackedDeviceCount; ++i) {
        if (sys->GetTrackedDeviceClass(i) != vr::TrackedDeviceClass_Controller) continue;
        int role = static_cast<int>(sys->GetControllerRoleForTrackedDeviceIndex(i));
        int side = role == vr::TrackedControllerRole_LeftHand ? 0
                   : role == vr::TrackedControllerRole_RightHand ? 1
                                                                 : -1;
        if (side < 0) {
            vr::ETrackedPropertyError pe;
            int hint = sys->GetInt32TrackedDeviceProperty(i, vr::Prop_ControllerRoleHint_Int32, &pe);
            if (pe == vr::TrackedProp_Success)
                side = hint == vr::TrackedControllerRole_LeftHand ? 0
                       : hint == vr::TrackedControllerRole_RightHand ? 1
                                                                     : -1;
        }
        if (side < 0) {
            char serial[96] = "", model[96] = "";
            sys->GetStringTrackedDeviceProperty(i, vr::Prop_SerialNumber_String, serial, sizeof(serial));
            sys->GetStringTrackedDeviceProperty(i, vr::Prop_ModelNumber_String, model, sizeof(model));
            std::string n = std::string(serial) + " " + model;
            for (auto& ch : n) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (n.find("left") != std::string::npos) side = 0;
            else if (n.find("right") != std::string::npos) side = 1;
        }
        if (side == 0) c.left = i;
        else if (side == 1) c.right = i;
    }
    return c;
}

struct LiveFrame {
    StreamHeader hdr{};
    std::vector<uint8_t> cam0;
    std::vector<uint8_t> cam1;
};

struct SharedState {
    std::mutex m;
    std::condition_variable cv;
    std::shared_ptr<LiveFrame> latest;
    uint64_t gen = 0;
    bool stop = false;
};

bool send_all(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void sender_loop(int listen_fd, SharedState& st) {
    int client = -1;
    uint64_t last_gen = 0;
    uint64_t sent_frames = 0;
    while (true) {
        {
            std::lock_guard<std::mutex> lk(st.m);
            if (st.stop) break;
        }
        if (client < 0) {
            pollfd pfd{listen_fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 100);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                client = ::accept(listen_fd, nullptr, nullptr);
                if (client >= 0) {
                    timeval tv{2, 0};
                    ::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                    last_gen = 0;
                    sent_frames = 0;
                    std::printf("client connected\n");
                    std::fflush(stdout);
                }
            }
            continue;
        }
        std::shared_ptr<LiveFrame> frame;
        {
            std::unique_lock<std::mutex> lk(st.m);
            st.cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return st.stop || st.gen > last_gen; });
            if (st.stop) break;
            if (st.gen > last_gen && st.latest) {
                frame = st.latest;
                last_gen = st.gen;
            }
        }
        if (!frame) continue;
        bool ok = send_all(client, &frame->hdr, sizeof(frame->hdr)) &&
                  send_all(client, frame->cam0.data(), frame->cam0.size()) &&
                  send_all(client, frame->cam1.data(), frame->cam1.size());
        if (!ok) {
            std::printf("client disconnected\n");
            std::fflush(stdout);
            ::close(client);
            client = -1;
            continue;
        }
        ++sent_frames;
        if (sent_frames == 1 || sent_frames % 50 == 0) {
            std::printf("streamed %llu frames (seq %u)\n", static_cast<unsigned long long>(sent_frames),
                        frame->hdr.seq);
            std::fflush(stdout);
        }
    }
    if (client >= 0) ::close(client);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int port = 27873;
    double hz = 10.0;
    double seconds = 0.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--hz" && i + 1 < argc) hz = std::atof(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s [--port 27873] [--hz 10] [--seconds 0]\n", argv[0]);
            std::printf("  streams PSVR2 luma pairs + OpenVR Standing/Raw head + controller poses to 127.0.0.1:PORT\n");
            std::printf("  (0 seconds = until Ctrl+C; headset worn, SteamVR + PSVR2 Toolkit running)\n");
            return 0;
        } else {
            std::printf("unknown argument: %s\n", a.c_str());
            return 1;
        }
    }
    if (port <= 0 || port > 65535) {
        std::printf("invalid port\n");
        return 1;
    }
    if (!(hz > 0.0 && hz <= 60.0)) hz = 10.0;
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    vr::EVRInitError ie = vr::VRInitError_None;
    vr::IVRSystem* vr_sys = vr::VR_Init(&ie, vr::VRApplication_Background);
    if (!vr_sys) {
        std::printf("Couldn't connect to SteamVR: %s\n(Start SteamVR with the PS VR2 App and PSVR2 Toolkit first.)\n",
                    vr::VR_GetVRInitErrorAsEnglishDescription(ie));
        return 1;
    }
    fht::Psvr2Source src;
    std::string err;
    if (!src.try_attach(err)) {
        std::printf("No PSVR2 shared memory: %s\n(Is SteamVR running with the PS VR2 App and the PSVR2 Toolkit?)\n",
                    err.c_str());
        vr::VR_Shutdown();
        return 1;
    }

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::printf("cannot create TCP socket\n");
        vr::VR_Shutdown();
        return 1;
    }
    int yes = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(listen_fd, 1) != 0) {
        std::printf("cannot listen on 127.0.0.1:%d\n", port);
        ::close(listen_fd);
        vr::VR_Shutdown();
        return 1;
    }
    std::printf("Attached to SHARE_VRT2_WIN; streaming on 127.0.0.1:%d at %.1f Hz\n", port, hz);

    SharedState shared;
    std::thread sender(sender_loop, listen_fd, std::ref(shared));

    std::vector<vr::TrackedDevicePose_t> poses(vr::k_unMaxTrackedDeviceCount), raw_poses(vr::k_unMaxTrackedDeviceCount);
    StreamHeader pose_hdr{};
    pose_hdr.magic = kStreamMagic;
    pose_hdr.version = kStreamVersion;
    pose_hdr.q_rs[0] = 1.0f;

    const int64_t interval_ns = static_cast<int64_t>(1e9 / hz);
    int64_t last_saved_ns = 0;
    int64_t last_ctl_scan_ns = 0;
    Controllers ctl = find_controllers(vr_sys);
    int64_t start_ns = mono_ns();
    uint32_t frame_seq = 0;
    bool warned_wait = false;
    struct Pending {
        bool want = false;
        uint32_t seq = 0;
        int64_t ts_ns = 0;
        int width = 0, height = 0;
        std::vector<uint8_t> cam0;
    } pending;

    while (!g_stop) {
        int64_t now = mono_ns();
        if (seconds > 0.0 && now - start_ns >= static_cast<int64_t>(seconds * 1e9)) break;

        vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0.0f, poses.data(),
                                                vr::k_unMaxTrackedDeviceCount);
        vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseRawAndUncalibrated, 0.0f, raw_poses.data(),
                                                vr::k_unMaxTrackedDeviceCount);
        const vr::TrackedDevicePose_t& hs = poses[vr::k_unTrackedDeviceIndex_Hmd];
        const vr::TrackedDevicePose_t& hr = raw_poses[vr::k_unTrackedDeviceIndex_Hmd];
        pose_hdr.head_valid = hs.bPoseIsValid ? 1u : 0u;
        pose_hdr.raw_valid = hr.bPoseIsValid ? 1u : 0u;
        if (hs.bPoseIsValid) {
            fht::Pose p = pose_from_matrix(hs.mDeviceToAbsoluteTracking);
            float R[3][3];
            matrix_from_quat(p.orientation, R);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) pose_hdr.head_R[r * 3 + c] = R[r][c];
            pose_hdr.head_t[0] = p.position.x;
            pose_hdr.head_t[1] = p.position.y;
            pose_hdr.head_t[2] = p.position.z;
        }
        if (hs.bPoseIsValid && hr.bPoseIsValid) {
            fht::Pose ps = pose_from_matrix(hs.mDeviceToAbsoluteTracking);
            fht::Pose pr = pose_from_matrix(hr.mDeviceToAbsoluteTracking);
            fht::Quat q_rs = quat_normalized(pr.orientation * fht::conjugate(ps.orientation));
            fht::Vec3 t_rs = pr.position - fht::rotate(q_rs, ps.position);
            pose_hdr.q_rs[0] = q_rs.w; pose_hdr.q_rs[1] = q_rs.x; pose_hdr.q_rs[2] = q_rs.y; pose_hdr.q_rs[3] = q_rs.z;
            pose_hdr.t_rs[0] = t_rs.x; pose_hdr.t_rs[1] = t_rs.y; pose_hdr.t_rs[2] = t_rs.z;
        }
        if (now - last_ctl_scan_ns > 2'000'000'000LL) {
            last_ctl_scan_ns = now;
            Controllers c2 = find_controllers(vr_sys);
            if (c2.left != ctl.left || c2.right != ctl.right) {
                ctl = c2;
                std::printf("controllers: left %u right %u\n", ctl.left, ctl.right);
            }
        }
        vr::TrackedDeviceIndex_t cidx[2] = {ctl.left, ctl.right};
        for (int s = 0; s < 2; ++s) {
            pose_hdr.ctl_valid[s] = 0;
            if (cidx[s] < vr::k_unMaxTrackedDeviceCount && poses[cidx[s]].bPoseIsValid) {
                fht::Pose cp = pose_from_matrix(poses[cidx[s]].mDeviceToAbsoluteTracking);
                float R[3][3];
                matrix_from_quat(cp.orientation, R);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) pose_hdr.ctl_R[s][r * 3 + c] = R[r][c];
                pose_hdr.ctl_t[s][0] = cp.position.x;
                pose_hdr.ctl_t[s][1] = cp.position.y;
                pose_hdr.ctl_t[s][2] = cp.position.z;
                pose_hdr.ctl_valid[s] = 1;
            }
        }

        src.poll(1, [&](const fht::TapFrame& f) {
            if (f.node == 0) {
                bool take = interval_ns <= 0 || last_saved_ns == 0 ||
                            f.timestamp_ns - last_saved_ns >= interval_ns || f.timestamp_ns < last_saved_ns;
                pending.want = take;
                if (take) {
                    pending.seq = f.sequence;
                    pending.ts_ns = f.timestamp_ns;
                    pending.width = f.width;
                    pending.height = f.height;
                    const size_t n = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
                    pending.cam0.assign(f.luma, f.luma + n);
                }
            } else if (f.node == 1 && pending.want && f.sequence == pending.seq) {
                auto lf = std::make_shared<LiveFrame>();
                lf->hdr = pose_hdr;
                lf->hdr.seq = frame_seq++;
                lf->hdr.width = static_cast<uint32_t>(pending.width);
                lf->hdr.height = static_cast<uint32_t>(pending.height);
                lf->hdr.timestamp_ns = pending.ts_ns;
                lf->cam0 = std::move(pending.cam0);
                const size_t n = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
                lf->cam1.assign(f.luma, f.luma + n);
                {
                    std::lock_guard<std::mutex> lk(shared.m);
                    shared.latest = std::move(lf);
                    ++shared.gen;
                }
                shared.cv.notify_one();
                last_saved_ns = pending.ts_ns;
                pending.want = false;
            }
        });
        if (!warned_wait && shared.gen == 0 && now - start_ns > 3'000'000'000LL) {
            warned_wait = true;
            std::printf("waiting for PSVR2 camera frames (is the headset worn / proximity sensor covered?)...\n");
        }
    }
    {
        std::lock_guard<std::mutex> lk(shared.m);
        shared.stop = true;
    }
    shared.cv.notify_all();
    sender.join();
    ::close(listen_fd);
    vr::VR_Shutdown();
    return 0;
}
