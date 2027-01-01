// fht_psvr2_capture: records synchronized PSVR2 tracking-camera luma frames and OpenVR head/controller poses
// for offline testing of the camera body pipeline on real hardware.
//
// Run on the PC while SteamVR with the PS VR2 App and the PSVR2 Toolkit is running and the headset is worn:
//   fht_psvr2_capture [--seconds 10] [--out DIR] [--save-hz 5] [--max-frames N]
//
// Output: frame_%06d_cam0.gray / frame_%06d_cam1.gray (1016x1016 uint8 luma, Psvr2Source/Toolkit LUT applied),
// manifest.jsonl (one JSON line per saved frame pair), capture_meta.json, first_cam{0,1}.png.
#include <openvr.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "common/png_writer.h"
#include "common/psvr2_camera.h"
#include "daemon/psvr2_source.h"
#include "fht/math.h"

namespace {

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

fht::Pose interp_pose(const fht::Pose& a, const fht::Pose& b, float alpha) {
    fht::Vec3 p = fht::lerp(a.position, b.position, alpha);
    fht::Quat qa = a.orientation, qb = b.orientation;
    float d = qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z;
    if (d < 0.0f) qb = {-qb.w, -qb.x, -qb.y, -qb.z};
    fht::Quat q{qa.w * (1.0f - alpha) + qb.w * alpha, qa.x * (1.0f - alpha) + qb.x * alpha,
                qa.y * (1.0f - alpha) + qb.y * alpha, qa.z * (1.0f - alpha) + qb.z * alpha};
    return {p, quat_normalized(q)};
}

struct PoseSample {
    int64_t t_ns = 0;
    fht::Pose pose{};
};

class PoseHistory {
public:
    void add(int64_t t_ns, const fht::Pose& p) {
        if (!q_.empty() && t_ns <= q_.back().t_ns) return;
        q_.push_back({t_ns, p});
        while (q_.size() > 2 && q_.front().t_ns < t_ns - 2'000'000'000LL) q_.pop_front();
    }
    bool at(int64_t t_ns, fht::Pose& out, int64_t max_gap_ns = 50'000'000LL) const {
        if (q_.empty()) return false;
        if (t_ns <= q_.front().t_ns) {
            if (q_.front().t_ns - t_ns > max_gap_ns) return false;
            out = q_.front().pose;
            return true;
        }
        if (t_ns >= q_.back().t_ns) {
            if (t_ns - q_.back().t_ns > max_gap_ns) return false;
            out = q_.back().pose;
            return true;
        }
        auto it = std::lower_bound(q_.begin(), q_.end(), t_ns,
                                   [](const PoseSample& s, int64_t t) { return s.t_ns < t; });
        if (it == q_.begin()) {
            if (it->t_ns - t_ns > max_gap_ns) return false;
            out = it->pose;
            return true;
        }
        if (it == q_.end()) {
            const auto& b = q_.back();
            if (t_ns - b.t_ns > max_gap_ns) return false;
            out = b.pose;
            return true;
        }
        const auto& b = *it;
        const auto& a = *(it - 1);
        if (b.t_ns == a.t_ns) {
            out = b.pose;
            return true;
        }
        if (b.t_ns - a.t_ns > 100'000'000LL) {
            const PoseSample& n = (t_ns - a.t_ns <= b.t_ns - t_ns) ? a : b;
            if (std::llabs(n.t_ns - t_ns) > max_gap_ns) return false;
            out = n.pose;
            return true;
        }
        float alpha = static_cast<float>(double(t_ns - a.t_ns) / double(b.t_ns - a.t_ns));
        out = interp_pose(a.pose, b.pose, alpha);
        return true;
    }
    void clear() { q_.clear(); }

private:
    std::deque<PoseSample> q_;
};

void matrix_from_quat(const fht::Quat& q, float R[3][3]) {
    fht::Vec3 x = fht::rotate(q, {1, 0, 0});
    fht::Vec3 y = fht::rotate(q, {0, 1, 0});
    fht::Vec3 z = fht::rotate(q, {0, 0, 1});
    R[0][0] = x.x; R[0][1] = y.x; R[0][2] = z.x;
    R[1][0] = x.y; R[1][1] = y.y; R[1][2] = z.y;
    R[2][0] = x.z; R[2][1] = y.z; R[2][2] = z.z;
}

void write_pose(FILE* fp, const char* key, bool valid, const fht::Pose& p) {
    if (!valid) {
        std::fprintf(fp, "\"%s\":{\"valid\":false}", key);
        return;
    }
    float R[3][3];
    matrix_from_quat(p.orientation, R);
    std::fprintf(fp,
                 "\"%s\":{\"valid\":true,\"t\":[%.9g,%.9g,%.9g],\"q_wxyz\":[%.9g,%.9g,%.9g,%.9g],"
                 "\"R\":[[%.9g,%.9g,%.9g],[%.9g,%.9g,%.9g],[%.9g,%.9g,%.9g]]}",
                 key, p.position.x, p.position.y, p.position.z, p.orientation.w, p.orientation.x, p.orientation.y,
                 p.orientation.z, R[0][0], R[0][1], R[0][2], R[1][0], R[1][1], R[1][2], R[2][0], R[2][1], R[2][2]);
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

}  // namespace

int main(int argc, char** argv) {
    int seconds = 10;
    double save_hz = 5.0;
    int max_frames = 0;
    std::string out_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seconds" && i + 1 < argc) seconds = std::atoi(argv[++i]);
        else if (a == "--save-hz" && i + 1 < argc) save_hz = std::atof(argv[++i]);
        else if (a == "--max-frames" && i + 1 < argc) max_frames = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s [--seconds N] [--out DIR] [--save-hz HZ] [--max-frames N]\n", argv[0]);
            std::printf("  records PSVR2 camera frames + OpenVR head/controller poses (headset worn, SteamVR + PSVR2 Toolkit running)\n");
            return 0;
        } else {
            std::printf("unknown argument: %s\n", a.c_str());
            return 1;
        }
    }
    if (out_dir.empty()) {
        char stamp[64];
        std::time_t now = std::time(nullptr);
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
        const char* home = std::getenv("HOME");
        out_dir = std::string(home ? home : ".") + "/fht_psvr2_capture_" + stamp;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::printf("cannot create output directory %s: %s\n", out_dir.c_str(), ec.message().c_str());
        return 1;
    }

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
    std::printf("Attached to SHARE_VRT2_WIN. Saving to %s\n", out_dir.c_str());

    fht::Psvr2Calibration cal;
    float r_raw[2][9] = {};
    bool have_r_raw = false;
    bool cal_ok = src.load_calibration(cal, r_raw, have_r_raw, err);
    if (cal_ok) {
        for (int id = 0; id < 2; ++id) {
            const fht::Psvr2CameraConfig* c = cal.config(static_cast<uint32_t>(id));
            if (c) {
                std::printf("camera %d: %ux%u fx %.3f fy %.3f cx %.3f cy %.3f\n", id, c->width_px, c->height_px,
                            c->px_mat[0], c->px_mat[4], c->px_mat[2], c->px_mat[5]);
            }
        }
    } else {
        std::printf("Calibration not ready: %s (capturing images anyway)\n", err.c_str());
    }

    Controllers ctl = find_controllers(vr_sys);
    std::printf("OpenVR connected: HMD %u, controllers left %u right %u\n", vr::k_unTrackedDeviceIndex_Hmd, ctl.left,
                ctl.right);

    FILE* manifest = std::fopen((out_dir + "/manifest.jsonl").c_str(), "w");
    if (!manifest) {
        std::printf("cannot write manifest in %s\n", out_dir.c_str());
        vr::VR_Shutdown();
        return 1;
    }

    PoseHistory head_hist, left_hist, right_hist;
    std::vector<vr::TrackedDevicePose_t> poses(vr::k_unMaxTrackedDeviceCount);
    const int64_t interval_ns = save_hz > 0.0 ? static_cast<int64_t>(1e9 / save_hz) : 0;
    int saved = 0;
    int64_t last_save_ns = 0;
    int64_t last_ctl_scan_ns = 0;
    int64_t start_ns = mono_ns();
    bool printed_wait = false;
    bool first_png_done = false;

    struct Pending {
        bool want = false;
        uint32_t seq = 0;
        int64_t ts_ns = 0;
        int width = 0, height = 0;
        std::vector<uint8_t> cam0, cam1;
        fht::Pose cam_pose{};
        bool cam_pose_valid = false;
    } pending;

    auto save_frame = [&]() {
        if (pending.cam0.empty() || pending.cam1.empty()) return;
        char name0[96], name1[96];
        std::snprintf(name0, sizeof(name0), "frame_%06d_cam0.gray", saved);
        std::snprintf(name1, sizeof(name1), "frame_%06d_cam1.gray", saved);
        FILE* f0 = std::fopen((out_dir + "/" + name0).c_str(), "wb");
        FILE* f1 = std::fopen((out_dir + "/" + name1).c_str(), "wb");
        if (!f0 || !f1) {
            std::printf("cannot write frame %d\n", saved);
            if (f0) std::fclose(f0);
            if (f1) std::fclose(f1);
            return;
        }
        std::fwrite(pending.cam0.data(), 1, pending.cam0.size(), f0);
        std::fwrite(pending.cam1.data(), 1, pending.cam1.size(), f1);
        std::fclose(f0);
        std::fclose(f1);
        if (!first_png_done) {
            fht::png::write_png(out_dir + "/first_cam0.png", pending.cam0.data(), pending.width, pending.height, 1);
            fht::png::write_png(out_dir + "/first_cam1.png", pending.cam1.data(), pending.width, pending.height, 1);
            first_png_done = true;
        }
        fht::Pose head{}, lp{}, rp{};
        bool head_ok = head_hist.at(pending.ts_ns, head);
        bool left_ok = left_hist.at(pending.ts_ns, lp);
        bool right_ok = right_hist.at(pending.ts_ns, rp);
        std::fprintf(manifest, "{\"frame\":%d,\"sequence\":%u,\"timestamp_ns\":%lld,\"width\":%d,\"height\":%d,",
                     saved, pending.seq, static_cast<long long>(pending.ts_ns), pending.width, pending.height);
        std::fprintf(manifest, "\"cam0_file\":\"%s\",\"cam1_file\":\"%s\",", name0, name1);
        write_pose(manifest, "head", head_ok, head);
        std::fprintf(manifest, ",");
        write_pose(manifest, "left_controller", left_ok, lp);
        std::fprintf(manifest, ",");
        write_pose(manifest, "right_controller", right_ok, rp);
        std::fprintf(manifest, ",");
        write_pose(manifest, "camera0_tracking_pose", pending.cam_pose_valid, pending.cam_pose);
        std::fprintf(manifest, "}\n");
        std::fflush(manifest);
        std::printf("frame %d seq %u: head %s, left %s, right %s\n", saved, pending.seq, head_ok ? "ok" : "MISSING",
                    left_ok ? "ok" : "-", right_ok ? "ok" : "-");
        ++saved;
        last_save_ns = pending.ts_ns;
    };

    auto sample_poses = [&]() {
        vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0.0f, poses.data(),
                                                vr::k_unMaxTrackedDeviceCount);
        int64_t now = mono_ns();
        const vr::TrackedDevicePose_t& hp = poses[vr::k_unTrackedDeviceIndex_Hmd];
        if (hp.bPoseIsValid) head_hist.add(now, pose_from_matrix(hp.mDeviceToAbsoluteTracking));
        if (ctl.left < vr::k_unMaxTrackedDeviceCount && poses[ctl.left].bPoseIsValid)
            left_hist.add(now, pose_from_matrix(poses[ctl.left].mDeviceToAbsoluteTracking));
        if (ctl.right < vr::k_unMaxTrackedDeviceCount && poses[ctl.right].bPoseIsValid)
            right_hist.add(now, pose_from_matrix(poses[ctl.right].mDeviceToAbsoluteTracking));
    };

    while (true) {
        int64_t now = mono_ns();
        if (now - start_ns >= static_cast<int64_t>(seconds) * 1'000'000'000LL) break;
        if (max_frames > 0 && saved >= max_frames) break;
        if (now - last_ctl_scan_ns > 2'000'000'000LL) {
            Controllers c2 = find_controllers(vr_sys);
            if (c2.left != ctl.left || c2.right != ctl.right) {
                if (c2.left != ctl.left) left_hist.clear();
                if (c2.right != ctl.right) right_hist.clear();
                ctl = c2;
                std::printf("controllers updated: left %u right %u\n", ctl.left, ctl.right);
            }
            last_ctl_scan_ns = now;
        }
        sample_poses();
        src.poll(1, [&](const fht::TapFrame& f) {
            if (f.node == 0) {
                bool take = false;
                if (max_frames == 0 || saved < max_frames) {
                    if (interval_ns <= 0 || last_save_ns == 0 || f.timestamp_ns - last_save_ns >= interval_ns ||
                        f.timestamp_ns < last_save_ns)
                        take = true;
                }
                pending.want = take;
                if (take) {
                    pending.seq = f.sequence;
                    pending.ts_ns = f.timestamp_ns;
                    pending.width = f.width;
                    pending.height = f.height;
                    const size_t n = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
                    pending.cam0.assign(f.luma, f.luma + n);
                    pending.cam_pose = f.pose;
                    pending.cam_pose_valid = f.pose_valid;
                }
            } else if (f.node == 1 && pending.want && f.sequence == pending.seq) {
                const size_t n = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
                pending.cam1.assign(f.luma, f.luma + n);
                save_frame();
                pending.want = false;
            }
        });
        if (!printed_wait && saved == 0 && now - start_ns > 3'000'000'000LL) {
            printed_wait = true;
            std::printf("waiting for PSVR2 camera frames (is the headset worn / proximity sensor covered?)...\n");
        }
    }
    std::fclose(manifest);
    if (!first_png_done) {
        std::printf("no camera frames captured. Check that the headset is worn and SteamVR + PSVR2 Toolkit are streaming.\n");
        vr::VR_Shutdown();
        return 1;
    }

    FILE* meta = std::fopen((out_dir + "/capture_meta.json").c_str(), "w");
    if (meta) {
        std::fprintf(meta, "{\n \"format\": 1,\n \"tool\": \"fht_psvr2_capture\",\n \"image_size\": [%d, %d],\n",
                     fht::kPsvr2Width, fht::kPsvr2Height);
        std::fprintf(meta, " \"frames_saved\": %d,\n \"seconds\": %d,\n \"save_hz\": %.3f,\n", saved, seconds,
                     save_hz);
        std::fprintf(meta, " \"camera_clock\": \"%s\",\n \"camera_clock_report\": \"%s\",\n",
                     src.camera_clock().c_str(), src.clock_report().c_str());
        std::fprintf(meta, " \"luma\": \"Psvr2Source decode_psvr2_bc4 with PSVR2 Toolkit luma LUT\",\n");
        std::fprintf(meta, " \"pose_source\": \"OpenVR TrackingUniverseStanding (sampled ~1 kHz, interpolated to camera stamp)\",\n");
        std::fprintf(meta, " \"calibration\": {\"loaded\": %s", cal_ok ? "true" : "false");
        if (cal_ok) {
            for (int id = 0; id < 2; ++id) {
                const fht::Psvr2CameraConfig* c = cal.config(static_cast<uint32_t>(id));
                if (!c) continue;
                std::fprintf(meta, ",\n  \"cam%d\": {\"width\": %u, \"height\": %u, \"fx\": %.9g, \"fy\": %.9g, \"cx\": %.9g, \"cy\": %.9g, \"coeffs\": [",
                             id, c->width_px, c->height_px, c->px_mat[0], c->px_mat[4], c->px_mat[2], c->px_mat[5]);
                for (int k = 0; k < 20; ++k) std::fprintf(meta, "%s%.9g", k ? "," : "", c->coeffs[k]);
                std::fprintf(meta, "]}");
            }
            if (have_r_raw) {
                std::fprintf(meta, ",\n  \"r_raw\": [");
                for (int id = 0; id < 2; ++id) {
                    std::fprintf(meta, "%s[", id ? "," : "");
                    for (int k = 0; k < 9; ++k) std::fprintf(meta, "%s%.9g", k ? "," : "", r_raw[id][k]);
                    std::fprintf(meta, "]");
                }
                std::fprintf(meta, "]");
            }
        }
        std::fprintf(meta, "},\n \"notes\": \"Use psvr2_capture_ref.py with the local PSVR2 calibration JSON (or update it from this capture's calibration if this is a different headset).\"\n}\n");
        std::fclose(meta);
    }
    std::printf("saved %d frame pairs to %s (manifest.jsonl, capture_meta.json)\n", saved, out_dir.c_str());
    vr::VR_Shutdown();
    return 0;
}
