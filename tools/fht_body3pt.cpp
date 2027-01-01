// fht_body3pt: runs Meta's 3-point/IOBT body pose models (FBS_3PT/FBS_IOBT) on PSVR2/SteamVR poses.
// Loads the decoded model file (exported by docs/meta_runtime/tools/body_3pt) and prints contact/pose predictions.
// Run while SteamVR is running with controllers tracked:
//   fht_body3pt --model body_3pt.ufb3 [--seconds 10] [--stride N] [--log out.csv]
// Offline smoke test without SteamVR:
//   fht_body3pt --model body_3pt.ufb3 --synthetic
#include <openvr.h>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

#include "backends/body3pt/body3pt.h"
#include "backends/body3pt/body3pt_fk.h"
#include "backends/body3pt/body3pt_features.h"
#include "common/body_tracker_net.h"
#include "fht/math.h"

namespace {

const char* kDefaultModelRel = ".local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3";
const char* kDefaultSkelRel = ".local/share/frame-hand-tracking/models/body3pt/body_3pt.skel.json";

fht::Pose pose_of_matrix(const vr::HmdMatrix34_t& m) {
    return {{m.m[0][3], m.m[1][3], m.m[2][3]},
            fht::quat_from_basis({m.m[0][0], m.m[1][0], m.m[2][0]}, {m.m[0][1], m.m[1][1], m.m[2][1]},
                                 {m.m[0][2], m.m[1][2], m.m[2][2]})};
}

void openvr_pose_to_feature(const vr::HmdMatrix34_t& m, const fht::Mat3& local_pre, const fht::Quat& q_s,
                            const fht::Vec3& t_s, float out[9]) {
    fht::body3pt_pose_to_feature(pose_of_matrix(m), local_pre, q_s, t_s, out);
}

void raw_pose_to_feature(const vr::HmdMatrix34_t& m, float out[9]) {
    fht::body3pt_raw_pose_to_feature(pose_of_matrix(m), out);
}

void synthetic_feature(int joint, float t, float out[9]) {
    // joint 0=head, 1=right wrist, 2=left wrist; units cm, OpenXR-style x right, y up, -z forward.
    float tx, ty, tz, yaw;
    if (joint == 0) {
        tx = 10.0f * std::sin(t * 0.05f);
        ty = 139.0f + 2.0f * std::sin(t * 0.1f);
        tz = 5.0f * std::cos(t * 0.07f);
        yaw = 0.1f * std::sin(t * 0.05f);
    } else {
        float side = (joint == 1) ? -1.0f : 1.0f;
        tx = side * 20.0f + 5.0f * std::sin(t * 0.08f);
        ty = 101.0f + 6.0f * std::sin(t * 0.11f);
        tz = -30.0f + 8.0f * std::cos(t * 0.06f);
        yaw = side * 0.2f + 0.1f * std::sin(t * 0.09f);
    }
    float qw = std::cos(yaw * 0.5f), qy = std::sin(yaw * 0.5f);
    fht::body3pt_joint_features(tx, ty, tz, 0.0f, qy, 0.0f, qw, out);
}

// FBS_IOBT expects 9 joints: head, R shoulder/arm/forearm/wrist, L shoulder/arm/forearm/wrist.
void synthetic_feature_iobt(int joint, float t, float out[9]) {
    if (joint == 0) { synthetic_feature(0, t, out); return; }
    if (joint == 4) { synthetic_feature(1, t, out); return; }
    if (joint == 8) { synthetic_feature(2, t, out); return; }
    float head[9], rw[9], lw[9];
    synthetic_feature(0, t, head);
    synthetic_feature(1, t, rw);
    synthetic_feature(2, t, lw);
    bool right = joint < 4;
    const float* wrist = right ? rw : lw;
    float sh[3] = {head[0] + (right ? -17.0f : 17.0f), head[1] - 14.0f, head[2] + 0.0f};
    float frac = (joint == 1 || joint == 5) ? 0.0f : (joint == 2 || joint == 6) ? 0.35f : 0.70f;
    float tx = sh[0] + frac * (wrist[0] - sh[0]);
    float ty = sh[1] + frac * (wrist[1] - sh[1]);
    float tz = sh[2] + frac * (wrist[2] - sh[2]);
    // Intermediate joints' rotations are masked out by the runtime; supply identity 6D.
    fht::body3pt_joint_features(tx, ty, tz, 0.0f, 0.0f, 0.0f, 1.0f, out);
}

struct Controllers {
    vr::TrackedDeviceIndex_t left = vr::k_unTrackedDeviceIndexInvalid;
    vr::TrackedDeviceIndex_t right = vr::k_unTrackedDeviceIndexInvalid;
};

bool find_controllers(vr::IVRSystem* sys, Controllers& c) {
    Controllers found;
    for (vr::TrackedDeviceIndex_t i = 1; i < vr::k_unMaxTrackedDeviceCount; ++i) {
        if (sys->GetTrackedDeviceClass(i) != vr::TrackedDeviceClass_Controller) continue;
        char serial[96] = "";
        sys->GetStringTrackedDeviceProperty(i, vr::Prop_SerialNumber_String, serial, sizeof(serial));
        if (std::strncmp(serial, "FHT-HAND", 8) == 0) continue;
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
            char type[96] = "", model[96] = "";
            sys->GetStringTrackedDeviceProperty(i, vr::Prop_ControllerType_String, type, sizeof(type));
            sys->GetStringTrackedDeviceProperty(i, vr::Prop_ModelNumber_String, model, sizeof(model));
            std::string n = std::string(type) + " " + model + " " + serial;
            for (auto& ch : n) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (n.find("left") != std::string::npos) side = 0;
            else if (n.find("right") != std::string::npos) side = 1;
        }
        if (side == 0) found.left = i;
        if (side == 1) found.right = i;
    }
    bool changed = found.left != c.left || found.right != c.right;
    c = found;
    return changed;
}

void print_result(const fht::Body3PTResult& r) {
    std::printf("contact %.3f %.3f %.3f %.3f  hip %.3f  root_t (%+.1f %+.1f %+.1f)  root_r6 (%+.2f %+.2f %+.2f %+.2f %+.2f %+.2f)\n",
                r.contact_classif[0], r.contact_classif[1], r.contact_classif[2], r.contact_classif[3],
                r.contact_classif_hip, r.pose[0], r.pose[1], r.pose[2], r.pose[3], r.pose[4], r.pose[5],
                r.pose[6], r.pose[7], r.pose[8]);
}

void write_csv_row(FILE* f, double t, const fht::Body3PTResult& r) {
    if (!f) return;
    std::fprintf(f, "%.4f", t);
    for (float v : r.contact_classif) std::fprintf(f, ",%.6f", v);
    std::fprintf(f, ",%.6f", r.contact_classif_hip);
    for (float v : r.pose) std::fprintf(f, ",%.6f", v);
    std::fprintf(f, "\n");
}

fht::Quat quat_of_matrix(const vr::HmdMatrix34_t& m) {
    return fht::quat_from_basis({m.m[0][0], m.m[1][0], m.m[2][0]},
                                {m.m[0][1], m.m[1][1], m.m[2][1]},
                                {m.m[0][2], m.m[1][2], m.m[2][2]});
}

fht::Vec3 pos_of_matrix(const vr::HmdMatrix34_t& m) {
    return {m.m[0][3], m.m[1][3], m.m[2][3]};
}

// Converts a tracker pose from SteamVR's Standing universe into RawAndUncalibrated,
// which is the universe server drivers submit poses in.
void standing_to_raw(const fht::Quat& q_rs, const fht::Vec3& t_rs, fht::Body3PTTrackerPose& p) {
    fht::Body3PTUniverse u{q_rs, t_rs, true};
    fht::Pose raw = fht::body3pt_standing_to_raw(u, {{p.pos[0], p.pos[1], p.pos[2]},
                                                     {p.quat[0], p.quat[1], p.quat[2], p.quat[3]}});
    p.pos[0] = raw.position.x;
    p.pos[1] = raw.position.y;
    p.pos[2] = raw.position.z;
    p.quat[0] = raw.orientation.w;
    p.quat[1] = raw.orientation.x;
    p.quat[2] = raw.orientation.y;
    p.quat[3] = raw.orientation.z;
}

bool send_tracker_udp(int fd, const sockaddr_in& addr, uint32_t& seq, const fht::Body3PTTrackerPose tp[8],
                      uint64_t time_us) {
    if (fd < 0) return false;
    fht::BodyTrackerPacket pkt{};
    pkt.magic = fht::kBodyTrackerMagic;
    pkt.seq = seq++;
    pkt.time_us = time_us;
    for (int ti = 0; ti < fht::kTrackerCount; ++ti) {
        for (int k = 0; k < 3; ++k) pkt.pose[ti].pos[k] = tp[ti].pos[k];
        for (int k = 0; k < 4; ++k) pkt.pose[ti].quat[k] = tp[ti].quat[k];
    }
    ssize_t sent = sendto(fd, reinterpret_cast<const char*>(&pkt), sizeof(pkt), 0,
                          reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    return sent == static_cast<ssize_t>(sizeof(pkt));
}

int run_synthetic(fht::Body3PTModel& model, int stride, int frames, FILE* log, fht::Body3PTSkeleton* skeleton,
                  int udp_fd, const sockaddr_in* udp_addr, vr::IVRSystem* vr_sys) {
    fht::Body3PTTracker tracker;
    tracker.init(&model, stride);
    int runs = 0;
    std::string err;
    fht::Body3PTExtrapolator extrap;
    uint32_t seq = 0;
    const bool send_trackers = skeleton != nullptr && udp_fd >= 0 && udp_addr != nullptr;
    const int nfeat = model.n_features();
    const int njoints = model.n_joints();
    if (nfeat != 27 && nfeat != 81) {
        std::printf("unsupported model feature count %d\n", nfeat);
        return 1;
    }
    std::vector<float> feat_buf(static_cast<size_t>(nfeat));
    for (int i = 0; i < frames; ++i) {
        float t = static_cast<float>(i);
        float* feat = feat_buf.data();
        if (nfeat == 27) {
            for (int j = 0; j < 3; ++j) synthetic_feature(j, t, feat + j * 9);
        } else {
            for (int j = 0; j < njoints; ++j) synthetic_feature_iobt(j, t, feat + j * 9);
        }
        fht::Body3PTResult out;
        bool ran = tracker.push(feat, out, err);
        if (!err.empty()) {
            std::printf("run error: %s\n", err.c_str());
            return 1;
        }
        double tt = i / 60.0;
        if (ran) extrap.push(tt, out);
        if (send_trackers && (i % 2 == 0) && extrap.has_output()) {
            fht::Body3PTResult pred = extrap.predict(tt);
            fht::Body3PTTrackerPose tp[8];
            std::string terr;
            if (skeleton->tracker_poses(pred.pose, feat[0], feat[2], tp, terr)) {
                if (vr_sys) {
                    std::vector<vr::TrackedDevicePose_t> ps(vr::k_unMaxTrackedDeviceCount), pr(vr::k_unMaxTrackedDeviceCount);
                    vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0.0f, ps.data(), ps.size());
                    vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseRawAndUncalibrated, 0.0f, pr.data(), pr.size());
                    if (ps[vr::k_unTrackedDeviceIndex_Hmd].bPoseIsValid && pr[vr::k_unTrackedDeviceIndex_Hmd].bPoseIsValid) {
                        fht::Quat q_sh = quat_of_matrix(ps[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Quat q_rh = quat_of_matrix(pr[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Vec3 p_sh = pos_of_matrix(ps[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Vec3 p_rh = pos_of_matrix(pr[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Quat q_rs = q_rh * fht::conjugate(q_sh);
                        fht::Vec3 t_rs = p_rh - fht::rotate(q_rs, p_sh);
                        for (int ti = 0; ti < fht::kTrackerCount; ++ti) standing_to_raw(q_rs, t_rs, tp[ti]);
                    }
                }
                uint64_t tus = static_cast<uint64_t>(tt * 1e6);
                send_tracker_udp(udp_fd, *udp_addr, seq, tp, tus);
            }
        }
        if (ran) {
            ++runs;
            if (runs == 1 || runs % 30 == 0) {
                std::printf("frame %d: ", i);
                print_result(out);
            }
            write_csv_row(log, i / 72.0, out);
        }
        if (send_trackers) std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    std::printf("synthetic: %d frames, %d model runs, stride %d\n", frames, runs, stride);
    return 0;
}

int run_replay(fht::Body3PTModel& model, int stride, const std::string& replay_path, const std::string& fk_path,
               FILE* log, fht::Body3PTSkeleton* skeleton, double fps) {
    FILE* rf = std::fopen(replay_path.c_str(), "rb");
    if (!rf) {
        std::printf("cannot open replay file %s\n", replay_path.c_str());
        return 1;
    }
    FILE* fkf = nullptr;
    if (!fk_path.empty()) {
        fkf = std::fopen(fk_path.c_str(), "w");
        if (!fkf) {
            std::printf("cannot open FK csv %s\n", fk_path.c_str());
            std::fclose(rf);
            return 1;
        }
        std::fprintf(fkf, "t");
        for (int ti = 0; ti < fht::kTrackerCount; ++ti)
            std::fprintf(fkf, ",x%d,y%d,z%d,qw%d,qx%d,qy%d,qz%d", ti, ti, ti, ti, ti, ti, ti);
        std::fprintf(fkf, "\n");
        std::fflush(fkf);
    }
    const int nfeat = model.n_features();
    if (nfeat != 27 && nfeat != 81) {
        std::printf("unsupported model feature count %d\n", nfeat);
        std::fclose(rf);
        if (fkf) std::fclose(fkf);
        return 1;
    }
    if (stride <= 0) stride = 1;
    fht::Body3PTTracker tracker;
    tracker.init(&model, stride);
    std::vector<float> feat(static_cast<size_t>(nfeat));
    std::string err;
    int frames = 0, runs = 0;
    while (true) {
        size_t got = std::fread(feat.data(), sizeof(float), static_cast<size_t>(nfeat), rf);
        if (got != static_cast<size_t>(nfeat)) break;
        fht::Body3PTResult out;
        bool ran = tracker.push(feat.data(), out, err);
        if (!err.empty()) {
            std::printf("run error: %s\n", err.c_str());
            break;
        }
        double t = frames / (fps > 0 ? fps : 30.0);
        if (ran) {
            ++runs;
            write_csv_row(log, t, out);
            if (fkf && skeleton) {
                fht::Body3PTTrackerPose tp[8];
                std::string terr;
                if (skeleton->tracker_poses(out.pose, feat[0], feat[2], tp, terr)) {
                    std::fprintf(fkf, "%.4f", t);
                    for (int ti = 0; ti < fht::kTrackerCount; ++ti) {
                        std::fprintf(fkf, ",%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f", tp[ti].pos[0], tp[ti].pos[1], tp[ti].pos[2],
                                     tp[ti].quat[0], tp[ti].quat[1], tp[ti].quat[2], tp[ti].quat[3]);
                    }
                    std::fprintf(fkf, "\n");
                    std::fflush(fkf);
                } else {
                    std::printf("tracker FK error: %s\n", terr.c_str());
                }
            }
        }
        ++frames;
    }
    std::printf("replay: %d frames, %d model runs, stride %d\n", frames, runs, stride);
    std::fclose(rf);
    if (fkf) std::fclose(fkf);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_path;
    std::string log_path;
    std::string frames_path;
    std::string input_path;
    std::string skel_path;
    std::string replay_path;
    std::string fk_path;
    double replay_fps = 30.0;
    int seconds = 10;
    int stride = 0;
    bool synthetic = false;
    bool interp = false;
    bool trackers = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atoi(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) stride = std::atoi(argv[++i]);
        else if (a == "--log" && i + 1 < argc) log_path = argv[++i];
        else if (a == "--log-frames" && i + 1 < argc) frames_path = argv[++i];
        else if (a == "--log-input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--replay" && i + 1 < argc) replay_path = argv[++i];
        else if (a == "--fk-csv" && i + 1 < argc) fk_path = argv[++i];
        else if (a == "--fps" && i + 1 < argc) replay_fps = std::atof(argv[++i]);
        else if (a == "--synthetic") synthetic = true;
        else if (a == "--interp") interp = true;
        else if (a == "--trackers") trackers = true;
        else if (a == "--skel" && i + 1 < argc) skel_path = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s --model <body_3pt.ufb3|body_iobt.ufb3> [--seconds N] [--stride N] [--interp] [--trackers] [--skel file.json] [--log file.csv] [--log-frames file.bin] [--log-input file.bin] [--replay file.bin] [--fk-csv file.csv] [--fps N] [--synthetic]\n",
                        argv[0]);
            return 0;
        } else {
            std::printf("unknown argument: %s\n", a.c_str());
            return 1;
        }
    }
    if (model_path.empty()) {
        const char* home = std::getenv("HOME");
        model_path = std::string(home ? home : ".") + "/" + kDefaultModelRel;
    }
    if (skel_path.empty()) {
        const char* home = std::getenv("HOME");
        skel_path = std::string(home ? home : ".") + "/" + kDefaultSkelRel;
    }
    if (trackers) interp = true;
    fht::Body3PTModel model;
    std::string err;
    if (!model.load(model_path, err)) {
        std::printf("failed to load model %s: %s\n", model_path.c_str(), err.c_str());
        return 1;
    }
    fht::Body3PTSkeleton skeleton;
    if ((trackers || !fk_path.empty()) && !skeleton.load(skel_path, err)) {
        std::printf("failed to load skeleton %s: %s\n", skel_path.c_str(), err.c_str());
        return 1;
    }
    FILE* log = nullptr;
    if (!log_path.empty()) {
        log = std::fopen(log_path.c_str(), "w");
        if (!log) {
            std::printf("cannot open log %s\n", log_path.c_str());
            return 1;
        }
        std::fprintf(log, "t,c0,c1,c2,c3,hip");
        for (int i = 0; i < 69; ++i) std::fprintf(log, ",p%d", i);
        std::fprintf(log, "\n");
    }
    FILE* frames_file = nullptr;
    if (!frames_path.empty()) {
        frames_file = std::fopen(frames_path.c_str(), "wb");
        if (!frames_file) {
            std::printf("cannot open frames log %s\n", frames_path.c_str());
            return 1;
        }
    }
    FILE* input_file = nullptr;
    if (!input_path.empty()) {
        input_file = std::fopen(input_path.c_str(), "wb");
        if (!input_file) {
            std::printf("cannot open input log %s\n", input_path.c_str());
            if (log) std::fclose(log);
            if (frames_file) std::fclose(frames_file);
            return 1;
        }
    }
    int udp_fd = -1;
    sockaddr_in udp_addr{};
    if (trackers) {
        udp_fd = static_cast<int>(socket(AF_INET, SOCK_DGRAM, 0));
        if (udp_fd < 0) {
            std::printf("cannot create tracker UDP socket\n");
            if (log) std::fclose(log);
            return 1;
        }
        udp_addr.sin_family = AF_INET;
        udp_addr.sin_port = htons(fht::kBodyTrackerUdpPort);
        inet_pton(AF_INET, "127.0.0.1", &udp_addr.sin_addr);
        std::printf("trackers: UDP 127.0.0.1:%u (8 virtual generic trackers)\n", fht::kBodyTrackerUdpPort);
    }
    if (synthetic) {
        vr::IVRSystem* syn_sys = nullptr;
        if (trackers) {
            vr::EVRInitError se = vr::VRInitError_None;
            syn_sys = vr::VR_Init(&se, vr::VRApplication_Background);
            if (!syn_sys) syn_sys = nullptr;
        }
        int rc = run_synthetic(model, stride > 0 ? stride : 2, 180, log, trackers ? &skeleton : nullptr, udp_fd,
                               trackers ? &udp_addr : nullptr, syn_sys);
        if (syn_sys) vr::VR_Shutdown();
        if (udp_fd >= 0) close(udp_fd);
        if (log) std::fclose(log);
        return rc;
    }
    if (!replay_path.empty()) {
        int rc = run_replay(model, stride > 0 ? stride : 1, replay_path, fk_path, log,
                            fk_path.empty() ? nullptr : &skeleton, replay_fps);
        if (log) std::fclose(log);
        return rc;
    }

    vr::EVRInitError ie = vr::VRInitError_None;
    vr::IVRSystem* sys = vr::VR_Init(&ie, vr::VRApplication_Background);
    if (!sys) {
        std::printf("Couldn't connect to SteamVR: %s\n", vr::VR_GetVRInitErrorAsEnglishDescription(ie));
        if (log) std::fclose(log);
        return 1;
    }
    vr::IVRSystem* vr_sys = vr::VRSystem();
    float rate = vr_sys->GetFloatTrackedDeviceProperty(vr::k_unTrackedDeviceIndex_Hmd,
                                                       vr::Prop_DisplayFrequency_Float, nullptr);
    if (!(rate >= 20.0f && rate <= 240.0f)) rate = 90.0f;
    if (stride <= 0) {
        int skip = static_cast<int>(std::floor(rate / 36.0f - 0.3f));
        stride = 1 + std::max(0, skip);
    }
    std::printf("SteamVR connected: %.1f Hz, stride %d (%.1f Hz model), model %s\n", rate, stride,
                rate / stride, model_path.c_str());

    Controllers ctl;
    find_controllers(vr_sys, ctl);
    std::vector<vr::TrackedDevicePose_t> poses(vr::k_unMaxTrackedDeviceCount);
    std::vector<vr::TrackedDevicePose_t> raw_poses(vr::k_unMaxTrackedDeviceCount);
    fht::Body3PTTracker tracker;
    tracker.init(&model, stride);
    fht::Body3PTExtrapolator extrap;
    int out_stride = interp ? std::max(1, static_cast<int>(std::lround(rate / 60.0))) : 1;
    if (interp) {
        std::printf("motion-vector output: every %d frame(s), ~%.1f Hz\n", out_stride, rate / out_stride);
    }
    uint32_t tracker_seq = 0;
    bool have_last[3] = {false, false, false};
    vr::HmdMatrix34_t last_m[3] = {};
    int runs = 0, frames = 0, misses = 0;
    auto start = std::chrono::steady_clock::now();
    bool started = false;
    auto next = start;
    auto next_scan = start;
    auto next_print = start;
    const double period = 1.0 / static_cast<double>(rate);
    double last_print_t = -1.0;
    while (!started || seconds <= 0 ||
           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
        auto now = std::chrono::steady_clock::now();
        if (now < next) {
            std::this_thread::sleep_until(next);
            now = std::chrono::steady_clock::now();
        }
        next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(period));
        if (next < now) next = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(period));
        if (now >= next_scan) {
            next_scan = now + std::chrono::seconds(2);
            if (find_controllers(vr_sys, ctl)) {
                std::printf("controllers: left %u right %u\n", ctl.left, ctl.right);
            }
        }
        vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0.0f, poses.data(),
                                                vr::k_unMaxTrackedDeviceCount);
        if (trackers) {
            vr_sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseRawAndUncalibrated, 0.0f, raw_poses.data(),
                                                    vr::k_unMaxTrackedDeviceCount);
        }
        const vr::TrackedDevicePose_t& hp = poses[vr::k_unTrackedDeviceIndex_Hmd];
        bool ok = hp.bPoseIsValid;
        if (ok) {
            last_m[0] = hp.mDeviceToAbsoluteTracking;
            have_last[0] = true;
        }
        vr::TrackedDeviceIndex_t idx[2] = {ctl.right, ctl.left};
        for (int s = 0; s < 2; ++s) {
            if (idx[s] < vr::k_unMaxTrackedDeviceCount && poses[idx[s]].bPoseIsValid) {
                last_m[1 + s] = poses[idx[s]].mDeviceToAbsoluteTracking;
                have_last[1 + s] = true;
            }
        }
        if (!ok || !have_last[0] || !have_last[1] || !have_last[2]) {
            ++misses;
            if (misses % 60 == 1) {
                std::printf("waiting for head/controllers (head %d, right %d, left %d)...\n",
                            have_last[0] ? 1 : 0, have_last[1] ? 1 : 0, have_last[2] ? 1 : 0);
            }
            continue;
        }
        if (!started) {
            start = std::chrono::steady_clock::now();
            next = start;
            started = true;
            std::printf("capture timer started\n");
        }
        const int nfeat = model.n_features();
        const int njoints = model.n_joints();
        if (nfeat != 27 && nfeat != 81) {
            std::printf("unsupported model feature count %d\n", nfeat);
            break;
        }
        std::vector<float> feat_buf(static_cast<size_t>(nfeat), 0.0f);
        float* feat = feat_buf.data();
        fht::body3pt_build_features(pose_of_matrix(last_m[0]), pose_of_matrix(last_m[1]),
                                    pose_of_matrix(last_m[2]), nfeat, feat);
        if (nfeat != 27) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::printf("IOBT live input: shoulders/arms/forearms are interpolated approximations\n");
            }
        }
        if (frames_file) {
            float raw_feat[27];
            for (int j = 0; j < 3; ++j) raw_pose_to_feature(last_m[j], raw_feat + j * 9);
            std::fwrite(raw_feat, sizeof(float), 27, frames_file);
        }
        if (input_file) std::fwrite(feat, sizeof(float), nfeat, input_file);
        fht::Body3PTResult out;
        bool ran = tracker.push(feat, out, err);
        ++frames;
        if (!err.empty()) {
            std::printf("run error: %s\n", err.c_str());
            break;
        }
        double t = std::chrono::duration<double>(now - start).count();
        bool emit = false;
        fht::Body3PTResult emit_out;
        if (ran) {
            ++runs;
            extrap.push(t, out);
            if (!interp || frames % out_stride == 0) {
                emit = true;
                emit_out = interp ? extrap.predict(t) : out;
            }
        } else if (interp && extrap.has_output() && frames % out_stride == 0) {
            emit = true;
            emit_out = extrap.predict(t);
        }
        if (emit) {
            if (trackers) {
                fht::Body3PTTrackerPose tp[8];
                std::string terr;
                if (skeleton.tracker_poses(emit_out.pose, feat[0], feat[2], tp, terr)) {
                    if (raw_poses[vr::k_unTrackedDeviceIndex_Hmd].bPoseIsValid &&
                        poses[vr::k_unTrackedDeviceIndex_Hmd].bPoseIsValid) {
                        fht::Quat q_sh = quat_of_matrix(poses[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Quat q_rh = quat_of_matrix(raw_poses[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Vec3 p_sh = pos_of_matrix(poses[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Vec3 p_rh = pos_of_matrix(raw_poses[vr::k_unTrackedDeviceIndex_Hmd].mDeviceToAbsoluteTracking);
                        fht::Quat q_rs = q_rh * fht::conjugate(q_sh);
                        fht::Vec3 t_rs = p_rh - fht::rotate(q_rs, p_sh);
                        for (int ti = 0; ti < fht::kTrackerCount; ++ti) standing_to_raw(q_rs, t_rs, tp[ti]);
                    }
                    uint64_t tus = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count());
                    send_tracker_udp(udp_fd, udp_addr, tracker_seq, tp, tus);
                } else {
                    std::printf("tracker FK error: %s\n", terr.c_str());
                }
            }
            write_csv_row(log, t, emit_out);
            if (t - last_print_t >= 0.5) {
                last_print_t = t;
                std::printf("t=%.2fs%s ", t, ran ? "" : " (mv)");
                print_result(emit_out);
                std::printf("  poses cm: head (%+.1f %+.1f %+.1f) right (%+.1f %+.1f %+.1f) left (%+.1f %+.1f %+.1f)\n",
                            last_m[0].m[0][3] * 100, last_m[0].m[1][3] * 100, last_m[0].m[2][3] * 100,
                            last_m[1].m[0][3] * 100, last_m[1].m[1][3] * 100, last_m[1].m[2][3] * 100,
                            last_m[2].m[0][3] * 100, last_m[2].m[1][3] * 100, last_m[2].m[2][3] * 100);
            }
        }
    }
    double secs = started ? std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() : 0.0;
    std::printf("done: %.1f s, %d frames, %d model runs (%.1f Hz), %d pose misses\n", secs, frames, runs,
                secs > 0 ? runs / secs : 0.0, misses);
    vr::VR_Shutdown();
    if (udp_fd >= 0) close(udp_fd);
    if (log) std::fclose(log);
    if (frames_file) std::fclose(frames_file);
    if (input_file) std::fclose(input_file);
    return 0;
}
