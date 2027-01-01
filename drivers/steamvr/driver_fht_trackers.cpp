// SteamVR server driver: eight virtual GenericTrackers driven over local UDP by fht_body3pt.
// Roles: Waist, Chest, LeftFoot, RightFoot, LeftKnee, RightKnee, LeftElbow, RightElbow.
#include <openvr_driver.h>

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>

#ifndef _WIN32
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "common/body_tracker_net.h"

#if defined(_WIN32)
#define FHT_TRACKERS_EXPORT extern "C" __declspec(dllexport)
#else
#define FHT_TRACKERS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kTrackerCount = fht::kTrackerCount;
const char* kSerials[kTrackerCount] = {
    "FHT-BODY-WAIST", "FHT-BODY-CHEST", "FHT-BODY-LFOOT", "FHT-BODY-RFOOT",
    "FHT-BODY-LKNEE", "FHT-BODY-RKNEE", "FHT-BODY-LELBOW", "FHT-BODY-RELBOW",
};
const char* kRoles[kTrackerCount] = {
    "TrackerRole_Waist", "TrackerRole_Chest", "TrackerRole_LeftFoot", "TrackerRole_RightFoot",
    "TrackerRole_LeftKnee", "TrackerRole_RightKnee", "TrackerRole_LeftElbow", "TrackerRole_RightElbow",
};

void logf(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (vr::VRDriverLog()) vr::VRDriverLog()->Log((std::string("[fht_trackers] ") + buf).c_str());
}

vr::HmdMatrix34_t matrix_from_pose(const fht::BodyTrackerPoseNet& p) {
    vr::HmdMatrix34_t m{};
    float w = p.quat[0], x = p.quat[1], y = p.quat[2], z = p.quat[3];
    float n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n > 1e-12f) { w /= n; x /= n; y /= n; z /= n; } else { w = 1; x = y = z = 0; }
    m.m[0][0] = 1 - 2 * (y * y + z * z);
    m.m[0][1] = 2 * (x * y - z * w);
    m.m[0][2] = 2 * (x * z + y * w);
    m.m[1][0] = 2 * (x * y + z * w);
    m.m[1][1] = 1 - 2 * (x * x + z * z);
    m.m[1][2] = 2 * (y * z - x * w);
    m.m[2][0] = 2 * (x * z - y * w);
    m.m[2][1] = 2 * (y * z + x * w);
    m.m[2][2] = 1 - 2 * (x * x + y * y);
    m.m[0][3] = p.pos[0];
    m.m[1][3] = p.pos[1];
    m.m[2][3] = p.pos[2];
    return m;
}

class TrackerDevice : public vr::ITrackedDeviceServerDriver {
public:
    TrackerDevice(int slot, vr::IServerTrackedDeviceProvider* provider) : slot_(slot), provider_(provider) {
        pose_.deviceIsConnected = true;
        pose_.poseIsValid = true;
        pose_.result = vr::TrackingResult_Running_OK;
        pose_.qRotation.w = 1.0f;
        pose_.qWorldFromDriverRotation.w = 1.0f;
        pose_.qDriverFromHeadRotation.w = 1.0f;
        pose_.vecPosition[0] = 0.0f;
        pose_.vecPosition[1] = 1.0f;
        pose_.vecPosition[2] = 0.0f;
    }

    const char* serial() const { return kSerials[slot_]; }

    vr::EVRInitError Activate(uint32_t unObjectId) override {
        device_index_ = unObjectId;
        auto props = vr::VRProperties()->TrackedDeviceToPropertyContainer(device_index_);
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ManufacturerName_String, "UmeFrame");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ModelNumber_String, "UmeFrame Body Tracker");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_RenderModelName_String,
                                              "{htc}/rendermodels/vr_tracker_vive_1_0");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_InputProfilePath_String,
                                              "{fht_trackers}/input/fht_tracker_profile.json");
        // SlimeVR writes the role here; SteamVR applies it on the next restart.
        vr::VRSettings()->SetString(vr::k_pch_Trackers_Section,
                                    (std::string("/devices/fht_trackers/") + kSerials[slot_]).c_str(), kRoles[slot_]);
        logf("Activate %s (index %u) role %s", kSerials[slot_], unObjectId, kRoles[slot_]);
        return vr::VRInitError_None;
    }

    void Deactivate() override { device_index_ = vr::k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char* pchComponentNameAndVersion) override {
        (void)pchComponentNameAndVersion;
        return nullptr;
    }
    void DebugRequest(const char* pchRequest, char* pchResponseBuffer, uint32_t unResponseBufferSize) override {
        (void)pchRequest;
        if (unResponseBufferSize >= 1) pchResponseBuffer[0] = 0;
    }
    vr::DriverPose_t GetPose() override { return pose_; }

    void apply(const fht::BodyTrackerPoseNet& p) {
        pose_.vecPosition[0] = p.pos[0];
        pose_.vecPosition[1] = p.pos[1];
        pose_.vecPosition[2] = p.pos[2];
        pose_.qRotation.w = p.quat[0];
        pose_.qRotation.x = p.quat[1];
        pose_.qRotation.y = p.quat[2];
        pose_.qRotation.z = p.quat[3];
        pose_.poseIsValid = true;
        pose_.deviceIsConnected = true;
        pose_.result = vr::TrackingResult_Running_OK;
        send();
    }
    void send() {
        if (device_index_ != vr::k_unTrackedDeviceIndexInvalid && vr::VRServerDriverHost())
            vr::VRServerDriverHost()->TrackedDevicePoseUpdated(device_index_, pose_, sizeof(vr::DriverPose_t));
    }
    bool active() const { return device_index_ != vr::k_unTrackedDeviceIndexInvalid; }

private:
    int slot_ = 0;
    vr::IServerTrackedDeviceProvider* provider_ = nullptr;
    uint32_t device_index_ = vr::k_unTrackedDeviceIndexInvalid;
    vr::DriverPose_t pose_{};
};

class TrackerProvider : public vr::IServerTrackedDeviceProvider {
public:
    vr::EVRInitError Init(vr::IVRDriverContext* pDriverContext) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(pDriverContext);
        for (int i = 0; i < kTrackerCount; ++i) {
            devices_[i] = std::make_unique<TrackerDevice>(i, this);
            if (!vr::VRServerDriverHost()->TrackedDeviceAdded(kSerials[i], vr::TrackedDeviceClass_GenericTracker,
                                                              devices_[i].get())) {
                logf("TrackedDeviceAdded failed for %s", kSerials[i]);
            } else {
                logf("added %s (%s)", kSerials[i], kRoles[i]);
            }
        }
#ifndef _WIN32
        sock_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (sock_ >= 0) {
            int yes = 1;
            ::setsockopt(sock_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            int flags = ::fcntl(sock_, F_GETFL, 0);
            if (flags >= 0) ::fcntl(sock_, F_SETFL, flags | O_NONBLOCK);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(fht::kBodyTrackerUdpPort);
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (::bind(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                logf("UDP bind failed on port %u: %s", fht::kBodyTrackerUdpPort, std::strerror(errno));
                ::close(sock_);
                sock_ = -1;
            } else {
                logf("listening on UDP 127.0.0.1:%u", fht::kBodyTrackerUdpPort);
            }
        } else {
            logf("UDP socket failed");
        }
#endif
        return vr::VRInitError_None;
    }

    void Cleanup() override {
#ifndef _WIN32
        if (sock_ >= 0) { ::close(sock_); sock_ = -1; }
#endif
        for (auto& d : devices_) d.reset();
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }

    void RunFrame() override {
#ifndef _WIN32
        if (sock_ >= 0) {
            for (;;) {
                fht::BodyTrackerPacket pkt{};
                ssize_t n = ::recv(sock_, &pkt, sizeof(pkt), 0);
                if (n < 0) break;
                if (n != static_cast<ssize_t>(sizeof(pkt)) || pkt.magic != fht::kBodyTrackerMagic) continue;
                for (int i = 0; i < kTrackerCount; ++i) {
                    if (devices_[i]) devices_[i]->apply(pkt.pose[i]);
                }
                packets_++;
            }
        }
#endif
        for (int i = 0; i < kTrackerCount; ++i) {
            if (devices_[i] && devices_[i]->active()) devices_[i]->send();
        }
        auto now = std::chrono::steady_clock::now();
        if (now - last_log_ > std::chrono::seconds(5)) {
            last_log_ = now;
            logf("packets %llu", static_cast<unsigned long long>(packets_));
        }
    }

    const char* const* GetInterfaceVersions() override { return vr::k_InterfaceVersions; }
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}

private:
    std::array<std::unique_ptr<TrackerDevice>, kTrackerCount> devices_;
    int sock_ = -1;
    uint64_t packets_ = 0;
    std::chrono::steady_clock::time_point last_log_ = std::chrono::steady_clock::now();
};

TrackerProvider g_provider;

}  // namespace

FHT_TRACKERS_EXPORT void* HmdDriverFactory(const char* interface_name, int* return_code) {
    if (std::strcmp(interface_name, vr::IServerTrackedDeviceProvider_Version) == 0) {
        return &g_provider;
    }
    if (return_code) *return_code = vr::VRInitError_Init_InterfaceNotFound;
    return nullptr;
}
