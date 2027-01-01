// PSVR2 camera source: reads the two tracking cameras (1024x1016 BC4, 1016x1016 after the crop) from the PSVR2
// Toolkit's shared memory ("SHARE_VRT2_WIN"), the same feed the toolkit's Unity play-area setup uses. Linux/POSIX
// shared memory; the toolkit's CrossIPC uses shm_open even under Wine/Proton.
#pragma once
#include <pthread.h>
#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "common/psvr2_camera.h"
#include "daemon/camera_source.h"

namespace fht {

class Psvr2Source : public CameraSource {
public:
    Psvr2Source() = default;
    ~Psvr2Source() override;
    Psvr2Source(const Psvr2Source&) = delete;
    Psvr2Source& operator=(const Psvr2Source&) = delete;

    // Attach to the shared memory and its mutexes. False (with a reason) while SteamVR/PSVR2 isn't running.
    bool try_attach(std::string& error);
    bool attached() const { return base_ != nullptr; }
    // Reads the camera calibration (0x50c block) and rotation block (0xd0c). False until the driver has filled them.
    bool load_calibration(Psvr2Calibration& cal, float r_raw[2][9], bool& have_r_raw, std::string& error);

    bool poll(int timeout_ms, const std::function<void(const TapFrame&)>& on_frame) override;
    bool connected() const override { return base_ != nullptr; }
    uint64_t connection_generation() const override { return generation_; }
    const std::string& camera_clock() const override { return clock_name_; }
    std::string clock_report() override;
    int clock_realigns() const override { return realigns_; }
    void reset_alignment() override;

    // Camera 0's pose in tracking space (OpenVR axes) from the latest image slot's tracking data.
    Pose last_camera_pose() const { return last_pose_; }
    bool last_camera_pose_valid() const { return last_pose_valid_; }
    Psvr2ImageHeader last_header() const { return last_header_; }
    uint64_t frames() const { return frames_; }

private:
    struct SharedMutex {
        int fd = -1;
        pthread_mutex_t* m = nullptr;
        ~SharedMutex() { close(); }
        bool open(const char* name);
        void close();
        bool lock();
        void unlock();
    };

    void detach();
    bool same_shm();
    void open_event(const char* name);
    void close_event();
    void set_event();
    void keepalive(int64_t now_ns);
    int64_t frame_timestamp(uint32_t hdr_ts_us, int64_t arrival_ns);
    void deliver(const std::function<void(const TapFrame&)>& on_frame, int node, uint32_t seq, int64_t ts);

    uint8_t* base_ = nullptr;
    int shm_fd_ = -1;
    ino_t ino_ = 0;
    dev_t dev_ = 0;
    SharedMutex image_mtx_, common_mtx_, calib_mtx_;
    int ev_fd_ = -1;
    uint32_t* ev_state_ = nullptr;

    bool have_seq_ = false;
    uint32_t last_seq_ = 0;
    uint64_t generation_ = 0;
    int64_t last_keepalive_ns_ = 0;
    int64_t last_identity_check_ns_ = 0;
    uint64_t frames_ = 0;

    std::vector<uint8_t> bc4_[2];
    std::vector<uint8_t> luma_[2];
    uint8_t lut_[256] = {};
    uint8_t header_[kPsvr2ImageHeaderSize] = {};
    uint8_t tracking_[56] = {};
    Pose last_pose_{};
    bool last_pose_valid_ = false;
    Psvr2ImageHeader last_header_{};
    bool warned_header_ = false;

    // Timestamp alignment (the PSVR2 image header stamp is the headset's clock, not ours).
    bool clk_have_ = false;
    int64_t clk_min_ = 0, clk_cur_ = 0, clk_prev_ = 0, clk_block_ = 0;
    int64_t clk_sum_ = 0;
    int clk_n_ = 0;
    int realigns_ = 0;
    std::string clock_name_;
};

}  // namespace fht
