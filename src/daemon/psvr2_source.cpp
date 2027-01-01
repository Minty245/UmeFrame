#include "daemon/psvr2_source.h"

#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace fht {

namespace {

int64_t mono_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<int64_t>(t.tv_sec) * 1'000'000'000LL + t.tv_nsec;
}

}  // namespace

Psvr2Source::~Psvr2Source() { detach(); }

bool Psvr2Source::SharedMutex::open(const char* name) {
    close();
    int f = shm_open(name, O_RDWR | O_CLOEXEC, 0);
    if (f < 0) return false;
    struct stat st {};
    if (fstat(f, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(pthread_mutex_t))) {
        ::close(f);
        return false;
    }
    void* p = mmap(nullptr, sizeof(pthread_mutex_t), PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
    if (p == MAP_FAILED) {
        ::close(f);
        return false;
    }
    fd = f;
    m = static_cast<pthread_mutex_t*>(p);
    return true;
}

void Psvr2Source::SharedMutex::close() {
    if (m) munmap(m, sizeof(pthread_mutex_t));
    m = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
}

bool Psvr2Source::SharedMutex::lock() {
    if (!m) return false;
    int r = pthread_mutex_lock(m);
    if (r == EOWNERDEAD) {
        pthread_mutex_consistent(m);
        return true;
    }
    return r == 0;
}

void Psvr2Source::SharedMutex::unlock() {
    if (m) pthread_mutex_unlock(m);
}

void Psvr2Source::open_event(const char* name) {
    close_event();
    int f = shm_open(name, O_RDWR | O_CLOEXEC, 0);
    if (f < 0) return;
    struct stat st {};
    if (fstat(f, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(uint32_t))) {
        ::close(f);
        return;
    }
    void* p = mmap(nullptr, sizeof(uint32_t), PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
    if (p == MAP_FAILED) {
        ::close(f);
        return;
    }
    ev_fd_ = f;
    ev_state_ = static_cast<uint32_t*>(p);
}

void Psvr2Source::close_event() {
    if (ev_state_) munmap(ev_state_, sizeof(uint32_t));
    ev_state_ = nullptr;
    if (ev_fd_ >= 0) ::close(ev_fd_);
    ev_fd_ = -1;
}

void Psvr2Source::set_event() {
    if (!ev_state_) return;
    __atomic_store_n(ev_state_, 1u, __ATOMIC_RELEASE);
    syscall(SYS_futex, ev_state_, FUTEX_WAKE, 0x7fffffff, nullptr, nullptr, 0);
}

void Psvr2Source::detach() {
    image_mtx_.close();
    common_mtx_.close();
    calib_mtx_.close();
    close_event();
    if (base_) munmap(base_, kPsvr2ShmSize);
    base_ = nullptr;
    if (shm_fd_ >= 0) ::close(shm_fd_);
    shm_fd_ = -1;
    have_seq_ = false;
    last_seq_ = 0;
    last_pose_valid_ = false;
    clk_have_ = false;
    clock_name_.clear();
}

bool Psvr2Source::same_shm() {
    int f = shm_open("/SHARE_VRT2_WIN", O_RDONLY | O_CLOEXEC, 0);
    if (f < 0) return false;
    struct stat st {};
    bool same = fstat(f, &st) == 0 && st.st_ino == ino_ && st.st_dev == dev_;
    ::close(f);
    return same;
}

bool Psvr2Source::try_attach(std::string& error) {
    if (base_) return true;
    int fd = shm_open("/SHARE_VRT2_WIN", O_RDWR | O_CLOEXEC, 0);
    if (fd < 0) {
        error = std::string("SHARE_VRT2_WIN: ") + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kPsvr2ShmSize)) {
        error = "SHARE_VRT2_WIN is smaller than 32 MB";
        ::close(fd);
        return false;
    }
    void* p = mmap(nullptr, kPsvr2ShmSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        error = std::string("mmap SHARE_VRT2_WIN: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    if (!image_mtx_.open("/SHARE_VRT2_WIN_IMAGE_MTX_MTX_SHM")) {
        error = "SHARE_VRT2_WIN_IMAGE_MTX not available";
        munmap(p, kPsvr2ShmSize);
        ::close(fd);
        return false;
    }
    if (!common_mtx_.open("/SHARE_VRT2_WIN_COMMON_MTX_MTX_SHM")) {
        error = "SHARE_VRT2_WIN_COMMON_MTX not available";
        image_mtx_.close();
        munmap(p, kPsvr2ShmSize);
        ::close(fd);
        return false;
    }
    calib_mtx_.open("/SHARE_VRT2_WIN_CALIB_MTX_MTX_SHM");
    open_event("/SHARE_VRT2_WIN_COMMON_EVT_EVT_SHM");
    base_ = static_cast<uint8_t*>(p);
    shm_fd_ = fd;
    ino_ = st.st_ino;
    dev_ = st.st_dev;
    have_seq_ = false;
    last_seq_ = 0;
    last_pose_valid_ = false;
    clk_have_ = false;
    clock_name_.clear();
    last_keepalive_ns_ = 0;
    last_identity_check_ns_ = 0;
    warned_header_ = false;
    bc4_[0].resize(kPsvr2Bc4Size);
    bc4_[1].resize(kPsvr2Bc4Size);
    luma_[0].resize(static_cast<size_t>(kPsvr2Width) * kPsvr2Height);
    luma_[1].resize(static_cast<size_t>(kPsvr2Width) * kPsvr2Height);
    psvr2_luma_lut(lut_);
    ++generation_;
    return true;
}

bool Psvr2Source::load_calibration(Psvr2Calibration& cal, float r_raw[2][9], bool& have_r_raw, std::string& error) {
    if (!base_) {
        error = "PSVR2 shared memory not attached";
        return false;
    }
    uint8_t blk50[kPsvr2CalibBlockSize], blkd0[kPsvr2CalibBlockSize];
    uint32_t ctr50 = 0;
    bool locked = calib_mtx_.lock();
    std::memcpy(blk50, base_ + kPsvr2Calib50cOffset, sizeof(blk50));
    std::memcpy(blkd0, base_ + kPsvr2CalibD0cOffset, sizeof(blkd0));
    std::memcpy(&ctr50, base_ + kPsvr2Ctr50cOffset, sizeof(ctr50));
    if (locked) calib_mtx_.unlock();
    if (ctr50 == 0) {
        error = "camera calibration block is empty";
        return false;
    }
    if (!parse_psvr2_calibration(blk50, sizeof(blk50), cal)) {
        error = "camera calibration block has no usable camera 0/1 config";
        return false;
    }
    have_r_raw = parse_psvr2_rotations(blkd0, sizeof(blkd0), r_raw);
    return true;
}

int64_t Psvr2Source::frame_timestamp(uint32_t hdr_ts_us, int64_t arrival_ns) {
    if (hdr_ts_us == 0) return arrival_ns - 15'000'000;
    const int64_t stamp = static_cast<int64_t>(hdr_ts_us) * 1000;
    const int64_t d = arrival_ns - stamp;
    if (!clk_have_ || std::llabs(d - clk_min_) > 500'000'000) {
        if (clk_have_) ++realigns_;
        clk_have_ = true;
        clk_min_ = clk_cur_ = clk_prev_ = d;
        clk_block_ = arrival_ns;
    } else {
        if (arrival_ns - clk_block_ > 3'000'000'000) {
            clk_prev_ = clk_cur_;
            clk_cur_ = d;
            clk_block_ = arrival_ns;
        }
        clk_cur_ = std::min(clk_cur_, d);
        const int64_t m = std::min(clk_cur_, clk_prev_);
        if (m < clk_min_ - 2'000'000 || m > clk_min_ + 2'000'000) clk_min_ = m;
    }
    const bool fixing = clk_min_ < 2'000'000 || clk_min_ > 40'000'000;
    if (clock_name_.empty())
        clock_name_ = fixing ? "PSVR2 image timestamp (aligned to arrival)" : "PSVR2 image timestamp (CLOCK_MONOTONIC)";
    const int64_t t = fixing ? stamp + clk_min_ - 15'000'000 : stamp;
    clk_sum_ += arrival_ns - t;
    ++clk_n_;
    return std::min(t, arrival_ns);
}

void Psvr2Source::keepalive(int64_t now_ns) {
    if (now_ns - last_keepalive_ns_ < 200'000'000) return;
    last_keepalive_ns_ = now_ns;
    if (common_mtx_.lock()) {
        uint8_t* p = base_ + kPsvr2CommonKeepaliveOffset;
        *p = static_cast<uint8_t>(*p + 1);
        common_mtx_.unlock();
    }
    set_event();
}

void Psvr2Source::deliver(const std::function<void(const TapFrame&)>& on_frame, int node, uint32_t seq, int64_t ts) {
    TapFrame f;
    f.node = node;
    f.sequence = seq;
    f.timestamp_ns = ts;
    f.width = kPsvr2Width;
    f.height = kPsvr2Height;
    f.stride = kPsvr2Width;
    f.pixelformat = 0x47524559;  // 'GREY'
    f.luma = luma_[node].data();
    f.always_scene = true;
    f.pose_valid = last_pose_valid_;
    f.pose = last_pose_;
    on_frame(f);
}

bool Psvr2Source::poll(int timeout_ms, const std::function<void(const TapFrame&)>& on_frame) {
    const int64_t start = mono_ns();
    const int64_t deadline = start + static_cast<int64_t>(std::max(0, timeout_ms)) * 1'000'000;
    while (true) {
        const int64_t now = mono_ns();
        if (!base_) {
            std::string e;
            try_attach(e);
            if (!base_) {
                if (now >= deadline) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
        }
        if (now - last_identity_check_ns_ > 1'000'000'000) {
            last_identity_check_ns_ = now;
            if (!same_shm()) {
                detach();
                ++generation_;
                return true;
            }
        }
        keepalive(now);

        int best = -1;
        uint32_t best_seq = 0;
        if (image_mtx_.lock()) {
            for (size_t i = 0; i < kPsvr2ImageSlots; ++i) {
                const uint8_t* meta = base_ + kPsvr2ImageMetaOffset + i * kPsvr2ImageMetaStride;
                uint32_t state = 0, seq = 0;
                std::memcpy(&state, meta, sizeof(state));
                std::memcpy(&seq, meta + 8, sizeof(seq));
                if (state != 1 && state != 2) continue;
                if (have_seq_ && static_cast<int32_t>(seq - last_seq_) <= 0) continue;
                if (best < 0 || static_cast<int32_t>(seq - best_seq) > 0) {
                    best = static_cast<int>(i);
                    best_seq = seq;
                }
            }
            if (best >= 0) {
                const uint8_t* meta = base_ + kPsvr2ImageMetaOffset + best * kPsvr2ImageMetaStride;
                std::memcpy(tracking_, meta + 12, sizeof(tracking_));
                const uint8_t* slot = base_ + kPsvr2ImageDataOffset + static_cast<size_t>(best) * kPsvr2ImageDataStride;
                std::memcpy(header_, slot, sizeof(header_));
                std::memcpy(bc4_[0].data(), slot + kPsvr2ImagePayloadOffset, kPsvr2Bc4Size);
                std::memcpy(bc4_[1].data(), slot + kPsvr2ImagePayloadOffset + kPsvr2Bc4Size, kPsvr2Bc4Size);
            }
            image_mtx_.unlock();
        } else {
            detach();
            ++generation_;
            return true;
        }
        if (best >= 0) {
            const int64_t arrival = mono_ns();
            const Psvr2ImageHeader hdr = parse_psvr2_image_header(header_);
            last_header_ = hdr;
            if (!hdr.valid_magic && !warned_header_) {
                warned_header_ = true;
                std::fprintf(stderr,
                             "fht-trackerd: psvr2: image slot header is not a PSVR2 image (magic %02x %02x type %u); "
                             "using arrival time\n",
                             header_[0], header_[1], static_cast<unsigned>(hdr.image_type));
            }
            const int64_t ts = frame_timestamp(hdr.valid_magic ? hdr.timestamp : 0, arrival);
            last_pose_ = psvr2_tracking_pose(tracking_);
            last_pose_valid_ = true;
            last_seq_ = best_seq;
            have_seq_ = true;
            ++frames_;
            decode_psvr2_bc4(bc4_[0].data(), luma_[0].data(), lut_);
            decode_psvr2_bc4(bc4_[1].data(), luma_[1].data(), lut_);
            deliver(on_frame, 0, best_seq, ts);
            deliver(on_frame, 1, best_seq, ts);
            return true;
        }
        if (now >= deadline) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void Psvr2Source::reset_alignment() {
    clk_have_ = false;
    clock_name_.clear();
}

std::string Psvr2Source::clock_report() {
    if (clk_n_ == 0) return {};
    char b[160];
    std::snprintf(b, sizeof(b), "PSVR2 cameras %.0f ms after their stamp (quickest %.0f ms)%s", clk_sum_ / 1e6 / clk_n_,
                  clk_min_ / 1e6,
                  (clk_min_ < 2'000'000 || clk_min_ > 40'000'000) ? ", stamps off: aligned to arrival" : "");
    clk_sum_ = 0;
    clk_n_ = 0;
    return b;
}

}  // namespace fht
