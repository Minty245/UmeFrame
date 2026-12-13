#include "daemon/camtap_source.h"

#include <ctime>

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fht {

using namespace camtap;

CamtapSource::~CamtapSource() {
    drop_connection();
    if (listen_fd_ >= 0) {
        close(listen_fd_);
        if (bound_) unlink(path_.c_str());
    }
    if (lock_fd_ >= 0) close(lock_fd_);
}

bool CamtapSource::listen(std::string& error) {
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    socket_path(addr.sun_path, sizeof(addr.sun_path));
    path_ = addr.sun_path;
    lock_fd_ = open((path_ + ".lock").c_str(), O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_RDWR, 0600);
    if (lock_fd_ < 0 || flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
        error = path_ + ": another camera reader is running or the lock isn't accessible";
        return false;
    }
    struct stat old{};
    if (lstat(addr.sun_path, &old) == 0) {
        if (!S_ISSOCK(old.st_mode) || old.st_uid != getuid()) {
            error = path_ + ": existing path is not this user's socket";
            return false;
        }
        unlink(addr.sun_path);
    }
    listen_fd_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    bound_ = listen_fd_ >= 0 && bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
    if (!bound_ || ::listen(listen_fd_, 1) != 0) {
        error = path_ + ": " + std::strerror(errno);
        return false;
    }
    return true;
}

void CamtapSource::unmap(Mapped& m) {
    if (m.plane0) munmap(const_cast<uint8_t*>(m.plane0), m.len);
    m = Mapped{};
}

void CamtapSource::drop_connection() {
    for (auto& [k, m] : bufs_) unmap(m);
    bufs_.clear();
    if (conn_ >= 0) close(conn_);
    conn_ = -1;
}

bool CamtapSource::poll(int timeout_ms, const std::function<void(const TapFrame&)>& on_frame) {
    if (listen_fd_ < 0) return false;
    pollfd p[2] = {{listen_fd_, POLLIN, 0}, {conn_, POLLIN, 0}};
    int n = ::poll(p, conn_ >= 0 ? 2 : 1, timeout_ms);
    if (n < 0) return errno == EINTR;
    if (p[0].revents & POLLIN) {
        // XRService (re)connected: a new connection replaces the old one.
        int c = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (c >= 0) {
            drop_connection();
            conn_ = c;
            ++generation_;
            reset_alignment();
            clock_kind_ = -1;
            clock_name_.clear();
            // p[1] described the old descriptor. Don't apply its events to the new connection.
            return true;
        }
    }
    if (conn_ < 0 || !(p[1].revents & (POLLIN | POLLHUP | POLLERR))) return true;

    // Drain everything pending without blocking.
    for (;;) {
        alignas(8) uint8_t msg[512];
        alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int) * kMaxPlanes)];
        iovec iov{msg, sizeof(msg)};
        msghdr mh{};
        mh.msg_iov = &iov;
        mh.msg_iovlen = 1;
        mh.msg_control = ctrl;
        mh.msg_controllen = sizeof(ctrl);
        ssize_t r = recvmsg(conn_, &mh, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return true;
        if (r <= 0) {
            drop_connection();  // XRService went away; wait for it to come back
            return true;
        }
        int fds[kMaxPlanes], nfds = 0;
        for (cmsghdr* c = CMSG_FIRSTHDR(&mh); c; c = CMSG_NXTHDR(&mh, c))
            if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
                nfds = static_cast<int>((c->cmsg_len - CMSG_LEN(0)) / sizeof(int));
                if (nfds > static_cast<int>(kMaxPlanes)) nfds = kMaxPlanes;
                std::memcpy(fds, CMSG_DATA(c), sizeof(int) * nfds);
            }
        uint32_t magic = 0, type = 0;
        if (r >= 8) {
            std::memcpy(&magic, msg, 4);
            std::memcpy(&type, msg + 4, 4);
        }
        if (mh.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) {
            for (int k = 0; k < nfds; ++k) close(fds[k]);
            continue;
        }
        if (magic == kMagic && type == kBuffer && r >= static_cast<ssize_t>(sizeof(BufferMsg))) {
            BufferMsg bm;
            std::memcpy(&bm, msg, sizeof(bm));
            Mapped& m = bufs_[static_cast<uint64_t>(bm.node) << 32 | bm.index];
            unmap(m);
            m.info = bm;
            if (nfds > 0) {
                off_t len = bm.length[0] ? static_cast<off_t>(bm.length[0]) : lseek(fds[0], 0, SEEK_END);
                void* a = len > 0 ? mmap(nullptr, static_cast<size_t>(len), PROT_READ, MAP_SHARED, fds[0], 0) : MAP_FAILED;
                if (a != MAP_FAILED) {
                    m.plane0 = static_cast<const uint8_t*>(a);
                    m.len = len;
                }
            }
        } else if (magic == kMagic && type == kFrame && r >= static_cast<ssize_t>(sizeof(FrameMsg))) {
            FrameMsg fm;
            std::memcpy(&fm, msg, sizeof(fm));
            auto it = bufs_.find(static_cast<uint64_t>(fm.node) << 32 | fm.index);
            if (it != bufs_.end() && it->second.plane0) {
                const Mapped& m = it->second;
                uint32_t f = m.info.pixelformat;
                if (f == V4L2_PIX_FMT_GREY || f == V4L2_PIX_FMT_NV12 || f == V4L2_PIX_FMT_NV21) {
                    TapFrame t;
                    t.node = static_cast<int>(fm.node);
                    t.sequence = fm.sequence;
                    t.timestamp_ns = to_monotonic(fm.timestamp_ns, static_cast<int>(fm.node));
                    t.width = static_cast<int>(m.info.width);
                    t.height = static_cast<int>(m.info.height);
                    t.stride = static_cast<int>(luma_stride(m.info));
                    t.pixelformat = f;
                    if (t.width > 0 && t.height > 0 && t.stride >= t.width && m.info.data_offset[0] < m.len) {
                        size_t bytes = m.len - m.info.data_offset[0];
                        if (static_cast<size_t>(t.width) <= bytes &&
                            static_cast<size_t>(t.height - 1) <= (bytes - t.width) / t.stride) {
                            t.luma = m.plane0 + m.info.data_offset[0];
                            on_frame(t);
                        }
                    }
                } else {
                    ++skipped_;
                }
            }
        }
        for (int k = 0; k < nfds; ++k) close(fds[k]);
    }
}

}  // namespace fht

namespace fht {

// V4L2 drivers may stamp buffers with CLOCK_MONOTONIC, CLOCK_BOOTTIME (keeps counting through suspend) or something
// else. Everything downstream (latency stats, the head pose at capture time) wants CLOCK_MONOTONIC.
//
// The stamps are also checked against arrival, per camera: the quickest delivery (our time - its stamp, smallest
// over the last 3-6 s) must be 2-40 ms, as real exposure -> delivery is. Outside that, the stamps can't be trusted
// (2026-11-25: after a reboot every frame came stamped about when it arrived, the tracker found no head pose for
// half the frames and flipped between room space and head-relative tracking every few frames; 2026-12-10: after a
// reboot the stamps started at arrival and slid to ~170 ms before it within a minute, under the old 300 ms limit, so
// every frame took the head pose from ~150 ms too early and hands swung with the head), and that camera is aligned
// to arrival instead: its quickest delivery is taken as 15 ms after exposure. A frame is never stamped later than it
// arrived.
int64_t CamtapSource::to_monotonic(int64_t ts, int node) {
    auto now = [](clockid_t id) {
        timespec t{};
        clock_gettime(id, &t);
        return static_cast<int64_t>(t.tv_sec) * 1000000000LL + t.tv_nsec;
    };
    int64_t mono = now(CLOCK_MONOTONIC);
    auto fresh = [&](int64_t clock_now) { return clock_now - ts >= 0 && clock_now - ts < 500'000'000; };
    if (clock_kind_ < 0) {
        if (fresh(mono)) clock_kind_ = 0, clock_name_ = "CLOCK_MONOTONIC";
        else if (fresh(now(CLOCK_BOOTTIME))) clock_kind_ = 1, clock_name_ = "CLOCK_BOOTTIME (converted)";
        else if (fresh(now(CLOCK_REALTIME))) clock_kind_ = 2, clock_name_ = "CLOCK_REALTIME (converted)";
        else {
            clock_kind_ = 3;
            clock_name_ = "unrecognized (aligned to arrival; latency figures are estimates)";
        }
    }
    int64_t base = clock_kind_ == 1 ? ts - (now(CLOCK_BOOTTIME) - mono)
                 : clock_kind_ == 2 ? ts - (now(CLOCK_REALTIME) - mono)
                 : ts;
    NodeClock& c = node_clk_[node];
    int64_t d = mono - base;
    c.sum += d;
    ++c.n;
    if (!c.have || std::llabs(d - c.min) > 500'000'000) {  // first frame, or the clock jumped (headset slept)
        if (c.have) ++realigns_;
        c.have = true;
        c.min = c.cur = c.prev = d;
        c.block = mono;
    } else {
        if (mono - c.block > 3'000'000'000) {  // let the minimum follow slow drift
            c.prev = c.cur;
            c.cur = d;
            c.block = mono;
        }
        c.cur = std::min(c.cur, d);
        int64_t m = std::min(c.cur, c.prev);
        // Small changes are held back (2 ms), so frames of one set aren't mapped with different offsets.
        if (m < c.min - 2'000'000 || m > c.min + 2'000'000) c.min = m;
    }
    c.fixing = clock_kind_ == 3 || c.min < 2'000'000 || c.min > 40'000'000;
    int64_t t = c.fixing ? base + c.min - 15'000'000 : base;
    return std::min(t, mono);
}

std::string CamtapSource::clock_report() {
    std::string r;
    for (auto& [node, c] : node_clk_) {
        if (c.n == 0) continue;
        char b[160];
        std::snprintf(b, sizeof(b), "%svideo%d %.0f ms after its stamp (quickest %.0f)%s", r.empty() ? "" : ", ", node,
                      c.sum / 1e6 / c.n, c.min / 1e6, c.fixing ? ", stamps off: aligned to arrival" : "");
        r += b;
        c.sum = 0;
        c.n = 0;
    }
    return r;
}

}  // namespace fht
