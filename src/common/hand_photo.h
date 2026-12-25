// Pictures of your hands from the tracker to fht_handview, for hand_model = passthrough: per hand, the newest camera
// picture cut out around it (from the two cameras that see it best) and the tracked joints at that moment. fht_handview
// shows the picture where the hand is.
//
// Shared memory in the user's own runtime folder (/run/user/<uid>, readable by that user only). fht_handview makes it and
// keeps saying it wants pictures; the tracker writes none otherwise, and wipes the last ones once nobody wants them. When
// fht_handview quits it wipes them too and removes the file. The pictures are never written to a disk or sent anywhere.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fht::handphoto {

constexpr uint32_t kMagic = 0x50544846;  // "FHTP"
constexpr uint32_t kVersion = 3;
constexpr int kSize = 512;   // a picture's width and height
constexpr int kViews = 2;    // cameras per hand, the better one first
constexpr int kSlots = 3;    // pictures in turn, so one can be read while the next is written
constexpr int kJoints = 26;  // OpenXR hand joints
constexpr int64_t kWantedNs = 1'500'000'000;  // a wish for pictures holds this long

struct View {
    uint32_t valid;
    float camera_from_head[7];  // x y z, qw qx qy qz; camera: x right, y down, z forward
    float f[4];                // fx, fy, cx, cy in this picture's pixels (integer = pixel center)
    float k[4];                // Kannala-Brandt
    uint8_t px[kSize * kSize];
};

struct Photo {
    int64_t capture_ns;         // CLOCK_MONOTONIC
    float joints[kJoints][3];   // in the head frame at that moment, meters
    float head[7];              // where the head was in the room then: x y z, qw qx qy qz
    uint32_t head_known, pad;
    View view[kViews];
};

struct Slot {
    std::atomic<uint32_t> seq;  // odd while it's being written
    Photo photo;
};

struct Shared {
    std::atomic<uint32_t> magic;  // set last
    uint32_t version, bytes;
    std::atomic<uint32_t> around_mm;  // how much around the hand it wants in the picture, past its outline
    std::atomic<int64_t> wanted_ns;  // fht_handview last wanted pictures (CLOCK_MONOTONIC)
    struct Hand {
        std::atomic<uint32_t> newest;  // pictures written so far; the newest is in slot (newest - 1) % kSlots
        Slot slot[kSlots];
    } hand[2];
};
static_assert(std::atomic<uint32_t>::is_always_lock_free && std::atomic<int64_t>::is_always_lock_free, "shared between programs");

inline void put(Shared& s, int side, const Photo& p) {
    Shared::Hand& h = s.hand[side];
    const uint32_t n = h.newest.load(std::memory_order_relaxed);
    Slot& slot = h.slot[n % kSlots];
    const uint32_t q = slot.seq.load(std::memory_order_relaxed) & ~1u;
    slot.seq.store(q + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(&slot.photo, &p, sizeof(p));
    slot.seq.store(q + 2, std::memory_order_release);
    h.newest.store(n + 1, std::memory_order_release);
}

// The newest picture if it's another one than `seen` (updated). False if there is none, or it was overwritten meanwhile.
inline bool get(const Shared& s, int side, uint32_t& seen, Photo& out) {
    const Shared::Hand& h = s.hand[side];
    const uint32_t n = h.newest.load(std::memory_order_acquire);
    if (n == 0 || n == seen) return false;
    const Slot& slot = h.slot[(n - 1) % kSlots];
    const uint32_t q = slot.seq.load(std::memory_order_acquire);
    if (q & 1) return false;
    std::memcpy(&out, &slot.photo, sizeof(out));
    std::atomic_thread_fence(std::memory_order_acquire);
    if (slot.seq.load(std::memory_order_relaxed) != q) return false;
    seen = n;
    return true;
}

// When the newest picture was taken (0: none). Only a hint: it may be replaced while this reads it.
inline int64_t newest_ns(const Shared& s, int side) {
    const uint32_t n = s.hand[side].newest.load(std::memory_order_acquire);
    return n ? s.hand[side].slot[(n - 1) % kSlots].photo.capture_ns : 0;
}

#ifndef _WIN32
inline std::string path() {
    return "/run/user/" + std::to_string(static_cast<unsigned>(getuid())) + "/fht-handphoto";
}

// Maps it; `create` (fht_handview) makes it, else null while there is none.
inline Shared* map(const std::string& file, bool create) {
    const int fd = ::open(file.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | (create ? O_CREAT : 0), 0600);
    if (fd < 0) return nullptr;
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid();
    if (ok && create) ok = fchmod(fd, 0600) == 0 && ftruncate(fd, sizeof(Shared)) == 0;
    else ok = ok && st.st_size == static_cast<off_t>(sizeof(Shared));
    void* p = ok ? mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    ::close(fd);
    if (p == MAP_FAILED) return nullptr;
    auto* s = static_cast<Shared*>(p);
    if (create) {
        s->version = kVersion;
        s->bytes = sizeof(Shared);
        s->magic.store(kMagic, std::memory_order_release);
    } else if (s->magic.load(std::memory_order_acquire) != kMagic || s->version != kVersion || s->bytes != sizeof(Shared)) {
        munmap(p, sizeof(Shared));
        return nullptr;
    }
    return s;
}

// fht_handview is done: no more pictures, and none left behind.
inline void remove(Shared* s, const std::string& file) {
    if (!s) return;
    s->wanted_ns.store(0, std::memory_order_release);
    ::unlink(file.c_str());
    for (auto& h : s->hand)
        for (auto& slot : h.slot) std::memset(&slot.photo, 0, sizeof(slot.photo));
    munmap(s, sizeof(Shared));
}
#endif

}  // namespace fht::handphoto
