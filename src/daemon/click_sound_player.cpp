#include "daemon/click_sound_player.h"

#include <dlfcn.h>

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace fht {
namespace {

// The few libpulse-simple declarations used (stable C ABI), so no headers are needed to build.
struct pa_simple;
struct PaSampleSpec { int format; uint32_t rate; uint8_t channels; };
struct PaBufferAttr { uint32_t maxlength, tlength, prebuf, minreq, fragsize; };
constexpr int kPaSampleS16LE = 3, kPaStreamPlayback = 1;
constexpr int kRate = 48000;

struct Pulse {
    void* lib = nullptr;
    pa_simple* (*open)(const char*, const char*, int, const char*, const char*, const PaSampleSpec*, const void*,
                       const PaBufferAttr*, int*) = nullptr;
    int (*write)(pa_simple*, const void*, size_t, int*) = nullptr;
    void (*close)(pa_simple*) = nullptr;
    const char* (*strerror)(int) = nullptr;

    bool load() {
        if (lib) return true;
        lib = dlopen("libpulse-simple.so.0", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        void* l = dlopen("libpulse.so.0", RTLD_NOW | RTLD_LOCAL);  // pa_strerror lives here
        open = reinterpret_cast<decltype(open)>(dlsym(lib, "pa_simple_new"));
        write = reinterpret_cast<decltype(write)>(dlsym(lib, "pa_simple_write"));
        close = reinterpret_cast<decltype(close)>(dlsym(lib, "pa_simple_free"));
        if (l) strerror = reinterpret_cast<decltype(strerror)>(dlsym(l, "pa_strerror"));
        if (!open || !write || !close) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        return true;
    }
};

}  // namespace

ClickSoundPlayer::ClickSoundPlayer(Log log) : log_(std::move(log)), thread_([this] { run(); }) {}

ClickSoundPlayer::~ClickSoundPlayer() {
    {
        std::lock_guard<std::mutex> l(m_);
        quit_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

void ClickSoundPlayer::configure(bool enabled, float volume) {
    {
        std::lock_guard<std::mutex> l(m_);
        enabled_ = enabled;
        volume_ = volume;
    }
    cv_.notify_all();
}

void ClickSoundPlayer::play(ClickSound s) {
    if (s == ClickSound::None) return;
    {
        std::lock_guard<std::mutex> l(m_);
        if (!enabled_) return;
        pending_ = s;
    }
    cv_.notify_all();
}

void ClickSoundPlayer::run() {
    Pulse pa;
    pa_simple* stream = nullptr;
    bool told_no_lib = false, told_fail = false;
    auto retry_at = std::chrono::steady_clock::time_point{};
    std::vector<int16_t> sounds[3];
    float made_for = -1;
    std::unique_lock<std::mutex> l(m_);
    for (;;) {
        cv_.wait(l, [&] { return quit_ || pending_ != ClickSound::None || (!enabled_ && stream) || (enabled_ && !stream); });
        if (quit_) break;
        if (!enabled_) {
            pending_ = ClickSound::None;
            if (stream) {
                l.unlock();
                pa.close(stream);
                l.lock();
                stream = nullptr;
            }
            continue;
        }
        ClickSound s = pending_;
        pending_ = ClickSound::None;
        float vol = volume_;
        l.unlock();
        // Open the stream as soon as sounds are on, so the first click isn't late.
        if (!stream && std::chrono::steady_clock::now() >= retry_at) {
            if (!pa.load()) {
                if (!told_no_lib) log_("click sounds: libpulse-simple not found; no sounds");
                told_no_lib = true;
                retry_at = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            } else {
                PaSampleSpec spec{kPaSampleS16LE, kRate, 1};
                // ~20 ms target buffer, playback starts after ~3 ms of data: low latency, silent between sounds.
                PaBufferAttr attr{UINT32_MAX, kRate / 50 * 2, kRate / 400 * 2, UINT32_MAX, UINT32_MAX};
                int err = 0;
                stream = pa.open(nullptr, "UmeFrame", kPaStreamPlayback, nullptr, "click sounds", &spec, nullptr, &attr, &err);
                if (!stream) {
                    if (!told_fail) {
                        char b[160];
                        std::snprintf(b, sizeof(b), "click sounds: couldn't open a sound stream (%s); retrying",
                                      pa.strerror ? pa.strerror(err) : "error");
                        log_(b);
                    }
                    told_fail = true;
                    retry_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                } else {
                    if (told_fail) log_("click sounds: sound stream open");
                    told_fail = false;
                }
            }
        }
        if (stream && s != ClickSound::None) {
            if (vol != made_for) {
                for (int k = 1; k < 3; ++k) sounds[k] = click_sound_samples(static_cast<ClickSound>(k), kRate, vol);
                made_for = vol;
            }
            const auto& buf = sounds[static_cast<int>(s)];
            int err = 0;
            if (!buf.empty() && pa.write(stream, buf.data(), buf.size() * sizeof(int16_t), &err) < 0) {
                pa.close(stream);  // server went away (restart): reopen on the next sound
                stream = nullptr;
                retry_at = {};
            }
        }
        l.lock();
        if (!stream && enabled_ && pending_ == ClickSound::None) {
            // Couldn't open: wait for the retry time (or a change) instead of spinning.
            cv_.wait_until(l, retry_at, [&] { return quit_ || !enabled_ || pending_ != ClickSound::None; });
            if (!quit_ && enabled_ && pending_ == ClickSound::None && std::chrono::steady_clock::now() >= retry_at) continue;
        }
    }
    l.unlock();
    if (stream) pa.close(stream);
}

}  // namespace fht
