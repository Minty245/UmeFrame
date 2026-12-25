// The surface keyboard's key sounds (Linux): short clicks made here and written to one raw audio stream (PipeWire's
// pw-cat, else pacat or aplay), open only while hands are at the keyboard. play() never waits. How the stream is opened follows
// BetterFrameKeyboard (MIT), which runs on the Frame.
#pragma once
#include <string>
#include <vector>

#include <cstdint>
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>

namespace fht::keyboardview {

// A click: a low thump and a higher tap, both dying away fast. 48 kHz, 16-bit, mono.
inline std::vector<int16_t> make_click(bool deep, bool big, float volume) {
    const float rate = 48000, dur = deep ? 0.05f : 0.035f;
    const float low = (deep ? 170.0f : 310.0f) * (big ? 0.7f : 1.0f), high = (deep ? 850.0f : 1600.0f) * (big ? 0.7f : 1.0f);
    std::vector<int16_t> out(static_cast<size_t>(rate * dur));
    for (size_t i = 0; i < out.size(); ++i) {
        const float t = static_cast<float>(i) / rate, w = 6.2831853f * t;
        const float v = std::sin(w * low) * std::exp(-t * (deep ? 80.0f : 150.0f)) * 0.5f +
                        std::sin(w * high) * std::exp(-t * 300.0f) * 0.5f;
        const float edge = std::min({1.0f, t / 0.002f, (dur - t) / 0.006f});  // no pops at either end
        out[i] = static_cast<int16_t>(std::clamp(v * edge * volume, -1.0f, 1.0f) * 32767);
    }
    return out;
}

class KeySound {
public:
    ~KeySound() { close(); }
    // "off", "light" or "deep"; volume 0-1.
    void set(const std::string& kind, float volume) {
        on_ = kind == "light" || kind == "deep";
        if (!on_) return close();
        key_ = make_click(kind == "deep", false, volume);
        big_ = make_click(kind == "deep", true, volume);
    }
    // Keeps the stream open while `wanted` (called every frame; restarts one that died, at most every 5 s).
    void run(bool wanted) {
#ifndef _WIN32
        if (pid_ > 0) {
            int st = 0;
            if (waitpid(pid_, &st, WNOHANG) == pid_) {  // that player isn't there or gave up: the next one
                pid_ = 0;
                close();
                player_ = (player_ + 1) % 3;
            }
        }
        if (!on_ || !wanted) return close();
        if (pid_ > 0) return;
        auto now = std::chrono::steady_clock::now();
        if (tried_ != std::chrono::steady_clock::time_point{} && now - tried_ < std::chrono::seconds(player_ ? 1 : 5)) return;
        tried_ = now;
        open();
#else
        (void)wanted;
#endif
    }
    void play(bool big) {
#ifndef _WIN32
        if (fd_ < 0) return;
        const std::vector<int16_t>& c = big ? big_ : key_;
        const size_t bytes = c.size() * 2;
        int queued = 0;
        if (ioctl(fd_, FIONREAD, &queued) == 0 && static_cast<size_t>(queued) > bytes / 3) return;  // don't fall behind
        ssize_t n = ::write(fd_, c.data(), bytes);  // smaller than a pipe's buffer: all of it or nothing
        if (n < 0 && errno == EPIPE) close();
#else
        (void)big;
#endif
    }

private:
#ifndef _WIN32
    void open() {
        // pw-cat's latency (samples, 512 = 11 ms) sets how often the whole system's sound is worked on: not less than needed.
        static const char* const kPlayers[3][16] = {
            {"pw-cat", "--playback", "--raw", "--format", "s16", "--rate", "48000", "--channels", "1", "--latency", "512", "-", nullptr},
            {"pacat", "--raw", "--format=s16le", "--rate=48000", "--channels=1", "--latency-msec=5", nullptr},
            {"aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", "48000", "-c", "1", "-B", "10000", nullptr}};
        int p[2];
        if (pipe2(p, O_CLOEXEC) != 0) return;
        signal(SIGPIPE, SIG_IGN);
        pid_ = fork();
        if (pid_ == 0) {
            signal(SIGPIPE, SIG_DFL);
            dup2(p[0], 0);
            int null = ::open("/dev/null", O_WRONLY);
            if (null >= 0) dup2(null, 1), dup2(null, 2);
            execvp(kPlayers[player_][0], const_cast<char* const*>(kPlayers[player_]));
            _exit(127);
        }
        ::close(p[0]);
        if (pid_ < 0) {
            pid_ = 0;
            ::close(p[1]);
            return;
        }
        fd_ = p[1];
        fcntl(fd_, F_SETFL, O_NONBLOCK);
    }
#endif
    void close() {
#ifndef _WIN32
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        if (pid_ > 0) {
            kill(pid_, SIGKILL);  // it only holds a few ms of sound, and the wait is then short
            waitpid(pid_, nullptr, 0);
        }
        pid_ = 0;
#endif
    }
    bool on_ = false;
    std::vector<int16_t> key_, big_;
#ifndef _WIN32
    int fd_ = -1, player_ = 0;
    pid_t pid_ = 0;
    std::chrono::steady_clock::time_point tried_{};
#endif
};

}  // namespace fht::keyboardview
