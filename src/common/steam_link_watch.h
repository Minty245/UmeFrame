// Is Steam Link streaming a PC to this Frame? Its client (/opt/steamvr/tools/vrlink/.../vrlink) runs only during a
// stream: SteamVR's log shows it connect when one starts and exit when it ends (2026-11-20, 12-02, 12-27). So this
// looks for that process. Unlike our PC driver's announcements, it works when UmeFrame isn't on the PC (#42).
//
// Speed matters to the driver: Steam Link gave the PC its controllers 0.2 s after connecting to SteamVR when the PC's
// SteamVR was already up (2026-12-02), and our hands must be out of the hand roles by then. A poll lists /proc and
// reads only processes it hasn't settled on yet, so it's cheap enough to run ten times a second. Linux only.
#pragma once
#include <dirent.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>

namespace fht {

class SteamLinkWatch {
public:
    using Clock = std::chrono::steady_clock;
    explicit SteamLinkWatch(std::string proc = "/proc") : proc_(std::move(proc)) {}

    // The process id of Steam Link's client, 0 if it isn't running.
    int poll(Clock::time_point now) {
        if (pid_ != 0) {
            if (is_client(pid_)) return pid_;
            pid_ = 0;
            seen_.clear();
        }
        DIR* d = opendir(proc_.c_str());
        if (!d) return 0;
        std::map<int, Clock::time_point> alive;
        while (const dirent* e = readdir(d)) {
            if (e->d_name[0] < '1' || e->d_name[0] > '9') continue;
            const int pid = std::atoi(e->d_name);
            auto known = seen_.find(pid);
            const auto first = known == seen_.end() ? now : known->second;
            alive.emplace(pid, first);
            // A new process still has its parent's name until it starts its own program: keep looking for a while.
            if (now - first <= kSettle && is_client(pid)) {
                pid_ = pid;
                break;
            }
        }
        closedir(d);
        seen_.swap(alive);
        return pid_;
    }

private:
    static constexpr std::chrono::seconds kSettle{5};

    // By the program it was started as; empty for kernel threads and for a process that has ended.
    bool is_client(int pid) const {
        char path[64], line[512];
        std::snprintf(path, sizeof(path), "/%d/cmdline", pid);
        FILE* f = std::fopen((proc_ + path).c_str(), "r");
        if (!f) return false;
        const size_t n = std::fread(line, 1, sizeof(line) - 1, f);
        std::fclose(f);
        line[n] = 0;  // the arguments are separated by zeros, so this is the first one
        const char* slash = std::strrchr(line, '/');
        return std::strcmp(slash ? slash + 1 : line, "vrlink") == 0;
    }

    std::string proc_;
    std::map<int, Clock::time_point> seen_;  // processes that aren't it, and when each was first seen
    int pid_ = 0;
};

}  // namespace fht
