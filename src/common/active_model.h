// Which models the tracker is really running, for the settings page: /run/user/<uid>/fht-trackerd.model holds one
// word, meta | umetrack (or another backend's name), written once the models have started (after any
// fallback: Meta's that don't start -> UmeTrack) and removed while the tracker starts or stops.
// Header-only: the settings app (tools/settings) includes it too.
#pragma once
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <string>

namespace fht {

inline std::string active_model_path() {
    char p[96];
    std::snprintf(p, sizeof(p), "/run/user/%u/fht-trackerd.model", (unsigned)getuid());
    return p;
}

inline void write_active_model(const std::string& name) {
    std::string path = active_model_path(), tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return;
        f << name << "\n";
    }
    std::rename(tmp.c_str(), path.c_str());
}

inline void clear_active_model() { std::remove(active_model_path().c_str()); }

// "" when the tracker hasn't started its models (or isn't running).
inline std::string read_active_model() {
    std::ifstream f(active_model_path());
    std::string w;
    f >> w;
    return w;
}

// A PC driver that reads another hand packet version than this tracker sends (a different UmeFrame there, so no
// hands over Steam Link), or a stream from a PC without UmeFrame: /run/user/<uid>/fht-trackerd.pc holds pc_older,
// pc_newer or pc_missing; absent when they match or no PC is streaming.
inline std::string pc_mismatch_path() {
    char p[96];
    std::snprintf(p, sizeof(p), "/run/user/%u/fht-trackerd.pc", (unsigned)getuid());
    return p;
}

// pc_version: what the PC's driver reads (0 = not heard); ours: what this tracker sends.
inline std::string pc_mismatch(int pc_version, int ours) {
    return pc_version == 0 || pc_version == ours ? "" : pc_version < ours ? "pc_older" : "pc_newer";
}

inline void write_pc_mismatch(const std::string& word) {
    if (word.empty()) {
        std::remove(pc_mismatch_path().c_str());
        return;
    }
    std::string path = pc_mismatch_path(), tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return;
        f << word << "\n";
    }
    std::rename(tmp.c_str(), path.c_str());
}

inline std::string read_pc_mismatch() {
    std::ifstream f(pc_mismatch_path());
    std::string w;
    f >> w;
    return w;
}

// Streaming this long with nothing heard from UmeFrame on the PC: it isn't there. Its SteamVR may only start with the
// stream, and Steam Link here once got its answer 16 s after starting (2026-12-02).
constexpr int kPcMissingMs = 30000;

// The settings page's note for it ("" for none).
inline std::string pc_mismatch_note(const std::string& word) {
    return word == "pc_older"   ? "The PC has an older UmeFrame: update it there to use your hands over Steam Link."
           : word == "pc_newer" ? "The PC has a newer UmeFrame: update this Frame to use your hands over Steam Link."
           : word == "pc_missing"
               ? "Your PC doesn’t have UmeFrame. While streaming, only controllers work, even in the Frame’s menus. "
                 "Install it on the PC to use your hands."
                                : "";
}

}  // namespace fht
