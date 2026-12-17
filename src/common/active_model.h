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

}  // namespace fht
