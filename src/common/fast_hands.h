#pragma once

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace fht {

// Tracking frequency as XRService's settings file has it (1.1.x switched it there): "off", or the rate its camera mode gives
// ("45", "60", "90"; another mode number: "mode N"). Only captureSessionSettings.trackingCameras is looked at.
inline std::string read_fast_hands_xrs(const std::string& path) {
    if (path.empty()) return "off";
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return "off";
    std::string j;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof(buf), f)) > 0;) j.append(buf, n);
    std::fclose(f);
    size_t at = j.find("\"trackingCameras\"");
    if (at == std::string::npos) return "off";
    size_t open = j.find('{', at), close = open == std::string::npos ? open : j.find('}', open);
    if (close == std::string::npos) return "off";
    std::string t = j.substr(open, close - open);
    auto num = [&](const char* key) -> int {
        size_t k = t.find(std::string("\"") + key + "\"");
        if (k == std::string::npos) return -1;
        size_t c = t.find(':', k);
        return c == std::string::npos ? -1 : std::atoi(t.c_str() + c + 1);
    };
    if (num("streamingMode") != 0) return "off";
    int m = num("slamFrameFPSMode");
    return m == 2 ? "45" : m == 3 ? "60" : m == 4 ? "90" : "mode " + std::to_string(m);
}

// Tracking frequency as chosen (since 2026-12-09 it switches live, through camtap): config_dir/fast_hands, "off" / "60" / "90". Without that file, what an older version left in XRService's settings file.
inline std::string read_fast_hands(const std::string& config_dir, const std::string& xrs) {
    if (FILE* f = std::fopen((std::filesystem::path(config_dir) / "fast_hands").c_str(), "r")) {
        char buf[16] = {};
        size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        std::string v(buf, n);
        while (!v.empty() && (v.back() == '\n' || v.back() == ' ' || v.back() == '\r')) v.pop_back();
        if (v == "off" || v == "60" || v == "90") return v;
    }
    return read_fast_hands_xrs(xrs);
}

}  // namespace fht
