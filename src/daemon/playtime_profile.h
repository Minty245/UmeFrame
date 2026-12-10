#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#ifdef FHT_WITH_SYSTEMD_BUS
#include <cstring>
#include <systemd/sd-bus.h>
#endif

namespace fht {

// SteamOS advertises the Quick Access Playtime profile as Powersave on the
// user bus. Read it asynchronously so camera frame assembly never waits on IPC.
class PlaytimeProfile {
public:
    using Clock = std::chrono::steady_clock;

    bool poll(Clock::time_point now) {
        read_steam_choice(now);
#ifdef FHT_WITH_SYSTEMD_BUS
        poll_service(now);
#endif
        return steam_playtime_ || system_playtime_;
    }

#ifdef FHT_WITH_SYSTEMD_BUS
    ~PlaytimeProfile() { sd_bus_unref(bus_); }
    PlaytimeProfile() = default;
    PlaytimeProfile(const PlaytimeProfile&) = delete;
    PlaytimeProfile& operator=(const PlaytimeProfile&) = delete;

private:
    void poll_service(Clock::time_point now) {
        using namespace std::chrono_literals;
        if (!bus_) {
            if (now < next_ || sd_bus_open_user(&bus_) < 0) {
                if (now >= next_) next_ = now + 5s;
                return;
            }
            sd_bus_match_signal_async(bus_, nullptr, kService, kObject, kProperties,
                                      "PropertiesChanged", changed, nullptr, this);
        }
        for (int i = 0; i < 8; ++i) {
            const int n = sd_bus_process(bus_, nullptr);
            if (n == 0) break;
            if (n < 0) {
                bus_ = sd_bus_unref(bus_);
                pending_ = false;
                next_ = now + 5s;
                return;
            }
        }
        if (!pending_ && now >= next_) {
            pending_ = sd_bus_call_method_async(bus_, nullptr, kService, kObject, kProperties, "Get", read,
                                                this, "ss", kProfile, "PerformanceProfile") >= 0;
            next_ = now + 2s;
        }
    }

private:
    static constexpr const char* kService = "com.steampowered.SteamOSManager1";
    static constexpr const char* kObject = "/com/steampowered/SteamOSManager1";
    static constexpr const char* kProperties = "org.freedesktop.DBus.Properties";
    static constexpr const char* kProfile = "com.steampowered.SteamOSManager1.PerformanceProfile1";

    static int changed(sd_bus_message* msg, void* self, sd_bus_error*) {
        const char* interface = nullptr;
        if (sd_bus_message_read(msg, "s", &interface) > 0 && std::strcmp(interface, kProfile) == 0)
            static_cast<PlaytimeProfile*>(self)->next_ = {};
        return 0;
    }
    static int read(sd_bus_message* msg, void* self, sd_bus_error*) {
        auto& state = *static_cast<PlaytimeProfile*>(self);
        state.pending_ = false;
        const char* profile = nullptr;
        if (sd_bus_message_enter_container(msg, SD_BUS_TYPE_VARIANT, "s") > 0 &&
            sd_bus_message_read(msg, "s", &profile) > 0)
            state.system_playtime_ = std::strcmp(profile, "Powersave") == 0;
        return 0;
    }
    sd_bus* bus_ = nullptr;
    Clock::time_point next_{};
    bool pending_ = false;
#endif

private:
    // Steam can accept the Quick Access choice while the manager still
    // reports Performance, for example while the headset is charging.
    void read_steam_choice(Clock::time_point now) {
        if (now < next_log_ || steam_log_.empty()) return;
        next_log_ = now + std::chrono::milliseconds(500);
        std::error_code error;
        const auto modified = std::filesystem::last_write_time(steam_log_, error);
        if (error || modified == log_modified_) return;
        std::ifstream in(steam_log_, std::ios::binary | std::ios::ate);
        const auto end = in.tellg();
        if (end <= 0) return;
        const auto bytes = std::min<std::streamoff>(end, 64 * 1024);
        std::string tail(static_cast<size_t>(bytes), '\0');
        in.seekg(end - bytes);
        if (!in.read(tail.data(), bytes)) return;
        log_modified_ = modified;
        constexpr std::string_view marker = "Setting platform Performance Profile: ";
        const auto pos = tail.rfind(marker);
        if (pos == std::string::npos) return;
        const auto start = pos + marker.size();
        const auto newline = tail.find_first_of("\r\n", start);
        if (newline == std::string::npos) return;
        const auto profile = std::string_view(tail).substr(start, newline - start);
        if (profile == "Powersave") steam_playtime_ = true;
        else if (profile == "Performance" || profile == "Balanced") steam_playtime_ = false;
    }

    const std::filesystem::path steam_log_ = [] {
        const char* home = std::getenv("HOME");
        return home ? std::filesystem::path(home) / ".local/share/Steam/logs/steamui_steamos.txt" : std::filesystem::path{};
    }();
    Clock::time_point next_log_{};
    std::filesystem::file_time_type log_modified_ = std::filesystem::file_time_type::min();
    bool steam_playtime_ = false, system_playtime_ = false;
};

}  // namespace fht
