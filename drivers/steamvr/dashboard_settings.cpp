#include "dashboard_settings.h"

#include <openvr_driver.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <optional>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

#include "common/active_model.h"
#include "common/config.h"
#include "common/fast_hands.h"
#include "tools/settings/conf_file.h"

extern char** environ;

namespace fht {
namespace {

namespace fs = std::filesystem;
using Value = std::variant<bool, int, float, std::string>;
using Values = std::map<std::string, Value>;
constexpr const char* kSection = "driver_fht";
constexpr const char* kCameraSwitchUnit = "fht-fast-hands-settings.service";
constexpr auto kBlendSettleDelay = std::chrono::milliseconds(600);
constexpr int kShouldersPreset = 20;
constexpr int kHandsPreset = 100;
constexpr float kShouldersBlend = 0.2f;
constexpr float kHandsBlend = 1.0f;

// These IDs are matched by the model status rows in settingsschema.vrsettings.
enum ModelStatus { NoModelStatus, MetaStatus, UmeTrackStatus, CustomStatus = 4, StartingStatus };

void log(const std::string& message) {
    vr::VRDriverLog()->Log(("[fht] SteamVR settings: " + message).c_str());
}

std::optional<Value> read(const char* key, const Value& type, bool* unset = nullptr) {
    auto* vr_settings = vr::VRSettings();
    vr::EVRSettingsError error = vr::VRSettingsError_None;
    Value value;
    if (std::holds_alternative<bool>(type)) {
        value = vr_settings->GetBool(kSection, key, &error);
    } else if (std::holds_alternative<int>(type)) {
        value = static_cast<int>(vr_settings->GetInt32(kSection, key, &error));
    } else if (std::holds_alternative<float>(type)) {
        value = vr_settings->GetFloat(kSection, key, &error);
    } else {
        char buffer[vr::k_unMaxSettingsKeyLength] = {};
        vr_settings->GetString(kSection, key, buffer, sizeof(buffer), &error);
        value = std::string(buffer);
    }
    if (unset) *unset = error == vr::VRSettingsError_UnsetSettingHasNoDefault;
    if (error == vr::VRSettingsError_None) return value;
    return std::nullopt;
}

bool write(const char* key, const Value& value) {
    auto* vr_settings = vr::VRSettings();
    vr::EVRSettingsError error = vr::VRSettingsError_None;
    if (auto b = std::get_if<bool>(&value)) vr_settings->SetBool(kSection, key, *b, &error);
    else if (auto i = std::get_if<int>(&value)) vr_settings->SetInt32(kSection, key, *i, &error);
    else if (auto f = std::get_if<float>(&value)) vr_settings->SetFloat(kSection, key, *f, &error);
    else vr_settings->SetString(kSection, key, std::get<std::string>(value).c_str(), &error);
    if (error != vr::VRSettingsError_None) log(std::string("couldn't publish ") + key);
    return error == vr::VRSettingsError_None;
}

int run(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return -1;
    int result = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    if (result == 0) result = posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
    pid_t pid;
    if (result == 0) result = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (result != 0) return -1;
    int status = 0;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited == -1 && errno == EINTR);
    return waited == pid && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

bool camera_switch_pending() {
    // Only "no such unit" permits another launch. A finished transient unit
    // can still reserve its name until systemd collects it.
    return run({"systemctl", "--user", "--no-pager", "status", kCameraSwitchUnit}) != 4;
}

// Pause game input in Room View (#9). The tracker reads it when it starts, so it waits for Apply like the models.
constexpr const char* kRoomViewKey = "suppress_game_input_in_room_view";

bool one_of(const std::string& value, std::initializer_list<const char*> options) {
    return std::find(options.begin(), options.end(), value) != options.end();
}

std::string lower(std::string value) {
    for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

std::string choice(const std::string& value, std::initializer_list<const char*> options) {
    return one_of(value, options) ? value : "custom";
}

const std::array<const char*, 3> kChannels = {"hand_color_red", "hand_color_green", "hand_color_blue"};
const std::array<const char*, 7> kColors = {"8CC7FF", "4FE0C8", "FF7EB6", "F4F4F8", "FFB35C", "A78BFA", "303132"};

std::string color_choice(std::string value) {
    if (lower(value) == "auto") return "auto";
    for (char& c : value) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return std::find(kColors.begin(), kColors.end(), value) == kColors.end() ? "custom" : value;
}

std::array<int, 3> rgb(const std::string& color) {
    if (color.size() == 6 && color.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos) {
        unsigned hex = std::stoul(color, nullptr, 16);
        return {static_cast<int>(hex >> 16), static_cast<int>((hex >> 8) & 255), static_cast<int>(hex & 255)};
    }
    return {244, 244, 248};
}

struct Pending {
    std::string base;
    std::string value;
};

struct PendingBlend {
    float value;
    std::string base;
    std::chrono::steady_clock::time_point apply_at;
};

class DashboardSettings {
public:
    explicit DashboardSettings(const fs::path& path)
        : driver_file_(path), tracker_file_(path.parent_path() / "handtracking.conf"),
          directory_(path.parent_path()), home_(std::getenv("HOME") ? std::getenv("HOME") : ".") {
        // Capture the existing SteamVR values so a settings event can wake a
        // cold worker without reading the files for another driver's writes.
        for (const auto& [key, type] : desired_values()) {
            if (auto value = read(key.c_str(), type)) published_.emplace(key, *value);
        }
    }

    void tick(bool opening, bool closing, bool settings_event_only) {
        if (opening) next_status_ = {};
        Values observed, changes;
        bool reset = false;
        auto observe = [&](const std::string& key, const Value& type) {
            auto previous = published_.find(key);
            bool unset = false;
            auto value = read(key.c_str(), type, &unset);
            if (!value) {
                if (unset && key == "selected_tab" && previous != published_.end()) reset = true;
                return;
            }
            observed.emplace(key, *value);
            if (previous == published_.end() || *value != previous->second) changes.emplace(key, *value);
        };
        auto observe_settings = [&] {
            if (initialized_) {
                for (const auto& [key, type] : published_) observe(key, type);
            } else {
                for (const auto& [key, type] : desired_values()) observe(key, type);
            }
        };
        // SteamVR's driver settings event does not identify a section. Ignore
        // unrelated writes and the notifications from our own publications.
        if (settings_event_only) {
            observe_settings();
            if (changes.empty() && !reset) return;
            observed.clear();
            changes.clear();
            reset = false;
        }
        refresh();
        observe_settings();
        if (!initialized_) {
            auto tab = observed.find("selected_tab");
            if (tab != observed.end()) selected_tab_ = std::clamp(std::get<int>(tab->second), 0, 2);
            initialized_ = true;
        }
        if (reset) {
            selected_tab_ = 0;
            pending_.clear();
            apply_status_.clear();
            pending_blend_.reset();
            custom_color_ = false;
            missing_backend_.clear();
        } else {
            accept(changes, closing || settings_event_only);
        }
        publish(observed);
    }

private:
    static void reload_config(const fs::path& path, Config& config,
                              std::optional<fs::file_time_type>& loaded) {
        std::error_code error;
        auto modified = fs::last_write_time(path, error);
        if (error == std::errc::no_such_file_or_directory) {
            if (loaded) config = Config{};
            loaded.reset();
        } else if (!error && modified != loaded && config.load(path)) {
            loaded = modified;
        }
    }

    void refresh() {
        reload_config(driver_file_, driver_, driver_modified_);
        reload_config(tracker_file_, tracker_, tracker_modified_);
        bool camera_was_switching = camera_switching_;
        if (camera_was_switching || pending_.count("fast_hands"))
            camera_switching_ = camera_switch_pending();
        fast_hands_ = read_fast_hands(directory_.string(),
            (home_ / ".config/openvr/config/cv/xrservice/XRServiceSettings.json").string());
        for (auto it = pending_.begin(); it != pending_.end();) {
            auto saved = baseline(it->first);
            // The running switch may update the saved camera choice after the next edit is staged.
            if (it->first == "fast_hands" && (camera_was_switching || camera_switching_))
                it->second.base = saved;
            if (it->second.base != saved) it = pending_.erase(it);
            else ++it;
        }
        if (!camera_switching_) camera_rate_.clear();
        if (apply_status_ == "camera_busy" && (!camera_switching_ || !pending_.count("fast_hands")))
            apply_status_.clear();
        if (pending_.empty()) apply_status_.clear();

        std::string color = driver_.get_string("hand_color", "auto");
        if (color != disk_color_) {
            disk_color_ = color;
            channels_ = rgb(color);
            custom_color_ = color == color_written_;
        }
        color_written_.clear();
        auto now = std::chrono::steady_clock::now();
        if (now < next_status_) return;
        next_status_ = now + std::chrono::seconds(3);
        tracker_running_ = run({"systemctl", "--user", "is-active", "--quiet", "fht-trackerd"}) == 0;
        active_model_ = tracker_running_ ? read_active_model() : "";
        fs::path models = tracker_.get_path("models_dir", (home_ / ".local/share/frame-hand-tracking/models").string());
        model_directory_ = tracker_.get_path("umetrack_models", (models / "umetrack").string());
        bool meta_hand = have("hand_model.json");
        has_meta_int8_ = meta_hand && have("fwdpe_1view_int8.onnx") && have("fwdpe_2view_int8.onnx");
        has_meta_float_ = meta_hand && have("fwdpe_1view.onnx") && have("fwdpe_2view.onnx");
        has_umetrack_ = have("umetrack_1view_int8.onnx") && have("umetrack_2view_int8.onnx") &&
            (have("umetrack_hand_model.json") || have("hand_model.json"));
        if ((missing_backend_ == "meta" && has_meta()) || (missing_backend_ == "umetrack" && has_umetrack_))
            missing_backend_.clear();
    }

    bool have(const char* name) const {
        std::error_code error;
        return fs::is_regular_file(model_directory_ / name, error);
    }

    bool has_meta() const { return has_meta_int8_ || has_meta_float_; }

    std::string backend() const {
        auto backend = lower(tracker_.get_string("backend", "auto"));
        auto model = lower(tracker_.get_string("umetrack_model", ""));
        return backend == "umetrack" && model.rfind("meta", 0) == 0 ? "meta" : backend;
    }

    std::string baseline(const std::string& key) const {
        if (key == "backend")
            return tracker_.get_string("backend", "auto") + "\n" + tracker_.get_string("umetrack_model", "");
        if (key == "fast_hands") return fast_hands_;
        if (key == "tracking_enabled") return tracker_.get_string("enabled", "1");
        if (key == kRoomViewKey) return tracker_.get_bool(kRoomViewKey, false) ? "1" : "0";  // off by default
        return tracker_.get_string(key, "0");
    }

    void stage(const std::string& key, const std::string& value, const std::string& saved) {
        if (value == saved) pending_.erase(key);
        else pending_.insert_or_assign(key, Pending{baseline(key), value});
    }

    std::string displayed(const std::string& key, const std::string& saved) const {
        auto it = pending_.find(key);
        return it == pending_.end() ? saved : it->second.value;
    }

    bool save(settings::ConfFile& file) {
        std::string error;
        if (file.save(error)) return true;
        log(error);
        return false;
    }

    void apply(settings::ConfFile& tracker) {
        if (pending_.count("fast_hands")) {
            camera_switching_ = camera_switch_pending();
            if (camera_switching_) {
                apply_status_ = "camera_busy";
                return;
            }
        }
        bool restart = false;
        std::string fast;
        for (const auto& [key, edit] : pending_) {
            if (key == "backend") {
                if ((edit.value == "meta" && !has_meta()) || (edit.value == "umetrack" && !has_umetrack_)) continue;
                auto model = tracker.get("umetrack_model", "");
                bool meta = lower(model).rfind("meta", 0) == 0;
                if (edit.value == "meta") {
                    bool available = (model == "meta" && has_meta_float_) || (model == "meta_int8" && has_meta_int8_);
                    if (!available) model = has_meta_int8_ ? "meta_int8" : "meta";
                } else if (edit.value == "umetrack") {
                    if (meta || model.empty()) model = "int8";
                } else if (edit.value == "auto" || meta) {
                    model.clear();
                }
                tracker.set("backend", edit.value);
                tracker.set("umetrack_model", model);
                restart = true;
            } else if (key == kRoomViewKey) {  // the tracker reads it when it starts
                tracker.set(key, edit.value);
                restart = true;
            } else if (key == "tracking_enabled") {
                tracker.set("enabled", edit.value);
            } else if (key == "fast_hands") {
                fast = edit.value;
                tracker.set("fast_hands_max_rate", fast == "auto" ? "60" : fast == "off" ? "0" : fast);
            }
        }
        if (!save(tracker)) {
            apply_status_ = "save_failed";
            return;
        }
        apply_status_.clear();
        if (restart && run({"systemctl", "--user", "--no-block", "restart", "fht-trackerd"}) != 0)
            log("couldn't restart fht-trackerd");
        if (!fast.empty()) {
            std::string script = (home_ / ".local/share/frame-hand-tracking/bin/fast_hands.sh").string();
            // Wait for systemd to start the named service, then let it finish independently.
            if (run({"systemd-run", "--user", "--collect", "--quiet", "--service-type=exec",
                     std::string("--unit=") + kCameraSwitchUnit, script, "set", fast}) == 0) {
                camera_switching_ = true;
                camera_rate_ = fast;
            } else {
                log("couldn't switch the cameras");
                auto camera_edit = pending_.extract("fast_hands");
                pending_.clear();
                pending_.insert(std::move(camera_edit));
                camera_switching_ = camera_switch_pending();
                if (camera_switching_) apply_status_ = "camera_busy";
                return;
            }
        }
        pending_.clear();
    }

    void accept(const Values& changes, bool settle_blend) {
        auto now = std::chrono::steady_clock::now();
        std::string saved_blend = tracker_.get_string("aim_hand_blend", "");
        if (pending_blend_ && pending_blend_->base != saved_blend) pending_blend_.reset();
        if (changes.empty() && (!pending_blend_ || (!settle_blend && now < pending_blend_->apply_at))) return;
        settings::ConfFile driver(driver_file_), tracker(tracker_file_);
        driver.load();
        tracker.load();
        auto toggle = [&](const char* key, settings::ConfFile& file) {
            auto it = changes.find(key);
            if (it != changes.end()) file.set(key, std::get<bool>(it->second) ? "1" : "0");
        };
        auto select = [&](const char* key, settings::ConfFile& file, std::initializer_list<const char*> options) {
            auto it = changes.find(key);
            if (it == changes.end()) return;
            auto& value = std::get<std::string>(it->second);
            if (one_of(value, options)) file.set(key, value);
        };
        auto it = changes.find("selected_tab");
        if (it != changes.end()) selected_tab_ = std::clamp(std::get<int>(it->second), 0, 2);
        select("hand_model", driver, {"ghost", "solid", "capsules", "glove", "passthrough", "off"});
        select("hand_model_when", driver, {"auto", "dashboard", "always"});
        select("lost_hand_hold_ms", driver, {"0", "500", "1000", "2000", "3000"});
        select("streaming_hands", driver, {"frame", "controllers"});
        // One "Dashboard gesture" choice for dashboard_gesture (on/off) and dashboard_hand (which hand). Off keeps
        // the hand for when it's turned back on.
        it = changes.find("dashboard");
        if (it != changes.end()) {
            auto& value = std::get<std::string>(it->second);
            if (value == "off") {
                tracker.set("dashboard_gesture", "0");
            } else if (one_of(value, {"either", "left", "right"})) {
                tracker.set("dashboard_gesture", "1");
                tracker.set("dashboard_hand", value);
            }
        }
        toggle("debug_skeleton", driver);
        toggle("palm_pinch_recenter", tracker);
        toggle("passthrough_pinch", tracker);

        it = changes.find("aim_hand_blend");
        auto preset = changes.find("laser_direction_preset");
        if (it != changes.end()) {
            float value = std::get<float>(it->second);
            if (std::isfinite(value) && value >= 0 && value <= 1)
                pending_blend_ = PendingBlend{value, saved_blend, now + kBlendSettleDelay};
        } else if (preset != changes.end()) {
            int value = std::get<int>(preset->second);
            if (value == kShouldersPreset || value == kHandsPreset) {
                pending_blend_.reset();
                tracker.set("aim_hand_blend", std::to_string(value == kShouldersPreset ? kShouldersBlend : kHandsBlend));
            }
        }
        if (pending_blend_ && (settle_blend || now >= pending_blend_->apply_at)) {
            if (tracker.get("aim_hand_blend", "") == pending_blend_->base)
                tracker.set("aim_hand_blend", std::to_string(pending_blend_->value));
            pending_blend_.reset();
        }
        if (auto strength = changes.find("prediction_strength_pct"); strength != changes.end()) {
            const int percent = std::clamp(std::get<int>(strength->second), 0, 100);
            driver.set("prediction_strength_pct", std::to_string(percent));
        }
        if (auto area = changes.find("hand_passthrough_area_mm"); area != changes.end())
            driver.set("hand_passthrough_area_mm", std::to_string(std::clamp(std::get<int>(area->second), 0, 250)));
        accept_color(changes, driver);

        it = changes.find("tracking_enabled");
        if (it != changes.end()) {
            if (std::get<bool>(it->second)) {
                pending_.erase("tracking_enabled");
                if (!tracker_.get_bool("enabled", true)) tracker.set("enabled", "1");
            } else {
                stage("tracking_enabled", "0", tracker_.get_bool("enabled", true) ? "1" : "0");
            }
        }
        it = changes.find("backend");
        if (it != changes.end()) {
            const auto& value = std::get<std::string>(it->second);
            if (one_of(value, {"auto", "meta", "umetrack"})) {
                missing_backend_.clear();
                if ((value == "meta" && !has_meta()) || (value == "umetrack" && !has_umetrack_))
                    missing_backend_ = value;
                else stage("backend", value, backend());
            }
        }
        it = changes.find(kRoomViewKey);
        if (it != changes.end())
            stage(kRoomViewKey, std::get<bool>(it->second) ? "1" : "0", tracker_.get_bool(kRoomViewKey, false) ? "1" : "0");
        it = changes.find("fast_hands");
        if (it != changes.end()) {
            const auto& value = std::get<std::string>(it->second);
            if (one_of(value, {"off", "auto", "60", "90"})) {
                camera_switching_ = camera_switch_pending();
                stage("fast_hands", value, camera_switching_ && !camera_rate_.empty() ? camera_rate_ : fast_hands_);
            }
        }
        it = changes.find("commit_changes");
        int command = it == changes.end() ? 0 : std::get<int>(it->second);
        if (!save(driver)) {
            channels_ = rgb(disk_color_);
            color_written_.clear();
        }
        if (command == 1) apply(tracker);
        else {
            if (command == -1) pending_.clear();
            save(tracker);
        }
        refresh();
    }

    void accept_color(const Values& changes, settings::ConfFile& driver) {
        auto it = changes.find("hand_color");
        if (it != changes.end()) {
            const auto& value = std::get<std::string>(it->second);
            if (value == "custom") {
                custom_color_ = true;
            } else if (value == "auto" || std::find(kColors.begin(), kColors.end(), value) != kColors.end()) {
                custom_color_ = false;
                driver.set("hand_color", value);
                return;
            }
        }
        if (!custom_color_ && color_choice(disk_color_) != "custom") return;
        bool changed = false;
        for (size_t i = 0; i < channels_.size(); ++i) {
            auto channel = changes.find(kChannels[i]);
            if (channel == changes.end()) continue;
            channels_[i] = std::clamp(std::get<int>(channel->second), 0, 255);
            changed = true;
        }
        if (!changed) return;
        char hex[7];
        std::snprintf(hex, sizeof(hex), "%02X%02X%02X",
                      static_cast<unsigned>(channels_[0]), static_cast<unsigned>(channels_[1]),
                      static_cast<unsigned>(channels_[2]));
        driver.set("hand_color", hex);
        color_written_ = hex;
        custom_color_ = true;
    }

    Values desired_values() {
        auto model = lower(tracker_.get_string("umetrack_model", ""));
        auto chosen = backend();
        if (chosen == "auto")
            chosen = model.rfind("meta", 0) == 0 || (model.empty() && has_meta()) ? "meta"
                   : "umetrack";
        auto status_model = [](const std::string& name) {
            if (name == "meta") return MetaStatus;
            if (name == "umetrack") return UmeTrackStatus;
            return CustomStatus;
        };
        auto rank = [](const std::string& name) {
            return name == "meta" ? 3 : name == "umetrack" ? 2 : 0;
        };
        bool enabled = tracker_.get_bool("enabled", true);
        ModelStatus active = NoModelStatus, standby = NoModelStatus;
        if (!active_model_.empty()) active = status_model(active_model_);
        else if (tracker_running_ && enabled) active = StartingStatus;
        else standby = status_model(chosen);
        int tracking_status = !enabled ? 0 : fast_hands_ == "45" ? 2 : fast_hands_ == "60" ? 3
                                            : fast_hands_ == "90" ? 4 : fast_hands_ == "auto" ? 5 : 1;

        auto hand = lower(tracker_.get_string("dashboard_hand", "either"));
        hand = hand == "both" ? "either" : choice(hand, {"either", "left", "right"});  // the tracker reads both as either
        const bool dashboard = tracker_.get_bool("dashboard_gesture", true);
        float blend = static_cast<float>(tracker_.get_double("aim_hand_blend", kShouldersBlend));
        if (!std::isfinite(blend)) blend = kShouldersBlend;
        blend = std::clamp(blend, 0.0f, 1.0f);
        // Keep the preset dropdown stable while the dashboard is dragging the slider.
        float slider = pending_blend_ ? pending_blend_->value : blend;
        // SteamVR compares select options to the published value. Integer IDs match exactly.
        int preset = blend == kShouldersBlend ? kShouldersPreset : blend == kHandsBlend ? kHandsPreset : 0;
        Values desired{
            {"frame_settings", true}, {"selected_tab", selected_tab_}, {"commit_changes", 0},
            {"has_pending_changes", !pending_.empty()}, {"tracking_status", tracking_status},
            {"apply_status", apply_status_},
            {"active_model_status", static_cast<int>(active)}, {"chosen_model_status", static_cast<int>(standby)},
            {"model_fallback", !active_model_.empty() && rank(active_model_) > 0 && rank(chosen) > rank(active_model_)},
            {"tracker_stopped", !tracker_running_}, {"missing_backend", missing_backend_},
            {"tracking_enabled", displayed("tracking_enabled", enabled ? "1" : "0") == "1"},
            {"backend", displayed("backend", choice(backend(), {"auto", "meta", "umetrack"}))},
            {kRoomViewKey, displayed(kRoomViewKey, tracker_.get_bool(kRoomViewKey, false) ? "1" : "0") == "1"},
            {"fast_hands", displayed("fast_hands", choice(fast_hands_, {"off", "auto", "60", "90"}))},
            {"hand_passthrough_area_mm", std::clamp(driver_.get_int("hand_passthrough_area_mm", 10), 0, 250)},
            {"prediction_strength_pct", std::clamp(driver_.get_int("prediction_strength_pct", 50), 0, 100)},
            {"hand_model", choice(lower(driver_.get_string("hand_model", "ghost")), {"ghost", "solid", "capsules", "glove", "passthrough", "off"})},
            {"hand_color", custom_color_ ? "custom" : color_choice(disk_color_)},
            {"lost_hand_hold_ms", choice(driver_.get_string("lost_hand_hold_ms", "0"), {"0", "500", "1000", "2000", "3000"})},
            {"hand_model_when", choice(lower(driver_.get_string("hand_model_when", "auto")), {"auto", "dashboard", "always"})},
            {"debug_skeleton", driver_.get_bool("debug_skeleton", false)},
            {"dashboard", dashboard ? hand : std::string("off")},
            {"dashboard_gesture", dashboard},  // not shown; the recenter rows require it
            {"palm_pinch_recenter", tracker_.get_int("palm_pinch_recenter", 1) != 0},
            {"passthrough_pinch", tracker_.get_bool("passthrough_pinch", true)},
            {"streaming_hands", choice(lower(driver_.get_string("streaming_hands", "frame")), {"frame", "controllers"})},
            {"laser_direction_preset", preset}, {"aim_hand_blend", slider},
        };
        for (size_t i = 0; i < channels_.size(); ++i) desired.emplace(kChannels[i], channels_[i]);
        return desired;
    }

    void publish(const Values& observed) {
        const auto desired = desired_values();
        for (const auto& [key, value] : desired) {
            auto current = observed.find(key);
            bool same = current != observed.end() ? current->second == value : read(key.c_str(), value) == value;
            if (same || write(key.c_str(), value)) published_.insert_or_assign(key, value);
        }
    }

    fs::path driver_file_, tracker_file_, directory_, home_, model_directory_;
    Config driver_, tracker_;
    std::optional<fs::file_time_type> driver_modified_, tracker_modified_;
    Values published_;
    std::map<std::string, Pending> pending_;
    std::optional<PendingBlend> pending_blend_;
    std::chrono::steady_clock::time_point next_status_{};
    std::string fast_hands_, disk_color_, color_written_, active_model_, missing_backend_;
    std::string camera_rate_, apply_status_;
    bool camera_switching_ = false;
    std::array<int, 3> channels_ = rgb("auto");
    int selected_tab_ = 0;
    bool tracker_running_ = false, has_umetrack_ = false;
    bool has_meta_int8_ = false, has_meta_float_ = false;
    bool custom_color_ = false, initialized_ = false;
};

}  // namespace

void DashboardSettingsWorker::run(const fs::path& driver_config) {
    DashboardSettings settings(driver_config);
    std::unique_lock lock(mutex_);
    auto pending = [this] { return stopping_ || visibility_changed_ || settings_changed_; };
    while (!stopping_) {
        if (visible_) wake_.wait_for(lock, std::chrono::milliseconds(250), pending);
        else wake_.wait(lock, pending);
        if (stopping_) break;

        bool transition = std::exchange(visibility_changed_, false);
        settings_changed_ = false;
        bool visible = visible_;
        lock.unlock();
        settings.tick(transition && visible, transition && !visible, !transition && !visible);
        lock.lock();
    }
    visible_ = visibility_changed_ = settings_changed_ = stopping_ = false;
}

void DashboardSettingsWorker::update(bool visible, bool settings_changed) {
    std::lock_guard lock(mutex_);
    if (visible != visible_) {
        visible_ = visible;
        visibility_changed_ = true;
    }
    // While open the periodic tick already handles settings writes.
    settings_changed_ |= settings_changed && !visible;
    if (visibility_changed_ || settings_changed_) wake_.notify_one();
}

void DashboardSettingsWorker::stop() {
    std::lock_guard lock(mutex_);
    stopping_ = true;
    wake_.notify_one();
}

}  // namespace fht
