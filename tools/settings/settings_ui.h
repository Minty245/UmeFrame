// fht_settings: the settings page (RmlUi data model), styled like Pyrowave Link's overlay. The overlay (main.cpp) and
// the preview (--preview) both drive it.
#pragma once
#include <functional>
#include <memory>
#include <string>

namespace Rml { class Context; }

namespace fht::settings {

struct Paths {
    std::string config_dir;  // handtracking.conf, driver.txt, hands/
    std::string models_dir;  // holds umetrack/ (which models are installed); empty: handtracking.conf's models_dir
    std::string xrservice_settings;  // XRService's user settings (tracking frequency); empty: none (previews)
    static Paths defaults();  // ~/.config/frame-hand-tracking; models as handtracking.conf says
};

struct Hooks {
    std::function<void()> close;              // the Close button: the app quits
    std::function<bool()> restart_tracker;    // Apply: systemctl --user restart fht-trackerd
    std::function<int()> tracker_running;     // 1 running, 0 not, -1 unknown (not asked)
    // Apply of tracking frequency: fast_hands.sh set off | auto | 60 | 90, as its own systemd unit so it outlives this
    // page. Auto needs live switching. False if the unit couldn't be started.
    std::function<bool(const std::string&)> fast_hands;
};

class Page {
public:
    static bool load_fonts(const std::string& assets_dir);
    Page(Rml::Context* ctx, const std::string& assets_dir, Paths paths, Hooks hooks);
    ~Page();
    bool ok() const;
    // Every loop: re-reads the files if they changed, saves edits. True if the page needs drawing again.
    bool tick(double now_s);
    void update_context();  // Context::Update, with bindings syncing not taken as user edits
    // Preview and tests: "action:themes" (the keyboard's themes, "action:themes:Light" a group of them), "tab:tracking", "tab:hands", "tab:gestures", "confirm_off", "pending" (a model change waiting
    // for Apply), "closable" (the app's Close button).
    void show(const std::string& what);
    // Tallest tab (but the guide), in px, for sizing the overlay texture once.
    float tallest(const std::string& root_id);

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace fht::settings
