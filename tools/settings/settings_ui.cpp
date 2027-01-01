// fht_settings: the settings page. See settings_ui.h.
#include "settings_ui.h"

#include <RmlUi/Core.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <vector>

#include "common/active_model.h"
#include "common/fast_hands.h"
#include "conf_file.h"
#include "../keyboard_themes.h"

namespace fht::settings {

namespace fs = std::filesystem;

Paths Paths::defaults() {
    const char* home = std::getenv("HOME");
    std::string h = home ? home : ".";
    return {h + "/.config/frame-hand-tracking", "",  // models: where handtracking.conf says (models_dir)
            h + "/.config/openvr/config/cv/xrservice/XRServiceSettings.json"};
}

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// A switch's value as the tracker and the driver read it (Config::get_bool): 1/true/yes/on, 0/false/no/off; anything
// else (or nothing) is the default.
bool truthy(const std::string& v, bool def) {
    std::string s = lower(v);
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    return def;
}

// "~/x" -> $HOME/x, as Config::get_path.
std::string expand(const std::string& p) {
    const char* home = std::getenv("HOME");
    return p.rfind("~/", 0) == 0 && home ? std::string(home) + p.substr(1) : p;
}

enum class File { Tracker, Driver };
enum class Kind { Switch, Choice, Swatches };

struct Opt {
    Rml::String id, label, swatch;  // swatch: a color (#rrggbb) for color choices
    bool on = false, off = false;   // off: can't be picked (models not installed)
};

struct Row {
    Rml::String key, label, hint, kind, note;
    bool on = false, last = false, pending = false, off = false;
    std::vector<Opt> options;
};

struct Tab {
    Rml::String id, label;
    bool on = false;
};

// Each tab's rows, all built and one shown (swapping one list's rows makes RmlUi read options that just went away).
struct Card {
    Rml::String id;
    bool shown = false;
    std::vector<Row> rows;
};

// The Guide tab: what each gesture does, with its picture (assets/guide, drawn by dev/guide_pictures.py).
struct Tip {
    Rml::String picture, title, text;
};
struct TipGroup {
    Rml::String title;
    std::vector<Tip> tips;
};

// The keyboard's themes, on their own page (See all): each a small picture of the keyboard, in groups, all built and one shown.
struct ThemePicture {
    Rml::String id, name, picture;  // picture: see keyboard_picture() in main.cpp
    bool on = false, end = false;   // end: the last of its line of three
};
struct ThemeGroup {
    Rml::String id, label;
    bool shown = false;
    std::vector<ThemePicture> themes;
};
constexpr const char* kThemeGroups[] = {"Dark", "Color", "Light", "Special"};  // as keyboardview::Group

struct Chip {
    Rml::String text;
    int kind = 0;  // 1 pink, 2 mint, 3 gray, 4 green (good models running)
};

// The hand colors offered (hand_color in driver.txt; auto = the look's own).
const char* const kColors[][2] = {{"8CC7FF", "Pale blue"}, {"4FE0C8", "Mint"}, {"FF7EB6", "Pink"},
                                   {"F4F4F8", "White"},     {"FFB35C", "Amber"}, {"A78BFA", "Violet"},
                                   {"303132", "Gray"}};

// Settings the tracker only reads when it starts: changed together, written by Apply (which restarts it).
bool needs_restart(const std::string& key) {
    return key == "backend" || key == "suppress_game_input_in_room_view" || key == "surface_touchpad_position" ||
           key == "surface_keyboard" || key == "surface_keyboard_swipe_typing" || key == "surface_keyboard_autocorrect" ||
           key == "surface_touchpad" || key == "surface_touchpad_hand" || key == "surface_touchpad_natural_scroll";
}

// The touchpad's glide, one row for two settings (ms, 0 = off): the pointer's and the page's, with their defaults.
constexpr const char* kGlide[2][2] = {{"surface_touchpad_glide_ms", "300"}, {"surface_touchpad_scroll_glide_ms", "500"}};

}  // namespace

struct Page::Impl {
    Rml::Context* ctx;
    Paths paths;
    Hooks hooks;
    ConfFile tracker, driver;
    std::map<std::string, std::string> pending;  // restart settings waiting for Apply
    double next_poll = 0, next_status = 0;
    int running = -1;
    std::string active;  // the models the tracker really started (fht-trackerd.model), "" = not yet / not running
    std::string pc;      // the PC's UmeFrame doesn't match (fht-trackerd.pc): pc_older, pc_newer, pc_missing or ""
    int prediction = 50;
    int hand_area = 20;            // the slider's place, 0-100: finer at the small end
    Rml::String hand_area_text;    // what it stands for
    static constexpr int kMostArea = 250;  // mm
    static int area_mm(int at) { return int(std::lround(kMostArea * at * at / 10000.0)); }
    bool in_update = false, changed = true;
    std::string fast;  // tracking frequency now: off | auto | 60 | 90 (45: left by 1.1.x in XRService's file)
    Rml::ElementDocument* doc = nullptr;
    Rml::DataModelHandle model;

    // bound
    Rml::String tab = "tracking", error, apply_note;
    std::vector<Tab> tabs;
    std::vector<Card> cards;
    std::vector<Chip> chips;
    std::vector<TipGroup> guide;
    std::vector<ThemeGroup> theme_groups;
    Rml::String theme_picture;  // the one in use
    bool guide_shown = false, themes_shown = false;
    bool apply_shown = false, confirm_shown = false, closable = false;

    Impl(Rml::Context* c, Paths p, Hooks h)
        : ctx(c), paths(std::move(p)), hooks(std::move(h)), tracker(fs::path(paths.config_dir) / "handtracking.conf"),
          driver(fs::path(paths.config_dir) / "driver.txt") {
        closable = static_cast<bool>(hooks.close);
        tracker.load();
        driver.load();
        fast = paths.xrservice_settings.empty() ? "off" : read_fast_hands(paths.config_dir, paths.xrservice_settings);
    }

    ConfFile& file(File f) { return f == File::Tracker ? tracker : driver; }

    std::string value(File f, const std::string& key, const std::string& def) {
        if (f == File::Tracker) {
            auto it = pending.find(key);
            if (it != pending.end()) return it->second;
        }
        return file(f).get(key, def);
    }
    // A switch, read as the tracker or driver reads it.
    bool flag(File f, const std::string& key, bool def) { return truthy(value(f, key, ""), def); }
    // Whether the touchpad's pointer (0) or page (1) glides; with_pending: as chosen on the page, not yet applied.
    bool glides(int i, bool with_pending) {
        const std::string v = with_pending ? value(File::Tracker, kGlide[i][0], kGlide[i][1]) : tracker.get(kGlide[i][0], kGlide[i][1]);
        return std::atoi(v.empty() ? kGlide[i][1] : v.c_str()) > 0;
    }
    // A choice: the readers compare these in lower case.
    std::string word(File f, const std::string& key, const std::string& def) { return lower(value(f, key, def)); }

    // The tracker's model folder: umetrack_models, else models_dir/umetrack, from handtracking.conf (--models-dir wins).
    std::string ume_dir() const {
        std::string root = !paths.models_dir.empty() ? paths.models_dir
                         : expand(tracker.get("models_dir", "~/.local/share/frame-hand-tracking/models"));
        return paths.models_dir.empty() ? expand(tracker.get("umetrack_models", root + "/umetrack")) : root + "/umetrack";
    }

    bool have(const std::string& name) const {
        std::error_code ec;
        return fs::exists(fs::path(ume_dir()) / name, ec);
    }
    bool have_meta() const {
        return have("hand_model.json") && ((have("fwdpe_1view_int8.onnx") && have("fwdpe_2view_int8.onnx")) ||
                                           (have("fwdpe_1view.onnx") && have("fwdpe_2view.onnx")));
    }
    bool have_keyboard() const { return have("skb_v32_int8.onnx") || have("skb_v32.onnx"); }  // built since 1.3.0
    // The desk keyboard and the thumb gestures are Meta's models'.
    bool uses_meta() { return backend_now() == "meta" || active == "meta" || (backend_now() == "auto" && have_meta()); }
    bool have_umetrack() const {
        return have("umetrack_1view_int8.onnx") && have("umetrack_2view_int8.onnx") &&
               (have("umetrack_hand_model.json") || have("hand_model.json"));
    }

    // The tracking choice as the page shows it: auto | meta | umetrack (older configs: backend = umetrack
    // with umetrack_model = meta_int8 is Meta's).
    std::string backend_choice() {
        std::string b = word(File::Tracker, "backend", "auto");
        std::string m = word(File::Tracker, "umetrack_model", "");
        if (b == "umetrack" && m.rfind("meta", 0) == 0) return "meta";
        return b;
    }

    std::vector<std::string> custom_hands() const {
        std::vector<std::string> out;
        std::error_code ec;
        for (auto it = fs::directory_iterator(fs::path(paths.config_dir) / "hands", ec);
             !ec && it != fs::directory_iterator(); it.increment(ec))
            if (it->path().extension() == ".glb") out.push_back(it->path().stem().string());
        std::sort(out.begin(), out.end());
        return out;
    }

    Row choice(const char* key, const char* label, const char* hint, const std::string& cur,
               std::vector<std::pair<std::string, std::string>> opts) {
        Row r{key, label, hint, "choice"};
        for (auto& o : opts) r.options.push_back({o.first, o.second, "", o.first == cur});
        return r;
    }
    Row toggle(const char* key, const char* label, const char* hint, bool on) {
        Row r{key, label, hint, "switch"};
        r.on = on;
        return r;
    }

    // The gestures that are turned on, and no others.
    void build_guide() {
        auto on = [&](const char* key, bool def) { return flag(File::Tracker, key, def); };
        auto pic = [](const char* name) { return Rml::String("guide/") + name + ".png"; };
        TipGroup hands{"Hands", {}};
        auto& h = hands.tips;
        h.push_back({pic("click"), "Click", "Point, then pinch your thumb and index finger."});
        h.push_back({pic("scroll"), "Scroll", "Pinch your thumb and middle finger, then move up or down. Let go while moving to flick."});
        h.push_back({pic("right_click"), "Right click", "Pinch your thumb and little finger. In games: the menu button."});
        if (uses_meta()) {
            h.push_back({pic("thumb"), "Thumb swipe", "Slide your thumb along or across your index finger to scroll."});
            if (word(File::Tracker, "thumb_tap", "trigger") == "trigger")
                h.push_back({pic("thumb_tap"), "Thumb tap", "Tap your thumb on the side of your index finger to click."});
        }
        if (on("dashboard_gesture", true)) {
            const std::string side = word(File::Tracker, "dashboard_hand", "either");
            const std::string palm = side == "left" ? "Look at your left palm" : side == "right" ? "Look at your right palm" : "Look at your palm";
            const bool recenter = on("palm_pinch_recenter", true);
            h.push_back({pic("dashboard"), "Dashboard", palm + ", pinch your thumb and index finger" + (recenter ? ", and let go." : ".")});
            if (recenter) h.push_back({pic("recenter"), "Recenter", "The same, but keep holding until the ring fills. Then let go."});
        }
        if (on("passthrough_pinch", true))
            h.push_back({pic("passthrough"), "See your room", "Look at both palms, pinch with both hands and hold still a moment."});
        guide = {hands};
        if (!uses_meta() || !on("surface_keyboard", true) || !have_keyboard()) return;
        const bool alone = on("surface_touchpad", false) && word(File::Tracker, "surface_touchpad_position", "beside") == "alone";
        TipGroup keys{alone ? "Desk touchpad and small keyboard" : "Desk keyboard", {}};
        auto& k = keys.tips;
        k.push_back({pic("place"), "Place it", alone ? "Rest both hands flat on your desk for a moment. The touchpad appears between them."
                                                     : "Rest both hands flat on your desk for a moment. The keys appear under them."});
        k.push_back({pic("carry"), "Move it", std::string("Pinch the bar below the ") + (alone ? "touchpad" : "keys") + " and take it where you want it. Off the desk it tilts with your hand too."});
        k.push_back({pic("pats"), "Bring it to your hands", "Pat the desk twice with both hands, then leave them where you want it."});
        k.push_back({pic("lock"), "Lock and Close", "The lock keeps it where it is. The X puts it away: pat the desk twice to bring it back."});
        if (!alone) k.push_back({pic("caps"), "Caps Lock", "Tap Shift twice, quickly. A light on Shift shows it's on."});
        const std::string hold = word(File::Tracker, "surface_keyboard_hold", "backspace");
        if (hold.find("backspace") != std::string::npos || hold == "all")
            k.push_back({pic("hold"), "Repeat a key", "Keep your finger down on Backspace or Enter."});
        std::string swipe = hold == "all" ? "off" : word(File::Tracker, "surface_keyboard_swipe", "space, backspace");
        const size_t back = swipe.find("backspace");
        if (back != std::string::npos) swipe.erase(back, 9);
        if (swipe.find("space") != std::string::npos)
            k.push_back({pic("swipe_space"), "Move the text cursor", "Press the space bar and slide along it."});
        if (back != std::string::npos)
            k.push_back({pic("swipe_back"), "Highlight words", "Press Backspace and slide left. Then press it again to erase them, or type over them."});
        if (hold != "all" && on("surface_keyboard_swipe_typing", true))
            k.push_back({pic("swipe_word"), "Swipe a word", "Press its first letter, slide over the others, then lift. Wrong word? Tap another above the keys, or Backspace."});
        if (on("surface_keyboard_autocorrect", false))
            k.push_back({pic("undo"), "Undo autocorrect", "Press Backspace right after it changes a word, or tap another above the keys."});
        k.push_back({pic("raise"), "Get your laser back", "Lift your hand about 10 cm (4 in) above the desk."});
        guide.push_back(keys);
        if (!on("surface_touchpad", false)) return;
        TipGroup pad{"Desk touchpad", {}};
        auto& p = pad.tips;
        p.push_back({pic("point"), "Move the pointer", glides(0, true) ? "Slide your index or middle finger. Flick it and the pointer rolls on."
                                                                        : "Slide your index or middle finger."});
        p.push_back({pic("tap"), "Click", "Tap with one finger."});
        p.push_back({pic("drag"), "Drag", "Tap, then touch again right away and slide."});
        p.push_back({pic("tap2"), "Right click", "Tap with two fingers."});
        p.push_back({pic("tap3"), "Middle click", "Tap with three fingers."});
        p.push_back({pic("scroll2"), "Scroll", "Slide two fingers. The faster you go, the further it scrolls."});
        if (hold != "all" && on("surface_keyboard_swipe_typing", true))
            p.push_back({pic("small"), "Small keyboard", "Tap \"abc\" in the corner to swipe words there with one hand. Tap the corner again for the touchpad."});
        if (!alone) p.push_back({pic("full_pad"), "Big touchpad", "Tap the touchpad button above the keys to use the whole keyboard as one. Tap it again for the keys."});
        guide.push_back(pad);
    }

    // A small picture of the keyboard in this theme, with the key shape and accent color chosen: main.cpp draws it.
    std::string keyboard_picture(const keyboardview::Theme& t) {
        char radius[16];
        std::snprintf(radius, sizeof(radius), "%.2f", keyboardview::shape_radius(word(File::Driver, "keyboard_key_shape", "auto"), t));
        return std::string("?keyboard/") + t.id + "/" + lower(value(File::Driver, "keyboard_accent_color", "auto")) + "/" + radius;
    }
    void build_themes() {
        const keyboardview::Theme& now = keyboardview::find_theme(word(File::Driver, "keyboard_theme", "steam"));
        theme_picture = keyboard_picture(now);
        std::string shown;
        for (const ThemeGroup& g : theme_groups)
            if (g.shown) shown = g.id;
        if (!themes_shown || shown.empty()) shown = kThemeGroups[static_cast<size_t>(now.group)];  // opens at the one in use
        theme_groups.clear();
        for (const char* id : kThemeGroups) theme_groups.push_back({id, id, id == shown, {}});
        for (const keyboardview::Theme& t : keyboardview::kThemes) {
            std::vector<ThemePicture>& in = theme_groups[static_cast<size_t>(t.group)].themes;
            in.push_back({t.id, t.name, keyboard_picture(t), t.id == std::string(now.id), in.size() % 3 == 2});
        }
    }

    void rebuild() {
        tabs = {{"tracking", "Tracking", tab == "tracking"},
                {"hands", "Hand model", tab == "hands"},
                {"gestures", "Gestures", tab == "gestures"}};
        const bool keyboard = flag(File::Tracker, "surface_keyboard", true);
        if (uses_meta()) tabs.push_back({"keyboard", "Keyboard", tab == "keyboard"});
        else if (tab == "keyboard") tabs[0].on = true, tab = "tracking";
        guide_shown = tab == "guide";
        tabs.push_back({"guide", "Guide", guide_shown});
        build_guide();
        build_themes();
        themes_shown = themes_shown && tab == "keyboard" && keyboard;
        bool enabled = flag(File::Tracker, "enabled", true);
        cards = {{"tracking"}, {"hands"}, {"gestures"}, {"keyboard"}};
        for (Card& card : cards) {
            card.shown = card.id == tab && !themes_shown;
            std::vector<Row>& rows = card.rows;
            if (card.id == "tracking") {
                Row on = toggle("enabled", "Hand tracking",
                                enabled ? "On. Turning it off asks first: your hands stop working"
                                        : "Off: no hands until it's back on",
                                enabled);
                // Steam Link needs the same UmeFrame on both sides (the PC's driver says which version it reads), or
                // the hands do nothing while streaming.
                if (std::string n = fht::pc_mismatch_note(pc); !n.empty()) on.note = n;
                rows.push_back(on);
                std::string b = backend_choice();
                Row m = choice("backend", "Tracking models", "Auto will pick the best model available, in order: Meta, UmeTrack.", b,
                               {{"auto", "Auto"}, {"meta", "Meta’s"}, {"umetrack", "UmeTrack"}});
                for (Opt& o : m.options) {
                    if (o.id == "meta") o.off = !have_meta();
                    if (o.id == "umetrack") o.off = !have_umetrack();
                }
                m.pending = pending.count("backend") != 0;
                if (m.options[1].off) m.note = "Meta’s models are missing. Run the installer again to build them.";
                if (m.options[2].off) {
                    if (!m.note.empty()) m.note += " ";
                    m.note += "UmeTrack’s models are missing. Run the installer again to install them.";
                }
                if (std::none_of(m.options.begin(), m.options.end(), [](const Opt& o) { return o.on; }))
                    m.note = "handtracking.conf has backend = " + b +
                             ", which isn’t an option (treated as Auto): pick one to change it";
                rows.push_back(m);
                prediction = std::clamp(std::atoi(driver.get("prediction_strength_pct", "50").c_str()), 0, 100);
                rows.push_back({"prediction_strength_pct", "Prediction strength",
                                "At 0%, hands still move at the display rate.", "prediction"});
                // Tracking frequency: more camera frames for the hands, switched live through camtap (fast_hands.sh). 60 keeps
                // the controllers (XRService's controller mode at that rate); 90 turns them off for the most hand
                // frames. 45 was dropped: controller mode ignores it. One description whatever it's set to (a user who read it while off didn't know why their
                // controllers stopped tracking at 90, 2026-12-09).
                std::string fh = pending.count("fast_hands") ? pending["fast_hands"] : fast;
                Row f = choice("fast_hands", "Tracking frequency",
                               "Auto: 60 Hz while both hands are tracked. 90 Hz: controllers stop tracking. Higher rates "
                               "use more battery.",
                               fh == "45" ? std::string("off") : fh,
                               {{"off", "Default"}, {"auto", "Auto 60 Hz"}, {"60", "60 Hz"}, {"90", "90 Hz"}});
                f.pending = pending.count("fast_hands") != 0;
                if (!paths.xrservice_settings.empty() && !hooks.fast_hands) f.off = true;
                if (fh.rfind("mode ", 0) == 0) f.note = "XRService's settings have camera " + fh + " (set by hand)";
                if (fh == "45") f.note = "XRService's settings have 45 Hz from an older version (no controllers): pick one";
                rows.push_back(f);
            } else if (card.id == "hands") {
                std::string hm = value(File::Driver, "hand_model", "ghost");
                Row look = choice("hand_model", "Hand model", "Shown while no game draws its own hands", lower(hm),
                                  {{"ghost", "Ghost"}, {"solid", "Solid"}, {"capsules", "Capsules"}, {"glove", "Glove"},
                                   {"passthrough", "Real hands"}, {"off", "Off"}});
                bool builtin = std::any_of(look.options.begin(), look.options.end(), [](const Opt& o) { return o.on; });
                Row c{"hand_model", "Your models", "", "choice"};
                std::vector<std::string> mine = custom_hands();
                // Room for four on the row; the one in use always shows.
                auto used = std::find(mine.begin(), mine.end(), hm);
                if (builtin) used = mine.end();
                if (used != mine.end() && used - mine.begin() >= 4) std::iter_swap(used, mine.begin() + 3);
                for (size_t i = 0; i < mine.size() && i < 4; ++i)
                    c.options.push_back({mine[i], mine[i], "", !builtin && mine[i] == hm});
                c.hint = mine.empty() ? "Put .glb hands in ~/.config/frame-hand-tracking/hands"
                       : mine.size() <= 4 ? "From ~/.config/frame-hand-tracking/hands"
                                          : "First four of " + std::to_string(mine.size()) + "; others: hand_model in driver.txt";
                if (!builtin && used == mine.end())  // a file name or path the page doesn't list
                    look.note = "driver.txt has hand_model = " + hm;
                rows.push_back(look);
                if (lower(hm) == "passthrough") {
                    const int mm = std::clamp(std::atoi(driver.get("hand_passthrough_area_mm", "10").c_str()), 0, kMostArea);
                    if (area_mm(hand_area) != mm) hand_area = int(std::lround(100 * std::sqrt(double(mm) / kMostArea)));
                    hand_area_text = std::to_string(mm) + " mm";
                    rows.push_back({"hand_passthrough_area_mm", "Area around your hands",
                                    "Small: your hands’ shape. Big: a circle around them.", "area"});
                }
                rows.push_back(c);
                std::string col = lower(value(File::Driver, "hand_color", "auto"));
                Row s{"hand_color", "Model tint", "Auto: the look's own", "swatches"};
                s.options.push_back({"auto", "Auto", "", col == "auto"});
                for (auto& k : kColors) {
                    std::string id = k[0];
                    bool on = col.size() >= 6 && std::equal(id.begin(), id.end(), col.end() - 6, [](char a, char b) {
                                  return std::toupper(static_cast<unsigned char>(a)) == std::toupper(static_cast<unsigned char>(b));
                              });
                    s.options.push_back({id, k[1], "#" + id, on});
                }
                if (std::none_of(s.options.begin(), s.options.end(), [](const Opt& o) { return o.on; }))
                    s.note = "driver.txt has hand_color = " + value(File::Driver, "hand_color", "");
                rows.push_back(s);
                rows.push_back(choice("lost_hand_hold_ms", "Lost hand hold", "Keep the last pose still while releasing all controls.",
                                      value(File::Driver, "lost_hand_hold_ms", "0"),
                                      {{"0", "Off"}, {"500", "0.5 s"}, {"1000", "1 s"}, {"2000", "2 s"}, {"3000", "3 s"}}));
                rows.push_back(choice("hand_model_when", "Visibility", "",
                                      word(File::Driver, "hand_model_when", "auto"),
                                      {{"auto", "Dashboard & No App"}, {"dashboard", "Dashboard Only"}, {"always", "Always"}}));
                rows.push_back(toggle("debug_skeleton", "Debug skeleton", "Overlays tracked joints + the SteamVR skeleton.",
                                      flag(File::Driver, "debug_skeleton", false)));
            } else if (card.id == "keyboard") {
                auto later = [&](Row row) {  // waits for Apply
                    row.pending = pending.count(row.key) != 0;
                    rows.push_back(row);
                };
                Row main = toggle("surface_keyboard", "Desk keyboard", "Rest both hands flat on your desk and it appears under them.", keyboard);
                if (keyboard && word(File::Driver, "hand_model", "ghost") == "off" && !flag(File::Driver, "debug_skeleton", false))
                    main.note = "Needs the hand model, which is off";
                if (keyboard && !have_keyboard()) main.note = "Your Meta models are from before the keyboard. Run the installer again to add it";
                later(main);
                if (!keyboard) {
                    rows.back().last = true;
                    continue;
                }
                later(toggle("surface_keyboard_swipe_typing", "Swipe typing", "Slide from letter to letter, then lift. English.",
                             flag(File::Tracker, "surface_keyboard_swipe_typing", true)));
                later(toggle("surface_keyboard_autocorrect", "Autocorrect", "Space fixes the word before it. Backspace right after undoes that.",
                             flag(File::Tracker, "surface_keyboard_autocorrect", false)));
                const keyboardview::Theme& now = keyboardview::find_theme(word(File::Driver, "keyboard_theme", "steam"));
                rows.push_back({"keyboard_theme", "Theme", now.name, "theme"});
                const std::string ac = lower(value(File::Driver, "keyboard_accent_color", "auto"));
                Row a{"keyboard_accent_color", "Accent color", "Enter and pressed keys. Auto: the theme’s", "swatches"};
                a.options.push_back({"auto", "Auto", "", ac == "auto"});
                for (auto& k : kColors)
                    if (std::string(k[0]) != "303132") a.options.push_back({k[0], k[1], std::string("#") + k[0], ac == lower(k[0])});
                if (std::none_of(a.options.begin(), a.options.end(), [](const Opt& o) { return o.on; }))
                    a.note = "driver.txt has keyboard_accent_color = " + ac;
                rows.push_back(a);
                rows.push_back(choice("keyboard_effect", "Key effect", "What a key does after you press it", word(File::Driver, "keyboard_effect", "off"),
                                      {{"off", "Off"}, {"fade", "Fade"}, {"ripple", "Ripple"}, {"heat", "Heat"}}));
                rows.push_back(choice("keyboard_key_shape", "Key shape", "Auto: the theme’s", word(File::Driver, "keyboard_key_shape", "auto"),
                                      {{"auto", "Auto"}, {"square", "Square"}, {"rounded", "Rounded"}, {"round", "Round"}}));
                rows.push_back(choice("keyboard_opacity", "Opacity", "How much of your desk shows through",
                                      value(File::Driver, "keyboard_opacity", "80"),
                                      {{"40", "40%"}, {"60", "60%"}, {"80", "80%"}, {"100", "100%"}}));
                rows.push_back(choice("keyboard_idle_opacity", "When your hands leave", "",
                                      value(File::Driver, "keyboard_idle_opacity", "35"),
                                      {{"100", "Stay"}, {"35", "Fade"}, {"0", "Hide"}}));
                rows.push_back(choice("keyboard_sound", "Key sound", "", word(File::Driver, "keyboard_sound", "light"),
                                      {{"off", "Off"}, {"light", "Light"}, {"deep", "Deep"}}));
                // One row for surface_touchpad (on/off) and where it goes: Meta has it beside the keys, a laptop below.
                Row p = choice("touchpad", "Touchpad", "Beside or below the keys, or without them for a small desk",
                               flag(File::Tracker, "surface_touchpad", false) ? word(File::Tracker, "surface_touchpad_position", "beside") : "off",
                               {{"off", "Off"}, {"beside", "Beside"}, {"below", "Below"}, {"alone", "On its own"}});
                p.pending = pending.count("surface_touchpad") || pending.count("surface_touchpad_position");
                rows.push_back(p);
                // Also taste: which way scrolling goes is what your other computer does, and some like a pointer that rolls
                // on, some want it to stop where the finger does.
                if (flag(File::Tracker, "surface_touchpad", false)) {
                    const bool beside = word(File::Tracker, "surface_touchpad_position", "beside") == "beside";
                    Row hand = choice("surface_touchpad_hand", "Touchpad hand",
                                      beside ? "Which hand uses it. The touchpad is on that side of the keys" : "Which hand uses it",
                                      word(File::Tracker, "surface_touchpad_hand", "right"), {{"left", "Left"}, {"right", "Right"}});
                    later(hand);
                    Row n = toggle("surface_touchpad_natural_scroll", "Natural scrolling", "The page follows your fingers, as on a Mac.",
                                   flag(File::Tracker, "surface_touchpad_natural_scroll", false));
                    later(n);
                    const bool on[2] = {glides(0, true), glides(1, true)};
                    Row g = choice("glide", "Trackball glide", "Flick and lift: it rolls on. Touch the pad to stop it.",
                                   on[0] ? (on[1] ? "both" : "pointer") : on[1] ? "scroll" : "off",
                                   {{"off", "Off"}, {"pointer", "Pointer"}, {"scroll", "Scrolling"}, {"both", "Both"}});
                    g.pending = pending.count(kGlide[0][0]) || pending.count(kGlide[1][0]);
                    rows.push_back(g);
                }
            } else {
                bool dashboard = flag(File::Tracker, "dashboard_gesture", true);
                bool recenter = flag(File::Tracker, "palm_pinch_recenter", true);
                // One row for dashboard_gesture (on/off) and dashboard_hand (which hand).
                std::string dh = word(File::Tracker, "dashboard_hand", "either");
                if (dh == "both") dh = "either";  // the tracker reads both as either
                rows.push_back(choice("dashboard", "Dashboard gesture",
                                      recenter ? "Looking at your palm, pinch your thumb and index finger, then release."
                                               : "Looking at your palm, pinch your thumb and index finger.",
                                      dashboard ? dh : "off",
                                      {{"off", "Off"}, {"either", "Either hand"}, {"left", "Left hand"}, {"right", "Right hand"}}));
                if (dashboard)
                    rows.push_back(toggle("palm_pinch_recenter", "Recenter gesture",
                                          "Hold the dashboard gesture until the recenter indicator fills, then release.",
                                          recenter));
                Row room = toggle("suppress_game_input_in_room_view", "Pause game input in Room View",
                                  "Keep using your hands in the dashboard. Open each hand to resume game input",
                                  flag(File::Tracker, "suppress_game_input_in_room_view", false));
                room.pending = pending.count(room.key) != 0;
                rows.push_back(room);
                rows.push_back(toggle("passthrough_pinch", "Passthrough gesture", "Hold an open-palm pinch with both hands.",
                                      flag(File::Tracker, "passthrough_pinch", true)));
                // streaming_hands (driver.txt): Steam Link builds each PC controller once, from what holds that hand
                // on the Frame, so the Frame's hands and late controllers can't both work while streaming.
                std::string sh = lower(value(File::Driver, "streaming_hands", "frame"));
                Row st = choice("streaming_hands", "While streaming from a PC, prioritize",
                                sh == "controllers" ? "This option may help some games recognize your controllers consistently. "
                                                      "But, you may not be able to interact with the dashboard using your hands. "
                                                      "Hand tracking always works on the PC side."
                                                    : "This is the default behavior. Turn your controllers on before starting "
                                                      "SteamVR streaming. Hand tracking always works for both Frame and the PC.",
                                sh == "controllers" ? "controllers" : "frame", {{"frame", "Hands"}, {"controllers", "Controllers"}});
                rows.push_back(st);
                // aim_hand_blend: 0.2 (default) = Meta's ray from the shoulder through the hand, 1 = along the hand.
                std::string ab = value(File::Tracker, "aim_hand_blend", "0.2");
                double abv = std::atof(ab.c_str());
                std::string cur = abv >= 0.99 ? "1" : std::fabs(abv - 0.2) < 0.01 ? "0.2" : "";
                Row l = choice("aim_hand_blend", "Laser direction", "Shoulders aim through your hand. Hands aim along your hand.",
                               cur, {{"0.2", "Shoulders"}, {"1", "Hands"}});
                if (cur.empty()) l.note = "handtracking.conf has aim_hand_blend = " + ab;
                rows.push_back(l);
            }
            if (!rows.empty()) rows.back().last = true;
        }

        apply_shown = !pending.empty();
        apply_note = pending.count("fast_hands")
                         ? (pending.size() > 1 ? "Applying switches the cameras live and restarts hand tracking: your hands "
                                                 "drop out for a second or two."
                                               : "Applying switches the cameras live: head tracking keeps going.")
                         : "Applying restarts hand tracking: your hands drop out for a second or two.";
        chips.clear();
        // Tracking frequency rides on the first chip (a chip of its own squeezed the title).
        bool fast_on = fast == "45" || fast == "60" || fast == "90";
        chips.push_back({enabled ? (fast == "auto" ? "Tracking on, Auto 60 Hz"
                                                  : fast_on ? "Tracking on, " + fast + " Hz" : "Tracking on") : "Tracking off",
                         enabled ? 2 : 1});
        std::string b = backend_now();  // what's running (not a choice waiting for Apply)
        if (b == "auto") {  // as the tracker resolves it (select_tracking_model)
            std::string m = lower(tracker.get("umetrack_model", ""));
            b = m.rfind("meta", 0) == 0 || (m.empty() && have_meta()) ? "meta"
              : "umetrack";
        }
        // The model chip shows what the tracker really runs (after any fallback), green for Meta's or UmeTrack.
        auto name = [](const std::string& m) -> std::string {
            return m == "meta" ? "Meta’s models" : m == "umetrack" ? "UmeTrack"
                 : "Custom (handtracking.conf)";
        };
        if (running == 1 && !active.empty()) {
            std::string t = "Active model: " + name(active);
            // Fell back from the chosen models (they didn't start; the tracker log says why): short, so the chip fits.
            auto rank = [](const std::string& m) { return m == "meta" ? 3 : m == "umetrack" ? 2 : 0; };
            if (rank(b) > rank(active)) t += " (fallback)";
            chips.push_back({t, active == "meta" || active == "umetrack" ? 4 : 3});
        } else if (running == 1 && enabled) {
            chips.push_back({"Active model: starting…", 3});
        } else if (!have_meta() && !have_umetrack()) {
            chips.push_back({"No hand models installed", 1});  // why the tracker isn't running
        } else {
            chips.push_back({"Chosen model: " + name(b), 3});  // nothing running: what will run
        }
        if (running == 0 && (have_meta() || have_umetrack())) chips.push_back({"Tracker not running", 1});
        if (model) model.DirtyAllVariables();
        changed = true;
    }

    File file_of(const std::string& key) const {
        static const char* const kDriver[] = {"hand_model", "hand_color", "hand_model_when", "debug_skeleton",
                                              "streaming_hands", "lost_hand_hold_ms"};
        for (const char* k : kDriver)
            if (key == k) return File::Driver;
        if (key.rfind("keyboard_", 0) == 0) return File::Driver;  // its look (the tracker's own are surface_keyboard_*)
        return File::Tracker;
    }

    void set(const std::string& key, const std::string& v) {
        if (needs_restart(key)) {
            const bool on_by_default = key == "surface_keyboard" || key == "surface_keyboard_swipe_typing";
            std::string now = key == "surface_touchpad_position" ? lower(tracker.get(key, "beside"))
                            : key == "surface_touchpad_hand" ? lower(tracker.get(key, "right"))
                            : truthy(tracker.get(key, ""), on_by_default) ? "1" : "0";
            if (now == v) pending.erase(key);
            else pending[key] = v;
        } else {
            file(file_of(key)).set(key, v);
            save();
        }
        rebuild();
    }

    void save() {
        std::string e;
        for (ConfFile* f : {&tracker, &driver})
            if (f->dirty() && !f->save(e)) error = "Couldn't save: " + e;
    }

    void on_toggle(const std::string& key) {
        const Row* row = nullptr;
        for (const Card& card : cards)
            for (const Row& r : card.rows)
                if (r.key == key && r.kind == "switch") row = &r;
        if (!row || row->off) return;
        if (key == "enabled") {
            if (flag(File::Tracker, "enabled", true)) { confirm_shown = true; rebuild(); }  // ask first
            else set("enabled", "1");
            return;
        }
        set(key, row->on ? "0" : "1");
    }

    void on_choose(const std::string& key, const std::string& id) {
        for (const Card& card : cards)
            for (const Row& r : card.rows)
                if (r.key == key) {
                    if (r.off) return;
                    for (const Opt& o : r.options)
                        if (o.id == id && o.off) return;
                }
        if (key == "fast_hands") {
            if (id == fast) pending.erase("fast_hands");
            else pending["fast_hands"] = id;
            rebuild();
            return;
        }
        if (key == "backend") {
            // umetrack_model goes with it: Meta's need meta_int8, UmeTrack an UmeTrack variant (else the tracker reads
            // the older "umetrack + meta_int8" as Meta's), auto the default.
            std::string m = tracker.get("umetrack_model", "");
            bool meta_model = lower(m).rfind("meta", 0) == 0;
            std::string want_model = id == "meta" ? (meta_model ? m : "meta_int8")
                                     : id == "umetrack" ? (meta_model || m.empty() ? "int8" : m)
                                                        : (meta_model ? "" : m);
            if (want_model != m) pending["umetrack_model"] = want_model;
            else pending.erase("umetrack_model");
            if (backend_now() == id) { pending.erase("backend"); pending.erase("umetrack_model"); rebuild(); return; }
            pending["backend"] = id;
            rebuild();
            return;
        }
        if (key == "glide") {
            for (int i = 0; i < 2; ++i) {
                const bool want = id == "both" || id == (i ? "scroll" : "pointer");
                if (want == glides(i, false)) pending.erase(kGlide[i][0]);  // as it is: a value tuned by hand stays
                else pending[kGlide[i][0]] = want ? kGlide[i][1] : "0";
            }
            rebuild();
            return;
        }
        if (key == "touchpad") {
            if (id == "off") pending.erase("surface_touchpad_position");  // Off keeps the place for turning it back on
            else set("surface_touchpad_position", id);
            set("surface_touchpad", id == "off" ? "0" : "1");
            return;
        }
        if (key == "dashboard") {
            tracker.set("dashboard_gesture", id == "off" ? "0" : "1");
            if (id != "off") tracker.set("dashboard_hand", id);  // Off keeps the hand for turning it back on
            save();
            rebuild();
            return;
        }
        set(key, id);
    }

    // What's in the file now (not pending), as the page names it.
    std::string backend_now() {
        std::string b = lower(tracker.get("backend", "auto")), m = lower(tracker.get("umetrack_model", ""));
        return b == "umetrack" && m.rfind("meta", 0) == 0 ? "meta" : b;
    }

    void on_action(const std::string& a) {
        if (a == "close" && hooks.close) hooks.close();
        else if (a == "undo") { pending.clear(); rebuild(); }
        else if (a == "themes" || a == "themes_back") {
            themes_shown = a == "themes";
            theme_groups.clear();
            if (doc) doc->SetScrollTop(0);
            rebuild();
        } else if (a.rfind("themes:", 0) == 0) {  // a group of them
            for (ThemeGroup& g : theme_groups) g.shown = g.id == a.substr(7);
            rebuild();
        } else if (a == "theme_next" || a == "theme_prev") {
            const std::string now = keyboardview::find_theme(word(File::Driver, "keyboard_theme", "steam")).id;
            const size_t n = std::size(keyboardview::kThemes);
            size_t i = 0;
            while (keyboardview::kThemes[i].id != now) ++i;
            set("keyboard_theme", keyboardview::kThemes[(i + (a == "theme_next" ? 1 : n - 1)) % n].id);
        }
        else if (a == "apply") {
            std::string fh;
            if (auto it = pending.find("fast_hands"); it != pending.end()) {
                fh = it->second;
                pending.erase(it);
                // The tracker's cap follows the choice (it reads it live): the cameras may run faster than chosen.
                tracker.set("fast_hands_max_rate", fh == "auto" ? "60" : fh == "off" ? "0" : fh);
            }
            bool restart = !pending.empty();
            for (auto& kv : pending) tracker.set(kv.first, kv.second);
            pending.clear();
            save();
            if (error.empty() && restart && hooks.restart_tracker && !hooks.restart_tracker())
                error = "Saved, but couldn't restart the tracker (systemctl --user restart fht-trackerd)";
            if (!fh.empty()) {
                if (!hooks.fast_hands || !hooks.fast_hands(fh)) error = "Couldn't switch the cameras (fast_hands.sh missing?)";
                else fast = fh;  // shown at once; the file follows within a second
            }
            rebuild();
        } else if (a == "confirm_off") {
            confirm_shown = false;
            set("enabled", "0");
        } else if (a == "confirm_keep") {
            confirm_shown = false;
            rebuild();
        }
    }

    bool build_model() {
        Rml::DataModelConstructor c = ctx->CreateDataModel("page");
        if (!c) return false;
        if (auto h = c.RegisterStruct<Opt>()) {
            h.RegisterMember("id", &Opt::id);
            h.RegisterMember("label", &Opt::label);
            h.RegisterMember("swatch", &Opt::swatch);
            h.RegisterMember("on", &Opt::on);
            h.RegisterMember("off", &Opt::off);
        }
        c.RegisterArray<std::vector<Opt>>();
        if (auto h = c.RegisterStruct<Row>()) {
            h.RegisterMember("key", &Row::key);
            h.RegisterMember("label", &Row::label);
            h.RegisterMember("hint", &Row::hint);
            h.RegisterMember("kind", &Row::kind);
            h.RegisterMember("note", &Row::note);
            h.RegisterMember("on", &Row::on);
            h.RegisterMember("last", &Row::last);
            h.RegisterMember("pending", &Row::pending);
            h.RegisterMember("off", &Row::off);
            h.RegisterMember("options", &Row::options);
        }
        c.RegisterArray<std::vector<Row>>();
        if (auto h = c.RegisterStruct<Card>()) {
            h.RegisterMember("id", &Card::id);
            h.RegisterMember("shown", &Card::shown);
            h.RegisterMember("rows", &Card::rows);
        }
        c.RegisterArray<std::vector<Card>>();
        if (auto h = c.RegisterStruct<Tab>()) {
            h.RegisterMember("id", &Tab::id);
            h.RegisterMember("label", &Tab::label);
            h.RegisterMember("on", &Tab::on);
        }
        c.RegisterArray<std::vector<Tab>>();
        if (auto h = c.RegisterStruct<Tip>()) {
            h.RegisterMember("picture", &Tip::picture);
            h.RegisterMember("title", &Tip::title);
            h.RegisterMember("text", &Tip::text);
        }
        c.RegisterArray<std::vector<Tip>>();
        if (auto h = c.RegisterStruct<TipGroup>()) {
            h.RegisterMember("title", &TipGroup::title);
            h.RegisterMember("tips", &TipGroup::tips);
        }
        c.RegisterArray<std::vector<TipGroup>>();
        if (auto h = c.RegisterStruct<ThemePicture>()) {
            h.RegisterMember("id", &ThemePicture::id);
            h.RegisterMember("name", &ThemePicture::name);
            h.RegisterMember("picture", &ThemePicture::picture);
            h.RegisterMember("on", &ThemePicture::on);
            h.RegisterMember("end", &ThemePicture::end);
        }
        c.RegisterArray<std::vector<ThemePicture>>();
        if (auto h = c.RegisterStruct<ThemeGroup>()) {
            h.RegisterMember("id", &ThemeGroup::id);
            h.RegisterMember("label", &ThemeGroup::label);
            h.RegisterMember("shown", &ThemeGroup::shown);
            h.RegisterMember("themes", &ThemeGroup::themes);
        }
        c.RegisterArray<std::vector<ThemeGroup>>();
        if (auto h = c.RegisterStruct<Chip>()) {
            h.RegisterMember("text", &Chip::text);
            h.RegisterMember("kind", &Chip::kind);
        }
        c.RegisterArray<std::vector<Chip>>();
        c.Bind("tab", &tab);
        c.Bind("tabs", &tabs);
        c.Bind("cards", &cards);
        c.Bind("chips", &chips);
        c.Bind("guide", &guide);
        c.Bind("guide_shown", &guide_shown);
        c.Bind("theme_groups", &theme_groups);
        c.Bind("theme_picture", &theme_picture);
        c.Bind("themes_shown", &themes_shown);
        c.Bind("error", &error);
        c.Bind("apply_shown", &apply_shown);
        c.Bind("apply_note", &apply_note);
        c.Bind("confirm_shown", &confirm_shown);
        c.Bind("closable", &closable);
        auto arg = [](const Rml::VariantList& a, size_t i) { return a.size() > i ? a[i].Get<Rml::String>() : Rml::String(); };
        c.BindEventCallback("tab", [this, arg](Rml::DataModelHandle, Rml::Event&, const Rml::VariantList& a) {
            if (in_update || a.empty()) return;
            tab = arg(a, 0);
            themes_shown = false;
            if (doc) doc->SetScrollTop(0);
            rebuild();
        });
        c.Bind("prediction", &prediction);
        c.BindEventCallback("predict", [this](Rml::DataModelHandle, Rml::Event& event, const Rml::VariantList&) {
            if (in_update || confirm_shown) return;
            int percent = std::clamp(int(std::lround(event.GetParameter<float>("value", 100))), 0, 100);
            if (prediction == percent) return;
            prediction = percent;
            driver.set("prediction_strength_pct", std::to_string(percent));
            save();
            model.DirtyVariable("prediction");
        });
        c.Bind("hand_area", &hand_area);
        c.Bind("hand_area_text", &hand_area_text);
        c.BindEventCallback("area", [this](Rml::DataModelHandle, Rml::Event& event, const Rml::VariantList&) {
            if (in_update || confirm_shown) return;
            const int at = std::clamp(int(std::lround(event.GetParameter<float>("value", 20))), 0, 100);
            if (hand_area == at) return;
            const bool other = area_mm(at) != area_mm(hand_area);
            hand_area = at;
            model.DirtyVariable("hand_area");
            if (!other) return;
            hand_area_text = std::to_string(area_mm(at)) + " mm";
            model.DirtyVariable("hand_area_text");
            driver.set("hand_passthrough_area_mm", std::to_string(area_mm(at)));
            save();
        });
        c.BindEventCallback("toggle", [this, arg](Rml::DataModelHandle, Rml::Event&, const Rml::VariantList& a) {
            if (!in_update && !confirm_shown && !a.empty()) on_toggle(arg(a, 0));
        });
        c.BindEventCallback("choose", [this, arg](Rml::DataModelHandle, Rml::Event&, const Rml::VariantList& a) {
            if (!in_update && !confirm_shown && a.size() >= 2) on_choose(arg(a, 0), arg(a, 1));
        });
        c.BindEventCallback("action", [this, arg](Rml::DataModelHandle, Rml::Event&, const Rml::VariantList& a) {
            if (in_update || a.empty()) return;
            std::string what = arg(a, 0);
            if (confirm_shown && what.rfind("confirm_", 0) != 0) return;  // only the prompt's buttons while it's up
            on_action(what);
        });
        model = c.GetModelHandle();
        return true;
    }
};

bool Page::load_fonts(const std::string& assets_dir) {
    const char* faces[] = {"Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf", "JetBrainsMono-Medium.ttf"};
    bool ok = true;
    for (const char* f : faces) ok &= Rml::LoadFontFace(assets_dir + "/fonts/" + f, f[0] == 'I' && f[6] == 'R');
    return ok;
}

Page::Page(Rml::Context* ctx, const std::string& assets_dir, Paths paths, Hooks hooks)
    : d(new Impl(ctx, std::move(paths), std::move(hooks))) {
    d->rebuild();
    if (!d->build_model()) return;
    d->doc = ctx->LoadDocument(assets_dir + "/settings.rml");
    if (d->doc) d->doc->Show();
}

Page::~Page() = default;

bool Page::ok() const { return d->doc != nullptr; }

void Page::update_context() {
    d->in_update = true;
    d->ctx->Update();
    d->in_update = false;
}

bool Page::tick(double now) {
    if (now >= d->next_poll) {
        d->next_poll = now + 0.5;
        bool a = d->tracker.poll(), b = d->driver.poll();
        if (!d->paths.xrservice_settings.empty()) {  // our fast_hands file (or XRService's, from 1.1.x): both small
            std::string f = read_fast_hands(d->paths.config_dir, d->paths.xrservice_settings);
            if (f != d->fast) { d->fast = f; b = true; }
        }
        if (a || b) d->rebuild();
    }
    if (now >= d->next_status && d->hooks.tracker_running) {
        d->next_status = now + 3;
        int r = d->hooks.tracker_running();
        std::string a = r == 1 ? fht::read_active_model() : "";
        std::string pc = r == 1 ? fht::read_pc_mismatch() : "";
        if (r != d->running || a != d->active || pc != d->pc) {
            d->running = r;
            d->active = a;
            d->pc = pc;
            d->rebuild();
        }
    }
    bool c = d->changed;
    d->changed = false;
    return c;
}

void Page::show(const std::string& what) {
    if (what.rfind("tab:", 0) == 0) d->tab = what.substr(4);
    else if (what == "confirm_off") d->confirm_shown = true;
    else if (what == "closable") d->closable = true;  // the Close button, as in the app
    else if (what.rfind("fast:", 0) == 0) d->fast = what.substr(5);  // previews: simulate the current tracking frequency
    else if (what.rfind("active:", 0) == 0) {  // previews: as if the tracker ran these models
        d->running = 1;
        d->active = what.substr(7);
        d->hooks.tracker_running = nullptr;
    } else if (what.rfind("pc:", 0) == 0) {  // previews: as if the PC's UmeFrame didn't match
        d->pc = what.substr(3);
    } else if (what == "pending") { d->tab = "tracking"; d->pending["backend"] = "umetrack"; }
    // Tests: what a click does. toggle:KEY, choose:KEY:ID, action:NAME
    else if (what.rfind("toggle:", 0) == 0) d->on_toggle(what.substr(7));
    else if (what.rfind("action:", 0) == 0) d->on_action(what.substr(7));
    else if (what.rfind("choose:", 0) == 0) {
        size_t c = what.find(':', 7);
        if (c != std::string::npos) d->on_choose(what.substr(7, c - 7), what.substr(c + 1));
    }
    d->rebuild();
}

float Page::tallest(const std::string& root_id) {
    float h = 0;
    std::string keep = d->tab;
    for (const char* t : {"tracking", "hands", "gestures", "keyboard"}) {  // not the guide: it scrolls
        d->tab = t;
        d->rebuild();
        update_context();
        if (Rml::ElementDocument* doc = d->ctx->GetDocument(0))
            if (Rml::Element* root = doc->GetElementById(root_id))
                h = std::max(h, root->GetBox().GetSize(Rml::BoxArea::Margin).y);
    }
    d->tab = keep;
    d->rebuild();
    update_context();
    return h;
}

}  // namespace fht::settings
