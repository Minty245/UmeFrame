// The surface keyboard's color themes (fht_handview draws them, fht_settings lists them) and its look settings.
// SteamVR, Midnight, Slate, Light, Ocean, Violet, Forest, Sunset, Rose and High contrast are BetterFrameKeyboard's palettes
// (github.com/hardwaresteam/BetterFrameKeyboard, MIT, third_party/betterframekeyboard/LICENSE), so the desk keyboard matches
// it; its "steam" one follows SteamVR's keyboard. The others are ours.
#pragma once
#include <cstdint>
#include <string>

namespace fht::keyboardview {

struct Rgb {
    uint8_t r = 0, g = 0, b = 0;
};

// Where the settings page lists it.
enum class Group : uint8_t { Dark, Color, Light, Special };
// Keys that aren't all one color.
enum class Pattern : uint8_t { None, Rainbow, Fingers, Volcano };

struct Theme {
    const char *id, *name;
    Group group;
    Rgb key, mod;     // letter keys; Tab, Shift, Backspace...
    Rgb accent;       // Enter, and any key pressed or latched
    Rgb glow;         // the ring around a pressed key
    Rgb panel;        // behind the keys
    Rgb pad;          // the touchpad section
    Rgb text, sub;    // labels, and the small second symbol
    bool outline = false;
    Rgb line{};             // the keys' outline, with `outline`
    float radius = 0.2f;    // its key shape (keyboard_key_shape = auto), as Look's
    float line_px = 2;      // the outline's width
    Pattern pattern = Pattern::None;
    bool glass = false;     // hardly any color of its own, bright edges
};

inline constexpr Theme kThemes[] = {
    {"steam", "SteamVR", Group::Dark, {42, 55, 69}, {29, 38, 49}, {26, 143, 232}, {143, 203, 255}, {46, 47, 50}, {24, 33, 43}, {255, 255, 255}, {142, 153, 166}},
    {"midnight", "Midnight", Group::Dark, {24, 24, 27}, {14, 14, 16}, {26, 143, 232}, {143, 203, 255}, {0, 0, 0}, {12, 12, 14}, {255, 255, 255}, {128, 132, 140}},
    {"slate", "Slate", Group::Dark, {78, 84, 92}, {56, 61, 68}, {26, 143, 232}, {143, 203, 255}, {66, 69, 74}, {48, 52, 58}, {255, 255, 255}, {176, 182, 190}},
    // UmeFrame's own colors (the settings page's), and the first look the desk keyboard had.
    {"umeframe", "UmeFrame", Group::Dark, {27, 27, 36}, {18, 18, 24}, {79, 224, 200}, {255, 126, 182}, {11, 11, 15}, {17, 17, 23}, {237, 237, 242}, {140, 140, 156}, true, {42, 42, 54}},
    {"classic", "Classic", Group::Dark, {48, 56, 68}, {48, 56, 68}, {26, 159, 255}, {150, 165, 185}, {20, 24, 30}, {36, 42, 52}, {235, 240, 245}, {150, 165, 185}, true, {150, 165, 185}, 0.03f},
    {"contrast", "High contrast", Group::Dark, {0, 0, 0}, {0, 0, 0}, {0, 102, 255}, {255, 214, 0}, {0, 0, 0}, {0, 0, 0}, {255, 255, 255}, {230, 230, 230}, true, {255, 255, 255}},
    {"terminal", "Terminal", Group::Dark, {4, 12, 6}, {2, 8, 4}, {30, 190, 80}, {170, 255, 190}, {0, 4, 1}, {2, 8, 4}, {74, 240, 120}, {38, 140, 70}, true, {26, 104, 50}, 0.03f},
    {"amber", "Amber", Group::Dark, {18, 11, 3}, {12, 7, 2}, {240, 150, 20}, {255, 222, 150}, {8, 4, 0}, {12, 7, 2}, {255, 178, 50}, {160, 104, 30}, true, {110, 68, 14}, 0.03f},
    {"gold", "Gold", Group::Dark, {16, 15, 13}, {9, 8, 7}, {206, 164, 72}, {255, 232, 170}, {4, 4, 3}, {10, 9, 8}, {232, 196, 110}, {150, 124, 66}, true, {128, 100, 44}},

    {"ocean", "Ocean", Group::Color, {22, 64, 72}, {14, 44, 52}, {0, 168, 150}, {120, 236, 220}, {10, 40, 46}, {12, 38, 45}, {255, 255, 255}, {142, 153, 166}},
    {"violet", "Violet", Group::Color, {54, 42, 82}, {38, 29, 60}, {138, 92, 246}, {200, 176, 255}, {36, 28, 54}, {32, 24, 50}, {255, 255, 255}, {142, 153, 166}},
    {"forest", "Forest", Group::Color, {36, 62, 44}, {25, 44, 31}, {46, 160, 90}, {150, 230, 170}, {26, 40, 30}, {21, 37, 26}, {255, 255, 255}, {142, 153, 166}},
    {"sunset", "Sunset", Group::Color, {72, 46, 36}, {52, 32, 25}, {240, 120, 40}, {255, 196, 140}, {50, 32, 26}, {44, 27, 21}, {255, 255, 255}, {142, 153, 166}},
    {"rose", "Rose", Group::Color, {74, 40, 58}, {54, 28, 42}, {232, 76, 140}, {255, 170, 210}, {52, 28, 40}, {46, 24, 36}, {255, 255, 255}, {142, 153, 166}},
    {"synthwave", "Synthwave", Group::Color, {46, 22, 86}, {32, 14, 64}, {255, 46, 150}, {60, 240, 255}, {24, 10, 48}, {28, 12, 56}, {240, 226, 255}, {90, 214, 240}, true, {112, 48, 170}},
    {"blueprint", "Blueprint", Group::Color, {18, 62, 124}, {13, 50, 104}, {240, 246, 255}, {255, 214, 90}, {10, 44, 96}, {14, 54, 112}, {240, 246, 255}, {150, 186, 228}, true, {136, 176, 224}, 0.03f},
    {"coffee", "Coffee", Group::Color, {98, 68, 48}, {70, 47, 33}, {208, 142, 72}, {255, 216, 164}, {38, 25, 17}, {58, 39, 28}, {248, 232, 206}, {186, 156, 124}},
    {"ember", "Ember", Group::Color, {26, 20, 20}, {17, 13, 13}, {236, 62, 20}, {255, 176, 80}, {10, 7, 7}, {14, 11, 11}, {255, 226, 212}, {158, 104, 88}, true, {70, 26, 18}},
    {"gingerbread", "Gingerbread", Group::Color, {158, 92, 46}, {130, 72, 34}, {198, 36, 44}, {255, 255, 255}, {98, 54, 26}, {144, 82, 40}, {255, 248, 236}, {248, 222, 190}, true, {255, 246, 232}, 0.45f, 3.5f},
    {"halloween", "Halloween", Group::Color, {26, 18, 30}, {18, 12, 22}, {246, 118, 12}, {176, 84, 255}, {10, 6, 14}, {16, 10, 20}, {255, 170, 70}, {160, 98, 210}, true, {84, 40, 120}},

    {"light", "Light", Group::Light, {246, 247, 249}, {214, 219, 226}, {26, 143, 232}, {26, 120, 220}, {200, 205, 212}, {226, 230, 236}, {24, 28, 34}, {96, 104, 114}},
    {"retro", "Retro PC", Group::Light, {226, 217, 192}, {186, 175, 150}, {176, 70, 48}, {240, 150, 120}, {204, 194, 168}, {214, 204, 178}, {70, 52, 38}, {124, 104, 84}, false, {}, 0.1f},
    {"cherry", "Cherry Blossom", Group::Light, {255, 240, 244}, {248, 208, 220}, {232, 98, 144}, {190, 60, 110}, {244, 196, 210}, {252, 226, 234}, {96, 44, 62}, {178, 112, 134}, false, {}, 0.35f},
    {"matcha", "Matcha", Group::Light, {240, 240, 220}, {186, 206, 158}, {104, 148, 76}, {60, 104, 44}, {166, 190, 138}, {212, 222, 188}, {48, 66, 38}, {112, 132, 92}, false, {}, 0.3f},
    {"lavender", "Lavender", Group::Light, {240, 235, 253}, {212, 200, 242}, {138, 108, 220}, {92, 64, 180}, {198, 186, 234}, {224, 215, 248}, {62, 46, 100}, {132, 116, 176}, false, {}, 0.3f},
    {"arctic", "Arctic", Group::Light, {238, 248, 253}, {198, 224, 238}, {44, 158, 210}, {14, 110, 164}, {180, 212, 230}, {216, 236, 246}, {24, 58, 82}, {100, 140, 164}},

    {"glass", "Glass", Group::Special, {255, 255, 255}, {225, 238, 250}, {90, 180, 250}, {255, 255, 255}, {120, 140, 155}, {235, 244, 252}, {255, 255, 255}, {235, 242, 250}, true, {255, 255, 255}, 0.28f, 2.5f, Pattern::None, true},
    {"rainbow", "Rainbow", Group::Special, {60, 60, 70}, {46, 46, 54}, {255, 255, 255}, {255, 255, 255}, {16, 16, 20}, {26, 26, 32}, {255, 255, 255}, {235, 235, 240}, false, {}, 0.2f, 2, Pattern::Rainbow},
    {"volcano", "Volcano", Group::Special, {44, 32, 32}, {34, 25, 25}, {255, 132, 32}, {255, 226, 140}, {12, 8, 8}, {24, 16, 16}, {255, 240, 228}, {216, 168, 148}, true, {92, 38, 24}, 0.2f, 2, Pattern::Volcano},
    {"fingers", "Finger zones", Group::Special, {52, 112, 176}, {38, 82, 128}, {255, 255, 255}, {255, 255, 255}, {18, 18, 22}, {30, 30, 36}, {255, 255, 255}, {232, 232, 238}, false, {}, 0.2f, 2, Pattern::Fingers},
};

inline const Theme& find_theme(const std::string& id) {
    for (const Theme& t : kThemes)
        if (id == t.id) return t;
    return kThemes[0];
}

inline constexpr Rgb mix(Rgb a, Rgb b, float t) {
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    return {static_cast<uint8_t>(a.r + (b.r - a.r) * t), static_cast<uint8_t>(a.g + (b.g - a.g) * t), static_cast<uint8_t>(a.b + (b.b - a.b) * t)};
}
inline constexpr float brightness(Rgb c) { return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b; }  // 0-255

// keyboard_accent_color: the theme with another accent.
inline Theme with_accent(Theme t, Rgb accent) {
    t.accent = accent;
    t.glow = mix(accent, {255, 255, 255}, 0.55f);
    return t;
}

// keyboard_key_shape: square, rounded or round; anything else (auto): the theme's own.
inline float shape_radius(const std::string& shape, const Theme& t) {
    return shape == "square" ? 0.03f : shape == "rounded" ? 0.2f : shape == "round" ? 0.5f : t.radius;
}

// driver.txt's keyboard_* settings, resolved.
struct Look {
    Theme theme = kThemes[0];  // with keyboard_*_color put in
    float opacity = 0.8f;      // the keys and the panel; labels stay solid
    float radius = 0.2f;       // corner radius, in key heights: 0.03 square, 0.2 rounded, 0.5 round
    float label_size = 1;
    bool labels = true;        // without: the settings page's small pictures
};

}  // namespace fht::keyboardview
