// Surface keyboard view: the tracker (fht-trackerd) tells fht_handview where the keyboard lies on the desk, so it can
// draw the keys there, which key was typed last, and the touchpad section beside or below the keys (when the surface
// touchpad is on too). Localhost UDP, a few times a second and on every change.
#pragma once
#include <cstdint>

namespace fht::keyboardview {

constexpr uint16_t kPort = 27875;
constexpr uint32_t kMagic = 0x4b544846;  // "FHTK"
constexpr uint32_t kVersion = 8;
constexpr int kTrail = 32;  // about a second of a swiping finger
constexpr int kSuggestions = 3, kWordBytes = 24;

#pragma pack(push, 1)
struct Packet {
    uint32_t magic = kMagic;
    uint32_t version = kVersion;
    uint8_t placed = 0;    // 0: no keyboard (hide it)
    uint8_t hands = 0;     // bit 0: left hand on the keyboard, bit 1: right
    uint8_t shift = 0;     // Shift latched
    uint8_t held_vk = 0;   // a key being held down (Windows key code), 0: none
    int32_t last_vk = 0;   // the last key typed (Windows key code), 0: none yet
    uint32_t typed = 0;    // keys typed so far: a change = a new press
    // The keyboard's frame in room space (SteamVR's raw tracking space), meters: origin between G and H at the
    // fingertips' height, x to the right, y towards you, z down into the desk.
    float origin[3] = {}, x[3] = {}, y[3] = {}, z[3] = {};
    uint8_t touchpad = 0;  // bit 0: the keyboard has the touchpad section, bit 1: the touchpad hand is on it,
                           // bit 2: a finger touches it, bit 3: two fingers, bits 4-5: where it is (Place),
                           // bit 6: it can turn into the small keyboard, bit 7: it is one now
    uint8_t caps = 0;      // Caps Lock is on
    uint8_t trail_n = 0;   // a word is being swiped: where the finger has been, newest first
    uint8_t bar = 0;       // there's a row for words above the keys
    struct Point {
        int16_t x = 0, y = 0;  // in the keyboard's frame, 0.1 mm
        uint16_t age_ms = 0;
    } trail[kTrail];
    char words[kSuggestions][kWordBytes] = {};  // what the last word may have been instead, in that row
};
#pragma pack(pop)
static_assert(sizeof(Packet) == 4 + 4 + 4 + 4 + 4 + 48 + 4 + kTrail * 6 + kSuggestions * kWordBytes, "keyboard packet layout");

// The touchpad section (surface_touchpad and surface_keyboard both on): beside the keys on the touchpad hand's side, as
// Meta has it, or a laptop-style one below the space bar. Center and size in mm in the keyboard's frame. The tracker runs
// the touchpad for its hand while that hand's index fingertip is over it (the keyboard doesn't see that hand meanwhile).
struct Area {
    float x, y, w, h;
};
enum class Place : uint8_t { Below = 0, Right = 1, Left = 2, Alone = 3 };  // Alone: no keys, for a small desk
// The keys as drawn span x -127 to 156 and y -46.5 to 46.5; beside them the touchpad is as tall as they are.
inline constexpr Area touchpad_area(Place p) {
    return p == Place::Right ? Area{227, 0, 130, 93} : p == Place::Left ? Area{-199, 0, 130, 93} : p == Place::Alone ? Area{0, 0, 130, 93}
         : Area{0, 108, 130, 68};
}
inline constexpr uint8_t place_bits(Place p) { return static_cast<uint8_t>(static_cast<uint8_t>(p) << 4); }
inline constexpr Place place_of(uint8_t touchpad) {
    return static_cast<Place>(touchpad >> 4 & 3);
}

// The words to choose from after a swiped or corrected one: a row above the keys, as wide as they are.
inline constexpr Area suggestion_area(int i) { return {-127 + 283.0f / kSuggestions * (static_cast<float>(i) + 0.5f), -61, 283.0f / kSuggestions, 19}; }

// The keys the model types, where Meta's keyboard (its layout 2) has them (Esc and the arrow keys aren't drawn: where
// Meta puts them isn't decoded): center and size in mm in the keyboard's
// frame (x right, y towards you, from between G and H). A plain 19 mm-pitch keyboard. These are where a press belongs to
// a key; the hand view draws every key one row tall, so the space bar's part nearest you isn't drawn (as on Meta's).
constexpr float kRowMm = 19;
struct Key {
    int vk;            // Windows key code
    const char* label;
    float x, y, w, h;
};
inline constexpr Key kKeys[] = {
    {192, "`", -118.75f, -38, 19, 19}, {49, "1", -99.75f, -38, 19, 19}, {50, "2", -80.75f, -38, 19, 19},
    {51, "3", -61.75f, -38, 19, 19},   {52, "4", -42.75f, -38, 19, 19}, {53, "5", -23.75f, -38, 19, 19},
    {54, "6", -4.75f, -38, 19, 19},    {55, "7", 14.25f, -38, 19, 19},  {56, "8", 33.25f, -38, 19, 19},
    {57, "9", 52.25f, -38, 19, 19},    {48, "0", 71.25f, -38, 19, 19},  {189, "-", 90.25f, -38, 19, 19},
    {187, "=", 109.125f, -38, 18.75f, 19}, {8, "BKSP", 137.5f, -38, 38, 19},
    {9, "TAB", -114, -19, 28.5f, 19},  {81, "Q", -90.25f, -19, 19, 19}, {87, "W", -71.25f, -19, 19, 19},
    {69, "E", -52.25f, -19, 19, 19},   {82, "R", -33.25f, -19, 19, 19}, {84, "T", -14.25f, -19, 19, 19},
    {89, "Y", 4.75f, -19, 19, 19},     {85, "U", 23.75f, -19, 19, 19},  {73, "I", 42.75f, -19, 19, 19},
    {79, "O", 61.75f, -19, 19, 19},    {80, "P", 80.75f, -19, 19, 19},  {219, "[", 99.625f, -19, 18.75f, 19},
    {221, "]", 118.5f, -19, 19, 19},   {220, "\\", 142.25f, -19, 28.5f, 19},
    {20, "CAPS", -111.625f, 0, 33.25f, 19}, {65, "A", -85.5f, 0, 19, 19}, {83, "S", -66.5f, 0, 19, 19},
    {68, "D", -47.5f, 0, 19, 19},      {70, "F", -28.5f, 0, 19, 19},    {71, "G", -9.5f, 0, 19, 19},
    {72, "H", 9.5f, 0, 19, 19},        {74, "J", 28.5f, 0, 19, 19},     {75, "K", 47.5f, 0, 19, 19},
    {76, "L", 66.5f, 0, 19, 19},       {186, ";", 85.5f, 0, 19, 19},    {222, "'", 104.375f, 0, 18.75f, 19},
    {13, "ENTER", 135.125f, 0, 42.75f, 19},
    {16, "SHIFT", -106.875f, 19, 42.75f, 19}, {90, "Z", -76, 19, 19, 19}, {88, "X", -57, 19, 19, 19},
    {67, "C", -38, 19, 19, 19},        {86, "V", -19, 19, 19, 19},      {66, "B", 0, 19, 19, 19},
    {78, "N", 19, 19, 19, 19},         {77, "M", 38, 19, 19, 19},       {188, ",", 57, 19, 19, 19},
    {190, ".", 76, 19, 19, 19},        {191, "/", 94.875f, 19, 18.75f, 19}, {16, "SHIFT", 130.375f, 19, 52.25f, 19},
    {32, "", 2.375f, 45.125f, 118.75f, 33.25f},
};


// The small keyboard: for one hand to swipe on, in the touchpad's place. The button in the corner switches between them. Its
// letters lie as the big keyboard's do, so all that's known about swiping holds for it: this part of the keyboard's
// frame, shrunk to fit, with the words and its own Backspace, Space and Enter around them.
inline constexpr Area kSmall{-4.75f, 0, 190, 95};
inline constexpr int kSwitch = -1;
inline constexpr Key kSmallKeys[] = {
    {kSwitch, "", -85.5f, -38, 28.5f, 19}, {8, "BKSP", 68.875f, 19, 42.75f, 19}, {32, "", -33.25f, 38, 133, 19}, {13, "ENTER", 61.75f, 38, 57, 19},
};
inline constexpr Area small_suggestion_area(int i) {
    return {-71.25f + 161.5f / kSuggestions * (static_cast<float>(i) + 0.5f), -38, 161.5f / kSuggestions, 19};
}
// Where a piece of it lies on the desk.
inline constexpr Area on_pad(Place p, Area a) {
    const Area to = touchpad_area(p);
    return {to.x + (a.x - kSmall.x) * to.w / kSmall.w, to.y + (a.y - kSmall.y) * to.h / kSmall.h, a.w * to.w / kSmall.w, a.h * to.h / kSmall.h};
}
template <class F>
void each_small_key(F f) {
    for (const Key& k : kKeys)
        if (k.vk >= 'A' && k.vk <= 'Z') f(k);
    for (const Key& k : kSmallKeys) f(k);
}

}  // namespace fht::keyboardview
