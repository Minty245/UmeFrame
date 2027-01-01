// The surface keyboard's picture for fht_handview: the keys of fht/keyboard_view.h drawn into an RGBA image on the CPU
// (rounded, antialiased, in the look driver.txt asks for: keyboard_themes.h), lying on the desk where the tracker placed
// the keyboard. A pressed or held key lights up. With the surface touchpad on too, its section:
// brighter while the hand is on it, lit while a finger touches.
// The keys as they lie are kept (with and without Shift), so a key press or a touch only draws that key or the touchpad,
// and only what changed has to go to the GPU: fht_handview draws the hands on the same thread.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "fht/keyboard_view.h"
#include "keyboard_themes.h"
#include "lucide/keyboard_icons.h"
#include "stb/stb_truetype.h"  // one .cpp defines STB_TRUETYPE_IMPLEMENTATION

namespace fht::keyboardview {

constexpr float kPxPerMm = 4;
constexpr float kHandleMm = 11;  // the strip nearest you with the handle, off the panel
// What the picture covers in the keyboard's frame (mm): the keys, the rows for words and buttons above them, the touchpad
// section if there is one, and the handle.
struct Extent {
    float x0 = -131, x1 = 159, y0 = -96, y1 = 50 + kHandleMm;
    int w() const { return static_cast<int>((x1 - x0) * kPxPerMm); }
    int h() const { return static_cast<int>((y1 - y0) * kPxPerMm); }
    // Its center, where the overlay goes, and the overlay's width in meters.
    float cx() const { return (x0 + x1) / 2; }
    float cy() const { return (y0 + y1) / 2; }
    float width_m() const { return (x1 - x0) / 1000; }
    bool operator==(const Extent& o) const { return x0 == o.x0 && x1 == o.x1 && y0 == o.y0 && y1 == o.y1; }
    bool operator!=(const Extent& o) const { return !(*this == o); }
};
inline Extent extent_of(uint16_t touchpad) {  // Packet::touchpad
    Extent e;
    if (!(touchpad & 1)) return e;
    const Area a = touchpad_area(home_of(touchpad));
    constexpr float kRim = 3.75f;  // as around the keys
    if (home_of(touchpad) == Place::Alone)
        return {a.x - a.w / 2 - kRim, a.x + a.w / 2 + kRim, dash_area(Place::Alone, 0).y - 9.5f - kRim, a.y + a.h / 2 + kRim + kHandleMm};
    e.x0 = std::min(e.x0, a.x - a.w / 2 - kRim);
    e.x1 = std::max(e.x1, a.x + a.w / 2 + kRim);
    e.y1 = std::max(e.y1, a.y + a.h / 2 + kRim + kHandleMm);
    return e;
}

// What each key shows: typed plainly and with Shift (letters: just the case), or a name.
struct Label {
    int vk;
    const char *plain, *shifted;
};
inline const Label* find_label(int vk) {
    static const Label kLabels[] = {
        {192, "`", "~"}, {49, "1", "!"}, {50, "2", "@"}, {51, "3", "#"}, {52, "4", "$"}, {53, "5", "%"}, {54, "6", "^"},
        {55, "7", "&"}, {56, "8", "*"}, {57, "9", "("}, {48, "0", ")"}, {189, "-", "_"}, {187, "=", "+"}, {219, "[", "{"},
        {221, "]", "}"}, {220, "\\", "|"}, {186, ";", ":"}, {222, "'", "\""}, {188, ",", "<"}, {190, ".", ">"},
        {191, "/", "?"}, {8, "Backspace", nullptr}, {9, "Tab", nullptr}, {13, "Enter", nullptr}, {16, "Shift", nullptr},
    };
    // The dash's are icons (keyboard_icons.h's characters), but for Esc: every keyboard has that word on it.
    static const Label kDashNames[kDashButtons] = {
        {kDash + kEsc, "Esc", nullptr},      {kDash + kCut, "\1", nullptr},   {kDash + kCopy, "\2", nullptr}, {kDash + kPaste, "\3", nullptr},
        {kDash + kClipboard, "\4", nullptr}, {kDash + kEmoji, "\5", nullptr}, {kDash + kFullPad, "\11", nullptr},
        {kDash + kLock, "\6", nullptr},      {kDash + kClose, "\10", nullptr}};
    if (vk >= kDash && vk < kDash + kDashButtons) return &kDashNames[vk - kDash];
    for (const Label& l : kLabels)
        if (l.vk == vk) return &l;
    return nullptr;
}

// Every key there is to draw: the big keyboard's, unless the touchpad is on its own, and the small one's while it's there. `of`:
// where it lies on the big keyboard, which the themes' patterns go by.
constexpr int kOnSmall = 256;  // the small keyboard's keys: their key code + this
struct Drawn {
    int id;
    Key at, of;
    float row_mm;
};
template <class F>
void each_drawn(uint16_t pad, F f) {
    const Place place = place_of(pad);
    for (int i = 0; i < dash_count(place); ++i) {
        const Area a = dash_area(place, i);
        const Key k{kDash + dash_button(place, i), "", a.x, a.y, a.w, a.h};
        f(Drawn{k.vk, k, k, kRowMm});
    }
    if (has_keys(place))
        for (const Key& k : kKeys)
            if (k.vk != 20) f(Drawn{k.vk, k, k, kRowMm});  // not Caps Lock: the model doesn't know that key, Shift twice types it
    if (!(pad & 128)) return;
    each_small_key([&](const Key& k) {
        const Area a = on_pad(place_of(pad), {k.x, k.y, k.w, k.h});
        if (k.vk != kSwitch) f(Drawn{k.vk + kOnSmall, {k.vk, k.label, a.x, a.y, a.w, a.h}, k, a.h});
    });
}

// A key some of an effect is left on (keyboard_effects.h): how much of it still has its pressed look, or how hot it is (0-1).
struct Tint {
    int vk = 0;  // as Drawn::id
    float fade = 0, heat = 0;
    bool operator==(const Tint& o) const { return vk == o.vk && fade == o.fade && heat == o.heat; }
};

class KeyboardPainter {
public:
    // The letters' font (TrueType), the settings page's. Without one the keys are blank.
    bool load_font(std::vector<uint8_t> ttf) {
        ttf_ = std::move(ttf);
        have_font_ = !ttf_.empty() && stbtt_InitFont(&font_, ttf_.data(), stbtt_GetFontOffsetForIndex(ttf_.data(), 0)) != 0;
        stbtt_InitFont(&icons_, kIconFont, 0);
        glyphs_.clear();
        forget();
        return have_font_;
    }
    void set_look(const Look& l) {
        look_ = l;
        forget();
    }

    // A swiping finger's trail: where it was (mm in the keyboard's frame), newest first, and how much of it is left there
    // (1 now, 0 gone).
    struct TrailPoint {
        float x, y, left;
    };

    struct Rect {  // pixels, x1 and y1 past the end
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        bool empty() const { return x1 <= x0 || y1 <= y0; }
        void add(const Rect& r) {
            if (r.empty()) return;
            if (empty()) *this = r;
            else *this = {std::min(x0, r.x0), std::min(y0, r.y0), std::max(x1, r.x1), std::max(y1, r.y1)};
        }
    };

    // Draws the keyboard with `lit_vk` pressed (0: none; on the small keyboard: + kOnSmall). `pad`: Packet::touchpad's bits (0: no touchpad section).
    // `state`: Packet::state's bits, or kKeysOnly. RGBA with straight alpha, extent().w() x h(), row 0 = the far edge.
    static constexpr uint8_t kKeysOnly = 5;  // the panel ends above the keys, and there's no handle (the settings page's pictures)
    const std::vector<uint8_t>& draw(int lit_vk, bool shift, uint16_t pad, bool caps = false, const std::vector<TrailPoint>& trail = {},
                                     const std::vector<std::string>& words = {},
                                     const std::vector<Tint>& tints = {}, uint8_t state = 0) {
        const Extent e = extent_of(pad);
        if (((state ^ state_) & 5) != 0) forget();  // locked: Lock stays lit, and the handle goes
        state_ = state;
        if (e != ext_ || (pad & 449) != (pad_ & 449)) {  // 449: big or not, whether there's a touchpad, its button, the small keyboard
            ext_ = e;
            pad_ = pad;
            forget();
        }
        caps_ = caps;
        Image* base = base_ + (caps ? 2 : 0);
        for (int s = 0; s < 2; ++s)  // both at once: Shift then costs nothing
            if (base[s].empty()) draw_base(base[s], s == 1, pad);
        // The keys at rest again where the last picture had something on them, all of them if it was another set of keys.
        const Image& rest = base[shift ? 1 : 0];
        const Rect whole{0, 0, e.w(), e.h()};
        if (img_.size() != rest.size() || &rest != from_) {
            img_ = rest;
            painted_ = whole;
        } else {
            for (int y = painted_.y0; y < painted_.y1; ++y) {
                const size_t at = (static_cast<size_t>(y) * whole.x1 + painted_.x0) * 4;
                std::memcpy(&img_[at], &rest[at], static_cast<size_t>(painted_.x1 - painted_.x0) * 4);
            }
        }
        from_ = &rest;
        changed_ = painted_;
        painted_ = {};
        const bool small = (pad & 128) != 0;
        if ((pad & 1) && (pad & 14) && !small) {  // a hand on it
            draw_pad(img_, pad);
            if (pad & 64) draw_switch(img_, place_of(pad), false);
        }
        each_drawn(pad, [&](const Drawn& k) {
            Tint on;
            for (const Tint& t : tints)
                if (t.vk == k.id) on = t;
            const bool lit = lit_vk && k.id == lit_vk;
            if (lit || (on.vk && !latched(k.of, shift))) draw_key(img_, k, shift, lit, on);
        });
        for (size_t i = 0; i < words.size() && i < static_cast<size_t>(kSuggestions); ++i) {
            const int n = static_cast<int>(i);
            if (has_keys(place_of(pad))) draw_word(img_, n, words[i], suggestion_area(n));
            if (small) draw_word(img_, n, words[i], on_pad(place_of(pad), small_suggestion_area(n)));
        }
        if (trail.size() > 1) draw_trail(img_, trail);
        if (state & 2) draw_handle(img_, true);
        changed_.add(painted_);
        return img_;
    }

    const Extent& extent() const { return ext_; }  // of the last picture
    const Rect& changed() const { return changed_; }  // what of it differs from the one before

private:
    using Image = std::vector<uint8_t>;
    struct Glyph {
        int w = 0, h = 0, x = 0, y = 0;  // the bitmap's offset from the pen, y down from the baseline
        float advance = 0;
        std::vector<uint8_t> a;
    };

    void forget() {
        for (Image& b : base_) b.clear();
        from_ = nullptr;
    }
    // Where something was drawn (px, any of it outside the picture cut off).
    void mark(float x0, float y0, float x1, float y1) {
        painted_.add({std::max(0, static_cast<int>(x0) - 2), std::max(0, static_cast<int>(y0) - 2), std::min(ext_.w(), static_cast<int>(x1) + 3),
                      std::min(ext_.h(), static_cast<int>(y1) + 3)});
    }
    bool latched(const Key& k, bool shift) const { return (shift && k.vk == 16) || ((state_ & 1) && k.vk == kDash + kLock); }

    // Source-over with straight alpha.
    static void blend(uint8_t* d, Rgb c, float a) {
        if (a <= 0) return;
        float da = d[3] / 255.0f, oa = a + da * (1 - a);
        auto mix = [&](uint8_t s, uint8_t b) { return static_cast<uint8_t>(std::lround((s * a + b * da * (1 - a)) / oa)); };
        d[0] = mix(c.r, d[0]);
        d[1] = mix(c.g, d[1]);
        d[2] = mix(c.b, d[2]);
        d[3] = static_cast<uint8_t>(std::lround(oa * 255));
    }
    // A rounded rectangle in pixels, replacing what's under it (keys are as see-through as the panel, not more solid),
    // its edge antialiased; with a ring of `line` px inside it when line > 0.
    void rounded(Image& img, float x0, float y0, float x1, float y1, float r, Rgb c, float a, float line = 0, Rgb lc = {}, float la = 0) {
        const int W = ext_.w(), H = ext_.h();
        mark(x0, y0, x1, y1);
        r = std::min({r, (x1 - x0) / 2, (y1 - y0) / 2});
        const float cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, hx = (x1 - x0) / 2 - r, hy = (y1 - y0) / 2 - r;
        // Inside the edge a row is one solid run.
        const uint8_t solid[4] = {c.r, c.g, c.b, static_cast<uint8_t>(std::lround(std::clamp(a, 0.0f, 1.0f) * 255))};
        const float half = std::min(hx, hx + r - line - 2);
        for (int y = std::max(0, static_cast<int>(y0) - 1); y < std::min(H, static_cast<int>(y1) + 2); ++y) {
            const bool deep = hy + r - std::fabs(y + 0.5f - cy) > line + 1.5f && half > 1;
            const int run0 = deep ? std::max(0, static_cast<int>(std::ceil(cx - half))) : W,
                      run1 = deep ? std::min(W, static_cast<int>(cx + half)) : 0;
            for (int x = std::max(0, static_cast<int>(x0) - 1); x < std::min(W, static_cast<int>(x1) + 2); ++x) {
                if (x >= run0 && x < run1) {
                    uint8_t* p = &img[(static_cast<size_t>(y) * W + x) * 4];
                    for (; x < run1; ++x, p += 4) std::memcpy(p, solid, 4);
                    --x;
                    continue;
                }
                float qx = std::fabs(x + 0.5f - cx) - hx, qy = std::fabs(y + 0.5f - cy) - hy;
                float d = (qx > 0 && qy > 0 ? std::sqrt(qx * qx + qy * qy) : std::max(qx, qy)) - r;  // < 0 inside
                float in = std::clamp(0.5f - d, 0.0f, 1.0f);
                if (in <= 0) continue;
                float ring = line > 0 ? std::clamp(d + line + 0.5f, 0.0f, 1.0f) : 0;
                auto lerp = [](float p, float q, float t) { return p + (q - p) * t; };
                float fa = lerp(a, la, ring);
                uint8_t* p = &img[(static_cast<size_t>(y) * W + x) * 4];
                float oa = lerp(p[3] / 255.0f, fa, in);
                auto ch = [&](uint8_t s, uint8_t l2, uint8_t b) {
                    float f = lerp(s, l2, ring) * fa * in + b * (p[3] / 255.0f) * (1 - in);
                    return static_cast<uint8_t>(std::lround(oa > 0 ? std::clamp(f / oa, 0.0f, 255.0f) : 0));
                };
                p[0] = ch(c.r, lc.r, p[0]);
                p[1] = ch(c.g, lc.g, p[1]);
                p[2] = ch(c.b, lc.b, p[2]);
                p[3] = static_cast<uint8_t>(std::lround(oa * 255));
            }
        }
    }

    const Glyph& glyph_of(char ch, int px) {
        Glyph& g = glyphs_[{ch, px}];
        if (g.advance == 0) {
            const stbtt_fontinfo* font = ch > 0 && ch < 32 ? &icons_ : &font_;
            float s = stbtt_ScaleForPixelHeight(font, static_cast<float>(px));
            int adv = 0, lsb = 0;
            stbtt_GetCodepointHMetrics(font, ch, &adv, &lsb);
            g.advance = std::max(0.01f, adv * s);
            if (uint8_t* b = stbtt_GetCodepointBitmap(font, 0, s, ch, &g.w, &g.h, &g.x, &g.y)) {
                g.a.assign(b, b + static_cast<size_t>(g.w) * g.h);
                stbtt_FreeBitmap(b, nullptr);
            }
        }
        return g;
    }
    // One line of text `px` high (the font's full height) centered on cy; align 0: centered on x, -1: starting at x.
    void text(Image& img, const std::string& t, float x, float cy, float px, Rgb c, int align) {
        if (!have_font_) return;
        const int W = ext_.w(), H = ext_.h();
        const int size = std::max(6, static_cast<int>(std::lround(px)));
        float w = 0;
        for (char ch : t) w += glyph_of(ch, size).advance;
        float pen = align ? x : x - w / 2;
        mark(pen - size, cy - size, pen + w + size, cy + size);
        const float base = cy + size * 0.30f;  // capitals centered on cy
        for (char ch : t) {
            const Glyph& g = glyph_of(ch, size);
            const int ox = static_cast<int>(std::lround(pen)) + g.x, oy = static_cast<int>(std::lround(base)) + g.y;
            for (int y = 0; y < g.h; ++y)
                for (int i = 0; i < g.w; ++i) {
                    int X = ox + i, Y = oy + y;
                    if (X >= 0 && Y >= 0 && X < W && Y < H)
                        blend(&img[(static_cast<size_t>(Y) * W + X) * 4], c, g.a[static_cast<size_t>(y) * g.w + i] / 255.0f);
                }
            pen += g.advance;
        }
    }
    float px_x(float mm) const { return (mm - ext_.x0) * kPxPerMm; }
    float px_y(float mm) const { return (mm - ext_.y0) * kPxPerMm; }

    void draw_base(Image& img, bool shift, uint16_t pad) {
        img.assign(static_cast<size_t>(ext_.w()) * ext_.h() * 4, 0);
        const Theme& t = look_.theme;
        const float corner = 19 * kPxPerMm * look_.radius;
        const Extent e = place_of(pad) == Place::Full ? Extent{} : ext_;  // big: nothing beside it
        rounded(img, px_x(e.x0 + 1), px_y(state_ == kKeysOnly ? -49 : e.y0 + 1), px_x(e.x1 - 1), px_y(e.y1 - 1 - kHandleMm),
                std::min(corner * 1.6f, 9 * kPxPerMm), t.panel, fill_opacity() * 0.85f);
        if (!(state_ & 1)) draw_handle(img, false);
        if (pad & 1) draw_pad(img, pad & ~14);
        if (pad & 192) draw_switch(img, place_of(pad), (pad & 128) != 0);
        each_drawn(pad, [&](const Drawn& k) { draw_key(img, k, shift, latched(k.of, shift)); });
    }

    void draw_handle(Image& img, bool held) {
        const Theme& t = look_.theme;
        const Area a = handle_area(place_of(pad_));
        const float x = px_x(a.x), y = px_y(a.y), w = a.w / 2 * kPxPerMm, h = a.h / 2 * kPxPerMm;
        rounded(img, x - w, y - h, x + w, y + h, h, held ? t.accent : t.text, held ? 1 : look_.opacity * 0.75f);
    }

    void draw_word(Image& img, int i, const std::string& word, const Area& a) {
        const Theme& t = look_.theme;
        const float w = a.w * kPxPerMm, h = a.h * kPxPerMm, x = px_x(a.x), y = px_y(a.y);
        if (i > 0) rounded(img, x - w / 2 - 1, y - h * 0.3f, x - w / 2 + 1, y + h * 0.3f, 1, t.sub, look_.opacity);
        text(img, word, x, y, std::min(h * 0.46f, w * 1.4f / static_cast<float>(word.size())), t.text, 0);
    }

    void draw_pad(Image& img, uint16_t pad) {
        const Theme& t = look_.theme;
        const float a = fill_opacity(), corner = 19 * kPxPerMm * look_.radius;
        const Area p = touchpad_area(place_of(pad));
        const bool on = (pad & 2) != 0, touch = (pad & 4) != 0;
        auto up = [&](uint8_t v, uint8_t to, float f) { return static_cast<uint8_t>(v + (to - v) * f); };
        Rgb fill = t.pad;
        const float f = touch ? 0.35f : on ? 0.12f : 0;
        fill = {up(fill.r, t.accent.r, f), up(fill.g, t.accent.g, f), up(fill.b, t.accent.b, f)};
        const float x0 = px_x(p.x - p.w / 2), x1 = px_x(p.x + p.w / 2), y0 = px_y(p.y - p.h / 2), y1 = px_y(p.y + p.h / 2);
        const float r = std::min(corner, 5 * kPxPerMm);
        rounded(img, x0, y0, x1, y1, r, fill, a, touch ? 4.0f : 2.0f, touch ? t.accent : t.outline ? t.line : t.mod, look_.opacity);
        if (pad & 8)  // two fingers (scroll / right-click): a bar along the near edge
            rounded(img, x0 + 60, y1 - 18, x1 - 60, y1 - 10, 4, t.accent, look_.opacity);
    }

    // The button between the touchpad and the small keyboard: shows what it switches to.
    void draw_switch(Image& img, Place place, bool to_pad) {
        const Theme& t = look_.theme;
        const Key& k = kSmallKeys[0];
        const Area a = on_pad(place, {k.x, k.y, k.w, k.h});
        const float x = px_x(a.x), y = px_y(a.y), w = (a.w / 2 - 1) * kPxPerMm, h = (a.h / 2 - 1) * kPxPerMm;
        rounded(img, x - w, y - h, x + w, y + h, 2 * h * look_.radius, t.mod, fill_opacity(), t.outline ? 2.0f : 0.0f, t.line, look_.opacity);
        if (to_pad) rounded(img, x - 16, y - 12, x + 16, y + 12, 5, t.mod, fill_opacity(), 3, t.text, 1);
        else text(img, "abc", x, y, 26, t.text, 0);
    }

    // One line, thinner and fainter towards its end. Rounded at the tracked points, which are up to a centimeter apart.
    void draw_trail(Image& img, const std::vector<TrailPoint>& t) {
        constexpr int kSteps = 4;
        constexpr float kThick = 2.6f * kPxPerMm;  // half as wide as it is at the finger
        std::vector<TrailPoint> line{{px_x(t[0].x), px_y(t[0].y), t[0].left}};
        auto mid = [&](size_t i) {
            return TrailPoint{px_x((t[i].x + t[i + 1].x) / 2), px_y((t[i].y + t[i + 1].y) / 2), (t[i].left + t[i + 1].left) / 2};
        };
        line.push_back(mid(0));
        for (size_t i = 1; i + 1 < t.size(); ++i) {
            const TrailPoint a = line.back(), b{px_x(t[i].x), px_y(t[i].y), t[i].left}, c = mid(i);
            for (int k = 1; k <= kSteps; ++k) {
                const float u = static_cast<float>(k) / kSteps, p = (1 - u) * (1 - u), q = 2 * u * (1 - u), r = u * u;
                line.push_back({a.x * p + b.x * q + c.x * r, a.y * p + b.y * q + c.y * r, a.left * p + b.left * q + c.left * r});
            }
        }
        // Its strongest piece at each pixel first, so where pieces meet isn't darker.
        const int W = ext_.w(), H = ext_.h();
        trail_.assign(static_cast<size_t>(W) * H, 0);
        int left0 = W, right = 0, top = H, bottom = 0;
        for (size_t i = 0; i + 1 < line.size(); ++i) {
            const TrailPoint &a = line[i], &b = line[i + 1];
            if (std::max(a.left, b.left) <= 0) break;
            const float dx = b.x - a.x, dy = b.y - a.y, len2 = std::max(1e-3f, dx * dx + dy * dy);
            const int x0 = std::max(0, static_cast<int>(std::min(a.x, b.x) - kThick) - 1), x1 = std::min(W, static_cast<int>(std::max(a.x, b.x) + kThick) + 2),
                      y0 = std::max(0, static_cast<int>(std::min(a.y, b.y) - kThick) - 1), y1 = std::min(H, static_cast<int>(std::max(a.y, b.y) + kThick) + 2);
            left0 = std::min(left0, x0);
            right = std::max(right, x1);
            top = std::min(top, y0);
            bottom = std::max(bottom, y1);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const float ex = x + 0.5f - a.x, ey = y + 0.5f - a.y, u = std::clamp((ex * dx + ey * dy) / len2, 0.0f, 1.0f);
                    const float left = std::clamp(a.left + (b.left - a.left) * u, 0.0f, 1.0f), rx = ex - dx * u, ry = ey - dy * u, d = std::sqrt(rx * rx + ry * ry);
                    float& v = trail_[static_cast<size_t>(y) * W + x];
                    v = std::max(v, std::clamp(kThick * (0.25f + 0.75f * left) - d + 0.5f, 0.0f, 1.0f) * std::min(1.0f, left * 1.5f));
                }
        }
        if (right > left0) mark(static_cast<float>(left0), static_cast<float>(top), static_cast<float>(right), static_cast<float>(bottom));
        for (int y = top; y < bottom; ++y)
            for (int x = left0; x < right; ++x)
                blend(&img[(static_cast<size_t>(y) * W + x) * 4], look_.theme.glow, trail_[static_cast<size_t>(y) * W + x] * 0.65f);
    }

    // The keys and the panel: as see-through as asked for, glass far more.
    float fill_opacity() const { return look_.theme.glass ? look_.opacity * 0.2f : look_.opacity; }

    static Rgb hue(float h, float s, float v) {
        auto c = [&](float n) {
            const float k = std::fmod(n + (h - std::floor(h)) * 6, 6.0f);
            return static_cast<uint8_t>(255 * (v - v * s * std::clamp(std::min(k, 4 - k), 0.0f, 1.0f)));
        };
        return {c(5), c(3), c(1)};
    }
    // The key at rest.
    Rgb key_color(const Key& k, bool named) const {
        const Theme& t = look_.theme;
        const bool enter = k.vk == 13;
        const float left = k.x - k.w / 2;
        switch (t.pattern) {
            case Pattern::None: break;
            case Pattern::Rainbow: {
                const float h = (k.x + 130) / 265 * 0.88f + (k.y + 40) / 80 * 0.06f;
                return enter ? hue(h, 0.75f, 0.95f) : hue(h, named ? 0.66f : 0.62f, named ? 0.48f : 0.62f);
            }
            case Pattern::Fingers: {  // little finger, ring, middle, index, thumb
                constexpr Rgb c[5] = {{178, 74, 96}, {186, 124, 52}, {62, 136, 92}, {52, 112, 176}, {96, 84, 150}};
                int f = 0;
                for (const auto& [vks, finger] : {std::pair{"2WSX9OL", 1}, {"3EDC8IK", 2}, {"4567RTYUFGHJVBNM", 3}})
                    for (const char* v = vks; *v; ++v)
                        if (*v == k.vk) f = finger;
                f = k.vk == 190 ? 1 : k.vk == 188 ? 2 : k.vk == 32 ? 4 : f;
                return enter ? mix(c[f], {255, 255, 255}, 0.12f) : named ? mix(c[f], {0, 0, 0}, 0.28f) : c[f];
            }
            case Pattern::Volcano: {  // rock at the top, lava coming up from below, not the same everywhere
                if (enter) return t.accent;
                const float at = (k.y - k.h / 2 + kRowMm / 2 + 38) / 76, uneven = std::sin(left * 0.061f + k.y * 0.13f) * 0.11f;
                const float heat = std::clamp(at + uneven * at * 1.6f, 0.0f, 1.0f);
                const Rgb rock = named ? t.mod : t.key;
                return heat < 0.55f ? mix(rock, {104, 34, 22}, heat / 0.55f)
                     : heat < 0.8f  ? mix({104, 34, 22}, {176, 58, 20}, (heat - 0.55f) / 0.25f)
                                    : mix({176, 58, 20}, {236, 112, 28}, (heat - 0.8f) / 0.2f);
            }
        }
        return enter ? t.accent : named ? t.mod : t.key;
    }

    // A key's color at a heat of 0-1, from what it is at rest: red, orange, yellow.
    static Rgb heated(Rgb rest, float v) {
        return v < 0.35f ? mix(rest, {150, 34, 28}, v / 0.35f) : v < 0.7f ? mix({150, 34, 28}, {238, 110, 30}, (v - 0.35f) / 0.35f)
                                                                          : mix({238, 110, 30}, {255, 206, 96}, (v - 0.7f) / 0.3f);
    }

    void draw_key(Image& img, const Drawn& d, bool shift, bool lit, const Tint& tint = {}) {
        const Key& k = d.at;
        const float row_mm = d.row_mm;
        const Theme& t = look_.theme;
        const float gap = row_mm < kRowMm || k.w < 15 ? 0.6f : 1.0f, h = (std::min(row_mm, k.w) - 2 * gap) * kPxPerMm;
        const float x0 = px_x(k.x - k.w / 2 + gap), x1 = px_x(k.x + k.w / 2 - gap), y0 = px_y(k.y - k.h / 2 + gap),
                    y1 = px_y(k.y - k.h / 2 + row_mm - gap);  // one row, the space bar too
        const Label* label = find_label(k.vk);
        const bool letter = k.vk >= 'A' && k.vk <= 'Z', named = label && !label->shifted;
        const Rgb rest = key_color(d.of, named), edge = t.outline ? t.line : rest;
        // On the accent color, black or white: whichever reads better.
        const bool dark_ink = brightness(t.accent) > 170;
        const Rgb on_accent = dark_ink ? Rgb{16, 20, 24} : Rgb{255, 255, 255};
        const bool go = k.vk == 13 && t.pattern == Pattern::None;
        Rgb fill = rest, ring = edge, ink = go ? on_accent : t.text, faint = t.sub;
        float solid = fill_opacity(), line = t.outline ? t.line_px : 0, line_solid = look_.opacity;
        const float on = lit ? 1.0f : tint.fade;  // of the pressed look
        if (on > 0) {
            fill = mix(rest, t.accent, on);
            ring = mix(edge, t.glow, on);
            ink = on > 0.5f ? on_accent : ink;
            faint = on > 0.5f ? on_accent : faint;
            solid += (std::max(look_.opacity, 0.9f) - solid) * on;
            line = 3;
            line_solid += (1 - line_solid) * on;
        }
        if (tint.heat > 0) {
            fill = heated(rest, tint.heat);
            solid = std::max(solid, look_.opacity * std::min(1.0f, tint.heat * 3));
            if (!lit) ring = t.outline ? mix(edge, fill, 0.5f) : fill;
            // Its letters stay as they are where they read well on it.
            if (std::fabs(brightness(ink) - brightness(fill)) < 90) ink = faint = brightness(fill) > 140 ? Rgb{30, 16, 8} : Rgb{255, 255, 255};
        }
        rounded(img, x0, y0, x1, y1, h * look_.radius, fill, solid, line, ring, line_solid);
        if (t.glass && on < 0.5f && tint.heat <= 0) shine(img, x0, y0, x1, y1, h * look_.radius);
        if (k.vk == 16) {  // Caps Lock's lamp, dim while it's off
            const float r = h * 0.09f, lx = x1 - h * 0.3f, ly = (y0 + y1) / 2;
            const Rgb lamp = std::fabs(brightness(t.accent) - brightness(fill)) < 60 ? ink : t.accent;
            if (caps_) rounded(img, lx - r * 2, ly - r * 2, lx + r * 2, ly + r * 2, r * 2, mix(fill, lamp, 0.35f), solid);
            rounded(img, lx - r, ly - r, lx + r, ly + r, r, caps_ ? lamp : mix(fill, ink, 0.25f), caps_ ? 1 : solid);
        }
        if (!look_.labels) return;
        const float cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
        if (k.vk == 'F' || k.vk == 'J')  // the home keys' bumps
            rounded(img, cx - h * 0.13f, y1 - h * 0.16f, cx + h * 0.13f, y1 - h * 0.11f, 2, faint, 1);
        const float s = h * look_.label_size;
        if (letter) {
            text(img, std::string(1, static_cast<char>(shift != caps_ ? k.vk : k.vk + 32)), cx, cy, s * 0.52f, ink, 0);
        } else if (k.vk >= kDash) {
            const bool closed = k.vk == kDash + kLock && (state_ & 1), icon = label->plain[0] < 32;
            const bool back = k.vk == kDash + kFullPad && place_of(pad_) == Place::Full;  // to the keys
            text(img, closed ? "\7" : back ? "\12" : label->plain, cx, cy, s * (icon ? 0.6f : 0.42f), ink, 0);
        } else if (named) {
            // Names start at the key's left edge, as on SteamVR's; the narrow ones keep to their key.
            const float size = std::min({s * 0.36f, (x1 - x0) * 0.27f, (x1 - x0 - h * 0.3f) * 1.8f / static_cast<float>(std::strlen(label->plain))});
            text(img, label->plain, x0 + h * 0.2f, cy, size, ink, -1);
        } else if (label && d.id >= kOnSmall) {  // a number: too small for its symbol too
            text(img, shift ? label->shifted : label->plain, cx, cy, s * 0.6f, ink, 0);
        } else if (label) {
            text(img, shift ? label->plain : label->shifted, cx, cy - h * 0.24f, s * 0.29f, faint, 0);
            text(img, shift ? label->shifted : label->plain, cx, cy + h * 0.13f, s * 0.44f, ink, 0);
        }
    }

    // Glass: light from above on the upper half of a key.
    void shine(Image& img, float x0, float y0, float x1, float y1, float r) const {
        const float in = look_.theme.line_px;
        x0 += in, y0 += in, x1 -= in, y1 -= in;
        r = std::clamp(r - in, 0.5f, std::min(x1 - x0, y1 - y0) / 2);
        for (int y = static_cast<int>(y0); y < static_cast<int>(y1) + 1; ++y)
            for (int x = static_cast<int>(x0); x < static_cast<int>(x1) + 1; ++x) {
                const float px = x + 0.5f, py = y + 0.5f, dx = px - std::clamp(px, x0 + r, x1 - r), dy = py - std::clamp(py, y0 + r, y1 - r);
                const float inside = std::clamp(r - std::sqrt(dx * dx + dy * dy) + 0.5f, 0.0f, 1.0f), at = (py - y0) / (y1 - y0);
                blend(&img[(static_cast<size_t>(y) * ext_.w() + x) * 4], {255, 255, 255}, inside * (at < 0.5f ? 0.30f * (1 - at * 1.7f) : 0.045f) * look_.opacity / 0.8f);
            }
    }

    Look look_;
    std::vector<uint8_t> ttf_;
    stbtt_fontinfo font_{}, icons_{};
    bool have_font_ = false;
    std::map<std::pair<char, int>, Glyph> glyphs_;
    Image base_[4], img_;  // the keys at rest: without and with Shift, then the same with Caps Lock
    const Image* from_ = nullptr;  // the one img_ was last made from
    Rect painted_, changed_;       // what's on it, and what differs from the picture before
    std::vector<float> trail_;
    bool caps_ = false;
    uint16_t pad_ = 0, state_ = 0;
    Extent ext_;
};

}  // namespace fht::keyboardview
