#include "backends/umetrack/surface_keyboard.h"

#include "fht/keyboard_view.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <numeric>
#include <string>

namespace fht {

namespace {
// UmeTrack landmark order: 0-4 tips (thumb..little), 5 wrist, 6-7 thumb, then 3 per finger (proximal, intermediate,
// distal) from 8, 20 palm center.
constexpr int kThumbTip = 0, kIndexTip = 1, kLittleTip = 4, kWrist = 5;
constexpr int kFingerTips[4] = {1, 2, 3, 4};
constexpr Vec3 kUp{0, 1, 0};

// Meta's featurizer bounds (keyboard frame, mm).
constexpr float kBoxX = 250, kBoxY = 150, kBoxZLow = -150, kBoxZHigh = 50, kLeftIndexMinX = -160;

bool in_box(Vec3 p) {
    return p.x > -kBoxX && p.x < kBoxX && p.y > -kBoxY && p.y < kBoxY && p.z > kBoxZLow && p.z < kBoxZHigh;
}

void softmax(const float* in, int n, float* out) {
    float m = in[0];
    for (int i = 1; i < n; ++i) m = std::max(m, in[i]);
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += out[i] = std::exp(in[i] - m);
    for (int i = 0; i < n; ++i) out[i] /= sum;
}

// A hand resting flat: the back of the hand facing up and the four fingertips at about one height. As Meta's
// "two hands flat" check; its own per-hand flatness test isn't decoded, so this is ours. tips_mm / palm_deg: what was measured, for the log.
constexpr int kIndexKnuckle = 8, kLittleKnuckle = 17;
bool flat(const SurfaceKeyboard::Landmarks& lm, bool right, const KeyboardSettings& s, float& tips_mm, float& palm_deg) {
    float lo = 1e9f, hi = -1e9f;
    for (int t : kFingerTips) {
        float h = dot(lm[t], kUp);
        lo = std::min(lo, h);
        hi = std::max(hi, h);
    }
    tips_mm = (hi - lo) * 1000.0f;
    // The back of the hand: wrist -> index knuckle x wrist -> little knuckle points up on a left hand lying palm down
    // (down on a right one).
    Vec3 n = cross(lm[kIndexKnuckle] - lm[kWrist], lm[kLittleKnuckle] - lm[kWrist]);
    float len = length(n);
    float c = len > 0 ? dot(n, kUp) / len * (right ? -1.0f : 1.0f) : -1.0f;
    palm_deg = std::acos(std::clamp(c, -1.0f, 1.0f)) * 57.29578f;
    return tips_mm <= s.flat_mm && palm_deg <= s.palm_deg;
}

// The four fingertips' mean height, mm.
float tips_height(const SurfaceKeyboard::Landmarks& lm) {
    float h = 0;
    for (int t : kFingerTips) h += dot(lm[t], kUp) * 250.0f;
    return h;
}

// Fingers lying on the desk along their length: the middle joints barely higher than the fingertips.
bool stretched(const SurfaceKeyboard::Landmarks& lm) {
    float up = 0;
    for (int f = 0; f < 4; ++f) up += dot(lm[9 + 3 * f] - lm[kFingerTips[f]], kUp) * 250.0f;
    return std::fabs(up) <= 14;
}

// What a key looks like in the log.
std::string key_text(int vk, bool shift) {
    if (vk >= 'A' && vk <= 'Z') return std::string(1, static_cast<char>(shift ? vk : vk - 'A' + 'a'));
    if (vk == 32) return " ";
    if (vk >= '0' && vk <= '9') return std::string(1, shift ? ")!@#$%^&*("[vk - '0'] : static_cast<char>(vk));
    switch (vk) {
        case 186: return shift ? ":" : ";";
        case 187: return shift ? "+" : "=";
        case 188: return shift ? "<" : ",";
        case 189: return shift ? "_" : "-";
        case 190: return shift ? ">" : ".";
        case 191: return shift ? "?" : "/";
        case 192: return shift ? "~" : "`";
        case 219: return shift ? "{" : "[";
        case 220: return shift ? "|" : "\\";
        case 221: return shift ? "}" : "]";
        case 222: return shift ? "\"" : "'";
        case 8: return "[bksp]";
        case 13: return "[enter]";
        case 9: return "[tab]";
        case 27: return "[esc]";
        case 37: return "[left]";
        case 38: return "[up]";
        case 39: return "[right]";
        case 40: return "[down]";
        default: return "?";
    }
}
}  // namespace

const std::array<int, SurfaceKeyboard::kKeys>& SurfaceKeyboard::alphabet() {
    static const std::array<int, kKeys> a = {0,  32, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80,
                                             81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 8,  13, 9,  49, 50, 51, 52, 53,
                                             54, 55, 56, 57, 48, 186, 187, 188, 189, 190, 191, 192, 219, 220, 221, 222,
                                             27, 37, 38, 39, 40};
    return a;
}

SurfaceKeyboard::~SurfaceKeyboard() {
    if (rec_) std::fclose(rec_);
}

bool SurfaceKeyboard::record_to(const std::string& path) {
    rec_ = std::fopen(path.c_str(), "ab");
    return rec_ != nullptr;
}

void SurfaceKeyboard::release_shift() {
    if (shift) out_.push_back(Key{Key::kUp, 16});
    shift = false;
}

bool parse_hold(const std::string& text, KeyboardSettings& s) {
    s.hold.clear();
    s.hold_all = false;
    bool ok = true;
    std::string word;
    auto add = [&] {
        if (word == "all") s.hold_all = true;
        else if (word == "backspace") s.hold.push_back(8);
        else if (word == "enter") s.hold.push_back(13);
        else if (word == "space") s.hold.push_back(32);
        else if (word == "arrows") s.hold.insert(s.hold.end(), {37, 38, 39, 40});
        else if (!word.empty() && word != "off" && word != "0") ok = false;
        word.clear();
    };
    for (char c : text) {
        if (c == ',' || c == ' ' || c == '\t') add();
        else word += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    add();
    return ok;
}

void SurfaceKeyboard::let_go(size_t i, int64_t ts, const std::string& why) {
    char b[160];
    std::snprintf(b, sizeof(b), "let go of %s after %.1f s: %s", key_text(held_[i].vk, false).c_str(),
                  static_cast<double>(ts - held_[i].since) * 1e-9, why.c_str());
    last_release = b;
    if (!held_[i].next) out_.push_back(Key{Key::kUp, held_[i].vk});
    held_.erase(held_.begin() + static_cast<long>(i));
}

void SurfaceKeyboard::release_held() {
    while (!held_.empty()) let_go(0, std::max(last_active_, held_[0].since), "the hands or the keyboard are gone");
}

float SurfaceKeyboard::raised(int tip, float pressed_z) const {
    if (on_small(tip)) return touch_ ? 0.0f : 99.0f;  // Meta's touchpad model knows better than the height there
    const std::vector<Tip>& past = tips_[tip];
    // Up fast (against where it was in the last third of a second), or clearly above where it pressed. Not against the
    // lowest point since the press: tracking noise pushes that ever deeper, and a finger resting still then looked lifted
    // after a few seconds.
    std::vector<float> z;
    for (const Tip& p : past) z.push_back(p.mm.z);
    std::nth_element(z.begin(), z.begin() + static_cast<long>(z.size() * 3 / 4), z.end());
    const float recent = z[z.size() * 3 / 4];  // z points down: near the lowest, but not a single spike
    return std::max(recent - past.back().mm.z, (pressed_z - past.back().mm.z) - s_.lift_mm);
}

void SurfaceKeyboard::follow_tips(int64_t ts, const Hand hands[2]) {
    for (int t = 0; t < kTipsAll; ++t) {
        const Hand& h = hands[t / kDigits];
        std::vector<Tip>& past = tips_[t];
        if (!h.present && !(h.on_pad && on_small(t))) continue;
        past.push_back({ts, on_keys(h.pts[3 * (t % kDigits)], on_small(t))});
        if (past.size() > kTipHistory) past.erase(past.begin());
    }
    constexpr float kSlideMm = 25;       // the finger went to another key
    constexpr int64_t kGoneNs = 100'000'000;  // its hand hasn't been seen this long
    for (size_t i = 0; i < held_.size();) {
        Held& k = held_[i];
        const std::vector<Tip>& past = tips_[k.tip];
        if (past.empty() || ts - past.back().ts > kGoneNs) {
            let_go(i, ts, "its hand was lost");
            continue;
        }
        const Tip& now = past.back();
        const float up = raised(k.tip, k.at.z);
        const float slid = std::hypot(now.mm.x - k.at.x, now.mm.y - k.at.y);
        k.off = up > s_.lift_mm || slid > kSlideMm ? k.off + 1 : 0;
        if (k.off >= 2) {  // two frames in a row: not a glitch
            char b[64];
            std::snprintf(b, sizeof(b), up > s_.lift_mm ? "the finger lifted (%.0f mm)" : "the finger slid away (%.0f mm)",
                          up > s_.lift_mm ? k.at.z - now.mm.z : slid);
            let_go(i, ts, b);
        } else {
            for (; k.next && k.next <= ts; k.next += 40'000'000) out_.push_back(Key{Key::kTap, k.vk});
            ++i;
        }
    }
}

// How far (mm) a point in the keyboard's frame is outside a key.
static float off_key(const keyboardview::Key& k, const Vec3& p) {
    return std::hypot(std::max(0.0f, std::fabs(p.x - k.x) - k.w / 2), std::max(0.0f, std::fabs(p.y - k.y) - k.h / 2));
}

int SurfaceKeyboard::find_tip(int64_t ts, int vk, Vec3& at) const {
    if (landed_ >= 0) {
        at = tips_[landed_].back().mm;
        return landed_;
    }
    constexpr int64_t kRecentNs = 250'000'000;  // the model names a key a few frames after the finger came down
    constexpr float kNearMm = 35;
    // Which keys the finger can be over: Shift is two keys, the others one; the arrows' place isn't known.
    const keyboardview::Key* key = nullptr;
    for (const keyboardview::Key& k : keyboardview::kKeys)
        if (k.vk == vk) key = &k;
    int best = -1;
    float best_score = 1e9f;
    for (int t = 0; t < kTipsAll; ++t) {
        const std::vector<Tip>& past = tips_[t];
        if (past.empty() || ts - past.back().ts > 80'000'000 || on_small(t)) continue;
        const Tip* deep = nullptr;
        float high = 1e9f;
        for (const Tip& p : past) {
            if (ts - p.ts > kRecentNs) continue;
            if (!deep || p.mm.z >= deep->mm.z) deep = &p;
            high = std::min(high, p.mm.z);
        }
        if (!deep) continue;
        float score;
        if (key) {  // the fingertip nearest the key, where it pressed
            score = off_key(*key, deep->mm) + 0.01f * std::hypot(deep->mm.x - key->x, deep->mm.y - key->y);
            if (score > kNearMm) continue;
        } else {  // the right hand's finger that came down furthest
            if (t < kDigits || deep->mm.z - high < s_.lift_mm) continue;
            score = -(deep->mm.z - high);
        }
        if (score < best_score) {
            best_score = score;
            best = t;
            at = deep->mm;
        }
    }
    // Sliding away counts from here: a finger still arriving has moved on since its lowest point (the arrow keys let go
    // after 0.1 s for it on the Frame, 2026-12-22).
    if (best >= 0) {
        at.x = tips_[best].back().mm.x;
        at.y = tips_[best].back().mm.y;
    }
    // Lifted again already (a quick tap): nothing to hold.
    if (best >= 0 && at.z - tips_[best].back().mm.z > s_.lift_mm) return -1;
    return best;
}

void SurfaceKeyboard::hold_typed(int64_t ts, size_t first) {
    std::vector<Key> typed_now(out_.begin() + static_cast<long>(first), out_.end());
    out_.resize(first);
    for (const Key& k : typed_now) {
        if (k.kind != Key::kTap) {
            out_.push_back(k);
            continue;
        }
        // Typing goes on: the held key is let go first. When every key can be held, only the same one is (typed again).
        for (size_t i = 0; i < held_.size();) {
            if (!s_.hold_all || held_[i].vk == k.vk) {
                let_go(i, ts, held_[i].vk == k.vk ? "typed again" : "typed " + key_text(k.vk, false));
            } else {
                ++i;
            }
        }
        const int word = k.vk == 8 ? std::exchange(word_len_, 0) : 0;  // Backspace right after a swiped word takes it all
        begin_swipe(ts, k);
        word_len_ = 0;
        if (swipe_.vk == 8) {
            swipe_.waiting = std::max(word, 1);
            swipe_.pressed = ts;
            continue;
        }
        if (word) {
            out_.insert(out_.end(), static_cast<size_t>(word), k);
            continue;
        }
        Held h;
        bool can = (s_.hold_all && k.vk != 32) || std::find(s_.hold.begin(), s_.hold.end(), k.vk) != s_.hold.end();
        if (can && (h.tip = find_tip(ts, k.vk, h.at)) >= 0) {
            h.vk = k.vk;
            h.since = ts;
            held_.push_back(h);
            Key down = k;
            down.kind = Key::kDown;
            out_.push_back(down);
        } else {
            out_.push_back(k);
        }
    }
}

void SurfaceKeyboard::highlight(int words) {
    if (words == swipe_.words) return;
    if (!words) {  // the right arrow drops the highlight and leaves the cursor where the swipe began
        out_.push_back(Key{Key::kTap, 39});
    } else {
        out_.push_back(Key{Key::kDown, 17});
        if (!shift) out_.push_back(Key{Key::kDown, 16});
        for (int i = swipe_.words; i != words; i += words > i ? 1 : -1)
            out_.push_back(Key{Key::kTap, words > i ? 37 : 39, true});
        if (!shift) out_.push_back(Key{Key::kUp, 16});
        out_.push_back(Key{Key::kUp, 17});
    }
    swipe_.words = words;
}

// A letter, or a key the model may name for the letter next to it.
static bool starts_word(int vk) { return (vk >= 'A' && vk <= 'Z') || (vk >= '0' && vk <= '9') || vk >= 186; }

void SurfaceKeyboard::begin_swipe(int64_t ts, const Key& k) {
    const int slid = swipe_.word() ? swipe_.tip : -1;
    end_swipe();
    const bool letter = starts_word(k.vk);
    if (s_.hold_all || !(letter ? s_.swipe_words && read_word_ : k.vk == 32 ? s_.swipe_space : k.vk == 8 && s_.swipe_backspace)) return;
    Swipe w;
    if ((w.tip = find_tip(ts, k.vk, w.at)) < 0) return;
    if (letter && landed_ < 0)  // the finger that's down, if the nearest one only hovers beside it
        for (int t = w.tip / kDigits * kDigits + 1, end = t + kDigits - 1; t < end; ++t) {
            if (tips_[t].empty() || tips_[t].back().ts != tips_[w.tip].back().ts) continue;
            const Vec3 a = tips_[t].back().mm, b = tips_[w.tip].back().mm;
            if (a.z - b.z > 8 && std::hypot(a.x - b.x, a.y - b.y) < 40) w.tip = t, w.at = a;
        }
    const std::vector<Tip>& past = tips_[w.tip];
    w.vk = k.vk;
    w.last = ts;
    w.from = past.back().mm;
    if (letter) {
        // The model names a key a few frames after the finger landed, and it may be sliding by then: so from where it
        // landed, unless it's sliding on from another key.
        size_t i = past.size() - 1;
        while (i > 0 && w.tip != slid && ts - past[i - 1].ts < 250'000'000 && w.at.z - past[i - 1].mm.z < 4) --i;
        for (; i < past.size(); ++i) w.add(past[i]);
        w.from = w.path.front().mm;
        w.capital = k.shift;
    }
    swipe_ = std::move(w);
}

void SurfaceKeyboard::press_back() {
    for (; swipe_.waiting > 0; --swipe_.waiting) out_.push_back(Key{Key::kTap, 8});
}

void SurfaceKeyboard::type_word() {
    Swipe w = std::move(swipe_);
    swipe_ = {};
    // The path ends where the finger left the desk.
    std::vector<Tip> path = std::move(w.path);
    while (path.size() > 2 && path[path.size() - 2].mm.z - path.back().mm.z > 1.5f) path.pop_back();
    w.path.clear();
    w.length = 0;
    for (const Tip& p : path) w.add(p);
    const bool typing = !w.named.empty() && w.path.back().ts - w.path.front().ts < 600'000'000 &&
                        w.length < 60 * static_cast<float>(w.named.size() + 1);
    std::vector<std::string> words;
    if (w.long_enough() && !typing) words = read_word_(w.path);
    if (words.empty()) {
        out_.insert(out_.end(), w.named.begin(), w.named.end());
        return;
    }
    if (!on_small(w.tip)) swiped_ = std::move(w.path);
    for (std::string& word : words)
        if (w.capital || word.compare(0, 2, "i'") == 0) word[0] = static_cast<char>(word[0] - 'a' + 'A');
    word_ = words[0];
    words.erase(words.begin());
    if (!s_.suggestions) words.clear();
    others_ = std::move(words);
    out_.push_back(Key{Key::kTap, 8});  // the first letter, typed when the finger landed
    const bool space = before_.size() > 1 && before_[before_.size() - 2] == 'a';  // what's before that letter
    type_text(space ? " " + word_ : word_);
    word_len_ = static_cast<int>(word_.size()) + space;
}

void SurfaceKeyboard::type_text(const std::string& text) {
    bool down = shift;  // latched by now, it's for what comes next
    auto hold_shift = [&](bool on) {
        if (on != down) out_.push_back(Key{on ? Key::kDown : Key::kUp, 16});
        down = on;
    };
    for (char c : text) {
        const bool upper = c >= 'A' && c <= 'Z';
        hold_shift(upper);
        out_.push_back(Key{Key::kTap, c == ' ' ? 32 : c == '\'' ? 222 : upper ? c : c - 'a' + 'A', upper});
    }
    hold_shift(shift);
}

int SurfaceKeyboard::on_bar(int64_t ts) const {
    if (suggestions().empty() || !keyboardview::has_keys(pad_place_)) return -1;
    return tip_in(ts, keyboardview::suggestion_area(0), keyboardview::kSuggestions);
}

int SurfaceKeyboard::on_dash(int64_t ts) const { return tip_in(ts, keyboardview::dash_area(pad_place_, 0), keyboardview::dash_count(pad_place_)); }

int SurfaceKeyboard::tip_in(int64_t ts, const keyboardview::Area& a, int n) const {
    for (int h = 0; h < 2; ++h) {
        int down = -1;  // the hand's lowest: with the index on the top row, the middle finger hovers over the bar
        for (int t = h * kDigits; t < (h + 1) * kDigits; ++t)
            if (!tips_[t].empty() && tips_[t].back().ts == ts && (down < 0 || tips_[t].back().mm.z > tips_[down].back().mm.z)) down = t;
        if (down < 0) continue;
        if (on_small(down)) continue;
        const Vec3 p = tips_[down].back().mm;
        const float x = p.x - (a.x - a.w / 2);
        if (p.z > -8 && std::fabs(p.y - a.y) <= a.h / 2 + 2 && x >= 0 && x <= a.w * static_cast<float>(n)) return down;
    }
    return -1;
}

// Meta's model knows no keys there. A tap: a fingertip came down 12 mm within 0.3 s and stopped.
bool SurfaceKeyboard::tapped(int tip, int64_t ts, float from_mm) const {
    if (tip < 0 || tips_[tip].size() < 2) return false;
    const std::vector<Tip>& past = tips_[tip];
    const float z = past.back().mm.z;
    float high = z;
    for (const Tip& q : past)
        if (ts - q.ts < 300'000'000) high = std::min(high, q.mm.z);
    return z - high >= 12 && z - high <= from_mm && std::fabs(z - past[past.size() - 2].mm.z) <= 4;
}

void SurfaceKeyboard::watch_bar(int64_t ts) {
    if (ts - bar_at_ < 350'000'000) return;
    auto which = [&](int tip, const keyboardview::Area& first, int n) {
        return static_cast<int>(std::clamp((tips_[tip].back().mm.x - first.x) / first.w + 0.5f, 0.0f, static_cast<float>(n) - 1));
    };
    if (const int t = on_bar(ts); tapped(t, ts, 1e9f))
        return pick(static_cast<size_t>(which(t, keyboardview::suggestion_area(0), keyboardview::kSuggestions)), ts);
    // A hand landing on the desk from above isn't pressing a button, nor is one passing with its fingers closed.
    const int t = on_dash(ts);
    if (!tapped(t, ts, 60)) return;
    const std::vector<Tip>&thumb = tips_[t / kDigits * kDigits], &index = tips_[t / kDigits * kDigits + 1];
    if (!thumb.empty() && !index.empty() && distance(thumb.back().mm, index.back().mm) < 18) return;
    bar_at_ = ts;
    button_ = keyboardview::dash_button(pad_place_, which(t, keyboardview::dash_area(pad_place_, 0), keyboardview::dash_count(pad_place_)));
    ++keys_typed;
    if (button_ == keyboardview::kLock) locked_ = !locked_;
    if (button_ == keyboardview::kFullPad) {
        pad_place_ = pad_place_ == keyboardview::Place::Full ? pad_home_ : keyboardview::Place::Full;
        small_ = false;
        reset_state();
    }
    if (button_ == keyboardview::kClose) close();
}

void SurfaceKeyboard::close() {
    closed_desk_ = dot(board_.origin, kUp) * 1000.0f;
    set_board({});
    release_shift();
    closed_ = true;
    last_event = "closed with its button: two pats or a 3 s rest bring it back";
}

static Vec3 unit(const Vec3& v) {
    const float n = length(v);
    return n > 1e-6f ? v * (1 / n) : Vec3{};
}

// The back of the hand's axes: along it, across it, off it.
static std::array<Vec3, 3> back_of(const SurfaceKeyboard::Landmarks& lm) {
    const Vec3 along = unit((lm[kIndexKnuckle] + lm[kLittleKnuckle]) * 0.5f - lm[kWrist]), off = unit(cross(along, lm[kIndexKnuckle] - lm[kLittleKnuckle]));
    return {along, cross(off, along), off};
}

static Vec3 pinch_of(const SurfaceKeyboard::Landmarks& lm) { return (lm[kThumbTip] + lm[kIndexTip]) * 0.5f; }

bool SurfaceKeyboard::near_handle(const Landmarks& lm) const {
    const Vec3 p = on_keys(pinch_of(lm), false);
    const keyboardview::Area a = keyboardview::handle_area(pad_place_);
    // Fingers that close over the space bar are 20 mm short of it, and a pinch in the air is higher.
    return std::fabs(p.x - a.x) <= a.w / 2 + 15 && p.y > a.y - 14 && p.y < a.y + 25 && p.z > -25 && p.z < 25;
}

void SurfaceKeyboard::watch_handle(int64_t ts, const std::array<const Landmarks*, 2>& hands) {
    constexpr float kPinchMm = 18, kApartMm = 32, kDeskMm = 15, kLiftedMm = 60, kStraight = 5 / 57.29578f;
    if (!board_.valid || locked_) {
        grab_ = {};
        return;
    }
    auto gap = [](const Landmarks& lm) { return distance(lm[kThumbTip], lm[kIndexTip]) * 1000.0f; };
    // Which way the hand points, seen from above; a hand pointing down doesn't say.
    auto heading = [&](const Landmarks& lm, float otherwise) {
        const Vec3 d = pinch_of(lm) - lm[kWrist];
        return std::hypot(d.x, d.z) > 0.04f ? std::atan2(d.x, d.z) : otherwise;
    };
    for (int h = 0; h < 2; ++h)
        if (hands[h] && gap(*hands[h]) > kApartMm) apart_[h] = ts;
    if (grab_.hand < 0) {
        for (int h = 0; h < 2; ++h)
            if (hands[h] && gap(*hands[h]) < kPinchMm && ts - apart_[h] < 700'000'000 && near_handle(*hands[h])) {
                const bool tilted = board_.z.y > -0.999f;
                if (!in_air_) ground_ = board_.origin.y;
                grab_ = {h, board_, pinch_of(*hands[h]), {}, heading(*hands[h], 0), 0, ts, 0, back_of(*hands[h]), tilted, tilted ? 1.0f : 0.0f, board_.x, board_.y, in_air_};
                return;
            }
        return;
    }
    const Landmarks* lm = hands[grab_.hand];
    if (lm) grab_.open = gap(*lm) > kApartMm ? grab_.open + 1 : 0;
    if (grab_.open >= 2 || ts - grab_.seen > 500'000'000) {
        char b[120];
        std::snprintf(b, sizeof(b), "moved %.0f mm by its handle, turned %.0f deg", length(grab_.by) * 1000.0f, grab_.turn * 57.29578f);
        last_event = b;
        grab_ = {};
        const bool air = in_air_;
        set_board(board_);
        in_air_ = air;
        return;
    }
    if (!lm || grab_.open) return;  // the fingers opening pull the pinch along
    const float dt = static_cast<float>(ts - grab_.seen) * 1e-9f, k = 1 - std::exp(-dt / 0.05f);
    grab_.seen = ts;
    const Board& from = grab_.from;
    auto beyond = [](float v, float slack) { return v > slack ? v - slack : v < -slack ? v + slack : 0; };
    Vec3 by = pinch_of(*lm) - grab_.at;
    if (!grab_.air) by.y = beyond(by.y, kDeskMm * 0.001f);
    const float up = (from.origin.y + by.y - ground_) * 1000;
    if (grab_.air && std::fabs(up) < kDeskMm) by.y -= up * 0.001f;  // back on the desk
    in_air_ = up > kLiftedMm - kDeskMm;
    const float turn = beyond(std::remainder(heading(*lm, grab_.heading) - grab_.heading, 6.2831853f), kStraight);
    grab_.by = grab_.by + (by - grab_.by) * k;
    grab_.turn += std::remainder(turn - grab_.turn, 6.2831853f) * k;
    // Level, turned with the hand.
    const Vec3 flat = unit({from.x.x, 0, from.x.z});
    const float c = std::cos(grab_.turn), s = std::sin(grab_.turn);
    const Vec3 x{flat.x * c + flat.z * s, 0, flat.z * c - flat.x * s}, y{-x.z, 0, x.x};
    // Turned every way the back of the hand has.
    const std::array<Vec3, 3> hand = back_of(*lm);
    auto turned = [&](const Vec3& v) {
        return hand[0] * dot(grab_.back[0], v) + hand[1] * dot(grab_.back[1], v) + hand[2] * dot(grab_.back[2], v);
    };
    grab_.x = grab_.x + (turned(from.x) - grab_.x) * k;
    grab_.y = grab_.y + (turned(from.y) - grab_.y) * k;
    // Up in the air it takes that angle, unless it's about level: then level is meant.
    const float off_level = std::acos(std::clamp(-unit(cross(grab_.x, grab_.y)).y, -1.0f, 1.0f)) * 57.29578f;
    grab_.tilts = in_air_ && off_level > (grab_.tilts ? 10 : 15);
    grab_.tilt += ((grab_.tilts ? 1.0f : 0.0f) - grab_.tilt) * (1 - std::exp(-dt / 0.1f));
    if (!grab_.tilts && grab_.tilt < 0.01f) grab_.tilt = 0;
    board_.x = unit(x + (grab_.x - x) * grab_.tilt);
    board_.z = unit(cross(board_.x, y + (grab_.y - y) * grab_.tilt));
    board_.y = cross(board_.z, board_.x);
    const Vec3 at = from.origin - grab_.at;  // the pinched point stays in the fingers
    board_.origin = grab_.at + grab_.by + board_.x * dot(from.x, at) + board_.y * dot(from.y, at) + board_.z * dot(from.z, at);
}

void SurfaceKeyboard::pick(size_t i, int64_t ts) {
    if (i >= suggestions().size()) return;
    bar_at_ = ts;
    if (word_len_ <= 0) {
        picked_ = static_cast<int>(i);
        return;
    }
    for (size_t n = word_.size(); n > 0; --n) out_.push_back(Key{Key::kTap, 8});
    word_len_ += static_cast<int>(others_[i].size()) - static_cast<int>(word_.size());
    std::swap(word_, others_[i]);  // and back with another tap
    type_text(word_);
}

void SurfaceKeyboard::watch_pad(int64_t ts, const Hand hands[2]) {
    // A swipe goes on while its hand isn't seen for a moment, not once it's on the big keys.
    for (int h = 0; h < 2; ++h) {
        const bool on = small_ && hands[h].on_pad;
        if (on == (small_hand_ == h) || (!on && small_ && !hands[h].present)) continue;
        small_hand_ = on ? h : -1;
        for (int t = h * kDigits; t < (h + 1) * kDigits; ++t) tips_[t].clear();
        if (swipe_.tip / kDigits == h) end_swipe();
    }
    follow_tips(ts, hands);
    const int h = hands[0].on_pad ? 0 : 1, was = touch_;
    touch_ = hands[h].on_pad ? hands[h].touch : 0;
    // Its height once it has settled, used when it lifts: moving the desk under a touch would break it off.
    if (touch_) {
        if (++touch_frames_ == 4) touch_z_ = on_keys(hands[h].pts[3 * touch_], false).z;
    } else {
        if (touch_frames_ >= 4) pressed_at(touch_z_);
        touch_frames_ = 0;
    }
    if (!touch_ || was || !has_small()) return;
    // A finger landed. Meta's touchpad model says so: it's surer of it than the fingertip's height.
    const Vec3 p = on_keys(hands[h].pts[3 * touch_], true);
    keyboardview::Key key{};
    float near = 1e9f;
    keyboardview::each_small_key([&](const keyboardview::Key& k) {
        const float off = off_key(k, p) + 0.01f * std::hypot(p.x - k.x, p.y - k.y);
        if (off < near) near = off, key = k;
    });
    const keyboardview::Area word = keyboardview::small_suggestion_area(0);
    const bool words = p.y < word.y + word.h / 2 && p.x > word.x - word.w / 2;
    if (key.vk == keyboardview::kSwitch && !words) {
        if (near > 1) return;  // on the touchpad beside the button
        small_ = !small_;
        return;
    }
    const int tip = h * kDigits + touch_;
    if (!small_ || (swipe_.vk && swipe_.tip == tip)) return;  // a touch that broke off for a frame or two
    if (words) return pick(static_cast<size_t>(std::clamp((p.x - word.x) / word.w + 0.5f, 0.0f, keyboardview::kSuggestions - 1.0f)), ts);
    const size_t first = out_.size();
    out_.push_back(Key{Key::kTap, key.vk, shift});
    ++keys_typed;
    landed_ = tip;
    hold_typed(ts, first);
    landed_ = -1;
}

Vec3 SurfaceKeyboard::on_keys(const Vec3& room, bool small) const {
    const Vec3 d = room - board_.origin;
    Vec3 p = Vec3{dot(d, board_.x), dot(d, board_.y), dot(d, board_.z)} * 1000.0f;
    if (!small) return p;
    const keyboardview::Area pad = keyboardview::touchpad_area(pad_place_), all = keyboardview::kSmall;
    p.x = all.x + (p.x - pad.x) * all.w / pad.w;
    p.y = all.y + (p.y - pad.y) * all.h / pad.h;
    return p;
}

Vec3 SurfaceKeyboard::on_desk(const Vec3& mm) const {
    if (!on_small(swipe_.tip)) return mm;
    const keyboardview::Area a = keyboardview::on_pad(pad_place_, {mm.x, mm.y, 0, 0});
    return {a.x, a.y, mm.z};
}

void SurfaceKeyboard::cursor_moved() {
    word_len_ = marked_ = 0;
    before_.clear();
    after_.clear();
}

void SurfaceKeyboard::sent(const std::vector<Key>& keys) {
    for (const Key& k : keys) note(k);
}

void SurfaceKeyboard::note(const Key& k) {
    if (k.vk == 17) ctrl_ = k.kind == Key::kDown;
    if (k.vk == 8) {
        if (k.kind == Key::kUp && now_ - back_since_ > 400'000'000) cursor_moved();  // it repeated: who knows how often
        if (k.kind == Key::kDown) back_since_ = now_;
    }
    if (k.kind == Key::kUp || (k.vk >= 16 && k.vk <= 20)) return;
    if (k.vk == 37 || k.vk == 39) {
        const bool left = k.vk == 37;
        std::string &from = left ? before_ : after_, &to = left ? after_ : before_;
        if (ctrl_) {
            marked_ += left ? 1 : -1;
        } else if (marked_) {
            marked_ = 0;  // only drops the highlight
        } else if (!from.empty()) {
            to += from.back();
            from.pop_back();
        } else if (left) {
            after_.clear();
        }
        return;
    }
    if (k.vk == 27 || k.vk == 38 || k.vk == 40) return cursor_moved();
    if (marked_) {
        for (; marked_ > 0; --marked_) {
            while (!before_.empty() && before_.back() == ' ') before_.pop_back();
            while (!before_.empty() && before_.back() != ' ') before_.pop_back();
        }
        marked_ = 0;
        if (k.vk == 8) return;
    }
    if (k.vk == 8) {
        if (!before_.empty()) before_.pop_back();
        return;
    }
    const bool space = k.vk == 32 || k.vk == 13 || k.vk == 9;
    const bool letter = k.vk >= 'A' && k.vk <= 'Z', digit = k.vk >= '0' && k.vk <= '9';
    // . , ; : ! ? % ) ] } end something; the others may begin a word or stand inside one.
    const bool ends = k.shift ? k.vk == '1' || k.vk == '5' || k.vk == '0' || k.vk == 186 || k.vk == 191 || k.vk == 221
                              : digit || k.vk == 186 || k.vk == 188 || k.vk == 190 || k.vk == 221;
    before_ += space ? ' ' : letter || ends ? 'a' : '-';
    if (before_.size() > 400) before_.erase(0, 200);
}

void SurfaceKeyboard::watch_swipe(int64_t ts) {
    if (!swipe_.vk) return;
    Swipe& w = swipe_;
    const std::vector<Tip>& past = tips_[w.tip];
    if (past.empty() || ts - past.back().ts > 100'000'000) {  // its hand is lost
        if (w.on && w.word()) type_word();
        end_swipe();
        return;
    }
    if (past.back().ts != ts) return;
    const Vec3 now = past.back().mm;
    // A sliding fingertip's tracked height wanders by up to 15 mm; lifting goes 20 mm and more within 0.1 s.
    const float lifted = w.on && w.word() ? 15 : s_.lift_mm;
    const float up = raised(w.tip, w.at.z), dt = std::clamp(static_cast<float>(ts - w.last) * 1e-9f, 0.001f, 0.1f);
    w.last = ts;
    const bool small = on_small(w.tip);
    w.off = up > lifted ? w.off + 1 : 0;
    if (w.off >= (small ? 2 : 1)) press_back();
    if (w.off >= (small ? 3 : 2)) {  // the touch may break off for two frames
        if (w.on && w.word()) type_word();
        end_swipe();
        return;
    }
    if (small && !touch_) return;
    if (w.word()) w.add(past.back());
    if (!w.on) {
        constexpr float kDriftMmS = 8, kSettleMmS = 10, kLevelMm = 6;  // a resting thumb wanders; a swipe is quicker
        auto follow = [&](float& a, float b, float mm_s) { a += std::clamp(b - a, -mm_s * dt, mm_s * dt); };
        follow(w.from.x, now.x, kDriftMmS);
        follow(w.from.y, now.y, kDriftMmS);
        follow(w.from.z, now.z, kSettleMmS);  // a finger sinks in a little after it pressed
        const bool space = w.vk == 32;
        w.deep = std::max(w.deep, now.z);
        const float dx = now.x - w.from.x, dy = std::fabs(now.y - w.from.y);
        const bool far = w.word() ? std::hypot(dx, dy) >= swipe_start()
                                  : (space ? std::fabs(dx) : -dx) >= swipe_start() && dy <= std::fabs(dx) * (space ? 0.5f : 1.0f);
        // A tapped Backspace: the finger is off it and on its way back (8 mm up and more; sliding on purpose, 5 at most).
        if (far && w.vk == 8 && !small && w.deep - now.z > 6) {
            end_swipe();
            return;
        }
        if (w.waiting && !small && w.deep - now.z > 6) press_back();  // on its way up
        // Resting on Backspace: it erases after a moment and goes on erasing, as a key that's held does.
        if (w.waiting && ts - w.pressed >= 500'000'000 && w.from.x - now.x < 4) {
            press_back();
            if (std::find(s_.hold.begin(), s_.hold.end(), 8) != s_.hold.end()) held_.push_back({8, w.tip, w.at, w.pressed, 0, ts + 40'000'000});
        }
        if (!far || (!small && std::fabs(now.z - w.from.z) > kLevelMm)) {
            w.far = 0;
            return;
        }
        if (++w.far < 2) return;  // a single frame may be a tracking glitch
        w.on = true;
        w.x = now.x;
        w.moved = ts;
        for (size_t i = held_.size(); i-- > 0;)
            if (held_[i].vk == w.vk) let_go(i, ts, "swiping");
        w.waiting = 0;
        if (w.vk == 8) highlight(1);
        return;
    }
    if (w.word()) return;  // typed once the finger lifts; its first letter shows until then
    const float dx = now.x - w.x;
    w.x = now.x;
    if (up > 3) return;  // lifting off moves it sideways too
    if (std::fabs(dx) > 30 * dt) w.moved = ts;
    if (w.vk == 32) {
        w.part += dx * std::clamp(std::fabs(dx) / dt / 100, 1.0f, 2.0f) / s_.swipe_mm;
        if (!w.moving && std::fabs(w.part) >= 1) {  // only now the Space goes: a thumb that slid but moved nothing typed it
            w.moving = true;
            Key back{Key::kTap, 8};
            back.untype = true;
            out_.push_back(back);
        }
        for (; w.part >= 1; w.part -= 1) out_.push_back(Key{Key::kTap, 39, shift});
        for (; w.part <= -1; w.part += 1) out_.push_back(Key{Key::kTap, 37, shift});
    } else {
        constexpr float kWordMm = 12, kSlackMm = 3;  // slack: on the edge between two it doesn't flicker
        const float far = (w.from.x - now.x - swipe_start()) / kWordMm + 1;
        const int more = static_cast<int>(std::floor(far)), less = static_cast<int>(std::floor(far + kSlackMm / kWordMm));
        highlight(std::max(0, more > w.words ? more : less < w.words ? less : w.words));
    }
}

bool SurfaceKeyboard::under_finger(const Key& k, int64_t ts) const {
    if (swipe_.on && on_small(swipe_.tip)) return false;
    const std::vector<Tip>& path = swipe_.on ? swipe_.path : swiped_;
    for (const keyboardview::Key& key : keyboardview::kKeys)
        for (size_t i = path.size(); key.vk == k.vk && i-- > 0 && ts - path[i].ts < 300'000'000;)
            if (off_key(key, path[i].mm) < 15) return true;
    return false;
}

void SurfaceKeyboard::swipe_keys(int64_t ts, size_t first) {
    if (!swipe_.on || swipe_.word()) {
        // Where a swiped word turns, or as the finger lifts, the model may name the key there. Typing fast, a finger can also
        // slide on to its next key without lifting: type_word() tells them apart. A key somewhere else is typing.
        for (size_t i = first; i < out_.size();) {
            const Key k = out_[i];
            if (k.kind != Key::kTap || !starts_word(k.vk) || !under_finger(k, ts)) {
                if (k.kind == Key::kTap && swipe_.on) {
                    out_.insert(out_.begin() + static_cast<long>(first), swipe_.named.begin(), swipe_.named.end());
                    return;
                }
                ++i;
                continue;
            }
            if (swipe_.on) swipe_.named.push_back(k);
            out_.erase(out_.begin() + static_cast<long>(i));
        }
        return;
    }
    const Vec3 tip = tips_[swipe_.tip].back().mm;
    for (size_t i = first; i < out_.size();) {
        if (out_[i].kind != Key::kTap) {
            ++i;
            continue;
        }
        bool own = false;
        for (const keyboardview::Key& k : keyboardview::kKeys)
            own = own || (k.vk == out_[i].vk && off_key(k, tip) < 15);
        if (!own || ts - swipe_.moved > 300'000'000) {  // another finger, or this one pressing anew: typing again
            swipe_ = {};
            return;
        }
        out_.erase(out_.begin() + static_cast<long>(i));
    }
}

bool SurfaceKeyboard::on_shift(int64_t ts, int vk) const {
    Vec3 at;
    if (find_tip(ts, vk, at) < 0) return false;
    for (const keyboardview::Key& k : keyboardview::kKeys)
        if (k.vk == 16 && off_key(k, at) < 3) return true;
    return false;
}

bool SurfaceKeyboard::beside_shift() const {
    const std::vector<Tip>&little = tips_[kLittleTip], &ring = tips_[kLittleTip - 1];
    if (little.empty() || ring.empty() || little.back().ts != ring.back().ts || on_small(kLittleTip)) return false;
    // Pressing A on purpose, the ring finger goes as low as the one on Shift.
    const Vec3 p = little.back().mm;
    if (p.z - ring.back().mm.z < 1.5f) return false;
    float to_shift = 1e9f, to_a = 1e9f;
    for (const keyboardview::Key& k : keyboardview::kKeys) {
        if (k.vk == 16) to_shift = std::min(to_shift, off_key(k, p));
        if (k.vk == 'A') to_a = off_key(k, p);
    }
    return to_shift < 10 && to_shift < to_a;
}

void SurfaceKeyboard::watch_caps(int64_t ts, size_t first) {
    for (size_t i = first; i < out_.size(); ++i) {
        const Key k = out_[i];
        if (k.vk == 'A' && k.kind == Key::kTap && shift && beside_shift()) {
            out_.erase(out_.begin() + static_cast<long>(i--));
            --keys_typed;
            continue;
        }
        // Tapped twice near its edge, the model names the key beside Shift too, or instead: A with Shift down, Z without.
        if (shift_taps_ == 1 && k.kind == Key::kTap && ts - shift_at_ <= 400'000'000 &&
            (k.vk == 'A' || k.vk == 'Z' || k.vk == 191 || k.vk == 222) && (shift || on_shift(ts, k.vk))) {
            if (!shift && ts - shift_at_ >= 100'000'000) {  // the second tap itself; sooner it's still the first
                shift_taps_ = 0;
                out_[i] = Key{Key::kTap, 20};
            } else {
                out_.erase(out_.begin() + static_cast<long>(i--));
                --keys_typed;
            }
            continue;
        }
        if (k.vk != 16) {
            if (k.kind != Key::kUp) shift_taps_ = 0, shift_at_ = 0;
            continue;
        }
        const bool quick = ts - shift_at_ <= 400'000'000;
        shift_at_ = ts;
        if (k.kind == Key::kDown) {
            if (!quick) shift_taps_ = 0;
        } else if (!quick) {
            shift_taps_ = 0;
        } else if (++shift_taps_ == 2) {
            shift_taps_ = 0;
            out_.insert(out_.begin() + static_cast<long>(++i), Key{Key::kTap, 20});
            ++keys_typed;
        }
    }
}

void SurfaceKeyboard::reset_state() {
    release_held();
    end_swipe();
    for (auto& t : tips_) t.clear();
    small_hand_ = -1;
    reset_model();
}

void SurfaceKeyboard::reset_model() {
    st_ = State{};
    fresh_ = true;
    prev_sym_ = 0;
    release_shift();
    hand_valid = {};
}

void SurfaceKeyboard::lost() {
    if (!fresh_) reset_state();
    release_held();
    end_swipe();
    release_shift();
    flat_since_ = 0;
    flat_used_ = false;
}

void SurfaceKeyboard::set_board(const Board& b) {
    board_ = b;
    closed_ = false;
    if (!b.valid) locked_ = false;
    in_air_ = b.valid && b.z.y > -0.999f;
    on_desk_ = false;
    presses_.clear();
    press_wait_ = 0;
    for (auto& d : deep_) d.clear();
    have_pitch0_ = false;  // head pitch counts from here
    reset_state();
}

bool SurfaceKeyboard::hand_at(const Landmarks& lm, bool was) const {
    if (!board_.valid) return false;
    if (!locked_ && near_handle(lm)) return true;
    Vec3 tips{};
    for (int t : kFingerTips) tips = tips + lm[t] * 0.25f;
    const Vec3 d = tips - board_.origin;
    const float slack = was ? 30.0f : 0.0f;
    const float up = dot(d, board_.z) * -1000.0f;
    const bool alone = pad_place_ == keyboardview::Place::Alone;
    return std::fabs(dot(d, board_.x)) * 1000.0f <= (alone ? 130 : 300) + slack &&
           std::fabs(dot(d, board_.y)) * 1000.0f <= (alone ? 90 : 110) + slack &&
           up <= 60 + slack && up >= -60;
}

bool SurfaceKeyboard::over_keys(const Landmarks& lm) const {
    if (!board_.valid) return false;
    const Vec3 index = on_keys(lm[kIndexTip], false), middle = on_keys(lm[kIndexTip + 1], false);
    const Vec3 p = middle.z > index.z + 5 ? middle : index;
    const keyboardview::Area a = keyboardview::dash_area(pad_place_, 0);
    const float x = p.x - (a.x - a.w / 2);
    if (std::fabs(p.y - a.y) <= a.h / 2 && x >= 0 && x <= a.w * static_cast<float>(keyboardview::dash_count(pad_place_))) return true;
    if (!keyboardview::has_keys(pad_place_)) return false;
    for (const keyboardview::Key& k : keyboardview::kKeys)
        if (off_key(k, p) <= 0) return true;
    return false;
}

void SurfaceKeyboard::shift_height(float down_mm) {
    board_.origin = board_.origin + board_.z * (down_mm * 0.001f);
    for (auto& past : tips_)  // these are measured from it
        for (Tip& p : past) p.mm.z -= down_mm;
    for (Held& h : held_) h.at.z -= down_mm;
    swipe_.at.z -= down_mm;
    swipe_.from.z -= down_mm;
    swipe_.deep -= down_mm;
    for (Tip& p : swipe_.path) p.mm.z -= down_mm;
    for (float& z : presses_) z -= down_mm;
    for (auto& d : deep_) d.clear();
}

void SurfaceKeyboard::pressed_at(float down_mm) {
    if (height_fixed()) return;
    presses_.push_back(down_mm);
    if (presses_.size() > 24) presses_.erase(presses_.begin());
    if (!knows_desk() || --press_wait_ > 0) return;
    std::vector<float> z = presses_;
    std::sort(z.begin(), z.end());
    const size_t q = z.size() / 4;  // the mean of the middle half: one hand is often tracked a little lower than the other
    const float mid = std::accumulate(z.begin() + static_cast<long>(q), z.end() - static_cast<long>(q), 0.0f) / static_cast<float>(z.size() - 2 * q);
    if (std::fabs(mid) <= 4) return;
    press_wait_ = 12;  // one step at a time, not up and down
    char b[120];
    std::snprintf(b, sizeof(b), "moved the keyboard %.0f mm %s: that's where your fingertips press", std::fabs(mid), mid > 0 ? "down" : "up");
    last_event = b;
    shift_height(mid);
    on_desk_ = true;
}

void SurfaceKeyboard::watch_desk(int64_t ts, int hand, const Landmarks& lm) {
    if (!board_.valid) return;
    if (height_fixed()) return deep_[hand].clear();
    constexpr float kNearMm = 15, kTooDeepMm = 45;  // from hovering just above the desk to a hand under it
    constexpr int64_t kPast = 3'000'000'000, kEnough = 1'500'000'000;
    float deepest = -1e9f;
    for (int t : kFingerTips) {
        const Vec3 d = lm[t] - board_.origin;
        const float x = dot(d, board_.x) * 1000.0f, y = dot(d, board_.y) * 1000.0f;
        if (std::fabs(x) > 300 || std::fabs(y) > 60) continue;  // off the keys and the touchpad beside them
        deepest = std::max(deepest, dot(d, board_.z) * 1000.0f);
    }
    if (deepest < -kNearMm) return;
    std::vector<std::pair<int64_t, float>>& past = deep_[hand];
    if (deepest > kTooDeepMm) {
        past.clear();
        return;
    }
    if (!past.empty() && ts - past.back().first > 500'000'000) past.clear();  // lifted or gone in between
    past.push_back({ts, deepest});
    while (ts - past.front().first > kPast) past.erase(past.begin());
    if (ts - past.front().first < kEnough) return;
    std::vector<float> z;
    for (const auto& p : past) z.push_back(p.second);
    const auto at = z.begin() + static_cast<long>(z.size() * 85 / 100);
    std::nth_element(z.begin(), at, z.end());  // where that finger lands, but not the odd wrong pose
    if (*at <= (knows_desk() ? 2 : 1) * s_.sink_mm) return;  // presses know better, unless it's far off
    const float down = *at - s_.sink_mm / 2;  // a pressing fingertip sits a little below a resting one
    char b[160];
    std::snprintf(b, sizeof(b), "moved the keyboard %.0f mm down: the %s hand's fingertips kept going %.0f mm below it", down,
                  hand ? "right" : "left", *at);
    last_event = b;
    shift_height(down);
    on_desk_ = true;
}

SurfaceKeyboard::Board SurfaceKeyboard::place(const Vec3 index[2], const Vec3 thumb[2], const Vec3 little[2]) {
    Vec3 ic = (index[0] + index[1]) * 0.5f, tc = (thumb[0] + thumb[1]) * 0.5f;
    Vec3 d = little[1] - little[0];
    d.y = 0;
    float n = length(d);
    Board b;
    b.valid = true;
    b.x = n < 1e-6f ? Vec3{1, 0, 0} : d * (1.0f / n);  // level, left to right along the little fingertips
    b.y = {-b.x.z, 0, b.x.x};                           // level, towards you
    b.z = {0, -1, 0};                                   // down into the desk
    Vec3 off = spacebar_offset_mm() * 0.001f;
    Vec3 off_room = b.x * off.x + b.y * off.y + b.z * off.z;
    // Index height and left-right position; towards you as far as the thumbs (space bar) plus the G/H offset.
    b.origin = ic + b.y * dot(b.y, tc - ic + off_room);
    return b;
}

float SurfaceKeyboard::head_pitch(const Board& b, const Pose& head) {
    float r22 = dot(rotate(head.orientation, {0, 0, 1}), b.y);
    return std::acos(std::clamp(-r22, -1.0f, 1.0f));
}

bool SurfaceKeyboard::features(const Board& b, const Points& pts, bool right, float confidence, float tilt,
                               float out[kPerHand]) {
    auto kb = [&](Vec3 p) {
        Vec3 d = p - b.origin;
        return Vec3{dot(d, b.x) * 1000.0f, dot(d, b.y) * 1000.0f, dot(d, b.z) * 1000.0f};
    };
    Vec3 P[kPoints];
    for (int i = 0; i < kPoints; ++i) P[i] = kb(pts[i]);
    // The index finger (before mirroring) mustn't come nearer you than 70 mm from G/H (past the space bar) or reach
    // too far out sideways.
    constexpr float max_y = 70, max_right_x = 250;  // (Meta's arrow key position 3, Day0's)
    bool valid = confidence > 0.5f;
    for (int k = 0; k < 3; ++k) {
        Vec3 q = P[3 + k];
        if (q.y > max_y || (right ? q.x > max_right_x : q.x < kLeftIndexMinX)) valid = false;
    }
    float sx = right ? -1.0f : 1.0f;
    auto put = [&](int d, int slot, Vec3 v) {
        float* o = out + 2 + d * 12 + slot * 3;
        o[0] = v.x * sx;
        o[1] = v.y;
        o[2] = v.z;
    };
    // As Meta's runtime: digit by digit, each digit's slots all hold its fingertip while every point so far is inside the
    // box; from the first digit outside it, zeros.
    for (int d = 0; d < kDigits; ++d) {
        valid = valid && in_box(P[3 * d]) && in_box(P[3 * d + 1]) && in_box(P[3 * d + 2]);
        for (int slot = 0; slot < 4; ++slot) put(d, slot, valid ? P[3 * d] : Vec3{});
    }
    out[0] = valid ? confidence : 0.0f;
    out[1] = valid ? tilt : 0.0f;
    return valid;
}

void SurfaceKeyboard::watch_pats(int64_t ts, const Hand hands[2]) {
    // Typing lifts the fingers up to about 20 mm, and they don't land level.
    constexpr float kPatMm = 17, kTypingMm = 20, kNearMm = 40;
    if (!(board_.valid || closed_) || locked_ || !(hands[0].present || hands[0].on_pad) || !(hands[1].present || hands[1].on_pad)) return;
    const float desk = closed_ ? closed_desk_ : dot(board_.origin, kUp) * 1000.0f;
    bool came_down = false, fast = true, near = true, level = true;
    for (int h = 0; h < 2; ++h) {
        Pat& p = pat_hand_[h];
        const float z = tips_height(hands[h].lm);
        while (!p.z.empty() && ts - p.z.front().first > 200'000'000) p.z.erase(p.z.begin());
        p.z.push_back({ts, z});
        float high = z;
        for (const auto& q : p.z) high = std::max(high, q.second);
        float spread, palm;
        level = level && flat(hands[h].lm, h == 1, s_, spread, palm);
        fast = fast && high - z >= kTypingMm;
        near = near && std::fabs(p.low - desk) < kNearMm;  // the last time down was on the desk
        if (p.down) {
            p.low = std::min(p.low, z);
            if (z - p.low >= kPatMm) p.down = false, p.top = z;
        } else {
            p.top = std::max(p.top, z);
            if (p.top - z >= kPatMm) p.down = came_down = true, p.low = z, p.at = ts;
        }
    }
    if (fast && level) patting_until_ = ts + 150'000'000;  // the model may answer a little late
    const int64_t apart = pat_hand_[0].at - pat_hand_[1].at;
    if (!came_down || !pat_hand_[0].down || !pat_hand_[1].down || std::abs(apart) > 150'000'000) return;
    if (near && ts - pat_ < 1'000'000'000) two_pats_ = ts;
    pat_ = ts;
}

void SurfaceKeyboard::watch_flat(int64_t ts, const Hand hands[2]) {
    // A hand resting on the touchpad doesn't move the keyboard, unless it just patted.
    const bool pad = two_pats_ && ts - two_pats_ < 2'000'000'000;
    bool both = (hands[0].present || (pad && hands[0].on_pad)) && (hands[1].present || (pad && hands[1].on_pad));
    if (!both) {
        rest_check = "both hands needed";
    } else {
        float tips[2], palm[2];
        bool ok0 = flat(hands[0].lm, false, s_, tips[0], palm[0]), ok1 = flat(hands[1].lm, true, s_, tips[1], palm[1]);
        float apart = distance(hands[0].lm[kThumbTip], hands[1].lm[kThumbTip]) * 1000.0f;
        both = ok0 && ok1 && apart <= s_.thumbs_mm;
        char b[160];
        std::snprintf(b, sizeof(b), "fingertip heights L %.0f R %.0f mm (flat <= %.0f), backs of hands L %.0f R %.0f deg "
                      "from up (<= %.0f), thumbs %.0f mm apart (<= %.0f)", tips[0], tips[1], s_.flat_mm, palm[0], palm[1],
                      s_.palm_deg, apart, s_.thumbs_mm);
        rest_check = both ? "" : b;
    }
    if (!both) {
        flat_since_ = 0;
        flat_used_ = false;
        return;
    }
    bool moved = false;
    for (int h = 0; h < 2; ++h)
        if (distance(hands[h].lm[kWrist], flat_wrist_[h]) * 1000.0f > s_.still_mm ||
            std::fabs(tips_height(hands[h].lm) - flat_tip_[h]) > s_.settle_mm)
            moved = true;
    if (!flat_since_ || moved) {  // a new rest starts
        flat_since_ = ts;
        flat_used_ = false;
        flat_level_ = false;
        flat_n_ = 0;
        for (int h = 0; h < 2; ++h) {
            flat_wrist_[h] = hands[h].lm[kWrist];
            flat_tip_[h] = tips_height(hands[h].lm);
            acc_index_[h] = acc_thumb_[h] = acc_little_[h] = {};
        }
    }
    if (flat_used_) return;
    // Average the fingertips over the rest, as Meta's calibration samples them.
    for (int h = 0; h < 2; ++h) {
        acc_index_[h] = acc_index_[h] + hands[h].lm[kIndexTip];
        acc_thumb_[h] = acc_thumb_[h] + hands[h].lm[kThumbTip];
        acc_little_[h] = acc_little_[h] + hands[h].lm[kLittleTip];
    }
    ++flat_n_;
    // Two pats and then resting: here, please (a rest begins once the hands have stopped, a moment after the pat).
    const bool asked = two_pats_ && flat_since_ - two_pats_ > -100'000'000 && flat_since_ - two_pats_ < 700'000'000;
    // Already placed: a rest with the fingers stretched out (not curled on the home row, whose fingertips sit lower)
    // sets the height again.
    if (board_.valid && !height_fixed() && !flat_level_ && !asked && !knows_desk() && (ts - flat_since_) * 1e-9 >= s_.place_s &&
        stretched(hands[0].lm) && stretched(hands[1].lm)) {
        flat_level_ = true;
        const Vec3 at = (acc_index_[0] + acc_index_[1]) * (0.5f / static_cast<float>(flat_n_)) - board_.origin;
        const float down = dot(at, board_.z) * 1000.0f;
        const float x = dot(at, board_.x) * 1000.0f, y = dot(at, board_.y) * 1000.0f;
        // Not up again once typing fingertips have shown the desk to be here: a flat hand can be tracked 2 cm higher than
        // a typing one, and the keyboard then went up and down (the Frame, 2026-12-22).
        if ((down > 3 || (down < -3 && !on_desk_)) && std::fabs(down) <= s_.move_mm && std::fabs(x) < 150 && std::fabs(y) < 100) {
            char b[120];
            std::snprintf(b, sizeof(b), "moved the keyboard %.0f mm %s: that's where the flat hands are", std::fabs(down),
                          down > 0 ? "down" : "up");
            last_event = b;
            shift_height(down);
        }
    }
    if (locked_ || (ts - flat_since_) * 1e-9 < ((board_.valid || closed_) && !asked ? s_.move_s : s_.place_s)) return;
    flat_used_ = true;
    Vec3 idx[2], th[2], li[2];
    float k = 1.0f / static_cast<float>(flat_n_);
    for (int h = 0; h < 2; ++h) {
        idx[h] = acc_index_[h] * k;
        th[h] = acc_thumb_[h] * k;
        li[h] = acc_little_[h] * k;
    }
    Board b = place(idx, th, li);
    const float higher = dot(b.origin - board_.origin, kUp);
    const bool same_desk = asked && on_desk_ && std::fabs(higher) < 0.03f;
    if (same_desk) b.origin = b.origin - kUp * higher;  // typing has shown its height better than flat hands do
    if (board_.valid && !asked) {  // about where it is: keep the keyboard (and the model's memory)
        float moved_mm = distance(b.origin, board_.origin) * 1000.0f;
        float turn = std::acos(std::clamp(dot(b.x, board_.x), -1.0f, 1.0f)) * 57.29578f;
        if (moved_mm <= s_.move_mm && turn <= s_.move_deg) return;
    }
    set_board(b);
    on_desk_ = same_desk;
    two_pats_ = 0;
    ++placements;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "placed the keyboard%s (between G and H at %.0f mm room height, %.0f mm from the index "
                  "fingertips towards you)", asked ? " after two pats" : "", dot(b.origin, kUp) * 1000.0f,
                  dot(b.origin - (idx[0] + idx[1]) * 0.5f, b.y) * 1000.0f);
    last_event = buf;
}

void SurfaceKeyboard::push(int64_t ts, const Hand hands[2], const Pose& head, bool run) {
    now_ = ts;
    run = run && keyboardview::has_keys(pad_place_);  // no keys: Meta's model needn't run
    watch_pats(ts, hands);
    watch_flat(ts, hands);
    if (!loaded_ || !board_.valid) return;
    watch_pad(ts, hands);
    watch_bar(ts);
    if (!board_.valid) return;  // closed
    watch_swipe(ts);
    if (!fresh_ && (ts - last_active_) * 1e-6 > s_.idle_ms) reset_model();
    const bool idle = !run || (fresh_ && !hands[0].present && !hands[1].present);
    if (idle) {
        float none[2 * kPerHand] = {}, blank[kKeys + kMods * 2] = {9};
        if (hands[0].on_pad || hands[1].on_pad) record(ts, hands, head, none, blank);
        return;
    }
    float pitch = head_pitch(board_, head);
    if (!have_pitch0_) {
        pitch0_ = pitch;
        have_pitch0_ = true;
    }
    const float tilt = pitch - pitch0_;
    float feat[2 * kPerHand], lat[2 * kLatent];
    bool any = false;
    for (int h = 0; h < 2; ++h) {
        bool v = hands[h].present &&
                 features(board_, hands[h].pts, h == 1, hands[h].confidence, tilt, feat + h * kPerHand);
        if (!hands[h].present) std::fill_n(feat + h * kPerHand, kPerHand, 0.0f);
        for (int i = 0; i < kLatent; ++i)
            lat[h * kLatent + i] = v && hands[h].latent ? hands[h].latent[i] : 0.0f;
        hand_valid[h] = v ? 1.0f : 0.0f;
        any = any || v;
    }
    if (any) last_active_ = ts;
    if (!any && fresh_) return;
    float out[kKeys + kMods * 2];
    auto t0 = std::chrono::steady_clock::now();
    if (!runner_(feat, lat, out, st_)) return;
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    total_ms += last_ms;
    ++runs;
    fresh_ = false;
    const size_t before = out_.size();
    decode(out, out + kKeys);
    if (ts < patting_until_ || ts - bar_at_ < 300'000'000 || on_bar(ts) >= 0 || on_dash(ts) >= 0)
        out_.erase(std::remove_if(out_.begin() + static_cast<long>(before), out_.end(), [](const Key& k) { return k.kind == Key::kTap; }),
                   out_.end());
    for (size_t i = before; i < out_.size(); ++i)
        if (Vec3 at; out_[i].kind == Key::kTap && find_tip(ts, out_[i].vk, at) >= 0) pressed_at(at.z);
    watch_caps(ts, before);
    swipe_keys(ts, before);
    hold_typed(ts, before);
    record(ts, hands, head, feat, out);
}

void SurfaceKeyboard::record(int64_t ts, const Hand hands[2], const Pose& head, const float* feat, const float* out) {
    if (!rec_) return;
    // Record (all float32 after the timestamp): board origin, x, y, z (12); head position, orientation w x y z (7);
    // per hand: present (on the touchpad: 0.25, 0.3 with the index finger down, 0.35 the middle one), confidence, 21
    // landmarks (63), 15 points (45), latent (128); features (124);
    // outputs (57 vocab logits, then Shift and Alt logits: 61); per hand what the cameras saw (HandViews, 15).
    std::fwrite(&ts, sizeof(ts), 1, rec_);
    float b[12] = {board_.origin.x, board_.origin.y, board_.origin.z, board_.x.x, board_.x.y, board_.x.z,
                   board_.y.x,      board_.y.y,      board_.y.z,      board_.z.x, board_.z.y, board_.z.z};
    std::fwrite(b, sizeof(float), 12, rec_);
    float hp[7] = {head.position.x,    head.position.y,    head.position.z,   head.orientation.w,
                   head.orientation.x, head.orientation.y, head.orientation.z};
    std::fwrite(hp, sizeof(float), 7, rec_);
    for (int h = 0; h < 2; ++h) {
        float pc[2] = {hands[h].present ? 1.0f : hands[h].on_pad ? 0.25f + 0.05f * static_cast<float>(hands[h].touch) : 0.0f, hands[h].confidence};
        std::fwrite(pc, sizeof(float), 2, rec_);
        for (const Vec3& p : hands[h].lm) std::fwrite(&p, sizeof(float), 3, rec_);
        for (const Vec3& p : hands[h].pts) std::fwrite(&p, sizeof(float), 3, rec_);
        float l[kLatent];
        for (int i = 0; i < kLatent; ++i) l[i] = hands[h].latent ? hands[h].latent[i] : 0.0f;
        std::fwrite(l, sizeof(float), kLatent, rec_);
    }
    std::fwrite(feat, sizeof(float), 2 * kPerHand, rec_);
    std::fwrite(out, sizeof(float), kKeys + kMods * 2, rec_);
    for (int h = 0; h < 2; ++h) std::fwrite(&hands[h].seen, sizeof(HandViews), 1, rec_);
}

void SurfaceKeyboard::decode(const float vocab_logits[kKeys], const float modifier_logits[kMods * 2]) {
    // Meta's GreedyDecoder (see the top of surface_keyboard.h).
    float p[kKeys], pm[2];
    softmax(vocab_logits, kKeys, p);
    softmax(modifier_logits, 2, pm);  // Shift's; Alt's come after it
    shift_prob = pm[1];
    // Shift first: latched, it stays on while its probability is at least "off"; unlatched, it comes on above "on" (Meta's
    // modifierLatchOn/OffThreshold). Each change goes out as the key going down or up.
    if (const bool now = shift ? shift_prob >= 0.1f : shift_prob > 0.4f; now != shift) {
        shift = now;
        out_.push_back(Key{now ? Key::kDown : Key::kUp, 16});
    }
    // The best key against the blank (with modifiers in the model, a tie goes to the key).
    int best = static_cast<int>(std::max_element(p + 1, p + kKeys) - p);
    last_key_prob = p[best];
    int sym = p[best] >= p[0] ? best : 0;
    if (sym == prev_sym_) return;
    prev_sym_ = sym;
    if (sym == 0) return;
    int vk = alphabet()[sym];
    Key key{Key::kTap, vk, shift};
    for (int i = 1; i < kKeys; ++i) {
        const int v = alphabet()[i];
        if (v >= 'A' && v <= 'Z') key.odds[v - 'A'] = p[i];
        else if (v == 222) key.odds[26] = p[i];
    }
    out_.push_back(key);
    ++keys_typed;
    typed += key_text(vk, shift);
    if (typed.size() > 40) typed.erase(0, typed.size() - 40);
}

std::vector<SurfaceKeyboard::Key> SurfaceKeyboard::take() {
    std::vector<Key> r;
    r.swap(out_);
    return r;
}

}  // namespace fht
