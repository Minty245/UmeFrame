// What a key press does on the surface keyboard's picture (keyboard_effect in driver.txt), as time goes on:
//   fade    the key goes back to its color slowly instead of at once
//   heat    keys get hotter the more they're used, and cool down again
//   ripple  rings spread from the key, as from a drop in water (drawn by the GPU: tools/shaders/ripple.frag)
// Swiping a word or along the space bar or Backspace has its own trail or none: whatever is left of an effect then goes at
// once, and none starts until it's over.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "fht/keyboard_view.h"
#include "keyboard_image.h"

namespace fht::keyboardview {

enum class Effect { Off, Fade, Ripple, Heat };
inline Effect find_effect(const std::string& s) {
    return s == "fade" ? Effect::Fade : s == "ripple" ? Effect::Ripple : s == "heat" ? Effect::Heat : Effect::Off;
}

class KeyEffects {
public:
    struct Ring {
        float x, y;      // where the key is, mm in the keyboard's frame
        float radius;    // of the outer ring, mm
        float strength;  // 0-1
    };
    static constexpr size_t kRings = 12;  // as ripple.frag

    void set(Effect e) {
        if (e == effect_) return;
        effect_ = e;
        clear();
    }
    void clear() {
        keys_.clear();
        drops_.clear();
    }

    // A new press (not a held key's repeats): the key as Drawn::id, `pad` Packet::touchpad. Times in seconds.
    void press(int vk, double t, uint16_t pad = 0) {
        if (effect_ == Effect::Off || swiping_) return;
        Drawn k;
        if (!find(vk, pad, k)) return;  // one that isn't drawn
        if (effect_ == Effect::Ripple) {
            if (drops_.size() == kRings) drops_.erase(drops_.begin());
            drops_.push_back({k.at.x, k.at.y - k.at.h / 2 + k.row_mm / 2, t});
        } else {
            State& s = state(vk);
            s.heat = std::min(1.3f, heat(s, t) + 0.62f);
            s.at = t;
        }
    }
    // Every frame: the key drawn as pressed now (0: none), and whether a finger is swiping.
    void update(int lit_vk, bool swiping, double t, uint16_t pad = 0) {
        if (swiping && !swiping_) swipe_at_ = t;
        swiping_ = swiping;
        if (swiping_ && t - swipe_at_ >= kClearS) clear();
        if (Drawn k; effect_ == Effect::Fade && lit_vk && !swiping_ && find(lit_vk, pad, k)) state(lit_vk).at = t;
        drops_.erase(std::remove_if(drops_.begin(), drops_.end(), [&](const Drop& d) { return t - d.at >= kDropS; }), drops_.end());
        keys_.erase(std::remove_if(keys_.begin(), keys_.end(), [&](const State& s) { return left(s, t) <= 0; }), keys_.end());
    }

    // The keys that don't look as they do at rest, in steps, so a picture is only drawn again when there's something to see.
    std::vector<Tint> tints(double t) const {
        std::vector<Tint> out;
        for (const State& s : keys_) {
            const float v = std::round(left(s, t) * calm(t) * 40) / 40;
            if (v > 0) out.push_back(effect_ == Effect::Heat ? Tint{s.vk, 0, v} : Tint{s.vk, v, 0});
        }
        return out;
    }
    std::vector<Ring> rings(double t) const {
        std::vector<Ring> out;
        for (const Drop& d : drops_) {
            const float age = static_cast<float>(t - d.at);
            if (age < 0 || age >= kDropS) continue;
            // Slower and slower as it spreads, and gone before it stops.
            const float strength = std::pow(1 - age / kDropS, 1.6f) * std::min(1.0f, age / 0.12f) * calm(t);
            if (strength > 0.004f) out.push_back({d.x, d.y, 82.5f * (1 - std::exp(-age / 1.05f)), strength});
        }
        return out;
    }

private:
    static constexpr float kDropS = 2.4f, kClearS = 0.15f;
    struct State {
        int vk;
        double at;        // when it was last pressed (fade: last drawn as pressed)
        float heat = 0;   // then
    };
    struct Drop {
        float x, y;
        double at;
    };
    static bool find(int vk, uint16_t pad, Drawn& found) {
        bool any = false;
        each_drawn(pad, [&](const Drawn& k) {
            if (k.id == vk && !any) found = k, any = true;
        });
        return any;
    }
    State& state(int vk) {
        for (State& s : keys_)
            if (s.vk == vk) return s;
        keys_.push_back({vk, 0});
        return keys_.back();
    }
    static float heat(const State& s, double t) { return s.heat * std::exp(-static_cast<float>(t - s.at) / 1.6f); }
    float left(const State& s, double t) const {
        const float v = effect_ == Effect::Heat ? std::min(1.0f, heat(s, t)) : std::exp(-static_cast<float>(t - s.at) / 0.45f);
        return v < 0.02f ? 0 : v;
    }
    float calm(double t) const { return swiping_ ? std::max(0.0f, 1 - static_cast<float>(t - swipe_at_) / kClearS) : 1; }

    Effect effect_ = Effect::Off;
    std::vector<State> keys_;
    std::vector<Drop> drops_;
    bool swiping_ = false;
    double swipe_at_ = 0;
};

}  // namespace fht::keyboardview
