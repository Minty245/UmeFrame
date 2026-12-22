// Click sounds: a short tick when a pinch clicks, a softer rising tone once it has been held (drag). Pure logic and
// synthesis here (tested everywhere); daemon/click_sound_player plays them on the Frame.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "common/config.h"

namespace fht {

struct ClickSoundSettings {
    bool enabled = false;
    float volume = 0.5f;      // 0..1
    int hold_ms = 300;        // 0 = no hold sound
    int min_gap_ms = 60;      // a new click within this of the last one stays silent (flicker)
    bool hands[2] = {true, true};

    static ClickSoundSettings from(const Config& c) {
        ClickSoundSettings s;
        s.enabled = c.get_bool("click_sound", s.enabled);
        s.volume = std::clamp(static_cast<float>(c.get_double("click_sound_volume", s.volume)), 0.0f, 1.0f);
        s.hold_ms = std::max(0, c.get_int("click_sound_hold_ms", s.hold_ms));
        std::string h = c.get_string("click_sound_hands", "both");
        s.hands[0] = h != "right";
        s.hands[1] = h != "left";
        return s;
    }
};

enum class ClickSound : uint8_t { None = 0, Click = 1, Hold = 2 };

// Per hand: which sound a frame should start, from the pinch (click) button.
class ClickSoundTrigger {
public:
    ClickSound update(bool pinch, int64_t ts_ns, const ClickSoundSettings& s) {
        ClickSound out = ClickSound::None;
        if (pinch && !down_) {
            down_ = true;
            held_sent_ = false;
            since_ = ts_ns;
            if (ts_ns - last_click_ >= int64_t(s.min_gap_ms) * 1000000) out = ClickSound::Click;
            last_click_ = ts_ns;
        } else if (pinch && down_) {
            if (!held_sent_ && s.hold_ms > 0 && ts_ns - since_ >= int64_t(s.hold_ms) * 1000000) {
                held_sent_ = true;
                out = ClickSound::Hold;
            }
        } else if (!pinch) {
            down_ = false;
        }
        return out;
    }
    void reset() { down_ = false; held_sent_ = false; }

private:
    bool down_ = false, held_sent_ = false;
    int64_t since_ = 0, last_click_ = INT64_MIN / 2;
};

// Mono signed 16-bit samples. Click: 25 ms tick (1.8 kHz with an octave, fast decay). Hold: 70 ms soft tone
// rising 700 -> 1100 Hz, so a drag sounds different from a click.
inline std::vector<int16_t> click_sound_samples(ClickSound kind, int rate, float volume) {
    std::vector<int16_t> out;
    if (kind == ClickSound::None || rate <= 0 || volume <= 0) return out;
    const bool click = kind == ClickSound::Click;
    const float dur = click ? 0.025f : 0.070f, attack = click ? 0.001f : 0.004f, tau = click ? 0.005f : 0.022f;
    const float peak = std::clamp(volume, 0.0f, 1.0f) * (click ? 0.6f : 0.45f) * 32767.0f;
    const int n = static_cast<int>(dur * rate);
    out.resize(n);
    const float kTwoPi = 6.28318530718f;
    float phase = 0, phase2 = 0;
    for (int i = 0; i < n; ++i) {
        float t = static_cast<float>(i) / rate;
        float env = std::min(1.0f, t / attack) * std::exp(-t / tau);
        float tail = std::min(1.0f, (dur - t) / 0.002f);  // no click at the end
        float f = click ? 1800.0f : 700.0f + 400.0f * (t / dur);
        phase += kTwoPi * f / rate;
        phase2 += kTwoPi * 2 * f / rate;
        float v = std::sin(phase) + (click ? 0.3f : 0.15f) * std::sin(phase2);
        out[i] = static_cast<int16_t>(std::clamp(v / 1.3f * env * tail * peak, -32767.0f, 32767.0f));
    }
    return out;
}

}  // namespace fht
