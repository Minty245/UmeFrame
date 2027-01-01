#include "backends/umetrack/surface_touchpad.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace fht {

namespace {
// UmeTrack landmark order: 0-4 tips (thumb..pinky), 20 palm center.
constexpr int kPalm = 20;
constexpr float kRestMmS = 6;  // slower than this, a finger rests
constexpr int64_t kTogetherNs = 80'000'000;  // fingers landing within this land together: a tap with two or three
constexpr int64_t kLiftNs = 200'000'000;  // how far back coming off the pad can have moved the pointer
}  // namespace

SurfaceTouchpad::~SurfaceTouchpad() {
    if (rec_) std::fclose(rec_);
}

bool SurfaceTouchpad::record_to(const std::string& path) {
    rec_ = std::fopen(path.c_str(), "ab");
    return rec_ != nullptr;
}

void SurfaceTouchpad::button(bool down) {
    if (down == down_) return;
    down_ = down;
    out_.left += down ? 'd' : 'u';
    if (down) ++out_.left_clicks;
}

void SurfaceTouchpad::reset_state() {
    st_ = State{};
    prob = {};
    finger_ = 0;
    air_ts_ = 0;
    end_gesture();
}

void SurfaceTouchpad::end_gesture() {
    button(false);
    touching = {};
    one_since_ = 0;
    g_ = G::Idle;
}

void SurfaceTouchpad::ignore_touch() {
    end_gesture();
    glide_ = Glide::None;
    g_ = G::Lifting;
}

void SurfaceTouchpad::lost() {
    reset_state();
    away_ = true;
}

void SurfaceTouchpad::set_surface(const Surface& s) {
    surface_ = s;
    reset_state();  // Meta's service resets the model when the touchpad moves
}

SurfaceTouchpad::Surface SurfaceTouchpad::on_keyboard(Vec3 origin, Vec3 x, Vec3 y, Vec3 z, float cx_mm, float cy_mm,
                                                     float desk_offset_mm) {
    Surface s;
    s.valid = true;
    s.x = x;
    s.y = y * -1.0f;  // away from you
    s.z = z * -1.0f;  // up
    s.origin = origin + x * (cx_mm * 0.001f) + y * (cy_mm * 0.001f) + z * (desk_offset_mm * 0.001f);
    return s;
}

bool SurfaceTouchpad::over(const Surface& s, Vec3 p, float w_mm, float h_mm, float margin_mm, float above_mm) {
    Vec3 d = p - s.origin;
    float x = dot(d, s.x) * 1000.0f, y = dot(d, s.y) * 1000.0f, z = dot(d, s.z) * 1000.0f;
    return std::fabs(x) <= w_mm / 2 + margin_mm && std::fabs(y) <= h_mm / 2 + margin_mm && z <= above_mm && z >= -40;
}

void SurfaceTouchpad::features(const Surface& surf, const Landmarks& lm, bool left, float confidence,
                               const float* f128, float out[kInput]) {
    for (int i = 0; i < kLandmarks; ++i) {
        Vec3 d = lm[i] - surf.origin;
        float x = dot(d, surf.x) * 1000.0f, y = dot(d, surf.y) * 1000.0f, z = dot(d, surf.z) * 1000.0f;
        // The model's axes are the surface keyboard's: x right, y towards you, z down into the desk. (With z up it took
        // lifted fingers for touching ones: recording of 2026-12-23.)
        out[3 * i + 0] = left ? -x : x;  // Meta mirrors a left hand (the model only knows right hands)
        out[3 * i + 1] = -y;
        out[3 * i + 2] = -z;
    }
    out[63] = confidence;
    out[64] = 1;
    for (int i = 0; i < kFeatures; ++i) out[65 + i] = f128 ? f128[i] : 0.0f;
}

void SurfaceTouchpad::push(int64_t ts, const Landmarks& lm, float confidence, const float* features128,
                           const HandViews* seen, bool gestures) {
    if (!surface_.valid || !loaded_) return;
    // Only near the pad: a hand away from it gets a fresh state when it comes back, and is tracked at half rate while it rests.
    const Vec3 palm = (lm[kPalm] - surface_.origin) * 1000.0f;
    const float above = dot(palm, surface_.z);
    if (above > s_.reach_mm || above < -50 || length(palm - surface_.z * above) > s_.beside_mm) {
        if (!away_) reset_state();
        away_ = true;
        return;
    }
    away_ = false;
    std::array<float, kDigits> p{};
    std::array<std::array<float, 2>, kDigits> vel{};
    if (in_air) {
        if (confidence <= 0) return;
        touch_air(ts, lm, p, vel);
    } else {
        float in[kInput], out[kDigits * 5];
        features(surface_, lm, s_.side == 0, confidence, features128, in);
        auto t0 = std::chrono::steady_clock::now();
        if (!runner_ || !runner_(in, out, st_)) return;
        last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total_ms += last_ms;
        ++runs;
        if (rec_) {
            std::fwrite(&ts, sizeof(ts), 1, rec_);
            std::fwrite(in, sizeof(float), kInput, rec_);
            std::fwrite(out, sizeof(float), kDigits * 5, rec_);
            HandViews none;
            std::fwrite(seen ? seen : &none, sizeof(HandViews), 1, rec_);
        }
        for (int d = 0; d < kDigits; ++d) {
            p[d] = out[5 * d];
            vel[d] = {out[5 * d + 1], -out[5 * d + 2]};  // back from the model's axes to the surface's
            if (s_.side == 0) vel[d][0] = -vel[d][0];  // and from the mirrored frame
        }
    }
    if (!finger_ || p[finger_] <= s_.contact_off) finger_ = p[1] > s_.contact_on ? 1 : p[2] > s_.contact_on ? 2 : 0;
    if (gestures) {
        gesture(ts, p, vel);
    } else {
        prob = p;
        end_gesture();
    }
}

void SurfaceTouchpad::touch_air(int64_t ts, const Landmarks& lm, std::array<float, kDigits>& p,
                                std::array<std::array<float, 2>, kDigits>& vel) {
    // How far a finger comes up before it lets go (or down again, still below the surface, before it touches), and the depth
    // (mm/s) a hand may wander meanwhile. Pointing with one finger, the other is some 13 mm higher (a recording); ring: closer.
    constexpr float kTurnMm = 8, kWanderMmS = 40, kBesideMm = 7, kRingMm = 5;
    constexpr float kGain = 0.8f;  // the model's speeds are this much of the fingertip's: the pointer is as fast as on a desk
    const float dt = air_ts_ && ts - air_ts_ < 100'000'000 ? static_cast<float>(ts - air_ts_) * 1e-9f : 0;
    std::array<float, kDigits> deep{};
    for (int d = 0; d < kDigits; ++d) {
        const Vec3 at = lm[d] - surface_.origin;
        const Vec3 tip{dot(at, surface_.x) * 1000, dot(at, surface_.y) * 1000, dot(at, surface_.z) * 1000};
        if (dt > 0) vel[d] = {(tip.x - air_tips_[d].x) / dt * kGain, (tip.y - air_tips_[d].y) / dt * kGain};
        deep[d] = s_.surface_offset_mm - tip.z;
        air_tips_[d] = tip;
    }
    const float lead = std::max(deep[1], deep[2]);
    if (dt <= 0) air_touch_ = false, air_low_ = air_high_ = lead;
    const bool above = air_high_ < 0;  // it came from above the surface
    air_low_ = std::max(lead, air_low_ - kWanderMmS * dt);
    air_high_ = std::min(lead, air_high_ + kWanderMmS * dt);
    if (air_touch_ ? lead < -3 || air_low_ - lead > kTurnMm : lead > 0 && (above || lead - air_high_ > kTurnMm)) {
        air_touch_ = !air_touch_;
        air_low_ = air_high_ = lead;
    }
    air_ts_ = ts;
    if (!air_touch_) return;
    for (int d = 1; d < kDigits; ++d) p[d] = lead - deep[d] < (d == 3 ? kRingMm : kBesideMm) + (touching[d] ? 2 : 0) ? 1.0f : 0.0f;
}

void SurfaceTouchpad::ended(int64_t ts, const char* what) {
    char b[120];
    std::snprintf(b, sizeof(b), "%s, %.2f s, %.0f mm, %.1f wheel steps; index p %.2f, middle p %.2f, ring p %.2f", what,
                  static_cast<double>(ts - g_start_) * 1e-9, g_travel_, g_wheel_, prob[1], prob[2], prob[3]);
    last_gesture = b;
}

float SurfaceTouchpad::steady(float speed) const {
    const float k = s_.steady_mm_s;
    return k <= 0 ? 1.0f : speed * speed / (speed * speed + k * k);
}

Vec3 SurfaceTouchpad::smooth(Vec3 m, float dt) {
    if (dt <= 0) return {};
    const Vec3 v = m * (1.0f / dt);
    for (size_t i = recent_.size() - 1; i > 0; --i) recent_[i] = recent_[i - 1];
    recent_[0] = v;
    // Averaged, but the faster the less, and a resting finger ends it: else the pointer creeps on after a stop.
    const float speed = length(v), tau = s_.smooth_ms * 1e-3f / (1 + std::max(speed, length(smooth_v_)) / 15);
    if (speed < kRestMmS || tau <= 0) smooth_v_ = v;
    else smooth_v_ = smooth_v_ + (v - smooth_v_) * (1 - std::exp(-dt / tau));
    return smooth_v_ * (dt * steady(length(smooth_v_)));
}

// A fingertip slides away from you as it comes off the pad (on nearly every touch of a recording, 2026-12-23), which moved
// the pointer up and off small icons. So it goes back to where the finger last rested, or, if it never did but was slow,
// by the last frame. Fast motion is meant.
Vec3 SurfaceTouchpad::undo_lift(int64_t ts) const {
    Vec3 since, last, back;
    bool rested = false;
    for (size_t i = steps_.size(); i-- > 0 && ts - steps_[i].ts <= kLiftNs && steps_[i].speed < 40;) {
        if (steps_[i].speed < 10) back = since, rested = true;
        since = since + steps_[i].sent;
        if (ts - steps_[i].ts <= 45'000'000 && steps_[i].speed < 25) last = since;
    }
    return rested ? back : last;
}

float SurfaceTouchpad::wheel(Vec3 m, float speed) const {
    return m.y / std::max(s_.scroll_mm, 0.5f) * std::clamp(speed / 120, 1.0f, 2.5f);
}

void SurfaceTouchpad::flick(bool scroll, int64_t since) {
    // Every one of the last three frames counts, so a finger that stopped before lifting doesn't glide; the fastest gives
    // the speed, since the last ones slow down as the finger comes off.
    float mean = 0, top = 0;
    Vec3 v;
    for (const Vec3& r : recent_) {
        const float speed = scroll ? std::fabs(r.y) : length(r);
        mean += speed / static_cast<float>(recent_.size());
        if (speed > top) top = speed, v = r;
    }
    if ((scroll ? s_.scroll_glide_ms : s_.glide_ms) <= 0 || mean < (scroll ? 40.0f : 80.0f)) return;
    glide_ = scroll ? Glide::Scroll : Glide::Pointer;
    glide_v_ = v * std::min(1.0f, 500.0f / top);
    glide_ts_ = since;
}

void SurfaceTouchpad::gesture(int64_t ts, const std::array<float, kDigits>& p,
                              const std::array<std::array<float, 2>, kDigits>& vel) {
    prob = p;
    for (int d = 0; d < kDigits; ++d) touching[d] = p[d] > (touching[d] ? s_.contact_off : s_.contact_on);
    const bool one = touching[1] || touching[2], two = touching[1] && touching[2];  // index and middle
    const int64_t before = last_ts_ ? last_ts_ : ts;
    const float dt = last_ts_ ? std::clamp(static_cast<float>(ts - last_ts_) * 1e-9f, 0.0f, 0.1f) : 0.0f;
    last_ts_ = ts;
    // A tap in the air takes longer, and the finger swings a little.
    const int tap_ms = in_air ? std::max(s_.tap_ms, 400) : s_.tap_ms;
    const float tap_mm = in_air ? std::max(s_.tap_mm, 8.0f) : s_.tap_mm;
    auto motion = [&](int d) { return Vec3{vel[d][0], vel[d][1], 0} * dt; };
    switch (g_) {
        case G::Idle:
            if (down_ && (two || ts >= up_at_)) button(false);  // not dragging: the click ends
            if (two || one) {
                g_ = two ? G::Two : G::One;
                g_finger_ = touching[1] ? 1 : 2;
                g_start_ = ts;
                g_tap_ = true;
                g_travel_ = held_dx_ = held_dy_ = g_wheel_ = 0;
                g_moving_ = false;
                recent_ = {};
                net_ = sent_ = smooth_v_ = {};
                steps_.clear();
                stopper_ = gliding();
                glide_ = Glide::None;
                one_since_ = 0;
                g_two_ = two;
                g_three_ = two && touching[3];
            }
            break;
        case G::One: {
            if (two) {  // a second finger joined: scrolling now, or a tap if they came down together
                g_tap_ = !down_ && !g_moving_ && ts - g_start_ <= kTogetherNs;
                button(false);
                g_ = G::Two;
                g_two_ = 1;
                g_three_ = touching[3];
                g_travel_ = g_wheel_ = 0;
                one_since_ = 0;
                recent_ = {};
                smooth_v_ = {};
                break;
            }
            if (!touching[g_finger_]) {
                const bool tap = !stopper_ && (ts - g_start_) * 1e-6 <= tap_ms && length(net_) <= tap_mm;
                const Vec3 back = tap ? sent_ : undo_lift(ts);
                acc_x_ -= back.x * s_.gain;
                acc_y_ += back.y * s_.gain;
                if (tap) {
                    button(false);  // the second tap of a double click
                    button(true);
                    up_at_ = ts + int64_t(s_.drag_ms) * 1'000'000;
                    if (s_.drag_ms <= 0) button(false);
                } else {
                    if (g_moving_ && !down_) flick(false, before);
                    button(false);  // a drag ends
                }
                ended(ts, g_moving_ ? "moved" : "tapped");
                g_ = G::Idle;
                break;
            }
            Vec3 m = motion(g_finger_);
            g_travel_ += length(m);
            net_ = net_ + m;
            Vec3 now = smooth(m, dt);
            while (!steps_.empty() && ts - steps_.front().ts > kLiftNs) steps_.erase(steps_.begin());
            steps_.push_back({ts, length(recent_[0]), {}});
            if (!g_moving_) {  // hold the motion back until it's clearly not a tap
                if (g_travel_ <= s_.tap_mm) {
                    held_dx_ += m.x;
                    held_dy_ += m.y;
                    break;
                }
                g_moving_ = true;
                now = now + Vec3{held_dx_, held_dy_, 0} * steady(length(smooth_v_));  // no jump into a slow start
            }
            m = now;
            sent_ = sent_ + m;
            steps_.back().sent = m;
            acc_x_ += m.x * s_.gain;
            acc_y_ -= m.y * s_.gain;  // away from you = up the screen
            break;
        }
        case G::Two: {
            if (!two && one) {  // one finger missing: a moment's doubt, or lifting one after the other
                if (!one_since_) one_since_ = ts;
                if (ts - one_since_ < 70'000'000) break;
            }
            if (!two) {
                // Three fingers if the ring finger was down for at least half of it: it often brushes the desk in a two-finger tap.
                const bool three = 2 * g_three_ >= g_two_;
                ended(ts, g_travel_ > tap_mm ? "scrolled" : three ? "three fingers" : "two fingers");
                const int64_t up = one_since_ ? one_since_ : ts;  // when the first finger left
                bool tap = g_tap_ && (up - g_start_) * 1e-6 <= tap_ms && g_travel_ <= tap_mm;
                if (tap && !stopper_) ++(three ? out_.middle_clicks : out_.right_clicks);
                if (g_travel_ > tap_mm) flick(true, one_since_ ? std::min(one_since_, before) : before);
                g_ = one ? G::Lifting : G::Idle;
                break;
            }
            one_since_ = 0;
            ++g_two_;
            g_three_ += touching[3];
            Vec3 m = (motion(1) + motion(2)) * 0.5f;
            g_travel_ += length(m);
            m = smooth(m, dt);
            if (g_travel_ > tap_mm) {
                const float steps = wheel(m, std::fabs(smooth_v_.y));
                acc_wheel_ += steps;
                g_wheel_ += steps;
            }
            break;
        }
        case G::Lifting:  // after two fingers, wait until both are up, or both down again
            if (two) {
                g_ = G::Two;
                g_start_ = ts;
                g_tap_ = false;
                g_travel_ = g_wheel_ = 0;
                one_since_ = 0;
                recent_ = {};
                smooth_v_ = {};
                glide_ = Glide::None;
            } else if (!one) {
                g_ = G::Idle;
            }
            break;
    }
}

SurfaceTouchpad::Mouse SurfaceTouchpad::take(int64_t ts) {
    if (gliding() && ts > glide_ts_) {
        const float dt = std::min(static_cast<float>(ts - glide_ts_) * 1e-9f, 0.1f);
        glide_ts_ = ts;
        const float tau = static_cast<float>(glide_ == Glide::Scroll ? s_.scroll_glide_ms : s_.glide_ms) * 1e-3f;
        const float left = std::exp(-dt / tau);
        const Vec3 m = glide_v_ * (tau * (1 - left) * steady(length(glide_v_)));
        glide_v_ = glide_v_ * left;
        if (glide_ == Glide::Scroll) {
            acc_wheel_ += wheel(m, std::fabs(glide_v_.y));
        } else {
            acc_x_ += m.x * s_.gain;
            acc_y_ -= m.y * s_.gain;
        }
        if (length(glide_v_) < 5) glide_ = Glide::None;
    }
    Mouse m = out_;
    m.dx = static_cast<int>(acc_x_);
    m.dy = static_cast<int>(acc_y_);
    m.wheel = static_cast<int>(acc_wheel_ * 120);
    acc_x_ -= m.dx;
    acc_y_ -= m.dy;
    acc_wheel_ -= static_cast<float>(m.wheel) / 120;
    if (s_.natural_scroll) m.wheel = -m.wheel;
    out_ = Mouse{};
    return m;
}

}  // namespace fht
