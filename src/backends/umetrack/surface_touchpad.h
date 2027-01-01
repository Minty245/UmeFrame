// Meta's surface touchpad (STPV32_Day0, the one Meta pairs with DPE V32; stp_v32.onnx, private: Meta's weights) as a
// mouse, on a section of the surface keyboard: slide the index or middle finger to move the pointer, tap to click, tap with
// both to right-click, with the ring finger too to middle-click, slide both to scroll.
// The model reads one hand per frame: its 21 landmarks in the touchpad's frame (mm, x right, y towards you, z down; a left
// hand mirrored to look like a right one, as Meta's service does), a confidence, a hand scale and Meta DPE V32's 128
// image features, and says per digit (thumb, index, middle, ring) how likely it is on the desk. The gestures on top
// are ours (Meta's GestureStateMachine isn't decoded).
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backends/umetrack/hand_views.h"
#include "fht/math.h"

namespace fht {

struct TouchpadSettings {
    int side = 1;                    // hand: 0 left, 1 right
    float contact_on = 0.6f;         // a digit touches above this probability...
    float contact_off = 0.4f;        // ...and lets go below this one
    float surface_offset_mm = 7;     // the desk is this far below the fingertip landmarks of a hand resting flat
    float gain = 12;                 // pointer pixels per mm of finger travel
    int tap_ms = 250;                // a touch this short...
    float tap_mm = 3;                // ...that moved less than this is a click (and moves the pointer only past this)
    // After a tap the button stays down this long: touching again in that time and sliding drags (as laptop touchpads
    // do); otherwise it's an ordinary click, that much later on its way up. 0 = no dragging.
    int drag_ms = 250;
    float scroll_mm = 4.5f;          // two-finger travel per wheel step, slowly; fast scrolling goes up to 2.5 times as far
    bool natural_scroll = false;     // the page follows the fingers, as on a Mac (off: the scroll bar does)
    // Slow motion counts for less, so a resting finger's tremor doesn't show: half at this speed (mm/s), nearly all of it
    // at four times that, next to nothing at a tenth. 0 = off.
    float steady_mm_s = 12;
    // Slow motion is averaged over about this long, fast motion hardly at all; a finger that rests stops the pointer at
    // once. 0 = off.
    float smooth_ms = 30;
    // Lifting off while still sliding fast: the pointer or the page rolls on like a trackball, slowing down to a third in
    // this time; touching the pad stops it. 0 = off.
    int glide_ms = 300, scroll_glide_ms = 500;
    float reach_mm = 150, beside_mm = 300;  // run the model only while the palm is this close above the desk, and to the pad's middle
};

class SurfaceTouchpad {
public:
    static constexpr int kLandmarks = 21, kFeatures = 128, kDigits = 4, kInput = 193;
    using Landmarks = std::array<Vec3, kLandmarks>;  // UmeTrack order, room space, meters, +Y up

    ~SurfaceTouchpad();
    // The model (surface_touchpad_model.cpp, needs ONNX Runtime). Tests can set_runner() a stand-in instead.
    bool load(const std::string& path, std::string& error);
    // The model's state, fed back every frame (all zeros to start).
    struct State {
        std::vector<float> last_tip = std::vector<float>(kDigits * 3), last_wrist = std::vector<float>(3),
                           k = std::vector<float>(6 * 31 * 128), v = std::vector<float>(6 * 31 * 128),
                           conv = std::vector<float>(6 * 128 * 15);
    };
    // in: the 193 values; out: fingers [4][5]; updates `st`.
    using Runner = std::function<bool(const float* in, float* out, State& st)>;
    void set_runner(Runner r) { runner_ = std::move(r); loaded_ = static_cast<bool>(runner_); }
    bool loaded() const { return loaded_; }
    bool running() const { return loaded_ && surface_.valid && !away_; }  // its hand is near the desk: wants every frame
    void configure(const TouchpadSettings& s) { s_ = s; }
    const TouchpadSettings& settings() const { return s_; }
    // Its keyboard hangs in the air: the model takes a finger that stops for one on the desk, and nothing stops it there. So a
    // finger past the surface touches, until it starts to rise, and moves the pointer as far as it's tracked to.
    bool in_air = false;
    void use_hand(int side) { lost(), s_.side = side; }
    // Append every model run for checking offline: time, input (193), output (20), what the cameras saw (15 floats).
    bool record_to(const std::string& path);

    // One tracked frame of the touchpad hand. confidence <= 0: unsure (the model zeroes its input for it).
    // features: Meta DPE's 128 image features for this frame, or nullptr (zeros: the model works poorly without).
    // seen: what the cameras saw of the hand (recorded only; nullptr: nothing).
    // gestures = false: run the model (its memory covers the last 31 frames, and Meta runs it on every frame of the hand)
    // but move and click nothing: the finger isn't over the pad, or the small keyboard is there.
    void push(int64_t ts, const Landmarks& lm, float confidence, const float* features, const HandViews* seen = nullptr,
              bool gestures = true);
    void end_gesture();  // let go without a click; the model's state stays
    void ignore_touch();  // until every finger is up
    void lost();  // the hand is gone: its model state and gesture end

    // The touchpad's frame in room space: on the desk, z up, y away from you along the hand, x to the right.
    struct Surface {
        bool valid = false;
        Vec3 origin, x, y, z;
    };
    int finger() const { return finger_; }  // the one on the desk: 1 index, 2 middle, 0 neither (also without gestures)
    const Surface& surface() const { return surface_; }
    void set_surface(const Surface& s);
    void nudge_surface(const Surface& s) { surface_ = s; }  // the same surface, a few mm off: the model and gesture go on
    // The touchpad as a section of the surface keyboard: its frame from the keyboard's (x right, y towards you, z down,
    // origin at the fingertips' height), centered at (cx_mm, cy_mm) in it, `desk_offset_mm` below the fingertips.
    static Surface on_keyboard(Vec3 origin, Vec3 x, Vec3 y, Vec3 z, float cx_mm, float cy_mm, float desk_offset_mm);
    // Whether `p` (room space) is over the w x h mm area centered on the surface's origin (grown by margin_mm on each
    // side) and at most above_mm above it.
    static bool over(const Surface& s, Vec3 p, float w_mm, float h_mm, float margin_mm, float above_mm);
    // The model's input row for this hand: landmarks in the surface's frame (mm, a left hand mirrored), confidence,
    // Meta's hand scale (always 1, an average hand: the model barely reacts to it), features (zeros if null).
    static void features(const Surface& surf, const Landmarks& lm, bool left, float confidence, const float* f128,
                         float out[kInput]);

    // The gestures on their own (tests, offline replay): per frame, each digit's contact probability and its velocity
    // (mm/s, x right, y away from you). The pointer follows that rather than the tracked fingertip, which drifts a few mm
    // when you turn your head.
    void gesture(int64_t ts, const std::array<float, kDigits>& prob, const std::array<std::array<float, 2>, kDigits>& vel);

    // What happened since the last take(): pointer motion in pixels (+y down), the wheel in 120ths of a step (+ = up),
    // clicks. `left` is the left button in order, 'd' down and 'u' up (left_clicks counts its downs). ts: now, for a glide
    // (call it every frame, also without a hand); 0: leave the glide where it is.
    struct Mouse {
        int dx = 0, dy = 0, wheel = 0, left_clicks = 0, right_clicks = 0, middle_clicks = 0;
        std::string left;
        bool any() const { return dx || dy || wheel || !left.empty() || right_clicks || middle_clicks; }
    };
    Mouse take(int64_t ts = 0);
    bool gliding() const { return glide_ != Glide::None; }

    // For the log
    std::array<float, kDigits> prob{};
    std::array<bool, kDigits> touching{};
    int runs = 0;
    double last_ms = 0, total_ms = 0;
    std::string last_gesture;  // what a gesture did and why it ended, cleared by the caller

private:
    void reset_state();
    void touch_air(int64_t ts, const Landmarks& lm, std::array<float, kDigits>& p, std::array<std::array<float, 2>, kDigits>& vel);
    std::array<Vec3, kDigits> air_tips_{};  // the fingertips last time (mm, in the surface's frame)
    int64_t air_ts_ = 0;                    // ...when that was; 0: never
    float air_low_ = 0, air_high_ = 0;      // the lead finger's depth: the most and the least lately
    bool air_touch_ = false;
    void button(bool down);  // the left button, if it isn't so already
    float steady(float speed) const;     // how much of motion at this speed (mm/s) counts
    Vec3 smooth(Vec3 m, float dt);       // one frame's finger motion (mm) without the tremor
    float wheel(Vec3 m, float speed) const;  // the wheel steps for this motion (mm) at this speed (mm/s)
    void flick(bool scroll, int64_t since);  // the fingers left: glide on from then if they were still sliding fast

    TouchpadSettings s_;
    bool loaded_ = false;
    Runner runner_;
    State st_;
    int finger_ = 0;
    bool away_ = true;  // the hand was away from the desk (or gone): its next frame starts a fresh model state
    FILE* rec_ = nullptr;
    Surface surface_;
    int64_t last_ts_ = 0;  // the last frame gesture() saw
    // A touch's motion so far (mm): the finger's own, and what the pointer was moved by, whole and frame by frame lately.
    Vec3 net_, sent_;
    struct Step {
        int64_t ts;
        float speed;  // the finger's (mm/s)
        Vec3 sent;
    };
    std::vector<Step> steps_;
    Vec3 undo_lift(int64_t ts) const;  // what the pointer was moved by while the finger was coming off
    Vec3 smooth_v_;  // mm/s, see smooth_ms
    std::array<Vec3, 3> recent_{};  // the finger's velocity (mm/s) on the last three frames of the touch, newest first
    enum class Glide { None, Pointer, Scroll } glide_ = Glide::None;
    Vec3 glide_v_;         // mm/s
    int64_t glide_ts_ = 0;
    bool stopper_ = false;  // this touch stopped a glide: not a click too
    int g_two_ = 0, g_three_ = 0;  // this tap's frames with two fingers down, and with the ring finger too
    int64_t one_since_ = 0;  // while scrolling: one finger has been missing since then
    float g_wheel_ = 0;
    void ended(int64_t ts, const char* what);
    // gestures
    enum class G { Idle, One, Two, Lifting } g_ = G::Idle;
    int64_t g_start_ = 0;
    int g_finger_ = 1;     // the one that points: the index finger, or the middle one on its own
    float g_travel_ = 0, held_dx_ = 0, held_dy_ = 0;
    bool g_moving_ = false, g_tap_ = false;
    bool down_ = false;    // the left button is down (just tapped, or dragging)
    int64_t up_at_ = 0;    // when it goes up unless a finger touches again
    float acc_x_ = 0, acc_y_ = 0, acc_wheel_ = 0;
    Mouse out_;
};

}  // namespace fht
