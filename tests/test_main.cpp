// Minimal self-contained tests (no framework). Run with ctest.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <set>
#include <string>
#include <thread>

#include "common/udp.h"
#include "common/active_model.h"
#include "common/config.h"
#include "common/cpu_place.h"
#include "common/steam_link_watch.h"
#include "common/synthetic_hand.h"
#include "gestures/gestures.h"
#include "gestures/velocity_one_euro.h"
#include "backends/backend.h"
#include "backends/brighten.h"
#include "backends/mediapipe/crop_equalize.h"
#include "backends/mediapipe/hand_fusion.h"
#include "backends/umetrack/hand_motion_filter.h"
#include "backends/umetrack/surface_keyboard.h"
#include "backends/umetrack/swipe_words.h"
#include "fht/keyboard_view.h"
#include "backends/umetrack/auto_correct.h"
#include "../tools/hand_photo_view.h"
#define STB_TRUETYPE_IMPLEMENTATION
#include "../tools/keyboard_effects.h"
#include "../tools/hand_models/hand_models.h"
#include "output/hand_photo_writer.h"
#include "backends/umetrack/surface_touchpad.h"
#include "backends/umetrack/ume_geometry.h"
#include "common/camera_model.h"
#include "common/frame_calibration.h"
#include "common/json.h"
#include "camtap/camtap_protocol.h"
#include "daemon/clip_file.h"
#include "daemon/frame_sets.h"
#include "daemon/head_feed.h"
#include "daemon/media_topology.h"
#include "output/controller_handover.h"
#include "output/display_velocity.h"
#include "output/hand_reconstructor.h"
#include "output/hand_processor.h"
#include "output/sender_clock.h"
#include "output/packet.h"
#include "output/pinch_scroll_motion.h"
#include "output/steamvr_skeleton.h"
#include "../tools/hand_skin.h"
#ifdef __linux__
#include "../tools/file_watch.h"
#endif
#include "../tools/settings/conf_file.h"

using namespace fht;

static int g_failed = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
            ++g_failed;                                                      \
        }                                                                    \
    } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::fabs((a) - (b)) <= (eps))

static void set(HandState& h, Joint j, Vec3 p) { h.joints[static_cast<int>(j)].pose.position = p; }

// A flat hand, fingers along -Z, back of the hand up (+Y), palm center at `c`.
static HandState flat_hand(Side side, Vec3 c, int64_t t_ns) {
    HandState h;
    h.side = side;
    h.tracked = true;
    h.confidence = 1;
    h.timestamp_ns = t_ns;
    for (auto& j : h.joints) j.radius = 0.008f;
    float sx = side == Side::Right ? 1.0f : -1.0f;
    set(h, Joint::Palm, c);
    set(h, Joint::Wrist, c + Vec3{0, 0, 0.05f});
    const Joint fingers[4][4] = {
        {Joint::IndexProximal, Joint::IndexIntermediate, Joint::IndexDistal, Joint::IndexTip},
        {Joint::MiddleProximal, Joint::MiddleIntermediate, Joint::MiddleDistal, Joint::MiddleTip},
        {Joint::RingProximal, Joint::RingIntermediate, Joint::RingDistal, Joint::RingTip},
        {Joint::LittleProximal, Joint::LittleIntermediate, Joint::LittleDistal, Joint::LittleTip}};
    for (int f = 0; f < 4; ++f) {
        float x = sx * (-0.03f + 0.02f * f);
        for (int k = 0; k < 4; ++k) set(h, fingers[f][k], c + Vec3{x, 0, -0.04f - 0.025f * k});
    }
    set(h, Joint::ThumbProximal, c + Vec3{sx * -0.05f, 0, -0.01f});
    set(h, Joint::ThumbTip, c + Vec3{sx * -0.08f, 0, -0.05f});
    return h;
}

static void curl(HandState& h, Joint prox, Joint inter, Joint dist, Joint tip) {
    Vec3 p = h.pos(prox);
    set(h, inter, p + Vec3{0, -0.025f, 0});
    set(h, dist, p + Vec3{0, -0.025f, 0.025f});
    set(h, tip, p + Vec3{0, 0, 0.025f});
}

static void make_pinch(HandState& h) { set(h, Joint::ThumbTip, h.pos(Joint::IndexTip)); }

static void test_config() {
    Config c;
    c.parse("# comment\n"
            "pinch_on = 0.9   # inline comment\n"
            "name=hello world\n"
            "bad line\n"
            "flag = yes\n"
            "num = abc\n"
            "typo_key = 1\n");
    CHECK_NEAR(c.get_double("pinch_on", 0), 0.9, 1e-9);
    CHECK(c.get_string("name", "") == "hello world");
    CHECK(c.get_bool("flag", false) == true);
    CHECK(c.get_int("num", 7) == 7);           // unparsable -> default
    CHECK(c.get_int("missing", 3) == 3);
    CHECK(c.warnings().size() == 2);            // "bad line" + "num"
    auto unk = c.unknown_keys();
    CHECK(unk.size() == 1 && unk[0] == "typo_key");
    // Reported once each; a key read through a copy (another thread) counts as read.
    CHECK(c.unreported_warnings().size() == 2);
    CHECK(c.unreported_warnings().empty());
    Config copy = c;
    copy.get_int("typo_key", 0);
    c.note_requested(copy);
    CHECK(c.unreported_unknown_keys().empty());
    Config d;
    d.parse("stand_aside_when_streaming = 0\n");
    auto u = d.unreported_unknown_keys();
    CHECK(u.size() == 1 && u[0] == "stand_aside_when_streaming");
    CHECK(d.unreported_unknown_keys().empty());
}

// The tracker's threads read, copy and reload the settings at the same moment, mostly while starting (it could crash).
static void test_config_threads() {
    Config c;
    c.parse("a = 1\nb = x\n");
    std::atomic<bool> stop{false}, wrong{false};
    std::vector<std::thread> threads;
    for (int n = 0; n < 4; ++n)
        threads.emplace_back([&, n] {
            for (int i = 0; !stop; ++i) {
                if (c.get_int("a", 0) != 1) wrong = true;
                c.get_int("missing_" + std::to_string(n) + "_" + std::to_string(i % 500), 0);
                if (i % 20 == 0) {
                    Config copy = c;
                    copy.get_int("copy_" + std::to_string(i % 500), 0);
                    c.note_requested(copy);
                }
            }
        });
    for (int i = 0; i < 200; ++i) {
        c.parse("a = 1\nb = x\n");
        c.unreported_unknown_keys();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    stop = true;
    for (auto& t : threads) t.join();
    CHECK(!wrong);
}

static void test_meta_pinch() {
    MetaPinch m;
    HandState h = flat_hand(Side::Right, {0.2f, -0.3f, -0.4f}, 0);
    // Thumb's last bone pointing at the index tip from `gap` away (along x).
    auto thumb_at = [&](float gap) {
        Vec3 tip = h.pos(Joint::IndexTip) + Vec3{gap, 0, 0};
        set(h, Joint::ThumbTip, tip);
        set(h, Joint::ThumbDistal, tip + Vec3{0.025f, 0, 0});
    };
    thumb_at(0.05f);
    PinchResult r = m.update(h, Joint::IndexTip);
    CHECK(!r.click && r.strength < 0.01f);
    CHECK_NEAR(MetaPinch::bone_distance(h, Joint::IndexTip), 0.05f, 1e-4f);
    thumb_at(0.010f);  // 10 mm: on within a frame or two
    bool on = false;
    for (int i = 0; i < 2; ++i) on |= m.update(h, Joint::IndexTip).pressed;
    CHECK(on);
    thumb_at(0.017f);  // between 14 and 20 mm: held
    for (int i = 0; i < 10; ++i) r = m.update(h, Joint::IndexTip);
    CHECK(r.click);
    thumb_at(0.025f);  // past 20 mm: off
    r = m.update(h, Joint::IndexTip);
    CHECK(r.released && !r.click);
    thumb_at(0.017f);  // 17 mm from open doesn't start one (smoothstep(0.85) leaves f ~0.06)
    for (int i = 0; i < 10; ++i) r = m.update(h, Joint::IndexTip);
    CHECK(!r.click);
    thumb_at(0.0f);
    m.update(h, Joint::IndexTip);
    h.tracked = false;  // lost hand ends the pinch
    r = m.update(h, Joint::IndexTip);
    CHECK(r.released && !r.click);
}

static void test_pinch() {
    PinchSettings s;
    s.debounce_ms = 30;
    PinchDetector d(s);
    int64_t t = 0, step = 10'000'000;  // 10 ms

    HandState h = flat_hand(Side::Right, {0.2f, -0.3f, -0.4f}, t);
    PinchResult r = d.update(h);
    CHECK(r.strength < 0.2f);
    CHECK(!r.click);

    // Touching tips: strength 1, click only after the debounce time.
    make_pinch(h);
    int pressed_at = -1;
    for (int i = 1; i <= 6; ++i) {
        h.timestamp_ns = t + i * step;
        r = d.update(h);
        CHECK_NEAR(r.strength, 1.0f, 1e-4f);
        if (r.pressed) pressed_at = i;
    }
    CHECK(pressed_at == 4);  // pending at 10 ms, fires once 30 ms have passed (40 ms)
    CHECK(r.click);

    // Hysteresis: a strength between off and on keeps the click held.
    float mid = 0.5f * (s.on + s.off);
    float gap = s.open_m - mid * (s.open_m - s.closed_m) + 2 * 0.008f;
    set(h, Joint::ThumbTip, h.pos(Joint::IndexTip) + Vec3{gap, 0, 0});
    h.timestamp_ns += step;
    r = d.update(h);
    CHECK_NEAR(r.strength, mid, 0.01f);
    CHECK(r.click);

    // Losing the hand releases.
    h.tracked = false;
    r = d.update(h);
    CHECK(r.released && !r.click);
}

static void test_aim() {
    AimSettings s;
    s.hand_blend = 0;
    AimRay aim(s);
    Pose head;  // at origin, looking down -Z
    HandState h = flat_hand(Side::Right, {0.2f, -0.3f, -0.4f}, 0);
    Pose p = aim.update(h, head);
    Vec3 dir = rotate(p.orientation, {0, 0, -1});
    Vec3 shoulder = AimRay::shoulder_position(Side::Right, head, s);
    CHECK(shoulder.x > 0 && shoulder.y < 0);
    Vec3 expect = normalize(p.position - shoulder);
    CHECK(dot(dir, expect) > 0.999f);
    CHECK(dir.z < -0.5f);  // pointing forward

    // Left shoulder is mirrored.
    CHECK(AimRay::shoulder_position(Side::Left, head, s).x < 0);

    // With the room head pose: looking down doesn't move the shoulder in the room.
    {
        AimSettings s2;
        AimRay a(s2);
        auto quat_axis = [](Vec3 ax, float deg) {
            float r = deg * 3.14159265f / 360.0f;
            return Quat{std::cos(r), ax.x * std::sin(r), ax.y * std::sin(r), ax.z * std::sin(r)};
        };
        // Heads turn about the neck (10 cm below, 9 cm behind the head's center), so that point stays put.
        Vec3 neck{0, 1.5f, 0.09f}, nk{0, -0.10f, 0.09f};
        auto head_at = [&](Quat q) { return Pose{neck - rotate(q, nk), q}; };
        Pose level = head_at({1, 0, 0, 0});
        a.set_room_head(true, level);
        Vec3 s_level = level.position + rotate(level.orientation, a.room_shoulder(Side::Right, 1000000000));
        Pose down = head_at(quat_axis({1, 0, 0}, -40));
        AimRay b(s2);
        b.set_room_head(true, down);
        Vec3 s_down = down.position + rotate(down.orientation, b.room_shoulder(Side::Right, 1000000000));
        CHECK(distance(s_level, s_down) < 0.001f);
        CHECK(s_level.y < 1.5f && s_level.x > 0.1f);
        CHECK(distance(s_level, Vec3{0.17f, 1.42f, 0.05f}) < 0.001f);  // level: same as shoulder_offset
        // A small head turn leaves the body (and shoulder) nearly put; a big one drags it along.
        Pose turn10 = head_at(quat_axis({0, 1, 0}, 10));
        a.set_room_head(true, turn10);
        Vec3 s10 = turn10.position + rotate(turn10.orientation, a.room_shoulder(Side::Right, 1033000000));
        CHECK(distance(s10, s_level) < 0.005f);
        Pose turn60 = head_at(quat_axis({0, 1, 0}, 60));
        a.set_room_head(true, turn60);
        Vec3 s60 = turn60.position + rotate(turn60.orientation, a.room_shoulder(Side::Right, 1066000000));
        auto yaw_of = [&](Vec3 v) { v = v - neck; return std::atan2(-v.z, v.x) * 180.0f / 3.14159265f; };  // around +Y
        float yaw = yaw_of(s60) - yaw_of(s_level);
        CHECK(yaw > 33 && yaw < 38);  // body followed to ~35 deg (60 minus the 25 deg allowance)
    }

    // look_rotation keeps -Z on the requested direction.
    Vec3 f = normalize({0.3f, 0.2f, -1.0f});
    CHECK(dot(rotate(look_rotation(f, {0, 1, 0}), {0, 0, -1}), f) > 0.9999f);
}

// The laser pose's twist about the ray: never the headset's.
static void test_aim_roll() {
    const float deg = 3.14159265f / 180.0f;
    auto room_aim = [&](Side side, float head_roll_deg) {
        AimRay a{AimSettings{}};
        const float r = head_roll_deg * deg / 2;
        Pose head{{0, 1.6f, 0}, {std::cos(r), 0, 0, std::sin(r)}};
        HandState h = flat_hand(side, {side == Side::Right ? 0.2f : -0.2f, 1.3f, -0.4f}, 1000000000);
        for (auto& j : h.joints) j.pose.position = transform(inverse(head), j.pose.position);
        a.set_room_head(true, head);
        Pose p = a.update(h, Pose{{0, 0, 0}, {1, 0, 0, 0}});
        return head.orientation * p.orientation;
    };
    auto up_angle = [&](Quat a, Quat b) {
        return std::acos(std::clamp(dot(rotate(a, {0, 1, 0}), rotate(b, {0, 1, 0})), -1.0f, 1.0f)) / deg;
    };
    for (Side side : {Side::Right, Side::Left}) {  // tilting the head with the hand still: no twist
        float d = up_angle(room_aim(side, 0), room_aim(side, 25));
        std::printf("aim: head tilted 25 deg twists the laser pose %.2f deg\n", d);
        CHECK(d < 3.0f);
    }
}

// Pointing near straight up or down: tracking noise must not spin the laser pose.
static void test_aim_steep() {
    const float deg = 3.14159265f / 180.0f;
    // Turns the whole arm (hand and shoulder line) to `pitch` above the horizontal; the head looks `head_pitch` up.
    auto worst_twist = [&](float pitch, float head_pitch) {
        AimSettings s = AimSettings::from(Config{});  // as the tracker runs it: no smoothing to hide the noise
        s.hand_blend = 1;  // the ray is the back of the hand's direction, so the test sets it exactly
        AimRay a{s};
        const Pose head{{0, 1.6f, 0}, {std::cos(head_pitch * deg / 2), std::sin(head_pitch * deg / 2), 0, 0}};
        Quat last{};
        float worst = 0;
        for (int i = 0; i < 200; ++i) {
            // Up to 0.4 degrees of noise around the ray, in every direction.
            const float n = 0.4f * deg, ph = i * 2.4f;
            Vec3 f{n * std::cos(ph), std::sin(pitch * deg + n * std::sin(ph)), -std::cos(pitch * deg + n * std::sin(ph))};
            f = normalize(f);
            HandState h = flat_hand(Side::Right, {0.2f, 1.3f, -0.4f}, 1000000000 + i * 33333333LL);
            const Vec3 wrist = h.pos(Joint::Wrist);
            h.joints[static_cast<int>(Joint::IndexProximal)].pose.position = wrist + f * 0.09f;
            for (auto& j : h.joints) j.pose.position = transform(inverse(head), j.pose.position);
            a.set_room_head(true, head);
            const Quat q = head.orientation * a.update(h, Pose{}).orientation;
            CHECK(dot(rotate(q, {0, 0, -1}), f) > 0.9999f);
            if (i) worst = std::max(worst, std::acos(std::clamp(dot(rotate(last, {1, 0, 0}), rotate(q, {1, 0, 0})), -1.0f, 1.0f)) / deg);
            last = q;
        }
        return worst;
    };
    for (auto [pitch, head_pitch] : {std::pair{0.f, 0.f}, {-60.f, -20.f}, {-75.f, -30.f}, {-85.f, -45.f}, {-90.f, 0.f}, {90.f, 80.f}, {88.f, 90.f}}) {
        const float w = worst_twist(pitch, head_pitch);
        std::printf("aim: ray %+.0f deg, head %+.0f deg: 0.8 deg of noise twists the laser up to %.1f deg\n", pitch, head_pitch, w);
        CHECK(w < 4.0f);
    }
}

static void test_pinch_scroll() {
    const int64_t frame = 33'333'333, display = 8'333'333;
    struct Run {
        PinchScroll scroll;
        PinchScrollMotion::Output out{};
        int64_t now = 1'000'000'000;
        float y = 0;
    };
    // One tracking frame, shown on four display frames.
    auto step = [&](Run& r, uint8_t pinches, float dy) {
        r.y += dy;
        const int64_t capture = r.now;
        for (int i = 0; i < 4; ++i) {
            r.out = r.scroll.update(pinches, i == 0, r.y, capture, r.now);
            r.now = capture + (i + 1) * display;
        }
        r.now = capture + frame;
    };
    constexpr uint8_t kIndex = 1, kMiddle = 2, kPinky = 8;
    auto flick = [&](Run& r, float dy) {
        step(r, 0, 0);
        for (int i = 0; i < 5; ++i) step(r, kMiddle, dy);
    };
    // Dragging up and down scrolls opposite ways; no pinch, or another finger's, never scrolls.
    for (float dir : {1.0f, -1.0f}) {
        Run r;
        for (int i = 0; i < 5; ++i) step(r, 0, dir * 0.02f);
        CHECK(!r.out.active && r.out.axis == 0);
        for (int i = 0; i < 5; ++i) step(r, kIndex | kPinky, dir * 0.02f);
        CHECK(!r.out.active && r.out.axis == 0);
        flick(r, dir * 0.02f);
        CHECK(r.out.active && r.out.axis * dir < -0.3f);
    }
    // An unhurried drag (0.3 m/s at 1 m) pushes the stick well over.
    {
        Run r;
        flick(r, 0.01f);
        CHECK(r.out.axis < -0.55f && r.out.axis > -0.75f);
    }
    // Held still, or let go of slowly: nothing scrolls on.
    {
        Run r;
        flick(r, 0);
        CHECK(r.out.active && r.out.axis == 0);
        step(r, 0, 0);
        CHECK(!r.out.active);
    }
    // A flick glides, slowing down, and ends by itself.
    {
        Run r;
        flick(r, 0.04f);
        step(r, 0, 0);
        float last = r.out.axis;
        CHECK(r.out.active && last < -0.3f);
        int frames = 1;
        for (; r.out.active && frames < 100; ++frames) {
            step(r, 0, 0);
            CHECK(r.out.axis >= last);
            last = r.out.axis;
        }
        CHECK(frames > 10 && frames * frame < 800'000'000);  // the laser waits for it
        CHECK(r.out.axis == 0);
    }
    // Any new pinch stops the glide in the same frame: the page doesn't move under a click.
    for (uint8_t pinch : {kIndex, kPinky, kMiddle}) {
        Run r;
        flick(r, 0.04f);
        step(r, 0, 0);
        CHECK(r.out.axis < 0);
        r.out = r.scroll.update(pinch, true, r.y, r.now, r.now);
        CHECK(r.out.axis == 0);
        CHECK(r.out.active == (pinch == kMiddle));
        // That pinch only stops the page; the next one clicks. (A middle pinch grabs it again.)
        CHECK(r.scroll.stopping() == (pinch != kMiddle));
        step(r, pinch, 0);
        CHECK(r.scroll.stopping() == (pinch != kMiddle));
        step(r, 0, 0);
        CHECK(!r.scroll.stopping());
        step(r, kIndex, 0);
        CHECK(!r.scroll.stopping());
    }
    // A second pinch while dragging doesn't interrupt the drag, and one already held doesn't stop the glide.
    {
        Run r;
        flick(r, 0.04f);
        step(r, kMiddle | kPinky, 0.04f);
        CHECK(r.out.axis < -0.3f);
        step(r, kPinky, 0.04f);
        CHECK(r.out.active && r.out.axis < 0);
    }
    // Losing the hand stops a drag, and reset() stops a glide.
    {
        Run r;
        flick(r, 0.04f);
        r.out = r.scroll.update(0, false, r.y, r.now, r.now + 100'000'000);
        CHECK(!r.out.active);
        Run g;
        flick(g, 0.04f);
        step(g, 0, 0);
        g.scroll.reset();
        g.out = g.scroll.update(0, false, g.y, g.now, g.now);
        CHECK(!g.out.active && g.out.axis == 0);
    }
}

static void test_laser_hold() {
    LaserHold h;
    const int64_t ms = 1'000'000;
    auto live = [](float deg) {
        const float r = deg * 3.14159265f / 360;
        return Pose{{0, deg * 0.01f, 0}, {std::cos(r), std::sin(r), 0, 0}};
    };
    auto pitch = [](const Pose& p) { return 2 * std::atan2(p.orientation.x, p.orientation.w) * 180 / 3.14159265f; };
    CHECK_NEAR(pitch(h.update(live(5), false, 0)), 5, 0.01);
    // Held through the whole scroll, however far the hand goes.
    for (int i = 0; i < 100; ++i) {
        const Pose p = h.update(live(10 + i * 0.5f), true, i * 10 * ms);
        CHECK_NEAR(pitch(p), 10, 0.01);
        CHECK_NEAR(p.position.y, 0.10f, 1e-5);
    }
    // Then back to the hand smoothly, within 80 ms.
    float last = 10;
    for (int i = 0; i <= 20; ++i) {
        const float a = pitch(h.update(live(60), false, (1000 + i * 10) * ms));
        CHECK(a >= last - 0.01f && a - last < 12);
        last = a;
    }
    CHECK_NEAR(last, 60, 0.01);
    // Scrolling again while it eases back holds it where it's shown, with no jump.
    h.update(live(0), true, 2000 * ms);
    h.update(live(40), false, 2010 * ms);
    const float mid = pitch(h.update(live(40), false, 2050 * ms));
    CHECK(mid > 5 && mid < 35);
    CHECK_NEAR(pitch(h.update(live(40), true, 2060 * ms)), mid, 0.01);
}

static void test_dashboard() {
    DashboardSettings s;
    s.hand = 0;  // left
    s.hold_ms = 100;
    DashboardGesture g(s);
    PinchSettings ps;
    ps.debounce_ms = 0;
    PinchDetector pinch(ps);
    Pose head;

    // Left hand 40 cm in front of the eyes, palm turned towards them (-90 degrees about X).
    HandState h = flat_hand(Side::Left, {0, 0, -0.4f}, 0);
    float a = -3.14159265f / 4;
    h.joints[static_cast<int>(Joint::Palm)].pose.orientation = {std::cos(a), std::sin(a), 0, 0};
    CHECK(DashboardGesture::palm_faces(h, head, 35));
    CHECK(DashboardGesture::openness(h) > 0.9f);

    // Palm down (identity) does not face the eyes.
    HandState down = flat_hand(Side::Left, {0, -0.3f, -0.4f}, 0);
    CHECK(!DashboardGesture::palm_faces(down, head, 35));

    // Curled fingers are not "open".
    HandState fist = h;
    curl(fist, Joint::MiddleProximal, Joint::MiddleIntermediate, Joint::MiddleDistal, Joint::MiddleTip);
    curl(fist, Joint::RingProximal, Joint::RingIntermediate, Joint::RingDistal, Joint::RingTip);
    curl(fist, Joint::LittleProximal, Joint::LittleIntermediate, Joint::LittleDistal, Joint::LittleTip);
    CHECK(DashboardGesture::openness(fist) < 0.2f);

    // Armed with an open palm; pinch held 100 ms fires exactly once.
    CHECK(!g.update(h, head, pinch.update(h)));
    CHECK(g.armed());
    make_pinch(h);
    int fires = 0;
    for (int i = 1; i <= 30; ++i) {
        h.timestamp_ns = i * 10'000'000LL;
        if (g.update(h, head, pinch.update(h))) ++fires;
    }
    CHECK(fires == 1);

    // Right hand is ignored when the setting says left.
    HandState r = h;
    r.side = Side::Right;
    DashboardGesture g2(s);
    CHECK(!g2.update(r, head, PinchResult{1, true, true, false}));
    CHECK(!g2.armed());
}

static void test_one_euro() {
    OneEuroFilter f({1.0f, 0.0f, 1.0f});
    float y = 0;
    for (int i = 0; i < 200; ++i) y = f.filter(1.0f, i * 10'000'000LL);
    CHECK_NEAR(y, 1.0f, 1e-3f);  // converges on a constant input
    OneEuroFilter g({1.0f, 0.0f, 1.0f});
    g.filter(0, 0);
    float step = g.filter(1.0f, 10'000'000LL);
    CHECK(step > 0 && step < 0.2f);  // a jump is smoothed
}


static Quat aa(Vec3 a, float rad) {
    a = normalize(a);
    float s = std::sin(rad * 0.5f);
    return {std::cos(rad * 0.5f), a.x * s, a.y * s, a.z * s};
}

static void test_synthetic_hand() {
    const float pi = 3.14159265f;
    Pose rp{{0.17f, -0.25f, -0.4f}, aa({0, 0, 1}, -pi / 2)};
    HandState open = make_synthetic_hand(Side::Right, rp, {0, 0}, 0);
    HandState pinched = make_synthetic_hand(Side::Right, rp, {1, 0}, 0);
    PinchSettings ps;
    CHECK(PinchDetector::strength(open, ps) < 0.3f);
    CHECK(PinchDetector::strength(pinched, ps) > 0.99f);
    {  // millimeter thresholds
        Config mc;
        mc.parse("pinch_click_distance_mm = 15\npinch_release_distance_mm = 25\npinch_debounce_ms = 0\npinch_smooth_min_cutoff_hz = 0\n");
        PinchDetector d(PinchSettings::from(mc));
        HandState h = pinched;
        auto set_gap = [&](float mm) {
            Vec3 thumb = h.pos(Joint::ThumbTip);
            h.joints[static_cast<int>(Joint::IndexTip)].pose.position = thumb + Vec3{mm / 1000.0f, 0, 0};
        };
        h.timestamp_ns = 1;
        set_gap(20);
        CHECK(!d.update(h).click);
        h.timestamp_ns = 2;
        set_gap(12);
        CHECK(d.update(h).click);
        h.timestamp_ns = 3;
        set_gap(22);
        CHECK(d.update(h).click);  // still held (release at 25)
        h.timestamp_ns = 4;
        set_gap(30);
        CHECK(!d.update(h).click);
    }
    // Right hand, palms-inward pose: palm faces -X (towards the body's midline).
    Vec3 palm_normal = -rotate(open.rot(Joint::Palm), {0, 1, 0});
    CHECK(palm_normal.x < -0.99f);
    // Thumb is above the index finger in this pose (thumbs up), fingers point forward.
    CHECK(open.pos(Joint::ThumbTip).y > open.pos(Joint::IndexTip).y);
    CHECK(open.pos(Joint::MiddleTip).z < open.pos(Joint::Wrist).z - 0.1f);
    // Joint -Z axes follow the bones.
    Vec3 bone = normalize(open.pos(Joint::IndexIntermediate) - open.pos(Joint::IndexProximal));
    CHECK(dot(rotate(open.rot(Joint::IndexProximal), {0, 0, -1}), bone) > 0.999f);
    // Fist closes the hand.
    HandState fist = make_synthetic_hand(Side::Right, rp, {0, 1}, 0);
    CHECK(DashboardGesture::openness(fist) < 0.2f);
    CHECK(DashboardGesture::openness(open) > 0.9f);
}

static void test_skeleton() {
    const float pi = 3.14159265f;
    HandState h = make_synthetic_hand(Side::Left, {{-0.2f, -0.2f, -0.4f}, aa({0, 0, 1}, pi / 2)}, {0.4f, 0.2f}, 0);
    Pose device{{-0.15f, -0.18f, -0.42f}, aa({0.2f, 1, 0.1f}, 0.7f)};
    for (Side side : {Side::Left, Side::Right}) {
        SkeletonFix fix = default_skeleton_fix(side);
        fix.reference_lengths = false;  // tracked proportions: the chain must land exactly on the joints
        fix.wrist_fit = fix.wrist_fit_position = 0;  // and the wrist as tracked
        auto local = to_steamvr_skeleton(h, device, fix);
        auto dev = chain_to_device_space(local);
        // Re-expressing the chain in the head frame must land on the original joints.
        auto to_head = [&](Vec3 p) { return device.position + rotate(device.orientation, p); };
        CHECK(distance(to_head(dev[1].position), h.pos(Joint::Wrist)) < 1e-4f);
        CHECK(distance(to_head(dev[5].position), h.pos(Joint::ThumbTip)) < 1e-4f);
        CHECK(distance(to_head(dev[10].position), h.pos(Joint::IndexTip)) < 1e-4f);
        CHECK(distance(to_head(dev[25].position), h.pos(Joint::LittleTip)) < 1e-4f);
        // Aux bones copy the last knuckles.
        CHECK(distance(dev[27].position, dev[9].position) < 1e-4f);
        CHECK(distance(dev[26].position, dev[4].position) < 1e-4f);
        // Root stays at the device origin.
        CHECK(length(local[0].position) < 1e-6f);
        // The fix is a pure change of frame: OpenXR's along-bone axis (-Z), expressed in the SteamVR frame,
        // still runs along the bone.
        Quat c = fix.finger;
        Vec3 bone_axis = rotate(Quat{c.w, -c.x, -c.y, -c.z}, {0, 0, -1});
        Vec3 along = normalize(dev[8].position - dev[7].position);
        CHECK(dot(rotate(dev[7].orientation, bone_axis), along) > 0.999f);
    }
    // Reference proportions: same rotations, SteamVR's bone lengths, mirrored knuckle bases, aux still on knuckles.
    for (Side side : {Side::Left, Side::Right}) {
        HandState hs = make_synthetic_hand(side, {{-0.2f, -0.2f, -0.4f}, {}}, {0.3f, 0.2f}, 0);
        SkeletonFix fr = default_skeleton_fix(side);
        fr.palm_shape = fr.palm_shape_outer = 0;  // palm bones aimed at the tracked knuckles (checked below)
        fr.palm_keep_knuckles = 0;  // the reference knuckle bases (checked below)
        fr.finger_twist_fit = fr.palm_roll = 0;  // tracked twists (checked below)
        fr.wrist_fit = 0;  // the wrist as tracked (checked below)
        fr.wrist_fit_position = 0;
        fr.wrist_turn_deg = {0, 0, 0};
        SkeletonFix ft = fr;
        ft.reference_lengths = false;
        auto r = to_steamvr_skeleton(hs, device, fr), t = to_steamvr_skeleton(hs, device, ft);
        for (int b = 1; b <= 30; ++b) {
            if (b == 2 || b == 6 || b == 11 || b == 16 || b == 21) continue;  // metacarpals are re-aimed
            if (b == 3 || b == 7 || b == 12 || b == 17 || b == 22) continue;  // so their children's local rotation shifts
            Quat a = r[b].orientation, c = t[b].orientation;
            CHECK(std::fabs(a.w * c.w + a.x * c.x + a.y * c.y + a.z * c.z) > 0.9999f);
        }
        CHECK(std::fabs(length(r[3].position) - 0.040406f) < 1e-5f);   // thumb proximal
        CHECK(std::fabs(length(r[8].position) - 0.043930f) < 1e-5f);   // index intermediate
        CHECK(std::fabs(r[6].position.x) < 0.001f && std::fabs(r[6].position.y - 0.026866f) < 1e-5f);
        CHECK((r[2].position.x > 0) == (side == Side::Right));         // thumb base mirrored per hand
        auto dr = chain_to_device_space(r), dt = chain_to_device_space(t);
        {   // skeleton_blend: 0 = reference, 1 = tracked, between = between (fingertip moves partway)
            SkeletonFix f1 = fr, fh = fr;
            fr.tracked_blend = 0;
            f1.tracked_blend = 1;
            fh.tracked_blend = 0.5f;
            auto d0 = chain_to_device_space(to_steamvr_skeleton(hs, device, fr));
            auto d1 = chain_to_device_space(to_steamvr_skeleton(hs, device, f1));
            auto dh = chain_to_device_space(to_steamvr_skeleton(hs, device, fh));
            for (int b = 1; b <= 25; ++b) {
                CHECK(distance(d0[b].position, dr[b].position) < 1e-5f);
                CHECK(distance(d1[b].position, dt[b].position) < 1e-4f);
            }
            float a0 = distance(dh[10].position, d0[10].position), a1 = distance(dh[10].position, d1[10].position);
            CHECK(a0 > 0.0005f && a1 > 0.0005f && a0 + a1 < distance(d0[10].position, d1[10].position) * 1.3f);
        }
        CHECK(distance(dr[26].position, dr[4].position) < 1e-5f);
        // Metacarpals re-aimed from the reference base at the tracked knuckle (no double-counted spread).
        for (int m : {6, 11, 16, 21}) {
            Vec3 aim = normalize(dt[m + 1].position - dr[m].position), bone = normalize(dr[m + 1].position - dr[m].position);
            CHECK(dot(aim, bone) > 0.999f);
        }
        CHECK(distance(dr[30].position, dr[24].position) < 1e-5f);
    }
    // Thumb frames from its bend: SteamVR bends every bone about local +Z (Valve's reference curl animation), i.e. our
    // -X. After the fix, each thumb bone's rotation onto the next must be about its own -X, like the fingers.
    for (Side side : {Side::Left, Side::Right}) {
        HandState hs = make_synthetic_hand(side, {{0.1f, -0.2f, -0.4f}, aa({0.3f, 1, 0.2f}, 0.8f)}, {0.7f, 0.3f}, 0);
        ThumbAxis st;
        thumb_frames_from_bend(hs, st);
        CHECK(st.have);
        Pose a = hs.joints[static_cast<int>(Joint::ThumbProximal)].pose, b = hs.joints[static_cast<int>(Joint::ThumbDistal)].pose;
        Quat rel = conjugate(a.orientation) * b.orientation;  // child in parent frame
        Vec3 ax{rel.x, rel.y, rel.z};
        float s2 = length(ax);
        if (s2 > 1e-4f) CHECK(dot(ax * (rel.w < 0 ? -1.0f : 1.0f), {-1, 0, 0}) / s2 > 0.98f);
        // -Z still runs along the bone.
        Vec3 bone = normalize(b.position - a.position);
        CHECK(dot(rotate(a.orientation, {0, 0, -1}), bone) > 0.999f);
        // Sizing: the synthetic hand vs SteamVR's reference.
        float k = steamvr_reference_scale(hs);
        CHECK(k > 0.5f && k < 1.5f);
    }
    // Known values (ALVR-derived): left and right finger fixes differ, wrist differs from fingers.
    SkeletonFix l = default_skeleton_fix(Side::Left), r = default_skeleton_fix(Side::Right);
    CHECK(std::fabs(l.finger.x - 0.7071068f) < 1e-5f && std::fabs(l.finger.z + 0.7071068f) < 1e-5f);
    CHECK(std::fabs(r.finger.w - 0.7071068f) < 1e-5f && std::fabs(r.finger.y + 0.7071068f) < 1e-5f);
    CHECK(std::fabs(l.wrist.y - 0.7071068f) < 1e-5f && std::fabs(r.wrist.y + 0.7071068f) < 1e-5f);
    CHECK(steamvr_bone_parent(6) == 1 && steamvr_bone_parent(7) == 6 && steamvr_bone_parent(27) == 0);
}

static void test_packet() {
    HandFrame l, r;
    l.hand = make_synthetic_hand(Side::Left, {{-0.2f, -0.2f, -0.4f}, {}}, {0.5f, 0}, 0);
    l.pinch[0] = 0.5f;
    l.buttons = wire::kIndexPinch | wire::kSystem;
    r.hand.tracked = false;
    wire::Packet p = make_packet(l, r, 42, 123);
    // Compact v5 fits in one network packet, joints within 0.02 mm, rotations within
    // ~0.01 deg, aim and palm exact.
    uint8_t buf[kWireBytes];
    int n = encode_packet(p, buf);
    CHECK(n == kWireBytes && n + 28 <= 1472);
    wire::Packet c;
    CHECK(read_packet(buf, n, c));
    CHECK(c.sequence == 42 && c.timestamp_ns == 123 && c.flags == p.flags && c.hands[0].tracked && !c.hands[1].tracked);
    CHECK(c.hands[0].buttons == p.hands[0].buttons && c.hands[0].side == 0 && c.hands[1].side == 1);
    CHECK(std::fabs(c.hands[0].pinch[0] - 0.5f) < 0.003f);
    HandState cb = to_hand_state(c.hands[0]);
    float worst_mm = 0, worst_q = 0;
    for (int j = 0; j < kJointCount; ++j) {
        worst_mm = std::max(worst_mm, distance(cb.joints[j].pose.position, l.hand.joints[j].pose.position) * 1000.0f);
        Quat d = cb.joints[j].pose.orientation * conjugate(l.hand.joints[j].pose.orientation);
        float deg = 2.0f * std::asin(std::min(1.0f, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z))) * 57.2958f;
        worst_q = std::max(worst_q, deg);
        CHECK(std::fabs(cb.joints[j].radius - l.hand.joints[j].radius) < 0.00001f);
    }
    CHECK(worst_mm < 0.02f);
    CHECK(worst_q < 0.02f);  // degrees
    CHECK(c.hands[0].aim.px == p.hands[0].aim.px && c.hands[0].joints[0].pose.pz == p.hands[0].joints[0].pose.pz);
    buf[4] = 9;  // another version
    CHECK(!read_packet(buf, n, c));
    buf[4] = wire::kCompactVersion;
    buf[0] = 0;
    CHECK(!read_packet(buf, n, c));
}

static Quat conj_q(Quat q) { return {q.w, -q.x, -q.y, -q.z}; }
static float quat_angle_deg(Quat a, Quat b) {
    // From the difference's vector part (asin), which keeps float precision near zero, unlike acos of the dot.
    const Quat d = a * conj_q(b);
    return 2 * std::asin(std::min(1.0f, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z))) * 57.2958f;
}

static void test_palm_shape_keeps_spread() {
    // palm_shape only tilts the palm bones towards the palm: the knuckles' spread across the hand stays as tracked.
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0, 0}, 0);
        SkeletonFix a = default_skeleton_fix(side);
        SkeletonFix f = a;
        a.palm_shape = a.palm_shape_outer = 0;
        f.palm_shape = f.palm_shape_outer = 1;
        auto da = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, a));
        auto df = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, f));
        float spread_a = distance(da[7].position, da[22].position), spread_f = distance(df[7].position, df[22].position);
        CHECK(std::fabs(spread_a - spread_f) < 0.004f);  // index to little knuckle
        for (int k : {7, 12, 17, 22}) CHECK(distance(da[k].position, df[k].position) < 0.02f);
    }
}

static void test_palm_keep_knuckles() {
    // palm_keep_knuckles: the knuckles don't move with palm_shape's tilt; the palm bones' tilt still changes.
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0, 0}, 0);
        SkeletonFix a = default_skeleton_fix(side);
        a.palm_keep_knuckles = 1;
        SkeletonFix f = a;
        a.palm_shape = a.palm_shape_outer = 0;
        f.palm_shape = f.palm_shape_outer = 1;
        auto da = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, a));
        auto df = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, f));
        for (int k : {7, 12, 17, 22}) CHECK(distance(da[k].position, df[k].position) < 1e-4f);
        for (int k : {10, 15}) CHECK(distance(da[k].position, df[k].position) < 1e-4f);  // fingertips too
        float turn = 0;
        for (int m : {6, 11}) turn = std::max(turn, 1.0f - std::fabs(dot(rotate(da[m].orientation, Vec3{1, 0, 0}),
                                                                            rotate(df[m].orientation, Vec3{1, 0, 0}))));
        CHECK(turn > 1e-3f);  // index / middle palm bones tilted
    }
}

static void test_wrist_fit() {
    // wrist_fit: only the wrist bone turns; every other bone stays where it is in the room, and the palm bones seen from
    // the wrist get closer to Valve's rest ones.
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0, 0}, 0);
        SkeletonFix a = default_skeleton_fix(side);
        a.wrist_fit = 0;
        a.wrist_fit_position = 0;
        a.wrist_turn_deg = {0, 0, 0};
        SkeletonFix f = a;
        f.wrist_fit = 1;
        f.wrist_fit_position = 1;
        auto la = to_steamvr_skeleton(h, h.joints[0].pose, a), lf = to_steamvr_skeleton(h, h.joints[0].pose, f);
        auto da = chain_to_device_space(la), df = chain_to_device_space(lf);
        for (int b = 1; b < kSteamVRBoneCount; ++b) {
            if (b == 1 || b == 2) continue;  // the wrist; the thumb's palm bone goes back to Valve's base
            CHECK(distance(da[b].position, df[b].position) < 1e-4f);
            Quat x = da[b].orientation, y = df[b].orientation;
            CHECK(std::fabs(x.w * y.w + x.x * y.x + x.y * y.y + x.z * y.z) > 0.9999f);
        }
        CHECK(f.wrist_fit_deg > 0.01f && a.wrist_fit_deg == 0);
        CHECK(f.wrist_fit_mm > 0.1f && a.wrist_fit_mm == 0);
        // The finger palm bones now start, on average, where Valve's do from the wrist.
        Vec3 mean{0, 0, 0};
        for (int m : {6, 11, 16, 21}) mean = mean + lf[m].position * 0.25f;
        float vz = (0.015002f + 0.016319f + 0.016348f + 0.015214f) / 4 * f.reference_scale;
        CHECK(std::fabs(mean.z - vz) < 1e-4f);
        // Index palm bone vs its local rotation with the fit off: the fit changed it (towards Valve's).
        Quat x = la[6].orientation, y = lf[6].orientation;
        CHECK(std::fabs(x.w * y.w + x.x * y.x + x.y * y.y + x.z * y.z) < 0.99999f);
    }
}

static void test_thumb_knuckle_and_twist_fit() {
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0.3f, 0.2f}, 0);
        SkeletonFix t = default_skeleton_fix(side);
        t.reference_lengths = false;
        t.wrist_fit = t.wrist_fit_position = 0;
        SkeletonFix f = default_skeleton_fix(side);
        f.finger_twist_fit = 1;
        auto dt = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, t));
        auto lf = to_steamvr_skeleton(h, h.joints[0].pose, f);
        auto df = chain_to_device_space(lf);
        // The thumb's knuckle (and every finger's) where tracked; the thumb's palm bone starts at Valve's base.
        for (int k : {3, 7, 12, 17, 22}) CHECK(distance(dt[k].position, df[k].position) < 1e-4f);
        float m = side == Side::Left ? -1.0f : 1.0f;
        Vec3 vb = Vec3{0.012083f * m, 0.028070f, 0.025050f} * f.reference_scale;
        CHECK(distance(lf[2].position, vb) < 1e-4f);
        // Twist fit: no joint moves, the bones turn.
        SkeletonFix g = f;
        g.finger_twist_fit = 0;
        auto lg = to_steamvr_skeleton(h, h.joints[0].pose, g);
        auto dg = chain_to_device_space(lg);
        for (int k = 2; k <= 25; ++k) CHECK(distance(df[k].position, dg[k].position) < 1e-4f);
        Quat x = df[12].orientation, y = dg[12].orientation;
        CHECK(std::fabs(x.w * y.w + x.x * y.x + x.y * y.y + x.z * y.z) < 0.9999f);
    }
}

static void test_skeleton_anchor() {
    // Valve's knuckle layout anchored at the index tip / pinch point: that point lands on the tracked one.
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0.3f, 0.2f}, 0);
        SkeletonFix t = default_skeleton_fix(side);
        t.reference_lengths = false;
        t.wrist_fit = t.wrist_fit_position = 0;
        auto dt = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, t));
        SkeletonFix f = default_skeleton_fix(side);
        f.palm_keep_knuckles = 0;
        f.anchor = SkeletonFix::Anchor::IndexTip;
        auto df = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, f));
        CHECK(distance(df[10].position, dt[10].position) < 1e-4f);
        f.anchor = SkeletonFix::Anchor::Pinch;
        df = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, f));
        CHECK(distance((df[5].position + df[10].position) * 0.5f, (dt[5].position + dt[10].position) * 0.5f) < 1e-4f);
        // Halfway knuckles sit between Valve's layout and the tracked ones.
        SkeletonFix v = default_skeleton_fix(side), m = v;
        v.palm_keep_knuckles = 0;
        m.palm_keep_knuckles = 0.5f;
        auto dv = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, v));
        auto dm = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, m));
        float a = distance(dv[7].position, dt[7].position), b = distance(dm[7].position, dt[7].position);
        CHECK(b < a);
    }
}

static void test_wrist_turn() {
    // wrist_turn: only the wrist bone turns (by the angle asked); every other joint stays in the room.
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0.3f, 0.2f}, 0);
        SkeletonFix a = default_skeleton_fix(side);
        a.wrist_turn_deg = {0, 0, 0};
        SkeletonFix f = a;
        f.wrist_turn_deg = {10, -5, 8};
        auto da = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, a));
        auto df = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, f));
        for (int b = 3; b <= 25; ++b) CHECK(distance(da[b].position, df[b].position) < 1e-4f);
        Quat x = da[1].orientation, y = df[1].orientation;
        float ang = 2 * std::acos(std::min(1.0f, std::fabs(x.w * y.w + x.x * y.x + x.y * y.y + x.z * y.z))) * 57.2958f;
        CHECK(ang > 12 && ang < 15);  // sqrt(10^2 + 5^2 + 8^2) = 13.7 degrees
    }
}

static void test_index_device_pose() {
    // The wrist bone, seen from the Index-style device pose, sits at Valve's reference offset (and the skeleton built
    // on that device pose still lands on the tracked joints). The pose splits into the wrist bone (SteamVR's
    // vecPosition / qRotation) and a fixed offset (driverFromHead), which compose to the same device pose as before.
    auto turn = [](Vec3 axis, float deg) { return aa(axis, deg * 0.0174533f); };
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0.1f, -0.2f, -0.4f}, aa({0.3f, 1, 0.2f}, 0.8f)}, {0.3f, 0.2f}, 0);
        SkeletonFix f = default_skeleton_fix(side);
        const Pose& w = h.joints[static_cast<int>(Joint::Wrist)].pose;
        {
            // Composed with offset_mm / turn_deg, as the device pose was computed in one piece before the split
            // (the left hand with the mirrored nudge).
            const Vec3 nudge_mm{12, -7, 20}, nudge_deg{10, -25, 40};
            const bool left = side == Side::Left;
            const Vec3 off_mm = left ? Vec3{-nudge_mm.x, nudge_mm.y, nudge_mm.z} : nudge_mm;
            const Vec3 turn_deg = left ? Vec3{nudge_deg.x, -nudge_deg.y, -nudge_deg.z} : nudge_deg;
            const Vec3 lp{left ? -0.034038f : 0.034038f, 0.036503f, 0.164722f};
            const Quat lq = left ? Quat{-0.055147f, -0.078608f, -0.920279f, 0.379296f}
                                 : Quat{-0.055147f, -0.078608f, 0.920279f, -0.379296f};
            const Quat wr = w.orientation * f.wrist;
            Quat r = wr * conj_q(lq);
            const Vec3 pos = w.position - rotate(r, lp) + rotate(r, off_mm * 0.001f);
            r = r * turn({1, 0, 0}, turn_deg.x) * turn({0, 1, 0}, turn_deg.y) * turn({0, 0, 1}, turn_deg.z);
            const DevicePose split = index_device_pose(h, f, nudge_mm, nudge_deg);
            CHECK(distance(split.origin.position, w.position) < 1e-6f);  // the origin is the wrist bone
            CHECK(quat_angle_deg(split.origin.orientation, wr) < 0.01f);
            const Pose dev = split.composed();
            CHECK(distance(dev.position, pos) < 1e-5f);
            CHECK(quat_angle_deg(dev.orientation, r) < 0.01f);
            // driverFromHead as SteamVR applies it: position + rotation * offset, rotation * offset rotation.
            const Vec3 steamvr = split.origin.position + rotate(split.origin.orientation, split.offset.position);
            CHECK(distance(steamvr, dev.position) < 1e-6f);
            CHECK(std::fabs(length(split.offset.position) - length(off_mm * 0.001f - lp)) < 1e-5f);  // rigid
        }
        {
            // The nudge, seen from the un-nudged device pose, is the right hand's mirror image on the left (x offset
            // and y, z turns negated), and as given on the right.
            const Vec3 off_mm{12, -7, 20}, turn_deg{10, -25, 40};
            auto nudge = [&](const HandState& hand) {
                return inverse(index_device_pose(hand, f).composed()) *
                       index_device_pose(hand, f, off_mm, turn_deg).composed();
            };
            HandState right = h;
            right.side = Side::Right;
            const Pose r = nudge(right);
            const Pose n = nudge(h);
            const float mx = side == Side::Left ? -1.0f : 1.0f;
            CHECK(distance(n.position, Vec3{mx * r.position.x, r.position.y, r.position.z}) < 1e-5f);
            CHECK(quat_angle_deg(n.orientation, Quat{r.orientation.w, r.orientation.x, mx * r.orientation.y,
                                                     mx * r.orientation.z}) < 0.01f);
            CHECK(distance(r.position, off_mm * 0.001f) < 1e-5f);  // in the controller's frame
        }
        Pose dev = index_device_pose(h, f).composed();
        Vec3 local = rotate(conj_q(dev.orientation), w.position - dev.position);
        float mx = side == Side::Left ? -1.0f : 1.0f;
        CHECK(distance(local, Vec3{0.034038f * mx, 0.036503f, 0.164722f}) < 1e-4f);
        SkeletonFix t = f;
        t.reference_lengths = false;
        t.wrist_fit = t.wrist_fit_position = 0;
        t.wrist_turn_deg = {0, 0, 0};
        auto d = chain_to_device_space(to_steamvr_skeleton(h, dev, t));
        Vec3 tip = dev.position + rotate(dev.orientation, d[10].position);
        CHECK(distance(tip, h.pos(Joint::IndexTip)) < 1e-4f);
    }
}

static void test_palm_offset() {
    // palm_little_offset: the little finger's palm bone moves back (towards the wrist); knuckles and fingertips stay put.
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0, 0}, 0);
        SkeletonFix a = default_skeleton_fix(side);
        SkeletonFix f = a;
        f.palm_little_offset_mm = {8, 3, 2};
        auto da = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, a));
        auto df = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, f));
        for (int k : {7, 12, 17, 22, 10, 15, 20, 25}) CHECK(distance(da[k].position, df[k].position) < 1e-4f);
        float moved = distance(da[21].position, df[21].position);
        CHECK(moved > 0.008f && moved < 0.0095f);  // sqrt(8^2 + 3^2 + 2^2) = 8.8 mm
        CHECK(distance(df[21].position, df[22].position) > distance(da[21].position, da[22].position) + 0.006f);  // back
        CHECK(distance(da[16].position, df[16].position) < 1e-5f);  // the ring finger's as it was
        // Thumb and index the same way: their digits stay put.
        SkeletonFix g = a;
        g.palm_thumb_offset_mm = {4, 0, -3};
        g.palm_index_offset_mm = {0, 3, 0};
        auto dg = chain_to_device_space(to_steamvr_skeleton(h, h.joints[0].pose, g));
        for (int k : {3, 4, 5, 7, 10}) CHECK(distance(da[k].position, dg[k].position) < 1e-4f);
        CHECK(distance(da[2].position, dg[2].position) > 0.004f && distance(da[6].position, dg[6].position) > 0.0025f);
    }
}

static void test_finger_frames_curl() {
    // Curling a finger past 90 degrees must not spin its bone frames half a turn (glove plates flipping).
    using namespace fht::mediapipe;
    for (bool right : {true, false}) {
        Vec3 prev{};
        float worst = 1;
        for (int deg = 0; deg <= 200; deg += 5) {
            Hand3D h;
            h.right = right;
            float sx = right ? 1.0f : -1.0f;
            for (auto& p : h.joints) p = {0, 0, 0};
            for (int f = 0; f < 4; ++f) {
                Vec3 p{sx * (0.03f - 0.02f * f), 0, -0.09f};
                h.joints[5 + 4 * f] = p;
                float a = 0;
                for (int k = 1; k < 4; ++k) {
                    a += deg * 0.0174533f / 3;
                    p = p + Vec3{0, -std::sin(a) * 0.03f, -std::cos(a) * 0.03f};
                    h.joints[5 + 4 * f + k] = p;
                }
            }
            for (int k = 1; k < 5; ++k) h.joints[k] = {-sx * 0.015f * (k + 1), 0, -0.02f * k};
            HandState st = to_openxr(h, 0);
            Vec3 side = rotate(st.joints[static_cast<int>(Joint::IndexIntermediate)].pose.orientation, {1, 0, 0});
            if (deg) worst = std::min(worst, dot(side, prev));
            prev = side;
        }
        CHECK(worst > 0.99f);
    }
}

static void test_palm_roll() {
    // Finger metacarpals get Valve's rest roll (index +17 deg, little +16 deg against our flat palm), both hands.
    const Quat ref_index{-0.421978771686554f, 0.644251465797424f, -0.422133147716522f, -0.478202432394028f};
    for (Side side : {Side::Right, Side::Left}) {
        HandState h = make_synthetic_hand(side, Pose{{0, 0, -0.4f}, {}}, {0, 0}, 0);
        SkeletonFix fix = default_skeleton_fix(side);
        fix.palm_roll = 1;  // Valve's own roll
        fix.wrist_fit = fix.wrist_fit_position = 0;
        fix.wrist_turn_deg = {0, 0, 0};
        auto L = to_steamvr_skeleton(h, h.joints[static_cast<int>(Joint::Wrist)].pose, fix);
        float mx = side == Side::Left ? -1.0f : 1.0f;
        Quat r = side == Side::Left ? Quat{ref_index.w, ref_index.x, -ref_index.y, -ref_index.z} * Quat{0, 1, 0, 0}
                                    : ref_index;
        Vec3 ax = rotate(L[6].orientation, {-mx, 0, 0});
        // Up axes, both made perpendicular to our bone axis: their angle is the roll difference.
        Vec3 u = rotate(L[6].orientation, {0, 1, 0}), v = rotate(r, {0, 1, 0});
        v = normalize(v - ax * dot(v, ax), {0, 1, 0});
        CHECK(dot(u, v) > 0.995f);
        {
            // Never a large turn against the tracker's flat palm (the left hand's bones flipped once).
            SkeletonFix flat = fix;
            flat.palm_roll = 0;
            auto F = to_steamvr_skeleton(h, h.joints[static_cast<int>(Joint::Wrist)].pose, flat);
            for (int b : {6, 11, 16, 21})
                CHECK(dot(rotate(L[b].orientation, {0, 1, 0}), rotate(F[b].orientation, {0, 1, 0})) > 0.93f);
        }
        // The finger itself keeps its tracked direction.
        auto D = chain_to_device_space(L);
        Vec3 finger = normalize(D[8].position - D[7].position, {0, 0, 0});
        Vec3 tracked = normalize(h.pos(Joint::IndexIntermediate) - h.pos(Joint::IndexProximal), {0, 0, 0});
        Vec3 tracked_dev = rotate(conj_q(h.joints[static_cast<int>(Joint::Wrist)].pose.orientation), tracked);
        CHECK(dot(finger, tracked_dev) > 0.99f);
    }
}

static void test_aim_pin() {
    AimPin pin;
    AimPinSettings wide;  // the timings below were written for a 3 degree release
    wide.release_deg = 3;
    pin.set_settings(wide);
    const int64_t ms = 1000000;
    auto aim_deg = [](float deg) {  // ray turned `deg` to the right of -Z
        float r = deg * 3.14159265f / 180;
        return Pose{{0, 0, 0}, look_rotation({std::sin(r), 0, -std::cos(r)}, {0, 1, 0})};
    };
    auto yaw = [](const Pose& p) {
        Vec3 d = rotate(p.orientation, {0, 0, -1});
        return std::atan2(d.x, -d.z) * 180 / 3.14159265f;
    };
    // Aim drifts 0.1 degree per 30 ms frame (the pinch nudging the hand).
    for (int i = 0; i <= 10; ++i) pin.update(aim_deg(0.1f * i), false, i * 30 * ms);
    Pose p = pin.update(aim_deg(1.4f), true, 330 * ms);  // click: back to where it was 80 ms before (frame 8)
    CHECK(pin.pinned());
    CHECK(std::fabs(yaw(p) - 0.8f) < 0.05f);
    p = pin.update(aim_deg(2.5f), true, 360 * ms);  // small wobble while clicked: stays pinned
    CHECK(pin.pinned() && std::fabs(yaw(p) - 0.8f) < 0.05f);
    p = pin.update(aim_deg(2.5f), false, 390 * ms);  // released: still pinned for a moment
    CHECK(pin.pinned());
    p = pin.update(aim_deg(2.5f), false, 560 * ms);  // after_release_ms: let go and ease back
    CHECK(!pin.pinned());
    p = pin.update(aim_deg(2.5f), false, 800 * ms);
    CHECK(std::fabs(yaw(p) - 2.5f) < 0.05f);
    // A drag: past release_deg the pin lets go while still clicked.
    pin.update(aim_deg(0), true, 1000 * ms);
    CHECK(pin.pinned());
    pin.update(aim_deg(8), true, 1030 * ms);
    CHECK(!pin.pinned());
    // Off: no pinning.
    AimPinSettings off;
    off.on = false;
    pin.reset();
    pin.set_settings(off);
    pin.update(aim_deg(0), false, 0);
    pin.update(aim_deg(1), true, 30 * ms);
    CHECK(!pin.pinned());
}

static void test_processor_tap_vs_swipe() {
    Config cfg;
    Pose head, at{{0.2f, -0.3f, -0.4f}, {}};
    HandProcessor proc(Side::Right);
    proc.configure(cfg);  // thumb_tap_after_swipe_ms 400
    auto at_ms = [&](int ms, int gesture) {
        HandState h = make_synthetic_hand(Side::Right, at, {0, 0}, ms * 1'000'000LL);
        h.gesture = gesture;
        return proc.process(h, head);
    };
    at_ms(0, 0);
    CHECK((at_ms(10, 5).buttons & wire::kIndexPinch) != 0);    // a tap clicks straight away
    at_ms(1000, 0);
    at_ms(1080, 4);                                            // a swipe...
    CHECK((at_ms(1350, 5).buttons & wire::kIndexPinch) == 0);  // ...then a tap right after it: ignored
    CHECK((at_ms(1600, 0).buttons & wire::kIndexPinch) == 0);
    CHECK((at_ms(2000, 5).buttons & wire::kIndexPinch) != 0);  // later taps click again
}

// Middle, ring and little fingers bent by these angles (degrees) at the knuckle, middle and end joints.
static HandState bent_hand(Side side, const Pose& at, float knuckle, float middle, float end, int64_t t_ns, float pinch = 0) {
    HandState h = make_synthetic_hand(side, {}, {pinch, 0}, t_ns);
    for (Joint first : {Joint::MiddleProximal, Joint::RingProximal, Joint::LittleProximal}) {
        const int b = static_cast<int>(first);
        const float bone[3] = {0.045f, 0.026f, 0.022f}, bend[3] = {knuckle, middle, end};
        float a = 0;
        for (int k = 0; k < 3; ++k) {
            a += bend[k] * 3.14159265f / 180.0f;
            h.joints[b + k + 1].pose.position =
                h.joints[b + k].pose.position + Vec3{0, -std::sin(a) * bone[k], -std::cos(a) * bone[k]};
        }
    }
    for (auto& j : h.joints) j.pose = at * j.pose;
    return h;
}

// Issue #36: a relaxed or pointing hand's curled fingers counted as grip. FramePlayerX grabs panels above 0.7 and
// recenters with both hands above 0.8, reading the amount and not the click.
static void test_processor_grip_needs_a_fist() {
    Config cfg;
    Pose head;
    const Pose places[2] = {{{0.2f, -0.3f, -0.4f}, {}}, {{-0.1f, -0.5f, -0.3f}, look_rotation(normalize(Vec3{0.6f, 0.5f, -0.4f}), {0, 1, 0})}};
    for (Side side : {Side::Left, Side::Right})
        for (const Pose& at : places) {
            auto grip = [&](float knuckle, float middle, float end, float pinch = 0) {
                HandProcessor proc(side);
                proc.configure(cfg);
                HandFrame f = proc.process(bent_hand(side, at, knuckle, middle, end, 1'000'000, pinch), head);
                CHECK(((f.buttons & wire::kGrip) != 0) == (f.grip >= 0.7f));
                return f.grip;
            };
            CHECK(grip(0, 0, 0) < 0.01f);
            CHECK(grip(35, 50, 25) < 0.3f);     // resting
            CHECK(grip(45, 65, 35) < 0.5f);     // resting, more curled
            CHECK(grip(35, 80, 40) < 0.65f);    // pointing
            CHECK(grip(50, 90, 45) < 0.65f);    // pointing or pinching, the other fingers tucked in
            CHECK(grip(50, 90, 45, 1) < 0.65f);
            CHECK(grip(10, 95, 55) < 0.65f);    // hooked fingers, straight knuckles
            CHECK(grip(65, 90, 45) >= 0.7f);    // a loose fist still grips
            CHECK(grip(75, 95, 50) > 0.85f);    // a fist
            CHECK(grip(90, 105, 70) > 0.99f);   // a tight one
        }
}

static void test_processor_gestures() {
    Config cfg;
    Pose head, at{{0.2f, -0.3f, -0.4f}, {}};
    for (Side side : {Side::Right, Side::Left}) {
        HandProcessor proc(side);
        proc.configure(cfg);
        auto at_ms = [&](int ms, int gesture) {
            HandState h = make_synthetic_hand(side, at, {0, 0}, ms * 1'000'000LL);
            h.gesture = gesture;
            return proc.process(h, head).gestures;
        };
        CHECK(at_ms(0, 0) == 0);
        {
            HandState h = make_synthetic_hand(side, at, {0, 0}, 10'000'000LL);
            h.gesture = 5;
            HandFrame f = proc.process(h, head);
            CHECK(f.gestures == wire::kThumbTap);       // thumb tap
            CHECK((f.buttons & wire::kIndexPinch) != 0);  // ... also the trigger, by default
            CHECK(f.pinch[0] > 0.99f);                    // ... at full value, like a pinch
        }
        CHECK(at_ms(60, 0) == wire::kThumbTap);  // held a moment (microgesture_hold_ms 75)
        CHECK(at_ms(400, 0) == 0);
        uint8_t tip = at_ms(500, 1);  // swipe to the tip: right on the right hand, left on the left
        CHECK(tip == (side == Side::Right ? wire::kSwipeRight : wire::kSwipeLeft));
        CHECK(at_ms(530, 4) == wire::kSwipeUp);  // swipe back = up; a new swipe replaces the held one
        CHECK(at_ms(800, 0) == wire::kSwipeUp);  // swipes hold longer (swipe_hold_ms 300)
        CHECK(at_ms(1100, 0) == 0);
        CHECK(at_ms(1200, 3) == wire::kSwipeDown);  // a held swipe stays until let go, even when the hold is only
        CHECK(at_ms(1800, 0) == 0);                 // known after the swipe's own hold ran out
        CHECK(at_ms(1850, 11) == wire::kSwipeDown);
        CHECK(at_ms(4000, 0) == wire::kSwipeDown);
        CHECK(at_ms(4100, 12) == 0);
        {
            // Right after a real index pinch the tap doesn't click again (same thumb movement).
            HandState h = make_synthetic_hand(side, at, {1.0f, 0}, 5'000'000'000LL);
            proc.process(h, head);
            h = make_synthetic_hand(side, at, {0, 0}, 5'100'000'000LL);
            h.gesture = 5;
            HandFrame f = proc.process(h, head);
            CHECK(f.gestures == wire::kThumbTap);
            CHECK((f.buttons & wire::kIndexPinch) == 0);
            proc.process(make_synthetic_hand(side, at, {0, 0}, 6'000'000'000LL), head);
        }
    }
}

static void test_processor_hybrid_without_model() {
    // Without Meta's microgesture model (UmeTrack's own model, MediaPipe) hybrid works as meta: a pinch clicks.
    Config cfg;
    cfg.set("pinch_mode", "hybrid");
    cfg.set("dashboard_gesture", "0");
    Pose head, at{{0.2f, -0.3f, -0.4f}, {}};
    HandProcessor proc(Side::Right);
    proc.configure(cfg);
    proc.process(make_synthetic_hand(Side::Right, at, {0, 0}, 0), head);
    proc.process(make_synthetic_hand(Side::Right, at, {1, 0}, 30'000'000LL), head);
    HandFrame f = proc.process(make_synthetic_hand(Side::Right, at, {1, 0}, 60'000'000LL), head);
    CHECK((f.buttons & wire::kIndexPinch) != 0);
}

static void test_processor_pose_only_keeps_pinch() {
    // A pose-only frame (unsure or bridged) keeps a held pinch instead of releasing it for one frame, and can't start
    // one. A pose-only run longer than 200 ms releases it.
    Config cfg;
    cfg.set("dashboard_gesture", "0");
    Pose head, at{{0.2f, -0.3f, -0.4f}, {}};
    HandProcessor proc(Side::Right);
    proc.configure(cfg);
    auto frame = [&](int ms, float pinch, bool pose_only) {
        HandState h = make_synthetic_hand(Side::Right, at, {pinch, 0}, ms * 1'000'000LL);
        h.pose_only = pose_only;
        return proc.process(h, head);
    };
    frame(0, 0, false);
    HandFrame f = frame(30, 1, false);
    CHECK((f.buttons & wire::kIndexPinch) != 0);
    f = frame(60, 0.5f, true);  // a fast move: the fingers look apart, but the frame is unsure
    CHECK((f.buttons & wire::kIndexPinch) != 0);
    f = frame(90, 1, false);  // still the same press: no release in between
    CHECK((f.buttons & wire::kIndexPinch) != 0);
    f = frame(120, 0, false);
    CHECK((f.buttons & wire::kIndexPinch) == 0);
    f = frame(150, 1, true);  // pose-only can't start a click
    CHECK((f.buttons & wire::kIndexPinch) == 0);
    frame(180, 1, false);
    for (int ms = 210; ms <= 420; ms += 30) f = frame(ms, 1, true);
    CHECK((f.buttons & wire::kIndexPinch) == 0);  // held past 200 ms of pose-only frames: released
}

static void test_sender_clock() {
    // Delivery of 5-8 ms with a clock difference of 1 s; now and then a quicker (3 ms) or very late (80 ms) packet.
    SenderClock c;
    const int64_t diff = 1'000'000'000;
    int64_t t = 0;
    for (int i = 0; i < 300; ++i) {
        t += 11'000'000;
        c.observe(t, t + diff + (5 + i % 4) * 1'000'000LL);
    }
    CHECK(std::fabs(c.offset_ms() - 1005.0) < 1.0);  // settled near the quickest delivery
    const double before = c.offset_ms();
    t += 11'000'000;
    c.observe(t, t + diff + 3'000'000);  // a quicker packet: eased in, not taken at once
    CHECK(before - c.offset_ms() <= 0.1 + 1e-9);
    const double settled = c.offset_ms();
    t += 11'000'000;
    c.observe(t, t + diff + 80'000'000);  // a late packet doesn't move it
    CHECK(c.offset_ms() == settled);
    t += 11'000'000;
    CHECK(c.observe(t, t + 2 * diff));  // a jump of over 500 ms starts over
    CHECK(std::fabs(c.offset_ms() - 2000.0) < 1e-6);
}

static void test_processor_hybrid_pinch() {
    Config cfg;
    cfg.set("pinch_mode", "hybrid");
    cfg.set("dashboard_gesture", "0");
    Pose head, at{{0.2f, -0.3f, -0.4f}, {}};
    HandProcessor proc(Side::Right);
    proc.configure(cfg);
    auto frame = [&](int ms, float pinch, int gesture) {
        HandState h = make_synthetic_hand(Side::Right, at, {pinch, 0}, ms * 1'000'000LL);
        h.gesture = gesture;
        h.gesture_model = true;
        return proc.process(h, head);
    };
    frame(0, 0, 0);
    HandFrame f = frame(30, 1, 0);  // fingers together, but no PinchStart from the model (e.g. a swipe): no click
    CHECK((f.buttons & wire::kIndexPinch) == 0);
    CHECK(f.pinch[0] < 0.2f);
    frame(60, 0, 0);
    frame(90, 1, 6);  // with the model's PinchStart: clicks
    f = frame(120, 1, 0);
    CHECK((f.buttons & wire::kIndexPinch) != 0);
    CHECK(f.pinch[0] > 0.99f);
    f = frame(150, 0, 0);  // apart: ends by the rule
    CHECK((f.buttons & wire::kIndexPinch) == 0);

    // The middle pinch: clicks at its start (8), stays down while held, and its end (9) alone never clicks.
    auto middle = [&](int ms, bool closed, int gesture) {
        HandState h = make_synthetic_hand(Side::Right, at, {0, 0}, ms * 1'000'000LL);
        if (closed)
            for (int k = 0; k < 2; ++k)
                h.joints[static_cast<int>(Joint::MiddleTip) - k].pose.position = h.joints[static_cast<int>(Joint::ThumbTip) - k].pose.position;
        h.gesture = gesture;
        h.gesture_model = true;
        return (proc.process(h, head).buttons & wire::kMiddlePinch) != 0;
    };
    CHECK(!middle(1000, false, 0));
    CHECK(!middle(1030, true, 0));
    CHECK(!middle(1060, true, 9));
    CHECK(!middle(1090, false, 0));
    CHECK(middle(2000, true, 8));
    for (int ms = 2030; ms < 4000; ms += 30) CHECK(middle(ms, true, 0));
    CHECK(!middle(4000, false, 9));
}

static void test_processor_dashboard() {
    // Same pose as `fht_fakehand --mode dashboard`: left hand up, palm to the eyes, pinching.
    const float pi = 3.14159265f;
    Pose lp{{-0.05f, -0.12f, -0.35f}, aa({0, 1, -1}, pi)};
    Config cfg;
    HandProcessor proc(Side::Left);
    proc.configure(cfg);
    Pose head;
    bool system_seen = false, armed_seen = false, index_click_seen = false, recenter_seen = false;
    for (int i = 0; i < 120; ++i) {
        int64_t t = i * 11'111'111LL;
        float pinch = i < 20 || i >= 70 ? 0.0f : 1.0f;  // held ~0.55 s: the dashboard opens on letting go
        HandFrame f = proc.process(make_synthetic_hand(Side::Left, lp, {pinch, 0.1f}, t), head);
        system_seen |= (f.buttons & wire::kSystem) != 0;
        armed_seen |= (f.buttons & wire::kDashboardArmed) != 0;
        index_click_seen |= (f.buttons & wire::kIndexPinch) != 0;
        recenter_seen |= (f.gestures & wire::kRecenterHeld) != 0;
    }
    CHECK(armed_seen);
    CHECK(system_seen);
    CHECK(recenter_seen);      // held while pinching (SteamVR only recenters on its own 1 s long press)
    CHECK(!index_click_seen);  // the dashboard pinch must not also click the laser

    // Held ~1.5 s, then let go: the recenter button was held throughout, and no dashboard.
    HandProcessor proc3(Side::Left);
    proc3.configure(cfg);
    system_seen = false;
    bool recenter_end = false;
    for (int i = 0; i < 200; ++i) {
        int64_t t = i * 11'111'111LL;
        float pinch = i < 20 || i >= 180 ? 0.0f : 1.0f;
        HandFrame f = proc3.process(make_synthetic_hand(Side::Left, lp, {pinch, 0.1f}, t), head);
        system_seen |= (f.buttons & wire::kSystem) != 0;
        if (i == 175) recenter_end = (f.gestures & wire::kRecenterHeld) != 0;
        if (i == 199) CHECK((f.gestures & wire::kRecenterHeld) == 0);
    }
    CHECK(recenter_end);
    CHECK(!system_seen);

    // With Meta's gesture model running (hybrid pinch) but no "pinch start" from it, and the hand hidden for
    // 100 ms mid-hold, the dashboard still opens.
    HandProcessor proc2(Side::Left);
    proc2.configure(cfg);
    system_seen = false;
    for (int i = 0; i < 120; ++i) {
        int64_t t = i * 11'111'111LL;
        float pinch = i < 20 || i >= 80 ? 0.0f : 1.0f;
        HandState h = make_synthetic_hand(Side::Left, lp, {pinch, 0.1f}, t);
        h.gesture_model = true;
        if (i >= 24 && i < 33) h.tracked = false;
        system_seen |= (proc2.process(h, head).buttons & wire::kSystem) != 0;
    }
    CHECK(system_seen);
}

// Frame-set grouping on the Frame's real cadence: 4 cameras, scene/dark alternating 8.3 / 21.7 ms, camera clocks
// within ~0.3 ms of each other, one camera missing a frame.
static void test_frame_sets() {
    ExposureClassifier cls;
    FrameSetBuilder b(4);
    std::vector<FrameSet> sets;
    auto out = [&](const FrameSet& s) { sets.push_back(s); };
    int scene = 0, dark = 0;
    uint64_t token = 0;
    int64_t t = 1'000'000'000;
    for (int i = 0; i < 40; ++i) {
        bool is_scene_slot = i % 2 == 0;  // frame i is followed by 8.3 ms (scene) or 21.7 ms (dark)
        for (int cam = 0; cam < 4; ++cam) {
            if (i == 20 && cam == 3) continue;  // dropped frame
            int64_t ts = t + cam * 300'000;
            FrameKind k = cls.classify(cam, ts, is_scene_slot ? 80.0f : 4.0f);
            if (k == FrameKind::Dark) ++dark;
            if (k == FrameKind::Scene) {
                ++scene;
                b.add(SetMember{cam, ts, ++token}, out);
            }
        }
        t += is_scene_slot ? 8'333'333 : 21'666'667;
    }
    // Frame 0 is Unknown for every camera; scene frames are the even ones after it: 19 per camera, minus one drop.
    CHECK(scene == 19 * 4 - 1);
    CHECK(dark == 20 * 4);
    CHECK(b.full_sets() == 18);
    CHECK(b.partial_sets() == 1);
    for (auto& s : sets) {
        int64_t lo = s.members.front().timestamp_ns, hi = lo;
        for (auto& m : s.members) {
            lo = std::min(lo, m.timestamp_ns);
            hi = std::max(hi, m.timestamp_ns);
        }
        CHECK(hi - lo < 2'000'000);  // never mixes moments
    }
    // Uniform 30 ms (no dark frames) -> everything after the first frame is a scene frame.
    ExposureClassifier u;
    int us = 0;
    for (int i = 0; i < 10; ++i) us += u.classify(0, i * 30'000'000LL, 80.0f) == FrameKind::Scene;
    CHECK(us == 9);

    // Controller mode at a higher SLAM rate: cameras 0 and 1 give a scene frame every moment, camera 2 a scene frame
    // only every other moment (a controller frame in between). Each set is emitted as soon as its moment is complete
    // (not 20 ms later), and none counts as partial.
    FrameSetBuilder h(3);
    std::vector<std::pair<int64_t, int64_t>> emitted;  // (set time, newest frame seen when emitted)
    int64_t newest = 0;
    auto hout = [&](const FrameSet& s) { emitted.push_back({s.timestamp_ns, newest}); };
    for (int i = 0; i < 12; ++i) {
        int64_t ts = 2'000'000'000LL + i * 16'666'667LL;
        newest = ts;
        h.add(SetMember{0, ts, 1}, hout);
        h.add(SetMember{1, ts + 200'000, 2}, hout);
        newest = ts + 400'000;
        if (i % 2 == 0) h.add(SetMember{2, ts + 400'000, 3}, hout);
        else h.absent(2, ts + 400'000, hout);
    }
    CHECK(emitted.size() == 12);
    CHECK(h.partial_sets() == 6 && h.full_sets() == 6);  // 2 of 3 cameras: partial, but emitted at once
    for (auto& [st, when] : emitted) CHECK(when - st < 1'000'000);
    // Every camera on a controller frame at once (the Frame's normal mode): nothing emitted for that moment.
    FrameSetBuilder n(2);
    int got = 0;
    auto nout = [&](const FrameSet&) { ++got; };
    n.absent(0, 5'000'000'000LL, nout);
    n.absent(1, 5'000'200'000LL, nout);
    n.add(SetMember{0, 5'030'000'000LL, 1}, nout);
    n.add(SetMember{1, 5'030'200'000LL, 2}, nout);
    CHECK(got == 1);

    // The real pattern (Minty's dump, 2026-12-09, controller mode at 60): lower cameras 0 and 1 repeat controller,
    // scene, scene (8.4 / 8.4 / 16.7 ms), the upper camera 2 scene, controller (25.1 / 8.4). Its scene frame lines up
    // with one of the lower ones (both alignments tried). Once the rhythms are learnt, no set may wait for camera 2.
    for (int align = 0; align < 2; ++align) {
        FrameSetBuilder r(3);
        struct F { int64_t ts; int cam; bool scene; };
        std::vector<F> fs;
        const int64_t cyc = 33'400'000, base = 3'000'000'000LL;
        const int64_t up_s = align ? 8'400'000 : 25'100'000;  // which lower scene frame the upper one lines up with
        for (int c = 0; c < 40; ++c) {
            int64_t t0 = base + c * cyc;
            for (int cam = 0; cam < 2; ++cam) {
                fs.push_back({t0 + cam * 100'000, cam, false});
                fs.push_back({t0 + 8'400'000 + cam * 100'000, cam, true});
                fs.push_back({t0 + 25'100'000 + cam * 100'000, cam, true});
            }
            fs.push_back({t0 + up_s + 200'000, 2, true});
            fs.push_back({t0 + up_s + 8'400'000 + 200'000, 2, false});
        }
        std::sort(fs.begin(), fs.end(), [](const F& a, const F& b) { return a.ts < b.ts; });
        int64_t now = 0, worst = 0;
        int n = 0;
        auto rout = [&](const FrameSet& st) {
            if (st.timestamp_ns > base + 10 * cyc) worst = std::max(worst, now - st.timestamp_ns), ++n;
        };
        for (auto& f : fs) {
            now = f.ts;
            if (f.scene) r.add(SetMember{f.cam, f.ts, 1}, rout);
            else r.absent(f.cam, f.ts, rout);
        }
        CHECK(n >= 55);              // 60 sets a second: two per 33.4 ms cycle
        CHECK(worst < 1'000'000);    // each out within a millisecond of its last frame, not 20 ms later
    }
}

// The Frame's combo-mode PHY: one csiphy carries a slam and an upper camera (sink 0 -> source 1, sink 2 -> source 3).
// The walk from each video node must reach the right sensor, not just the first one on the PHY.
static void test_media_walk() {
    const uint32_t kSensor = 0x20001;  // MEDIA_ENT_F_CAM_SENSOR
    MediaGraph g;
    // entities: 1 slam sensor, 2 upper sensor, 3 csiphy0, 4 csid4, 5 csid2, 6 rdi(vfe4), 7 rdi(vfe2), 8 video13, 9 video6
    g.entities = {{1, {"og01a1b 4-0060", kSensor}}, {2, {"og0ve10 5-0060", kSensor}}, {3, {"msm_csiphy0", 0}},
                  {4, {"msm_csid4", 0}}, {5, {"msm_csid2", 0}}, {6, {"msm_vfe4_rdi0", 0}}, {7, {"msm_vfe2_rdi0", 0}},
                  {8, {"msm_vfe4_video0", 0}}, {9, {"msm_vfe2_video0", 0}}};
    uint32_t id = 100;
    auto pad = [&](uint32_t ent, uint32_t idx, bool sink) { g.pads[++id] = {ent, idx, sink}; return id; };
    uint32_t s1 = pad(1, 0, false), s2 = pad(2, 0, false);
    uint32_t p0 = pad(3, 0, true), p1 = pad(3, 1, false), p2 = pad(3, 2, true), p3 = pad(3, 3, false);
    uint32_t c4in = pad(4, 0, true), c4out = pad(4, 1, false), c2in = pad(5, 0, true), c2out = pad(5, 1, false);
    uint32_t r6in = pad(6, 0, true), r6out = pad(6, 1, false), r7in = pad(7, 0, true), r7out = pad(7, 1, false);
    uint32_t v8 = pad(8, 0, true), v9 = pad(9, 0, true);
    g.links = {{s1, p0, true}, {s2, p2, true}, {p1, c4in, true}, {p3, c2in, true}, {p1, c2in, false},
               {c4out, r6in, true}, {c2out, r7in, true}, {r6out, v8, true}, {r7out, v9, true}};
    CHECK(find_sensor(g, 8, kSensor) == 1);  // video13 -> slam_left
    CHECK(find_sensor(g, 9, kSensor) == 2);  // video6 -> upper_left (the bug: used to return the slam sensor)
    CHECK(sensor_role("og0ve10 5-0060") == "upper_left");
}

static void test_cpu_place() {
    // The Frame: SteamOS starts user programs on cpu0-4; 0-1 are little cores (capacity 216), 2-4 big (855).
    CHECK((fastest_cpus({{0, 216}, {1, 216}, {2, 855}, {3, 855}, {4, 855}}) == std::vector<int>{2, 3, 4}));
    CHECK((fastest_cpus({{2, 855}, {5, 803}, {7, 1024}}) == std::vector<int>{2, 5, 7}));  // 803 is within 3/4 of 1024
    CHECK((fastest_cpus({{0, 216}, {1, -1}, {2, 855}}) == std::vector<int>{0, 1, 2}));   // unknown: don't guess
    CHECK((parse_cpu_list("2-4,7") == std::vector<int>{2, 3, 4, 7}));
    CHECK((parse_cpu_list(" 7, 2-3 ") == std::vector<int>{2, 3, 7}));
    CHECK(parse_cpu_list("auto").empty());
    CHECK(parse_cpu_list("4-2").empty());
    CHECK(parse_cpu_list("2,").empty());
    CHECK(format_cpu_list({0, 2, 3, 4, 7}) == "0,2-4,7");
}

static void test_json() {
    json::Value v;
    std::string err;
    CHECK(json::parse(R"({"a": [1, 2.5e1, -3], "b": {"c": "x\"y"}, "t": true, "n": null})", v, err));
    CHECK(v["a"].size() == 3 && v["a"][1].number() == 25.0 && v["a"][2].number() == -3.0);
    CHECK(v["b"]["c"].string() == "x\"y");
    CHECK(v["t"].b && v["n"].type == json::Value::Type::Null);
    CHECK(v["missing"]["deeper"][3].number(7) == 7);  // missing lookups are safe
    CHECK(!json::parse("{\"a\": [1, 2}", v, err) && !err.empty());
    CHECK(!json::parse("[1] x", v, err));
}

static void test_kb4() {
    KB4 m;
    m.fx = 330; m.fy = 329; m.cx = 528; m.cy = 508;
    m.k[0] = 0.032; m.k[1] = -0.0086; m.k[2] = -0.0034; m.k[3] = -0.00013;
    double worst = 0;
    for (double th = 0; th < 1.48; th += 0.1)
        for (double ph = 0; ph < 6.28; ph += 0.7) {
            Vec3 ray{static_cast<float>(std::sin(th) * std::cos(ph)), static_cast<float>(std::sin(th) * std::sin(ph)),
                     static_cast<float>(std::cos(th))};
            double u, v;
            CHECK(m.project(ray * 0.5f, u, v));
            Vec3 back = m.unproject(u, v);
            worst = std::fmax(worst, length(back - ray));
        }
    CHECK(worst < 1e-5);
    double u, v;
    CHECK(m.project({0, 0, 1}, u, v) && std::fabs(u - 528) < 1e-9 && std::fabs(v - 508) < 1e-9);
}

static void test_frame_calibration() {
    FrameCalibration cal;
    std::string err;
    bool ok = load_frame_calibration(FHT_TEST_DATA "/xrservice_sample.json", "/nonexistent.json", cal, err);
    CHECK(ok);
    if (!ok) { std::printf("  %s\n", err.c_str()); return; }
    CHECK(cal.head_source == "CAD block" && cal.device_serial == "TESTSERIAL");
    CHECK(cal.cameras.size() == 2);
    const FrameCamera* r = cal.find("slam_right");
    const FrameCamera* l = cal.find("slam_left");
    CHECK(r && l && r->kb4.fx == 300 && l->width == 1000);
    if (!r || !l) return;
    // CAD x is head-left (head plus_x = CAD -x), CAD z is head-forward (head plus_z = CAD -z), y shared.
    // cameras[0] sits at CAD (-50, -20, 40) mm -> head (+0.05, -0.02, -0.04) m: right, low, in front.
    Vec3 pr = r->head_from_camera.position, pl = l->head_from_camera.position;
    CHECK_NEAR(pr.x, 0.05f, 1e-5f); CHECK_NEAR(pr.y, -0.02f, 1e-5f); CHECK_NEAR(pr.z, -0.04f, 1e-5f);
    // slam_left is 100 mm along camera 0's +x (CAD +x = head left).
    CHECK_NEAR(pl.x, -0.05f, 1e-5f); CHECK_NEAR(pl.z, -0.04f, 1e-5f);
    // Camera +z (optical axis) = CAD +z = head forward (-Z).
    Vec3 axis = rotate(r->head_from_camera.orientation, {0, 0, 1});
    CHECK_NEAR(axis.z, -1.0f, 1e-5f);
    // Composition helpers: inverse undoes the pose.
    Pose p = r->head_from_camera * inverse(r->head_from_camera);
    CHECK(length(p.position) < 1e-6f && std::fabs(std::fabs(p.orientation.w) - 1) < 1e-6f);
}

// MediaPipe 21 <-> OpenXR 26, and 3D placement from one or two views.
static void test_mediapipe_fusion() {
    for (Side side : {Side::Left, Side::Right}) {
        HandState truth = make_synthetic_hand(side, Pose{{0.1f, -0.2f, -0.35f}, {}}, SyntheticPose{0.3f, 0.2f}, 0);
        auto mp21 = mediapipe::from_openxr(truth);
        mediapipe::Hand3D h;
        h.right = side == Side::Right;
        h.presence = 0.9f;
        h.joints = mp21;
        HandState back = mediapipe::to_openxr(h, 5);
        CHECK(back.side == side && back.tracked && back.timestamp_ns == 5);
        CHECK(distance(back.pos(Joint::IndexTip), truth.pos(Joint::IndexTip)) < 1e-6f);
        CHECK(distance(back.pos(Joint::ThumbTip), truth.pos(Joint::ThumbTip)) < 1e-6f);
        // Finger joint orientations match the synthetic hand's (same convention: -Z along bone, +Y dorsal).
        float worst = 0;
        for (Joint j : {Joint::IndexProximal, Joint::MiddleProximal, Joint::RingIntermediate, Joint::Wrist}) {
            Vec3 ya = rotate(back.rot(j), {0, 1, 0}), yb = rotate(truth.rot(j), {0, 1, 0});
            Vec3 za = rotate(back.rot(j), {0, 0, -1}), zb = rotate(truth.rot(j), {0, 0, -1});
            if (j == Joint::Wrist) zb = {0, 0, -1}, yb = {0, 1, 0};  // synthetic wrist is identity
            worst = std::max(worst, std::max(length(ya - yb), length(za - zb)));
        }
        CHECK(worst < 0.2f);  // within ~11 degrees (metacarpal interpolation, wrist from the middle finger)
    }
    // Place a known hand from rays: two cameras -> triangulation; one camera + exact shape -> exact.
    HandState truth = make_synthetic_hand(Side::Right, Pose{{0.05f, -0.25f, -0.4f}, {}}, SyntheticPose{0.2f, 0.1f}, 0);
    auto P = mediapipe::from_openxr(truth);
    std::vector<mediapipe::CameraHand> views;
    for (float x : {-0.053f, 0.053f}) {
        mediapipe::CameraHand v;
        v.camera = x < 0 ? 1 : 0;
        v.right = true;
        v.presence = 0.9f;
        v.origin = {x, -0.02f, -0.04f};
        for (int i = 0; i < mediapipe::kMpJoints; ++i) {
            v.rays[i] = normalize(P[i] - v.origin);
            v.shape[i] = P[i] - P[0] + Vec3{0.3f, 0.3f, 0.3f};  // any origin
        }
        views.push_back(v);
    }
    auto mono = mediapipe::place_mono(views[0]);
    CHECK(distance(mono[8], P[8]) < 1e-4f);
    auto fused = mediapipe::fuse(views);
    CHECK(fused.size() == 1 && fused[0].right && fused[0].cameras == 2);
    if (!fused.empty()) {
        float worst = 0;
        for (int i = 0; i < mediapipe::kMpJoints; ++i) worst = std::max(worst, distance(fused[0].joints[i], P[i]));
        CHECK(worst < 1e-4f);
    }
    // Cameras disagreeing on left/right for the same hand: still one hand.
    views[1].right = false;
    CHECK(mediapipe::fuse(views).size() == 1);
    // A second hand 30 cm to the left, seen by one camera: two hands, one each side.
    views[1].right = false;
    for (int i = 0; i < mediapipe::kMpJoints; ++i) views[1].rays[i] = normalize(P[i] + Vec3{-0.3f, 0, 0} - views[1].origin);
    auto two = mediapipe::fuse(views);
    CHECK(two.size() == 2 && !two[0].right && two[1].right);
    CHECK(two.size() == 2 && two[0].joints[0].x < two[1].joints[0].x);
    // A followed hand keeps its side even when every camera now says the other side.
    {
        auto one = views;
        one.resize(1);
        one[0].right = false;
        one[0].right_score = 0.05f;
        mediapipe::FusePrevious prev;
        prev.valid[1] = true;
        prev.wrist[1] = P[0];
        auto kept = mediapipe::fuse(one, 0.12f, &prev);
        CHECK(kept.size() == 1 && kept[0].right);
        CHECK(mediapipe::fuse(one).size() == 1 && !mediapipe::fuse(one)[0].right);
    }
    // Rigid fit recovers a known rotation + translation.
    {
        Pose truth_pose{{0.1f, -0.2f, -0.3f}, Quat{0.923381f, 0.205196f, -0.307794f, 0.102598f}};
        std::array<Vec3, mediapipe::kMpJoints> a, b;
        std::array<float, mediapipe::kMpJoints> w;
        for (int i = 0; i < mediapipe::kMpJoints; ++i) {
            a[i] = P[i] - P[0];
            b[i] = transform(truth_pose, a[i]);
            w[i] = 1;
        }
        Pose fit = mediapipe::fit_rigid(a, b, w);
        float worst = 0;
        for (int i = 0; i < mediapipe::kMpJoints; ++i) worst = std::max(worst, distance(transform(fit, a[i]), b[i]));
        CHECK(worst < 1e-4f);
    }
}

// UmeTrack geometry that doesn't need Meta's data files (the port is checked against their Python by
// tools/fht_umetrack_check).
static void test_umetrack_geometry() {
    using namespace umetrack;
    // Inverse of a transform with a mirror.
    Mat4 a = Mat4::scale(-1, 1, 1) * Mat4::from_pose({{0.1f, 0.2f, -0.3f}, {0.9238795f, 0, 0.3826834f, 0}});
    Mat4 id = a * a.inverse();
    double worst = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) worst = std::max(worst, std::fabs(id.m[i][j] - (i == j ? 1.0 : 0.0)));
    CHECK(worst < 1e-9);
    CHECK(a.det3() < 0);
    // Procrustes recovers a rotation + translation.
    Vec3 from[5] = {{0, 0, 0}, {0.1f, 0, 0}, {0, 0.1f, 0}, {0, 0, 0.1f}, {0.05f, 0.02f, -0.03f}}, to[5];
    Mat4 truth = Mat4::from_pose({{0.3f, -0.1f, 0.2f}, {0.7071068f, 0.7071068f, 0, 0}});
    for (int i = 0; i < 5; ++i) to[i] = truth.apply(from[i]);
    Mat4 fit = procrustes(from, to, 5);
    worst = 0;
    for (int i = 0; i < 5; ++i) worst = std::max(worst, double(distance(fit.apply(from[i]), to[i])));
    CHECK(worst < 1e-5);
    // A crop from a camera looking down -z of the head (+y up), points ahead: all points inside, head-up is up.
    SourceCamera cam;
    cam.index = 0;
    cam.head_from_camera = Mat4::from_pose({{0, 0, 0}, {0, 1, 0, 0}});  // 180 deg about x: looks down -z, image down = head down
    Vec3 pts[4] = {{-0.05f, -0.2f, -0.4f}, {0.05f, -0.15f, -0.45f}, {0.0f, -0.25f, -0.35f}, {0.02f, -0.1f, -0.42f}};
    for (bool mirror : {false, true}) {
        CropCamera c;
        CHECK(make_crop(cam, pts, 4, mirror, {0, 1, 0}, 0.95f, c));
        for (const Vec3& p : pts) {
            Vec3 e = c.world_to_eye.apply(p);
            float u = float(c.f * e.x / e.z + c.c), v = float(c.f * e.y / e.z + c.c);
            CHECK(e.z > 0 && u >= 0 && v >= 0 && u <= kCropSize - 1 && v <= kCropSize - 1);
        }
        Vec3 up = c.world_to_eye.rotate({0, 1, 0});
        CHECK(up.y < -0.9f);  // head up points to the top of the crop (-y)
        CHECK(mirror == (c.world_to_eye.det3() < 0));
    }
    // MediaPipe order: wrist first, thumb base second, tips at 4/8/12/16/20.
    std::array<Vec3, kLandmarks> u{};
    for (int i = 0; i < kLandmarks; ++i) u[i] = {float(i), 0, 0};
    auto mp = to_mediapipe_order(u, {99, 0, 0});
    CHECK(mp[0].x == 5 && mp[1].x == 99 && mp[4].x == 0 && mp[8].x == 1 && mp[12].x == 2 && mp[16].x == 3 && mp[20].x == 4);
    CHECK(mp[5].x == 8 && mp[9].x == 11 && mp[13].x == 14 && mp[17].x == 17);
}

// Scene / dark sorting by brightness (2026-11-30). A stream of the Frame's pairs: scene frame, 8.3 ms, dark frame,
// 21.7 ms. `swap_at`: from that pair on, the normal exposure sits in the other place of the pair. `drop`: frames lost.
struct ExpoRun {
    int scene_bright = 0, scene_dark = 0, dark_bright = 0, dark_dark = 0, unknown = 0;
};
static ExpoRun run_exposure(ExposureClassifier& c, int pairs, int swap_at, const std::function<bool(int)>& drop,
                            float bright = 80, float dim = 4, int from = 0, int64_t* t_io = nullptr) {
    ExpoRun r;
    int64_t t = t_io ? *t_io : 1'000'000'000;
    for (int i = 0; i < pairs * 2; ++i) {
        bool first = i % 2 == 0;                         // first of its pair (after the long gap)
        bool is_bright = (i / 2 >= swap_at) ? !first : first;
        int64_t ts = t;
        t += first ? 8'333'333 : 21'666'667;
        if (drop(i)) continue;
        FrameKind k = c.classify(0, ts, is_bright ? bright : dim);
        if (i < from) continue;
        if (k == FrameKind::Unknown) ++r.unknown;
        else if (k == FrameKind::Scene) (is_bright ? r.scene_bright : r.scene_dark)++;
        else (is_bright ? r.dark_bright : r.dark_dark)++;
    }
    if (t_io) *t_io = t;
    return r;
}

static void test_exposure_sorting() {
    auto none = [](int) { return false; };
    {  // Every frame right from the second one: no rhythm to learn (Minty's log: ~10 s of wrong sorting at a start).
        ExposureClassifier c;
        ExpoRun r = run_exposure(c, 100, 1 << 30, none);
        CHECK(r.unknown == 1 && r.scene_dark == 0 && r.dark_bright == 0);
        CHECK(r.scene_bright == 99 && r.dark_dark == 100);  // the very first frame is Unknown
    }
    {  // The camera swaps its beats mid-stream (a tester's headset, every 20-40 s): not one frame wrong, one swap.
        ExposureClassifier c;
        ExpoRun r = run_exposure(c, 400, 200, none);
        CHECK(r.scene_dark == 0 && r.dark_bright == 0);
        CHECK(r.scene_bright == 399);
        CHECK(c.swaps() == 1);
    }
    {  // Frames dropped anywhere (two of a kind in a row), the start included: still every frame right.
        for (int seed = 0; seed < 8; ++seed) {
            ExposureClassifier c;
            unsigned x = 12345u + seed * 977u;
            auto drop = [&](int i) {
                x = x * 1103515245u + 12345u;
                return i == seed || (x >> 16) % 7 == 0;
            };
            ExpoRun r = run_exposure(c, 300, 150, drop);
            CHECK(r.scene_dark == 0 && r.dark_bright == 0);
            CHECK(r.scene_bright > 200);
        }
    }
    {  // Dim room: the two kinds closer together (but still 3x apart) sort the same.
        ExposureClassifier c;
        ExpoRun r = run_exposure(c, 100, 50, none, 14, 3);
        CHECK(r.scene_dark == 0 && r.dark_bright == 0 && r.scene_bright == 99);
    }
    {  // Lights off (no contrast): within about a second timing takes over, one scene frame per pair (the one after
       // the long gap); nothing breaks, and the light coming back sorts by brightness again at once.
        ExposureClassifier c;
        int64_t t = 1'000'000'000;
        run_exposure(c, 50, 1 << 30, none, 80, 4, 0, &t);
        ExpoRun off = run_exposure(c, 100, 1 << 30, none, 4, 3, 80, &t);  // judged after ~1.2 s of darkness
        CHECK(off.scene_bright + off.scene_dark == 60 && off.dark_bright + off.dark_dark == 60);
        CHECK(off.scene_bright == 60);  // the first of each pair, as timing says
        ExpoRun on = run_exposure(c, 50, 25, none, 80, 4, 1, &t);
        CHECK(on.scene_dark == 0 && on.dark_bright == 0 && on.scene_bright == 49);
    }
    {  // Fast camera mode (XRService SLAM-only, 2026-12-07): even 11.1 ms, one brightness. Steady after 12 even gaps,
       // then every frame is a scene frame, dropped frames included; dark frames coming back end it at once.
        ExposureClassifier c;
        int64_t t = 1'000'000'000;
        int sc = 0, dk = 0, late_dark = 0;
        for (int i = 0; i < 300; ++i, t += 11'111'111) {
            if (i % 37 == 20 || i == 150 || i == 151) continue;  // drops, two in a row once
            FrameKind k = c.classify(0, t, 70.0f + (i % 5));
            sc += k == FrameKind::Scene;
            dk += k == FrameKind::Dark;
            if (i > 20 && k != FrameKind::Scene) ++late_dark;
        }
        CHECK(c.steady(0));
        CHECK(late_dark == 0);
        CHECK(sc > 270);
        CHECK(c.swaps() == 0);
        // The controllers' frames come back: the first contrast call ends steady and the pairs sort as before.
        ExpoRun r = run_exposure(c, 50, 1 << 30, none, 80, 4, 2, &t);
        CHECK(!c.steady(0));
        CHECK(r.scene_dark == 0 && r.dark_bright == 0 && r.scene_bright >= 48);
        // 45 Hz (22.2 ms) is steady too.
        ExposureClassifier h;
        int hs = 0;
        for (int i = 0; i < 60; ++i) hs += h.classify(0, i * 22'222'222LL, 60.0f) == FrameKind::Scene;
        CHECK(h.steady(0) && hs == 59);
    }
    {  // Pairs in a dark room (no contrast, uneven gaps) never turn steady: still one scene frame per pair.
        ExposureClassifier c;
        int64_t t = 1'000'000'000;
        ExpoRun off = run_exposure(c, 200, 1 << 30, none, 4, 3, 0, &t);
        CHECK(!c.steady(0));
        CHECK(off.scene_bright + off.scene_dark <= 201 && off.dark_bright + off.dark_dark >= 190);
    }
    {  // A camera's clock jumping back (re-aligned after sleep) doesn't matter to brightness.
        ExposureClassifier c;
        int64_t t = 6'000'000'000;
        run_exposure(c, 20, 1 << 30, none, 80, 4, 0, &t);
        t -= 5'000'000'000;
        ExpoRun r = run_exposure(c, 20, 1 << 30, none, 80, 4, 0, &t);
        CHECK(r.scene_dark == 0 && r.dark_bright == 0 && r.scene_bright == 20);
    }
}

// umetrack_thumb_scale: the thumb shrinks towards its base, nothing else moves.
static void test_thumb_scale() {
    using namespace fht::umetrack;
    HandSkeleton sk;
    for (auto& ax : sk.axes) ax = {0, 0, 1};
    for (int j = 0; j < 4; ++j) sk.rest[j] = {0.02f + 0.02f * j, 0, 0};      // thumb joints along x from its base
    for (int j = 4; j < 20; ++j) sk.rest[j] = {0.06f + 0.01f * (j % 4), 0.02f, 0};
    for (auto& bi : sk.bone_index) bi = {-1, -1, -1};
    sk.landmark_rest[0] = {0.10f, 0, 0};       // thumb tip, on the thumb's last bone (frame 4)
    sk.bone_index[0] = {4, -1, -1};
    sk.bone_weight[0] = {1, 0, 0};
    sk.landmark_rest[1] = {0.15f, 0.02f, 0};   // index tip (frame 7)
    sk.bone_index[1] = {7, -1, -1};
    sk.bone_weight[1] = {1, 0, 0};
    std::array<float, kJoints> zero{};
    auto a = sk.skin(zero, Mat4{}), b = sk.with_thumb(0.5f).skin(zero, Mat4{});
    CHECK(std::fabs(a[0].x - 0.10f) < 1e-5f && std::fabs(b[0].x - 0.06f) < 1e-5f);  // 8 cm from the base -> 4 cm
    CHECK(distance(a[1], b[1]) < 1e-6f);
    CHECK(distance(sk.with_thumb(1.0f).skin(zero, Mat4{})[0], a[0]) < 1e-6f);
    // Per digit: the index (joints 4-7 from its knuckle at x = 0.06) 1.5x leaves the thumb alone.
    auto c = sk.with_digits({1, 1.5f, 1, 1, 1}).skin(zero, Mat4{});
    CHECK(distance(c[0], a[0]) < 1e-6f);
    CHECK(std::fabs(c[1].x - (0.06f + 0.09f * 1.5f)) < 1e-5f);  // index tip 9 cm past its knuckle -> 13.5 cm
    // The surface keyboard's points skin and stretch the same way (index tip point = index tip landmark).
    CHECK(sk.skin_keyboard(zero, Mat4{})[3].x == 0);  // none in this skeleton: zeros
    sk.has_keyboard_points = true;
    for (auto& bi : sk.kb_bone_index) bi = {-1, -1, -1};
    sk.kb_rest[3] = sk.landmark_rest[1];
    sk.kb_bone_index[3] = {7, -1, -1};
    sk.kb_bone_weight[3] = {1, 0, 0};
    CHECK(distance(sk.with_digits({1, 1.5f, 1, 1, 1}).skin_keyboard(zero, Mat4{})[3], c[1]) < 1e-6f);
    CHECK(distance(sk.scaled(2).skin_keyboard(zero, Mat4{})[3], sk.scaled(2).skin(zero, Mat4{})[1]) < 1e-6f);
}

static void test_velocity_one_euro() {
    PoweredOneEuroParams<float> rp = kPointerPosition;
    // Still hand with 2 mm noise at 30 Hz: the output moves far less than the input.
    VelocityOneEuroVec3 f(rp);
    uint32_t seed = 7;
    auto noise = [&] { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) / 16777216.0f - 0.5f) * 0.004f; };
    float in_var = 0, out_var = 0;
    Vec3 prev_out{};
    for (int i = 0; i < 300; ++i) {
        Vec3 x{noise(), noise(), noise()};
        Vec3 y = f.filter(x, int64_t(i) * 33'333'333);
        if (i > 30) { in_var += dot(x, x); out_var += dot(y - prev_out, y - prev_out); }
        prev_out = y;
    }
    CHECK(out_var < in_var * 0.1f);
    // A steady 1 m/s sweep is followed closely (the cutoff opens up with speed).
    f.reset();
    Vec3 y{};
    for (int i = 0; i < 60; ++i) y = f.filter({i * 0.0333f, 0, 0}, int64_t(i) * 33'333'333);
    CHECK(std::fabs(y.x - 59 * 0.0333f) < 0.03f);
    // Rotations: settle on a held rotation, and follow a steady turn.
    VelocityOneEuroQuat q(kPointerRotation);
    Quat target = aa({0, 1, 0}, 1.0f), out{};
    for (int i = 0; i < 300; ++i) out = q.filter(i == 0 ? Quat{} : target, int64_t(i) * 33'333'333);
    CHECK(std::fabs(out.w * target.w + out.x * target.x + out.y * target.y + out.z * target.z) > 0.999f);
    q.reset();
    for (int i = 0; i < 60; ++i) out = q.filter(aa({0, 1, 0}, i * 0.1f), int64_t(i) * 33'333'333);  // 3 rad/s
    Quat want = aa({0, 1, 0}, 5.9f);
    CHECK(std::fabs(out.w * want.w + out.x * want.x + out.y * want.y + out.z * want.z) > 0.99f);
}

static void test_one_euro_quat() {
    OneEuroQuat f({4.0f, 0.5f, 1.0f});
    Quat a{1, 0, 0, 0};
    float h = 0.5f * 1.0f;  // 60 degrees about y
    Quat b{std::cos(h), 0, std::sin(h), 0};
    int64_t t = 0;
    f.filter(a, t);
    Quat q{};
    for (int i = 1; i <= 90; ++i) q = f.filter(i % 2 ? b : Quat{-b.w, -b.x, -b.y, -b.z}, t += 11'000'000);  // sign flips
    float d = std::fabs(q.w * b.w + q.x * b.x + q.y * b.y + q.z * b.z);
    CHECK(d > 0.9999f);  // settled on b despite the sign flips
    float n = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    CHECK(std::fabs(n - 1) < 1e-4f);
}

static void test_clock_map() {
    // PC clock 1000 s behind ours; network 3-9 ms, fastest 3 ms. Mapped time = sender time + 1000 s + 3 ms.
    ClockMap c;
    const int64_t off = 1'000'000'000'000;
    int64_t t = 0, last = 0;
    for (int i = 0; i < 900; ++i) {
        t = i * 11'000'000LL;
        int64_t net = 3'000'000 + (i * 7919 % 7) * 1'000'000;
        last = c.map(t, t + off + net);
    }
    CHECK(std::llabs(last - (t + off + 3'000'000)) < 100'000);
    CHECK(!c.same_clock());
    // Sender restarts with a different clock: follows at once.
    int64_t r = c.map(5, 5 + 2'000'000'000'000);
    CHECK(r == 5 + 2'000'000'000'000);
    // Same machine: offset ~0.
    ClockMap s;
    for (int i = 0; i < 50; ++i) s.map(i * 11'000'000LL, i * 11'000'000LL + 40'000);
    CHECK(s.same_clock());
}

// Picking our own PC when several announce themselves: open connections from /proc/net, and when to switch.
// Both index fingers pinched together (passthrough): together + held 1/3 s fires once; one after the other, moving,
// or too short doesn't; it fires again only after a hand lets go.
static void test_two_hand_pinch() {
    using fht::TwoHandPinch;
    const int64_t ms = 1000000;
    Vec3 L{-0.2f, -0.2f, -0.4f}, R{0.2f, -0.2f, -0.4f};
    auto run = [&](TwoHandPinch& g, int64_t t0, int64_t t1, bool lp, bool rp, Vec3 lw, Vec3 rw) {
        int fired = 0;
        for (int64_t t = t0; t < t1; t += 11 * ms) fired += g.update(t, lp, lw, rp, rw);
        return fired;
    };
    TwoHandPinch g;
    CHECK(run(g, 0, 300 * ms, true, true, L, R) == 0);          // not yet (1/3 s)
    CHECK(g.engaged());                                          // but the dashboard gesture stands down already
    CHECK(run(g, 300 * ms, 1000 * ms, true, true, L, R) == 1);  // fires once while held
    CHECK(g.engaged());                                            // still, after firing, until a hand lets go
    CHECK(run(g, 1000 * ms, 1100 * ms, false, true, L, R) == 0);  // left lets go
    CHECK(!g.engaged());
    CHECK(run(g, 1100 * ms, 1600 * ms, true, true, L, R) == 0);   // left again, 1.1 s after the right: a hold, not this
    CHECK(!g.engaged());                                           // ... so the dashboard gesture works as usual
    TwoHandPinch h;
    CHECK(run(h, 0, 100 * ms, false, true, L, R) == 0);
    CHECK(run(h, 100 * ms, 900 * ms, true, true, L, R) == 1);  // 100 ms apart: together enough
    TwoHandPinch m;
    int fired = 0;
    for (int64_t t = 0; t < 900 * ms; t += 11 * ms)  // pulling both hands apart while pinching (a grab): no
        fired += m.update(t, true, Vec3{L.x - float(t) / ms * 0.0003f, L.y, L.z}, true, R);
    CHECK(fired == 0);
    TwoHandPinch off(fht::TwoHandPinchSettings{false});
    CHECK(run(off, 0, 900 * ms, true, true, L, R) == 0);
}

static void test_pick_pc() {
    const std::string tcp =
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 1\n"
        "   1: 3201A8C0:9C40 1401A8C0:698C 01 00000000:00000000 00:00000000 00000000  1000        0 2\n"
        "   2: 3201A8C0:9C41 0100007F:1F90 01 00000000:00000000 00:00000000 00000000  1000        0 3\n";
    const std::string tcp6 =
        "  sl  local_address                         remote_address                        st\n"
        "   0: 0000000000000000FFFF00003201A8C0:9C42 0000000000000000FFFF00001E01A8C0:698C 01\n"
        "   1: 00000000000000000000000001000000:0016 00000000000000000000000000000000:0000 0A\n";
    auto a = fht::peers_from_proc_net(tcp);
    CHECK(a.size() == 1 && a[0] == (192u << 24 | 168u << 16 | 1u << 8 | 20u));  // 192.168.1.20; not 0.0.0.0, 127.x
    auto b = fht::peers_from_proc_net(tcp6);
    CHECK(b.size() == 1 && b[0] == (192u << 24 | 168u << 16 | 1u << 8 | 30u));  // IPv4-mapped; real IPv6 skipped
    using fht::HeadFeed;
    CHECK(HeadFeed::switch_pc(0, false, 5, false, false));   // none yet: take it
    CHECK(HeadFeed::switch_pc(5, true, 5, true, true));      // same PC
    CHECK(!HeadFeed::switch_pc(5, true, 6, false, false));   // ours still announcing: stay
    CHECK(!HeadFeed::switch_pc(5, true, 6, true, true));     // connected to both: stay
    CHECK(HeadFeed::switch_pc(5, true, 6, false, true));     // we stream from the other one
    CHECK(HeadFeed::switch_pc(5, false, 6, true, false));    // ours went quiet
}

static void test_head_history() {
    HeadHistory h;
    Pose none;
    CHECK(!h.at(0, none));
    h.add(1'000'000'000, {{0, 0, 0}, {1, 0, 0, 0}});
    h.add(1'010'000'000, {{1, 0, 0}, {0.70710678f, 0, 0.70710678f, 0}});  // +90 deg yaw
    Pose mid;
    CHECK(h.at(1'005'000'000, mid));
    CHECK(std::fabs(mid.position.x - 0.5f) < 1e-4f);
    Vec3 fwd = rotate(mid.orientation, {0, 0, -1});  // 45 deg between -Z and -X
    CHECK(std::fabs(fwd.x + 0.7071f) < 1e-3f && std::fabs(fwd.z + 0.7071f) < 1e-3f);
    CHECK(h.at(1'020'000'000, mid));    // just after the newest: hold it
    CHECK(!h.at(1'200'000'000, mid));   // too long after: no pose
}

static void test_controller_handover() {
    using namespace std::chrono_literals;
    auto t = HandoverClock::time_point{} + 100s;
    HeldDetector d;  // defaults: 0.15 m, 0.1 m/s, 1.5 s release, rests 2 mm / 1 deg for 0.4 s
    Vec3 ctl{0, 1, 0}, still{}, fast{0.5f, 0, 0};
    CHECK(!d.update(t, true, ctl, still, true, Vec3{0.5f, 1, 0}));        // palm far from the controller
    CHECK(d.update(t, true, ctl, still, true, Vec3{0.05f, 1, 0}));        // palm on it: held
    CHECK(d.update(t + 1s, true, ctl, still, true, Vec3{0.5f, 1, 0}));    // seen away for 1 s: still held
    CHECK(!d.update(t + 3s, true, ctl, still, true, Vec3{0.5f, 1, 0}));   // lying still, hand away: put down
    CHECK(d.update(t + 4s, true, ctl, fast, false, {}));                   // hand not seen, controller moving: held
    // Held, hand not seen (the tracker pauses it): stays held while the controller moves even slightly...
    for (int i = 1; i <= 30; ++i)
        CHECK(d.update(t + 4s + i * 100ms, true, Vec3{0.003f * (i % 2), 1, 0}, still, false, {}));
    // ...and once it lies still it isn't released on that alone (held very still while aiming, a tester's game
    // flipped to the hands, 2026-12-01): the tracker looks for the hand (from 0.4 s of rest). With no hand seen it
    // stays held (a hand around a controller is rarely found: Portal 2, 2026-12-06), unless rest_no_hand_ms is set.
    // (Updated every 100 ms, as the driver does.)
    auto run = [&](HeldDetector& h, std::chrono::milliseconds from, std::chrono::milliseconds to, bool seen, Vec3 palm) {
        bool held = false;
        for (auto at = from; at <= to; at += 100ms) held = h.update(t + at, true, ctl, still, seen, palm);
        return held;
    };
    CHECK(run(d, 7100ms, 7300ms, false, {}) && !d.looking());
    CHECK(run(d, 7400ms, 9s, false, {}) && d.looking());
    CHECK(run(d, 9100ms, 30s, false, {}));  // held still for 23 s, hand never seen: still held
    {
        HeldSettings hs;
        hs.rest_no_hand_ms = 4000;
        HeldDetector o;
        o.set(hs);
        CHECK(o.update(t, true, ctl, still, true, Vec3{0.05f, 1, 0}));
        CHECK(run(o, 100ms, 3900ms, false, {}));     // rest_no_hand_ms = 4000: held through 4 s of rest...
        CHECK(!run(o, 4000ms, 4300ms, false, {}));   // ...then put down with no hand seen
    }
    CHECK(!d.update(t + 33s, false, ctl, fast, true, ctl));                // no controller: never held
    // Resting and looking: the hand found at the controller keeps it held; found away from it, put down.
    HeldDetector r;
    CHECK(r.update(t, true, ctl, still, true, Vec3{0.05f, 1, 0}));
    CHECK(run(r, 100ms, 2s, false, {}) && r.looking());
    CHECK(run(r, 2100ms, 12s, true, Vec3{0.05f, 1, 0}));  // still holding it, very still, for 10 s
    CHECK(run(r, 12100ms, 12300ms, true, Vec3{0.5f, 1, 0}));  // hand seen away...
    CHECK(!run(r, 12400ms, 12500ms, true, Vec3{0.5f, 1, 0}));  // ...for 0.3 s: put down
    CHECK(std::strncmp(r.why(), "the hand was seen away from it, after 12.", 41) == 0);  // logged with the rest time
    // A held controller in use stays held with a hand seen elsewhere (a false find, the other hand): a tester's
    // held controller flipped to "put down" 13 times in 3 minutes on that (2026-11-30).
    HeldDetector e;
    CHECK(e.update(t, true, ctl, still, true, Vec3{0.05f, 1, 0}));
    for (int i = 1; i <= 50; ++i)
        CHECK(e.update(t + i * 100ms, true, Vec3{0.004f * (i % 2), 1, 0}, still, true, Vec3{0.6f, 1, 0}));
}

static void test_tracking_model() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "fht_test_models";
    fs::remove_all(dir);
    fs::create_directories(dir);
    auto touch = [&](const char* n) { std::ofstream(dir / n) << "x"; };
    auto pick = [&](const std::string& choice, const std::string& extra, std::string* model = nullptr,
                    std::string* finder = nullptr) {
        Config c;
        c.parse("umetrack_models = " + dir.string() + "\n" + extra);
        bool meta = select_tracking_model(choice, c);
        if (model) *model = c.get_string("umetrack_model", "");
        if (finder) *finder = c.get_string("mediapipe_hand_finder", "");
        return meta;
    };
    std::string m, f;
    CHECK(!pick("auto", ""));  // nothing installed
    touch("umetrack_hand_model.json");       // UmeTrack as the installer puts it (its own skeleton name)
    touch("umetrack_1view_int8.onnx");
    touch("umetrack_2view_int8.onnx");
    CHECK(!pick("auto", "", &m, &f) && m == "int8" && f == "palm");
    touch("fwdpe_1view_int8.onnx");
    touch("fwdpe_2view_int8.onnx");
    CHECK(!pick("auto", "", &m) && m == "int8");  // Meta's models without Meta's hand: not Meta
    touch("hand_model.json");
    CHECK(pick("auto", "", &m, &f) && m == "meta_int8" && f.empty());
    CHECK(!pick("umetrack", "", &m) && m == "int8");                       // asked for UmeTrack
    CHECK(!pick("umetrack", "umetrack_model = int8_fine\n", &m) && m == "int8_fine");
    CHECK(pick("umetrack", "umetrack_model = meta_int8\n", &m, &f) && m == "meta_int8" && f.empty());
    CHECK(pick("meta", "umetrack_model = meta\n", &m) && m == "meta");
    CHECK(!pick("umetrack", "mediapipe_hand_finder = auto\n", &m, &f) && f == "auto");  // user's own
    fs::remove_all(dir);
}

// Each hand model follows the joints: the bind joints give the bind mesh back, moving the hand moves the mesh rigidly,
// the other hand is the mesh mirrored, and on a generated hand the fingertips land on the tracked tips.
static void test_hand_skin() {
    using namespace hand_skin;
    for (const hand_models::Model& builtin : hand_models::kModels)
    for (int side = 0; side < 2; ++side) {
        const hand_models::Loaded model = hand_models::from_builtin(builtin);
        Mesh m = load(model, side == 1);
        std::vector<MeshVert> out;
        skin(m, m.J, out);
        float worst = 0;
        for (size_t v = 0; v < out.size(); ++v)
            for (int k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(out[v].p[k] - m.bind[v].p[k]));
        CHECK(worst < 1e-5f);
        // Where a rig puts the finger metacarpals' bases doesn't matter (ours puts them next to the wrist's center):
        // the palm hangs from the knuckles.
        Vec3 Jm[26];
        std::copy(m.J, m.J + 26, Jm);
        for (int b : {6, 11, 16, 21}) Jm[b] = lerp(m.J[1], m.J[b + 1], 0.15f);
        skin(m, Jm, out);
        worst = 0;
        for (size_t v = 0; v < out.size(); ++v)
            for (int k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(out[v].p[k] - m.bind[v].p[k]));
        CHECK(worst < 1e-5f);
        // Turned and moved.
        Pose T{{0.1f, -0.2f, 0.3f}, look_rotation(normalize(Vec3{0.3f, -0.4f, -1}), normalize(Vec3{0.2f, 1, 0.1f}))};
        Vec3 J[26];
        for (int j = 0; j < 26; ++j) J[j] = transform(T, m.J[j]);
        skin(m, J, out);
        worst = 0;
        for (size_t v = 0; v < out.size(); ++v) {
            Vec3 want = transform(T, Vec3{m.bind[v].p[0], m.bind[v].p[1], m.bind[v].p[2]});
            worst = std::max(worst, distance(want, Vec3{out[v].p[0], out[v].p[1], out[v].p[2]}));
        }
        CHECK(worst < 1e-5f);
    }
    // On a generated hand (open, then a fist): each fingertip's farthest mesh point is near the tracked tip.
    for (const hand_models::Model& builtin : hand_models::kModels)
    for (float curl : {0.0f, 1.0f})
        for (int side = 0; side < 2; ++side) {
            Side sd = side ? Side::Right : Side::Left;
            HandState h = make_synthetic_hand(sd, Pose{{0, 0, -0.4f}, {}}, SyntheticPose{0, curl}, 0);
            Vec3 J[26];
            for (int j = 0; j < 26; ++j) J[j] = h.joints[j].pose.position;
            const hand_models::Loaded model = hand_models::from_builtin(builtin);
            Mesh m = load(model, side == 1);
            // The rule that turns joints into a palm normal must agree with the mesh: on a left hand it points out
            // of the palm, on a right hand (the mirror) out of the back (the synthetic hand's back is its +Y).
            auto f = frames(J, J[2]);
            CHECK(dot(f[1].y, Vec3{0, 1, 0}) * (side ? 1 : -1) > 0.8f);
            // Curling a finger doesn't twist it: past the knuckle each bone keeps the first finger bone's sideways
            // axis (the synthetic hand bends its fingers 80 degrees at each joint, in one plane).
            for (int base : {11, 16, 21})
                for (int b = base + 2; b <= base + 3; ++b) {
                    if (dot(f[b].x, f[base + 1].x) <= 0.99f)
                        std::printf("  hand skin: side %d curl %.0f bone %d sideways axis %.3f\n", side, curl, b,
                                    dot(f[b].x, f[base + 1].x));
                    CHECK(dot(f[b].x, f[base + 1].x) > 0.99f);
                }
            // The thumb doesn't roll against its base as it bends.
            CHECK(dot(f[2].x, f[3].x) > 0.9f);
            // The palm lift (hand_model_palm_mm) moves the knuckles up their fingers, not the fingertips.
            for (int j : {7, 12, 17, 22}) {
                float moved = distance(bones(m, J, 0.008f)[j].o, bones(m, J)[j].o);
                CHECK(moved > 0.004f && moved < 0.013f);
            }
            for (float lift : {0.0f, 0.008f}) {
            std::vector<MeshVert> out;
            skin(m, J, out, lift, lift > 0 ? 1.2f : 1.0f);  // wider fingers don't move the fingertips either
            for (int tip : {5, 10, 15, 20, 25}) {
                int dip = tip - 1;
                Vec3 along = normalize(J[tip] - J[dip]);
                float best = -1e9f;
                Vec3 far{};
                for (size_t v = 0; v < out.size(); ++v) {
                    int top = 0;
                    for (int k = 1; k < 4; ++k)
                        if (m.weight[v][k] > m.weight[v][top]) top = k;
                    if (m.joint[v][top] != dip) continue;
                    Vec3 p{out[v].p[0], out[v].p[1], out[v].p[2]};
                    if (dot(p - J[dip], along) > best) best = dot(p - J[dip], along), far = p;
                }
                if (distance(far, J[tip]) >= 0.015f)
                    std::printf("  hand skin: %s side %d curl %.0f tip %d is %.1f mm from the mesh's end\n", model.name.c_str(),
                                side, curl, tip, distance(far, J[tip]) * 1000);
                CHECK(distance(far, J[tip]) < 0.015f);
            }
            }
        }
}

// A rigged hand model from a .glb (as tools/extract_lab_hands.py writes for The Lab's hands): the built-in GenericHand
// written out with Valve's bone names, read back, gives the same model; and the GPU's bone matrices move a vertex
// where the CPU fit does.
static void test_hand_model_glb() {
    using namespace hand_skin;
    const hand_models::Loaded src = hand_models::from_builtin(hand_models::kModels[0]);
    static const char* names[26] = {"palmFold", "wrist_r", "finger_thumb_0_r", "finger_thumb_1_r", "finger_thumb_2_r",
        "finger_thumb_r_end", "finger_index_meta_r", "finger_index_0_r", "finger_index_1_r", "finger_index_2_r",
        "finger_index_r_end", "finger_middle_meta_r", "finger_middle_0_r", "finger_middle_1_r", "finger_middle_2_r",
        "finger_middle_r_end", "finger_ring_meta_r", "finger_ring_0_r", "finger_ring_1_r", "finger_ring_2_r",
        "finger_ring_r_end", "finger_pinky_meta_r", "finger_pinky_0_r", "finger_pinky_1_r", "finger_pinky_2_r",
        "finger_pinky_r_end"};
    // Binary chunk: positions, normals, uv, joints (u16), weights, indices (u32), inverse bind matrices (in cm).
    std::string bin;
    auto put = [&](const void* p, size_t n) { bin.append(static_cast<const char*>(p), n); };
    const int nv = src.verts();
    std::vector<float> P, N, UV, W;
    std::vector<uint16_t> J;
    for (int v = 0; v < nv; ++v) {
        const float* s = &src.vertex[size_t(v) * 17];
        for (int k = 0; k < 3; ++k) P.push_back(s[k] * 100), N.push_back(s[3 + k]);
        UV.push_back(s[6]), UV.push_back(s[7]);
        for (int k = 0; k < 4; ++k) J.push_back(uint16_t(s[9 + k])), W.push_back(s[13 + k]);
    }
    size_t oP = bin.size(); put(P.data(), P.size() * 4);
    size_t oN = bin.size(); put(N.data(), N.size() * 4);
    size_t oU = bin.size(); put(UV.data(), UV.size() * 4);
    size_t oJ = bin.size(); put(J.data(), J.size() * 2);
    size_t oW = bin.size(); put(W.data(), W.size() * 4);
    size_t oI = bin.size(); put(src.index.data(), src.index.size() * 4);
    size_t oM = bin.size();
    for (int j = 0; j < 26; ++j) {
        float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -src.bind[j][0] * 100, -src.bind[j][1] * 100, -src.bind[j][2] * 100, 1};
        put(m, 64);
    }
    char js[4096];
    auto view = [](size_t off, size_t len) { return "{\"buffer\":0,\"byteOffset\":" + std::to_string(off) + ",\"byteLength\":" + std::to_string(len) + "}"; };
    std::string nodes;
    for (int j = 0; j < 26; ++j) nodes += std::string("{\"name\":\"") + names[j] + "\"},";
    std::snprintf(js, sizeof(js),
        "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[%s{\"mesh\":0,\"skin\":0}],"
        "\"skins\":[{\"joints\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],\"inverseBindMatrices\":6}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%d,\"type\":\"VEC3\"},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":%d,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":%d,\"type\":\"VEC2\"},"
        "{\"bufferView\":3,\"componentType\":5123,\"count\":%d,\"type\":\"VEC4\"},"
        "{\"bufferView\":4,\"componentType\":5126,\"count\":%d,\"type\":\"VEC4\"},"
        "{\"bufferView\":5,\"componentType\":5125,\"count\":%d,\"type\":\"SCALAR\"},"
        "{\"bufferView\":6,\"componentType\":5126,\"count\":26,\"type\":\"MAT4\"}],"
        "\"bufferViews\":[%s,%s,%s,%s,%s,%s,%s],\"buffers\":[{\"byteLength\":%zu}]}",
        nodes.c_str(), nv, nv, nv, nv, nv, int(src.index.size()), view(oP, oN - oP).c_str(), view(oN, oU - oN).c_str(),
        view(oU, oJ - oU).c_str(), view(oJ, oW - oJ).c_str(), view(oW, oI - oW).c_str(), view(oI, oM - oI).c_str(),
        view(oM, 26 * 64).c_str(), bin.size());
    std::string jss = js;
    while (jss.size() % 4) jss += ' ';
    while (bin.size() % 4) bin += '\0';
    std::string file;
    auto u32 = [&](uint32_t v) { file.append(reinterpret_cast<const char*>(&v), 4); };
    u32(0x46546C67); u32(2); u32(uint32_t(12 + 8 + jss.size() + 8 + bin.size()));
    u32(uint32_t(jss.size())); u32(0x4E4F534A); file += jss;
    u32(uint32_t(bin.size())); u32(0x004E4942); file += bin;
    std::string path = (std::filesystem::temp_directory_path() / "fht_test_hand.glb").string();
    { std::ofstream(path, std::ios::binary) << file; }
    hand_models::Loaded got;
    std::string err;
    CHECK(hand_models::load_glb(path, got, err));
    if (!err.empty()) std::printf("  glb: %s\n", err.c_str());
    std::filesystem::remove(path);
    CHECK(got.verts() == nv && got.index == src.index && got.right == src.right && got.parts.size() == 1);
    float worst = 0;
    for (int j = 1; j < 26; ++j)
        for (int k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(got.bind[j][k] - src.bind[j][k]));
    for (size_t i = 0; i < got.vertex.size() && i < src.vertex.size(); ++i)
        if (i % 17 < 8) worst = std::max(worst, std::fabs(got.vertex[i] - src.vertex[i]));  // position, normal, uv
    CHECK(worst < 1e-4f);
    // GPU matrices = CPU fit, on a generated fist.
    HandState h = make_synthetic_hand(Side::Left, Pose{{0, 0, -0.4f}, {}}, SyntheticPose{0.3f, 1}, 0);
    Vec3 live[26];
    for (int j = 0; j < 26; ++j) live[j] = h.joints[j].pose.position;
    Mesh m = load(got, false);
    std::vector<MeshVert> cpu, want;
    skin(m, live, cpu);
    skin(load(src, false), live, want);  // the weights came through (in whatever order)
    worst = 0;
    for (size_t v = 0; v < cpu.size(); ++v)
        for (int r = 0; r < 3; ++r) worst = std::max(worst, std::fabs(cpu[v].p[r] - want[v].p[r]));
    CHECK(worst < 1e-5f);
    float mats[52][16];
    bone_matrices(bones(m, live), mats);
    worst = 0;
    for (size_t v = 0; v < m.bind.size(); ++v) {
        float p[3] = {0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            const float* M = mats[m.joint[v][i]];
            float w = m.weight[v][i];
            for (int r = 0; r < 3; ++r)
                p[r] += w * (M[r] * m.bind[v].p[0] + M[4 + r] * m.bind[v].p[1] + M[8 + r] * m.bind[v].p[2] + M[12 + r]);
        }
        for (int r = 0; r < 3; ++r) worst = std::max(worst, std::fabs(p[r] - cpu[v].p[r]));
    }
    CHECK(worst < 1e-5f);
}

// Valve's rig follows SteamVR's skeleton as games draw it: posed as modeled it stays as modeled; and Valve's right
// glove mirrored for the left hand has the bone frames of Valve's own left glove (mirrored, fingers half-turned).
static void test_hand_rig() {
    using namespace hand_skin;
    const hand_models::Loaded right = hand_models::from_builtin(hand_models::kModels[hand_models::find("glove")]);
    const hand_models::Loaded left = hand_models::from_builtin(hand_models::kModels[hand_models::find("glove_slim")]);
    CHECK(right.rig && left.rig && right.right && !left.right);
    Mesh as_left = load(right, false);
    float worst = 0;
    for (int j = 1; j < 26; ++j) {
        float b[16];
        hand_models::glb_detail::inverse_affine(as_left.bind_inv[j].data(), b);
        for (int k = 0; k < 12; ++k) worst = std::max(worst, std::fabs(b[k] - left.bind_matrix[j][k]));  // rotation
    }
    CHECK(worst < 0.02f);
    // Posed as modeled: every vertex where it is.
    for (const hand_models::Loaded* m : {&right, &left})
        for (int side = 0; side < 2; ++side) {
            Mesh mesh = load(*m, side == 1);
            Pose bones[26];
            for (int j = 1; j < 26; ++j) {
                float b[16];
                hand_models::glb_detail::inverse_affine(mesh.bind_inv[j].data(), b);
                Vec3 x{b[0], b[1], b[2]}, y{b[4], b[5], b[6]}, z{b[8], b[9], b[10]};
                bones[j] = {{b[12], b[13], b[14]}, quat_from_basis(normalize(x), normalize(y), normalize(z))};
            }
            float mats[52][16];
            rig_matrices(mesh, bones, mats);
            worst = 0;
            for (size_t v = 0; v < mesh.bind.size(); ++v) {
                float p[3] = {0, 0, 0};
                for (int i = 0; i < 4; ++i) {
                    const float* M = mats[mesh.joint[v][i]];
                    for (int r = 0; r < 3; ++r)
                        p[r] += mesh.weight[v][i] * (M[r] * mesh.bind[v].p[0] + M[4 + r] * mesh.bind[v].p[1] +
                                                     M[8 + r] * mesh.bind[v].p[2] + M[12 + r]);
                }
                for (int r = 0; r < 3; ++r) worst = std::max(worst, std::fabs(p[r] - mesh.bind[v].p[r]));
            }
            if (worst >= 1e-4f) std::printf("  rig: %s side %d off by %.2f mm\n", m->name.c_str(), side, worst * 1000);
            CHECK(worst < 1e-4f);
        }
}

// The settings page edits handtracking.conf / driver.txt in place: values change, comments and layout stay.
// Surface touchpad: placing it from a flat hand, Meta's input layout (mm, left hand mirrored), the model state, and
// the gestures (tap = click, slide = move, two-finger tap = right click, two-finger slide = scroll).
static SurfaceTouchpad::Landmarks flat_hand_room(float desk_y, float tip_mm, bool curled = false, float x0 = 0) {
    // UmeTrack order, a hand lying flat facing -Z (away from you), meters; fingertips `tip_mm` above the desk.
    SurfaceTouchpad::Landmarks lm{};
    auto at = [&](float x, float fwd, float up_mm) { return Vec3{x0 + x, desk_y + up_mm * 0.001f, -0.30f - fwd}; };
    lm[5] = at(0, 0, 45);
    lm[20] = at(0, 0.05f, 30);
    lm[6] = at(-0.035f, 0.035f, 30);
    lm[7] = at(-0.05f, 0.06f, 22);
    lm[0] = at(-0.06f, 0.08f, tip_mm);
    const float xs[4] = {-0.025f, 0, 0.02f, 0.038f};
    for (int f = 0; f < 4; ++f) {
        int b = 8 + 3 * f;
        lm[b] = at(xs[f], 0.09f, 25);
        lm[b + 1] = at(xs[f], 0.125f, tip_mm + 5);
        lm[b + 2] = at(xs[f], 0.15f, tip_mm + 2);
        lm[1 + f] = at(xs[f], 0.17f, curled ? tip_mm - 30 : tip_mm);
    }
    return lm;
}

// Surface keyboard: Meta's placement from two flat hands, featurizer v4 (box, mirroring, Meta's fingertip-in-every-
// slot), head pitch, the decoder, and the model only running while a hand is on the keyboard.
static void test_surface_keyboard() {
    using SK = SurfaceKeyboard;
    // Facing -Z: index tips 4 cm either side, thumbs 7 cm nearer, little fingers wider. The keyboard's origin: level
    // with the index tips, between them, and 7 cm - 45.1 mm (G/H from the space bar) towards you.
    Vec3 idx[2] = {{-0.04f, 0.75f, -0.40f}, {0.04f, 0.75f, -0.40f}};
    Vec3 th[2] = {{-0.02f, 0.75f, -0.33f}, {0.02f, 0.75f, -0.33f}};
    Vec3 li[2] = {{-0.11f, 0.76f, -0.39f}, {0.11f, 0.74f, -0.39f}};
    SK::Board b = SK::place(idx, th, li);
    CHECK(b.valid && distance(b.x, {1, 0, 0}) < 1e-5f && distance(b.y, {0, 0, 1}) < 1e-5f && distance(b.z, {0, -1, 0}) < 1e-5f);
    CHECK(distance(b.origin, {0, 0.75f, -0.40f + 0.07f - 0.045125f}) < 1e-5f);
    {  // turned 90 degrees (facing -X): the axes follow the little fingers
        auto turn = [](Vec3 p) { return Vec3{p.z, p.y, -p.x}; };
        Vec3 i2[2] = {turn(idx[0]), turn(idx[1])}, t2[2] = {turn(th[0]), turn(th[1])}, l2[2] = {turn(li[0]), turn(li[1])};
        SK::Board r = SK::place(i2, t2, l2);
        CHECK(distance(r.x, turn(b.x)) < 1e-5f && distance(r.y, turn(b.y)) < 1e-5f && distance(r.origin, turn(b.origin)) < 1e-5f);
    }

    // Featurizer: points in the keyboard frame (mm; z down), the right hand mirrored.
    KeyboardSettings ks;
    SK::Points pts{};
    for (int d = 0; d < 5; ++d)
        for (int k = 0; k < 3; ++k)  // digit d at x = 20 d mm right of the origin, 10 mm nearer you, 5 mm above the desk
            pts[3 * d + k] = b.origin + Vec3{0.02f * d + 0.001f * k, 0.005f, 0.01f};
    float f[SK::kPerHand], fr[SK::kPerHand];
    CHECK(SK::features(b, pts, false, 0.9f, 0.1f, f));
    CHECK_NEAR(f[2 + 12 * 2 + 0], 40, 1e-3f); CHECK_NEAR(f[2 + 12 * 2 + 1], 10, 1e-3f); CHECK_NEAR(f[2 + 12 * 2 + 2], -5, 1e-3f);
    CHECK(f[2 + 12 * 2 + 9] == f[2 + 12 * 2 + 0] && f[2 + 12 * 2 + 3] == f[2 + 12 * 2 + 0]);  // the tip in every slot
    CHECK(f[0] == 0.9f && f[1] == 0.1f);
    CHECK(SK::features(b, pts, true, 0.9f, 0.1f, fr));
    CHECK_NEAR(fr[2 + 12 * 2 + 0], -40, 1e-3f);  // mirrored
    CHECK(!SK::features(b, pts, false, 0.5f, 0.1f, f) && f[2] == 0 && f[0] == 0);  // unsure hand: zeros
    SK::Points far = pts;
    far[3 * 3 + 2] = far[3 * 3 + 2] + Vec3{0, 0, 0.2f};  // ring finger's edge point 20 cm nearer you: outside the box
    CHECK(!SK::features(b, far, false, 0.9f, 0.1f, f));
    CHECK(f[2 + 12 * 2] != 0 && f[2 + 12 * 3] == 0 && f[2 + 12 * 4] == 0 && f[1] == 0);  // digits before it kept, as Meta's runtime
    SK::Points high = pts;
    for (int k = 0; k < 3; ++k) high[3 + k] = high[3 + k] + Vec3{0, 0, 0.07f};  // index 80 mm nearer you than G/H
    CHECK(!SK::features(b, high, false, 0.9f, 0.1f, f));

    // Head pitch: level, looking at the keyboard = pi; looking 10 degrees down = pi - 10 degrees.
    const Vec3 head = b.origin + Vec3{0, 0.4f, 0.3f};
    Pose level{head, Quat{}};
    CHECK_NEAR(SK::head_pitch(b, level), 3.14159265f, 1e-3f);
    float a = -10.0f * 3.14159265f / 180.0f;
    Pose down{head, Quat{std::cos(a / 2), std::sin(a / 2), 0, 0}};
    CHECK_NEAR(SK::head_pitch(b, down), 3.14159265f - 10.0f * 3.14159265f / 180.0f, 1e-3f);

    // Decoder (Meta's GreedyDecoder): CTC collapse (A A blank A -> two A), Shift latched with Meta's thresholds and held
    // down while latched; Alt never goes out (Meta's Day0 layout blocks it).
    {
        using K = SK::Key;
        float v[SK::kKeys], m[SK::kMods * 2];
        auto frame = [&](SK& k, int sym, float shift_on, float alt_on = -8) {
            for (float& x : v) x = 0;
            v[sym] = 10;
            m[0] = m[2] = 0;
            m[1] = shift_on;
            m[3] = alt_on;
            k.decode(v, m);
        };
        SK k;
        frame(k, 2, -5); frame(k, 2, -5); frame(k, 0, -5); frame(k, 2, -5);  // a a _ a
        frame(k, 3, 5); frame(k, 0, 0); frame(k, 3, -2.0f);  // Shift on; 0.12 keeps it (off below 0.1)
        frame(k, 0, -5); frame(k, 4, -5);                    // 0.007: Shift off
        frame(k, 0, -8, 5); frame(k, 52, -8, 5); frame(k, 0, -8, -5); frame(k, 53, -8, -6);  // Alt+Esc: Esc, then Left
        auto keys = k.take();
        CHECK(keys.size() == 9);
        CHECK(keys[0].kind == K::kTap && keys[0].vk == 'A' && !keys[0].shift && keys[1].vk == 'A');
        CHECK(keys[2].kind == K::kDown && keys[2].vk == 16 && keys[3].vk == 'B' && keys[3].shift);
        CHECK(keys[4].vk == 'B' && keys[4].shift && keys[5].kind == K::kUp && keys[5].vk == 16);
        CHECK(keys[6].vk == 'C' && !keys[6].shift && keys[7].vk == 27 && keys[8].vk == 37);
        CHECK(k.typed == "aaBBc[esc][left]");
        CHECK(SK::alphabet()[SK::kKeys - 1] == 40);
        // A tie with the blank goes to the key (no probability threshold of ours by default)
        v[0] = 0; for (int i = 1; i < SK::kKeys; ++i) v[i] = -30;
        v[5] = 0;
        k.decode(v, m);
        v[5] = -30; v[0] = 10;
        k.decode(v, m);
        keys = k.take();
        CHECK(keys.size() == 1 && keys[0].vk == 'D');

        SK kp;
        frame(kp, 2, 5);
        keys = kp.take();
        CHECK(keys.size() == 2 && keys[0].kind == K::kDown && keys[1].vk == 'A' && keys[1].shift);
        kp.lost();  // a held Shift goes up when the hands are gone
        keys = kp.take();
        CHECK(keys.size() == 1 && keys[0].kind == K::kUp && keys[0].vk == 16);
    }

    // Placing it from two flat hands, then the model runs only while a hand is on the keyboard.
    {
        SK k;
        k.configure(ks);
        int calls = 0;
        float seen_conf = -1;
        k.set_runner([&](const float* feat, const float*, float* out, SK::State& st) {
            ++calls;
            seen_conf = feat[0];
            st.k[0] += 1;
            for (int i = 0; i < SK::kKeys + SK::kMods * 2; ++i) out[i] = 0;
            out[0] = 5;
            return true;
        });
        SK::Hand hs[2];
        for (int h = 0; h < 2; ++h) {
            hs[h].present = true;
            hs[h].lm = flat_hand_room(0.75f, 8, false, h ? 0.08f : -0.08f);  // a right hand
            if (h == 0)
                for (auto& p : hs[h].lm) p.x = -0.16f - p.x;  // mirrored about x = -0.08: a left hand
            hs[h].confidence = 0.9f;
            for (int d = 0; d < 5; ++d)
                for (int j = 0; j < 3; ++j) hs[h].pts[3 * d + j] = hs[h].lm[d];
        }
        Pose hp{{0, 1.2f, 0}, Quat{}};
        int64_t t = 1'000'000'000;
        for (int i = 0; i < 12; ++i, t += 33'000'000) k.push(t, hs, hp);
        CHECK(!k.board().valid && calls == 0 && k.rest_check.empty());
        SK::Hand up[2] = {hs[0], hs[1]};  // the left hand turned palm up: not resting flat, and the log says why
        for (auto& p : up[0].lm) p = {-0.16f - p.x, 1.5f - p.y, p.z};  // turned over (180 degrees about its length)
        k.push(t, up, hp);
        CHECK(k.rest_check.find("backs of hands") != std::string::npos);
        for (int i = 0; i < 40; ++i, t += 33'000'000) k.push(t, hs, hp);
        CHECK(k.board().valid && k.placements == 1 && !k.last_event.empty());
        CHECK(calls > 0 && seen_conf == 0.9f);
        // A later rest in the same place doesn't move it (nor wipe the model's memory); 3 s somewhere else does.
        SK::Hand moved[2] = {hs[0], hs[1]};
        for (auto& h : moved)
            for (auto& p : h.lm) p = p + Vec3{0.05f, 0, 0};
        for (int i = 0; i < 60; ++i, t += 33'000'000) k.push(t, hs, hp);
        CHECK(k.placements == 1);
        for (int i = 0; i < 60; ++i, t += 33'000'000) k.push(t, moved, hp);  // 2 s: not yet
        CHECK(k.placements == 1);
        for (int i = 0; i < 40; ++i, t += 33'000'000) k.push(t, moved, hp);
        CHECK(k.placements == 2);
        // Hands lifted off and away: the model stops after idle_ms and starts fresh.
        SK::Hand away[2] = {hs[0], hs[1]};
        for (auto& h : away)
            for (auto& p : h.pts) p = p + Vec3{0, 0.5f, 0};
        int before = calls;
        for (int i = 0; i < 60; ++i, t += 33'000'000) k.push(t, away, hp);
        CHECK(calls > before && calls < before + 40);
    }
    // Shift tapped twice quickly, with no key in between, is Caps Lock; slowly, or with a key typed, it isn't.
    for (int how = 0; how < 4; ++how) {
        SK k;
        k.configure(ks);
        bool shift_on = false;
        int letter = 0;
        k.set_runner([&](const float*, const float*, float* out, SK::State&) {
            for (int i = 0; i < SK::kKeys + SK::kMods * 2; ++i) out[i] = 0;
            out[letter] = 20;
            out[SK::kKeys + (shift_on ? 1 : 0)] = 9;
            out[SK::kKeys + 2] = 9;
            return true;
        });
        k.set_board(b);
        SK::Hand hs[2];
        hs[0].present = true;
        hs[0].confidence = 0.9f;
        for (Vec3& p : hs[0].pts) p = b.origin;
        int64_t t = 1'000'000'000;
        std::string got;
        auto run = [&](int frames, bool shift, int sym = 0) {
            shift_on = shift, letter = sym;
            for (int i = 0; i < frames; ++i, t += 33'000'000) {
                k.push(t, hs, Pose{{0, 1.2f, 0}, Quat{}});
                for (const SK::Key& x : k.take()) got += x.vk == 16 ? x.kind == SK::Key::kDown ? "+" : "-" : x.vk == 20 ? "caps" : "a";
            }
        };
        run(5, false);
        run(how == 1 ? 20 : 5, true);
        if (how == 2) run(1, true, 2);
        run(how == 3 ? 20 : 4, false);
        run(5, true);
        run(5, false);
        CHECK(got == (how == 0 ? "+-+-caps" : how == 2 ? "+a-+-" : "+-+-"));
        if (how) continue;
        // Near Shift's edge the model names A along with the second tap, or Z right after the first and then instead of
        // Shift (Minty's recording, 2026-12-25). From a finger that isn't on Shift, Z is Z.
        got.clear();
        run(20, false), run(5, true), run(4, false), run(3, true), run(1, true, 2), run(2, true), run(20, false);
        CHECK(got == "+-+-caps");
        for (const bool on_shift : {true, false}) {
            for (Vec3& p : hs[0].pts) p = b.origin + b.x * (on_shift ? -0.092f : -0.076f) + b.y * 0.015f;
            got.clear();
            run(20, false), run(3, true), run(1, false), run(1, false, 27), run(4, false), run(1, false, 27), run(20, false);
            CHECK(got == (on_shift ? "+-caps" : "+-aa"));
        }
        // Shift held alone: A isn't meant if the ring finger over it stays higher than the little one on Shift.
        for (const float higher : {0.003f, 0.0f}) {
            for (int p = 0; p < 15; ++p)
                hs[0].pts[p] = b.origin + b.y * (p < 12 ? 0.005f : 0.02f) + b.x * (p < 12 ? -0.08f : -0.092f) - b.z * (p < 12 ? higher : 0);
            got.clear();
            run(20, false), run(10, true), run(1, true, 2), run(10, true), run(20, false);
            CHECK(got == (higher > 0 ? "+-" : "+a-"));
        }
    }
    // Two pats with both hands, then resting, move the keyboard under them however little it is; what they type is dropped.
    for (int how = 0; how < 7; ++how) {  // 5: the right hand on the touchpad, 6: only resting there
        SK k;
        k.configure(ks);
        k.set_runner([&](const float*, const float*, float* out, SK::State&) {
            static int n = 0;
            for (int i = 0; i < SK::kKeys + SK::kMods * 2; ++i) out[i] = 0;
            out[++n % 2 ? 2 : 0] = 20;  // types A all the time
            out[SK::kKeys] = out[SK::kKeys + 2] = 9;
            return true;
        });
        int64_t t = 1'000'000'000;
        int typed = 0;
        auto run = [&](int frames, float x, float left, float right) {  // mm: to the right, each hand's height
            for (int i = 0; i < frames; ++i, t += 33'000'000) {
                SK::Hand hs[2];
                for (int h = 0; h < 2; ++h) {
                    hs[h].on_pad = how >= 5 && h == 1 && k.placements;
                    hs[h].present = !hs[h].on_pad;
                    hs[h].lm = flat_hand_room(0.75f, 8, false, h ? 0.08f : -0.08f);
                    if (h == 0)
                        for (auto& p : hs[h].lm) p.x = -0.16f - p.x;
                    for (auto& p : hs[h].lm) p = p + Vec3{x, h ? right : left, 0} * 0.001f;
                    hs[h].confidence = 0.9f;
                    for (int d = 0; d < 5; ++d)
                        for (int j = 0; j < 3; ++j) hs[h].pts[3 * d + j] = hs[h].lm[d];
                }
                k.push(t, hs, Pose{{0, 1.2f, 0}, Quat{}});
                typed += static_cast<int>(k.take().size());
            }
        };
        run(40, 0, 0, 0);
        const Vec3 was = k.board().origin;
        CHECK(k.placements == 1 && typed > 0);
        if (how == 6) run(150, 60, 0, 0);
        const float lift = how == 2 || how == 6 ? 15 : 35, left = how == 3 ? 0 : lift;  // too low; only one hand
        run(2, 10, left / 2, lift / 2);
        run(2, 10, left, lift);
        typed = 0;
        run(3, 10, 0, 0);
        if (how == 0) CHECK(typed == 0);
        if (how == 4) run(40, 10, 0, 0);  // once isn't twice
        if (how != 1) {
            run(2, 10, left / 2, lift / 2);
            run(2, 10, left, lift);
        }
        run(25, 10, 0, 0);
        const float moved = distance(k.board().origin, was) * 1000;
        CHECK(how == 0 || how == 5 ? k.placements == 2 && std::fabs(moved - 10) < 1 : k.placements == 1 && moved < 1);
    }
}

// The touchpad section's places: clear of every key, and the hand view reads back where the tracker put it.
static void test_touchpad_place() {
    using namespace fht::keyboardview;
    for (Place p : {Place::Below, Place::Right, Place::Left, Place::Alone}) {
        const Area a = touchpad_area(p);
        for (const Key& k : kKeys)
            if (p != Place::Alone)
                CHECK(std::fabs(k.x - a.x) >= (k.w + a.w) / 2 || std::fabs(k.y - a.y) >= (k.h + a.h) / 2);
        for (int bits = 1; bits < 16; bits += 2) CHECK(place_of(static_cast<uint16_t>(bits | place_bits(p))) == p && place_of(static_cast<uint16_t>(bits | 256 | place_bits(p))) == Place::Full &&
                                                  home_of(static_cast<uint16_t>(bits | 256 | place_bits(p))) == p);
    }
    CHECK(touchpad_area(Place::Right).x > 0 && touchpad_area(Place::Left).x < 0 && touchpad_area(Place::Below).y > 0);
}

// Passthrough hands: the tracker's cut-out picture of a hand, and the hand view lining the hand up with it.
static void test_hand_photo() {
    using namespace fht::handphoto;
    // A camera at the head looking ahead, one 6 cm to the right of it, and one looking away.
    CameraRig rig;
    const Quat ahead{0, 1, 0, 0};  // camera y down, z forward; head y up, -z forward
    for (int i = 0; i < 3; ++i) {
        CameraCalibration c;
        c.width = 1056, c.height = 800;
        c.calibrated = true;
        c.kb4 = {400, 400, 527.5, 399.5, {0.02, -0.01, 0.002, 0}};
        c.head_from_camera = {{0.06f * i, 0, 0}, i == 2 ? Quat{1, 0, 0, 0} : ahead};
        rig.cameras.push_back(c);
    }
    std::vector<std::vector<uint8_t>> px(3, std::vector<uint8_t>(1056 * 800, 40));
    auto input = [&] {
        BackendInput in;
        for (int i = 0; i < 3; ++i) {
            CameraFrame f;
            f.camera_index = i, f.timestamp_ns = 1000 + i, f.width = f.stride = 1056, f.height = 800, f.data = px[i].data();
            in.frames.push_back(f);
        }
        return in;
    };
    auto photo = std::make_unique<Photo>();
    for (float distance : {0.45f, 0.15f}) {  // at arm's length: as taken; up close: at half or a third of the size
        const HandState hand = make_synthetic_hand(Side::Right, {{0.02f, 0, -distance}, {0.7071f, 0.7071f, 0, 0}}, {}, 1);
        const Vec3 tip = hand.pos(Joint::IndexTip);
        for (int i = 0; i < 2; ++i) {  // a bright spot at the index fingertip
            double u, v;
            CHECK(rig.cameras[i].kb4.project(transform(inverse(rig.cameras[i].head_from_camera), tip), u, v));
            for (int y = -4; y <= 4; ++y)
                for (int x = -4; x <= 4; ++x) px[i][(std::lround(v) + y) * 1056 + std::lround(u) + x] = 250;
        }
        int primary = -1;
        CHECK(HandPhotoWriter::cut(rig, input(), hand, primary, *photo));
        CHECK(primary == 0 && photo->view[0].valid && photo->view[1].valid && photo->capture_ns == 1000);
        for (const View& w : photo->view) {
            const float* c = w.camera_from_head;
            const Vec3 q = transform(Pose{{c[0], c[1], c[2]}, {c[3], c[4], c[5], c[6]}}, tip);
            KB4 k{w.f[0], w.f[1], w.f[2], w.f[3], {w.k[0], w.k[1], w.k[2], w.k[3]}};
            double u, v;
            CHECK(k.project(q, u, v));
            CHECK(u > 1 && v > 1 && u < kSize - 2 && v < kSize - 2 && w.px[std::lround(v) * kSize + std::lround(u)] > 200);
        }
        for (auto& p : px) std::fill(p.begin(), p.end(), uint8_t{40});
    }
    // With more around the hand wanted, the cut-out has room for it: 6 cm to the side of the index fingertip.
    for (float around : {0.0f, 0.08f}) {
        const HandState hand = make_synthetic_hand(Side::Right, {{0.02f, 0, -0.45f}, {0.7071f, 0.7071f, 0, 0}}, {}, 1);
        int primary = -1;
        CHECK(HandPhotoWriter::cut(rig, input(), hand, primary, *photo, around));
        const View& w = photo->view[0];
        float hi = -1e9f, reach = 0;
        for (int j = 0; j < kJoints; ++j) {
            const float* c = w.camera_from_head;
            const Vec3 q = transform(Pose{{c[0], c[1], c[2]}, {c[3], c[4], c[5], c[6]}}, hand.joints[j].pose.position);
            double u, v;
            KB4 k{w.f[0], w.f[1], w.f[2], w.f[3], {w.k[0], w.k[1], w.k[2], w.k[3]}};
            CHECK(k.project(q, u, v));
            if (u > hi) hi = static_cast<float>(u), reach = w.f[0] * (0.01f + around) / q.z;
        }
        CHECK(hi + reach < kSize);
    }
    // Behind you: no camera has it.
    int primary = -1;
    CHECK(!HandPhotoWriter::cut(rig, input(), make_synthetic_hand(Side::Left, {{0, 0.6f, 0}, {}}, {}, 1), primary, *photo));

    // Handing over: only new pictures, the newest one, and none while one is being written.
    auto shared = std::make_unique<Shared>();
    auto got = std::make_unique<Photo>();
    uint32_t seen = 0;
    CHECK(!get(*shared, 0, seen, *got) && newest_ns(*shared, 0) == 0);
    for (int i = 1; i <= 5; ++i) photo->capture_ns = i, put(*shared, 0, *photo);
    CHECK(newest_ns(*shared, 0) == 5 && get(*shared, 0, seen, *got) && got->capture_ns == 5 && !get(*shared, 0, seen, *got));
    CHECK(!get(*shared, 1, seen, *got));
    shared->hand[0].slot[(5 - 1) % kSlots].seq.fetch_add(1);
    seen = 0;
    CHECK(!get(*shared, 0, seen, *got));

    // Shown as it is, in the texture's two halves; the hand evened out to the same brightness whatever the light.
    const HandState hand = make_synthetic_hand(Side::Right, {{0.02f, 0, -0.35f}, {0.7071f, 0.7071f, 0, 0}}, {}, 1);
    primary = -1;
    BackendInput in = input();
    in.head = {{0.3f, 1.5f, -0.2f}, Quat{0.5f, 0.5f, -0.5f, 0.5f}};
    in.head_valid = true;
    CHECK(HandPhotoWriter::cut(rig, in, hand, primary, *photo) && photo->head_known);
    photo->capture_ns = 1;
    namespace view = hand_photo_view;
    std::vector<uint8_t> texture(size_t(view::kAtlasW) * view::kAtlasH);
    view::PhotoHand::copy(*photo, texture.data());
    CHECK(texture[size_t(100) * view::kAtlasW + 90] == photo->view[0].px[100 * kSize + 90] &&
          texture[size_t(100) * view::kAtlasW + kSize + 90] == photo->view[1].px[100 * kSize + 90]);
    auto light = [&](uint8_t v) {
        for (View& w : photo->view) std::memset(w.px, v, sizeof(w.px));
        view::PhotoHand h;
        h.ready(*photo, 1);
        return v * h.gpu().view[0].look[0];
    };
    CHECK(std::fabs(light(60) - light(120)) < 0.5f && light(120) > 80 && light(120) < 130);

    // It goes along: the hand moved and turned since. Each joint, seen from between the eyes, is where it is, and
    // directions turn back into the picture's.
    view::PhotoHand moved;
    moved.ready(*photo, 1);
    const Pose since{{0.05f, -0.02f, 0.03f}, Quat{0.5f, 0.5f, -0.5f, 0.5f}};
    Vec3 now[26];
    auto place = [&](const Pose& by, float area) {
        for (int j = 0; j < 26; ++j) now[j] = transform(by, hand.joints[j].pose.position);
        const Vec3 mid = by.position, middle = view::middle(now), z = normalize(mid - middle, {0, 0, 1});
        const Vec3 y = normalize(cross(z, {1, 0.2f, 0.1f}), {0, 1, 0}), x = cross(y, z);
        moved.place(now, mid, middle, x, y, 0.4f, area, nullptr);
        const view::Gpu& g = moved.gpu();
        for (int j = 1; j < 26; ++j) {
            const Vec3 on = middle + x * g.on[j][0] + y * g.on[j][1], back = mid + (on - mid) * g.on[j][2];
            CHECK(distance(back, now[j]) < 1e-4f && g.on[j][3] > 0.003f);
            const Vec3 d = now[j] - now[1];
            const Vec3 turned{g.turn[0] * d.x + g.turn[4] * d.y + g.turn[8] * d.z, g.turn[1] * d.x + g.turn[5] * d.y + g.turn[9] * d.z,
                              g.turn[2] * d.x + g.turn[6] * d.y + g.turn[10] * d.z};
            CHECK(distance(turned, hand.joints[j].pose.position - hand.joints[1].pose.position) < 1e-4f);
        }
        return g;
    };
    // The room stays put: known only when the head pose fits where the hand is.
    CHECK(place(since, 0.01f).room[15] == 0);
    const view::Gpu g = place(in.head, 0.2f);
    CHECK(g.room[15] == 1);
    const Vec3 p = now[8], was{g.room[0] * p.x + g.room[4] * p.y + g.room[8] * p.z + g.room[12],
                               g.room[1] * p.x + g.room[5] * p.y + g.room[9] * p.z + g.room[13],
                               g.room[2] * p.x + g.room[6] * p.y + g.room[10] * p.z + g.room[14]};
    CHECK(distance(was, hand.joints[8].pose.position) < 1e-4f);
    // The hand's shape when small, a circle around its middle when big, more and more so in between.
    CHECK(g.circle[3] == 1 && std::fabs(g.circle[0]) < 1e-4f && std::fabs(g.circle[1]) < 1e-4f && g.circle[2] > 0.05f);
    CHECK(place(in.head, 0.01f).circle[3] == 0 && view::roundness(0.04f) > 0.05f && view::roundness(0.04f) < view::roundness(0.06f));
}

// The surface keyboard's picture: every theme, only what changed is drawn again, and what key presses do to it.
static void test_keyboard_look() {
    using namespace fht::keyboardview;
    std::set<std::string> ids;
    int groups[4] = {};
    for (const Theme& t : kThemes) ids.insert(t.id), ++groups[static_cast<int>(t.group)];
    CHECK(ids.size() == std::size(kThemes) && std::string(find_theme("no such").id) == "steam");
    for (int n : groups) CHECK(n > 0 && n <= 12);  // a page of the settings app, without scrolling
    CHECK(shape_radius("auto", find_theme("terminal")) < 0.1f && shape_radius("round", find_theme("terminal")) == 0.5f);

    std::ifstream ttf(FHT_TEST_DATA "/../../tools/settings/assets/fonts/Inter-Medium.ttf", std::ios::binary);
    const std::vector<uint8_t> font{std::istreambuf_iterator<char>(ttf), std::istreambuf_iterator<char>()};
    // Drawn on what was there or from nothing: the same, and nothing changed outside changed().
    // With the touchpad (and its button), the small keyboard on it, and that without the big one.
    const uint16_t pads[] = {1 | 64 | place_bits(Place::Right), 1 | 64 | 128 | place_bits(Place::Right), 1 | 64 | 128 | place_bits(Place::Alone)};
    for (int i = 0; i < 12; ++i) {
        const char* id = std::array{"steam", "glass", "volcano", "gingerbread"}[i % 4];
        const uint8_t there = pads[i / 4];
        const int on = there & 128 ? kOnSmall : 0;
        Look look;
        look.theme = find_theme(id);
        KeyboardPainter kept;
        CHECK(kept.load_font(font));
        kept.set_look(look);
        std::vector<uint8_t> before = kept.draw(0, false, there);
        struct Step {
            int lit;
            bool shift;
            uint16_t pad;
            std::vector<KeyboardPainter::TrailPoint> trail;
            std::vector<Tint> tints;
        };
        const Step steps[] = {{'G' + on, false, 0, {}, {}},
                              {0, false, 0, {}, {{'G' + on, 0.6f, 0}, {13 + on, 0.4f, 0}}},
                              {32 + on, false, 6, {}, {{'A' + on, 0, 1}, {32 + on, 0, 0.5f}}},
                              {0, true, 0, {}, {{'A' + on, 0, 0.3f}}},
                              {0, true, 0, {{-40, 10, 1}, {0, -20, 0.8f}, {30, 5, 0.5f}}, {}},
                              {0, false, 0, {}, {}}};
        for (const Step& s : steps) {
            const uint16_t pad = static_cast<uint16_t>(there | s.pad);
            const std::vector<uint8_t> now = kept.draw(s.lit, s.shift, pad, false, s.trail, {}, s.tints);
            KeyboardPainter fresh;
            fresh.load_font(font);
            fresh.set_look(look);
            CHECK(now == fresh.draw(s.lit, s.shift, pad, false, s.trail, {}, s.tints));
            const auto c = kept.changed();
            const int w = kept.extent().w(), h = kept.extent().h();
            bool outside = false;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    if (x < c.x0 || x >= c.x1 || y < c.y0 || y >= c.y1)
                        outside = outside || std::memcmp(&now[(size_t(y) * w + x) * 4], &before[(size_t(y) * w + x) * 4], 4) != 0;
            CHECK(!outside);
            CHECK(now != before);
            before = now;
        }
    }

    KeyEffects fx;
    auto at = [&](int vk, double t) {
        for (const Tint& i : fx.tints(t))
            if (i.vk == vk) return i.fade + i.heat;
        return 0.0f;
    };
    fx.press('A', 0);
    CHECK(fx.tints(0.1).empty() && fx.rings(0.1).empty());  // off
    // Fade: full while it's drawn as pressed, gone a while after.
    fx.set(Effect::Fade);
    for (double t = 1; t < 1.25; t += 0.01) fx.update('A', false, t);
    CHECK(at('A', 1.25) > 0.9f && at('A', 1.7) < 0.5f && at('A', 1.7) > 0.2f);
    fx.update(0, false, 4);
    CHECK(fx.tints(4).empty());
    // Heat: more with every press, less with time.
    fx.set(Effect::Heat);
    fx.press('E', 10);
    const float once = at('E', 10);
    fx.press('E', 10.2);
    CHECK(once > 0.5f && at('E', 10.2) > once && at('E', 11) < at('E', 10.2) && at('E', 11) > 0.2f);
    fx.press(37, 10.2);  // an arrow: not drawn
    CHECK(fx.tints(10.2).size() == 1);
    // Ripple: outwards, slower and slower, fainter, then gone. Never more than the shader takes.
    fx.set(Effect::Ripple);
    CHECK(fx.tints(10.2).empty());
    fx.press(32, 20);
    const auto r1 = fx.rings(20.4), r2 = fx.rings(20.8), r3 = fx.rings(21.2);
    CHECK(r1.size() == 1 && r2.size() == 1 && r3.size() == 1);
    CHECK(r2[0].radius - r1[0].radius > r3[0].radius - r2[0].radius && r3[0].radius > r2[0].radius && r3[0].strength < r1[0].strength);
    CHECK(std::fabs(r1[0].y - 38) < 0.1f);  // the middle of the space bar as it's drawn
    CHECK(fx.rings(22.5).empty());
    for (int i = 0; i < 30; ++i) fx.press('A' + i % 26, 30 + i * 0.01);
    CHECK(fx.rings(30.5).size() == KeyEffects::kRings);
    // On the small keyboard it's that one's key, and none of the big one's are there when it's on its own.
    fx.set(Effect::Off);
    fx.set(Effect::Ripple);
    const uint16_t alone = 1 | 64 | 128 | place_bits(Place::Alone);
    fx.press('A', 35, alone);
    CHECK(fx.rings(35.3).empty());
    fx.press('A' + kOnSmall, 35, alone);
    const Area pad = touchpad_area(Place::Alone);
    CHECK(fx.rings(35.3).size() == 1 && std::fabs(fx.rings(35.3)[0].x - pad.x) < pad.w / 2 && std::fabs(fx.rings(35.3)[0].y - pad.y) < pad.h / 2);
    // A swipe clears it at once, and nothing starts until it's over.
    for (Effect e : {Effect::Fade, Effect::Ripple, Effect::Heat}) {
        fx.set(Effect::Off);
        fx.set(e);
        fx.update('A', false, 40);
        fx.press('A', 40);
        fx.update('A', false, 40.2);
        CHECK(!fx.tints(40.2).empty() || !fx.rings(40.2).empty());
        fx.update('A', true, 40.3);
        fx.update('A', true, 40.5);
        fx.press('B', 40.5);
        CHECK(fx.tints(40.5).empty() && fx.rings(40.5).empty());
        fx.update(0, false, 40.6);
        fx.press('B', 40.6);
        fx.update('B', false, 40.7);
        CHECK(!fx.tints(40.7).empty() || !fx.rings(40.7).empty());
    }
}

// Autocorrect: what a text box shows after typing. In the text typed, '<' is Backspace, '~' the left arrow, '|' a click.
static void test_autocorrect() {
    using K = SurfaceKeyboard::Key;
    struct Box {
        fht::AutoCorrect ac;
        std::string text;
        int64_t t = 1'000'000'000;
        bool shift = false;
        std::set<int> down;
        bool ok = true;
        Box() {
            std::string e;
            ok = ac.load(FHT_WORDS, e);
        }
        static std::pair<int, bool> key(char c) {
            if (c >= 'a' && c <= 'z') return {c - 'a' + 'A', false};
            if (c >= 'A' && c <= 'Z') return {c, true};
            if (c >= '0' && c <= '9') return {c, false};
            switch (c) {
                case ' ': return {32, false};
                case '<': return {8, false};
                case '~': return {37, false};
                case '\n': return {13, false};
                case '\'': return {222, false};
                case '"': return {222, true};
                case '.': return {190, false};
                case ',': return {188, false};
                case '?': return {191, true};
                case '!': return {'1', true};
                case '/': return {191, false};
                case '@': return {'2', true};
            }
            return {0, false};
        }
        // As a text box does (the arrows aside): a key already down doesn't type again.
        void show(const std::vector<K>& keys) {
            for (const K& k : keys) {
                if (k.vk == 16) {
                    ok = ok && shift == (k.kind == K::kUp);
                    shift = k.kind == K::kDown;
                    continue;
                }
                if (k.kind == K::kUp) {
                    ok = ok && down.erase(k.vk) == 1;
                    continue;
                }
                if (down.count(k.vk)) continue;
                if (k.kind == K::kDown) down.insert(k.vk);
                if (k.vk == 8) {
                    if (!text.empty()) text.pop_back();
                    continue;
                }
                for (char c = ' '; c <= '~'; ++c)
                    if (c != '<' && c != '~' && key(c).first == k.vk && key(c).second == shift) text += c;
                if (k.vk == 13) text += '\n';
            }
        }
        void press(K k) { show(ac.feed(t, {k})); }
        const std::string& type(const std::string& s, bool held = false) {
            for (char c : s) {
                t += 120'000'000;
                if (c == '|') {
                    ac.moved();
                    continue;
                }
                const auto [vk, sh] = key(c);
                if (sh != shift) press(K{sh ? K::kDown : K::kUp, 16});
                press(K{held ? K::kDown : K::kTap, vk, sh});
                t += 90'000'000;
                if (held) press(K{K::kUp, vk});
            }
            return text;
        }
    };
    struct Case {
        const char *typed, *shows;
    };
    const Case cases[] = {
        {"hllo thsi is a tset ", "hello this is a test "},
        {"helo, im hree! ", "hello, I'm here! "},
        {"i dont knwo ", "I don't know "},
        {"Hllo Hllo ", "Hello Hllo "},                  // a capital inside a sentence: a name
        {"ok.\nHllo ", "ok.\nHello "},
        {"\"hllo\" ", "\"hello\" "},
        {"inthe ", "in the "},
        {"hllo", "hllo"},                               // no space yet
        {"hllo\n", "hllo\n"},                           // Enter may have sent it
        {"LOL sooo umeframe daltons ", "LOL sooo umeframe daltons "},
        {"tset@exampel.com pasword1 a/hllo ", "tset@exampel.com pasword1 a/hllo "},
        {"hllo <", "hllo "},                            // put back...
        {"hllo <hllo ", "hllo hllo "},                  // ...and left alone from then on
        {"hllo, <", "hllo, "},
        {"hllo <<<<<", "h"},
        {"hllo <<<lo ", "hlllo "},                      // back into a word: only the user knows
        {"hllo a<<<<ko ", "helko "},
        {"wor|ds hllo ", "words hello "},               // a click in the middle of a word
        {"|teh hllo ", "teh hello "},                   // short, right after a click: maybe inside another word
        {"|hllo ", "hello "},
    };
    for (bool held : {false, true})
        for (const Case& c : cases) {
            Box b;
            const std::string got = b.type(c.typed, held);
            if (got != c.shows) std::printf("  autocorrect: \"%s\" shows \"%s\", not \"%s\"\n", c.typed, got.c_str(), c.shows);
            CHECK(got == c.shows && b.ok && b.down.empty());
        }
    // After an arrow key the word at hand is left alone, the next one isn't.
    Box a;
    a.type("hllo~");
    CHECK(a.type("hllo ").find("hello") == std::string::npos && a.type("hllo ").find("hello") != std::string::npos);
    // Shift still down from the next capital: the fix isn't in capitals, and Shift is down again after it.
    Box s;
    s.type("hllo");
    s.press(K{K::kDown, 16});
    s.press(K{K::kTap, 32, true});
    CHECK(s.text == "hello" && s.shift);  // Shift+Space: the box above types only a plain one
    // A letter still down when Space comes, as with surface_keyboard_hold = all: let go, so the fix can type it.
    Box h;
    h.type("hll");
    h.press(K{K::kDown, 'O'});
    h.type(" ");
    h.press(K{K::kUp, 'O'});
    CHECK(h.text == "hello " && h.ok && h.down.empty());
    // One that was down long enough to repeat: nobody knows how often.
    Box r;
    r.type("hll");
    r.press(K{K::kDown, 'O'});
    r.t += 400'000'000;
    r.type(" ");
    CHECK(r.text == "hllo ");
    // Backspace that put a word back and stays down goes on to delete.
    Box u;
    u.type("hllo ");
    u.press(K{K::kDown, 8});
    CHECK(u.text == "hllo " && u.down.empty());
    u.t += 600'000'000;
    u.show(u.ac.feed(u.t, {}));
    CHECK(u.text == "hllo" && u.down.count(8) == 1);
    u.press(K{K::kUp, 8});
    CHECK(u.down.empty() && u.ok);
    // Space began a swipe: the space goes, and so does its fix; the word can be fixed again later.
    Box p;
    p.type("hllo ");
    CHECK(p.text == "hello ");
    K back{K::kTap, 8};
    back.untype = true;
    p.press(back);
    CHECK(p.text == "hllo" && p.ok);
    p.type("| ");
    CHECK(p.type("hllo ").find("hello") != std::string::npos);
    // The words a user adds, and what the model saw: it held E nearly as likely as the W typed.
    Box w;
    w.ac.leave_alone("Hllo, minty");
    CHECK(w.type("hllo ") == "hllo ");
    std::vector<fht::AutoCorrect::Near> odds(4);
    for (int i = 0; i < 4; ++i) odds[i]["hwrw"[i] - 'a'] = 0.95f;
    const std::string plain = w.ac.best("hwrw", odds);
    odds[1]['e' - 'a'] = odds[3]['e' - 'a'] = 0.4f;
    odds[1]['w' - 'a'] = odds[3]['w' - 'a'] = 0.5f;
    CHECK(plain.empty() && w.ac.best("hwrw", odds) == "here");
    // Other words to choose from right after the space: what was typed and the next guesses, or guesses it wasn't sure of.
    Box c;
    c.type("Hllo, ");
    CHECK(c.text == "Hello, " && c.ac.others().size() >= 2 && c.ac.others()[0] == "Hllo");
    const std::string next = c.ac.others()[1];
    c.show(c.ac.choose(1));
    CHECK(c.text == next + ", " && c.ac.others()[1] == "Hello");
    CHECK(c.type("<") == "Hllo, " && c.ac.others().empty());  // Backspace still puts back what was typed
    Box d;
    d.type("teh ");
    d.show(d.ac.choose(0));
    CHECK(d.text == "teh " && d.type("teh ") == "teh teh ");  // chosen: left alone from then on
    CHECK(d.ac.others().empty() && d.ac.choose(0).empty());
    CHECK(d.type("wierd ") == "teh teh wierd " && !d.ac.others().empty());  // not sure: only offered
    const std::string guess = d.ac.others()[0];
    d.show(d.ac.choose(0));
    CHECK(d.text == "teh teh " + guess + " " && d.ac.others()[0] == "wierd");
    CHECK(d.type("a").back() == 'a' && d.ac.others().empty() && d.ok && d.down.empty());
    fht::AutoCorrect none;
    std::string e;
    CHECK(!none.load("/nonexistent", e) && !e.empty() && !none.loaded());
}

// The small keyboard on the touchpad: its button, words, taps and Backspace.
static void test_small_keyboard() {
    using SK = SurfaceKeyboard;
    using namespace fht::keyboardview;
    int runs = 0;
    for (Place place : {Place::Right, Place::Left, Place::Below, Place::Alone}) {
        SK k;
        k.configure(KeyboardSettings{});
        k.set_runner([&](const float*, const float*, float* o, SK::State&) { return ++runs, std::fill_n(o, SK::kKeys + 4, 0.0f), true; });
        k.set_pad(place);
        std::vector<SK::Tip> path;
        k.set_word_reader([&](const std::vector<SK::Tip>& p) { return path = p, std::vector<std::string>{"pat", "put"}; });
        SK::Board b;
        b.valid = true;
        b.origin = {0, 0.75f, 0}, b.x = {1, 0, 0}, b.y = {0, 0, 1}, b.z = {0, -1, 0};
        k.set_board(b);
        SK::Hand h[2];
        SK::Hand& hand = h[place == Place::Left ? 0 : 1];
        if (place == Place::Alone) {  // the other hand beside it
            h[0].present = true;
            h[0].confidence = 0.9f;
            for (Vec3& p : h[0].pts) p = {-0.1f, 0.74f, 0};
            for (Vec3& p : h[0].lm) p = {-0.1f, 0.74f, 0};
            CHECK(k.hand_at(h[0].lm, false));
            for (Vec3& p : h[0].lm) p.x = -0.2f;
            CHECK(!k.hand_at(h[0].lm, false));  // free to point the laser
        }
        if (place == Place::Right) {  // on Enter the middle finger is over the touchpad: still typing
            SK::Landmarks lm{};
            auto at = [&](float index, float middle, float middle_down) {
                lm[1] = {index * 0.001f, 0.76f, 0}, lm[2] = {middle * 0.001f, 0.76f - middle_down * 0.001f, -0.01f};
                return k.over_keys(lm);
            };
            CHECK(at(135, 165, 0) && !at(165, 190, 0) && !at(145, 165, 10) && at(60, 85, 0));
        }
        if (place == Place::Left) {  // the left hand's: its middle finger is over the touchpad with the index on Tab
            SK::Landmarks lm{};
            auto at = [&](float index, float middle) {
                lm[1] = {index * 0.001f, 0.76f, -0.019f}, lm[2] = {middle * 0.001f, 0.76f, -0.029f};
                return k.over_keys(lm);
            };
            CHECK(at(-114, -140) && !at(-150, -172) && at(-60, -85));
            SK::Landmarks far{};
            for (Vec3& p : far) p = {-0.25f, 0.74f, 0};  // at the touchpad's far side: still at the keyboard, no laser
            CHECK(k.hand_at(far, false));
        }
        int64_t t = 1'000'000'000;
        std::string out;
        auto frame = [&](float x, float y, float z, int touch) {  // the index finger, where it is on the small keyboard
            const Area a = on_pad(place, {x, y, 0, 0});
            hand.on_pad = true;
            hand.touch = touch;
            for (int p = 0; p < 15; ++p) hand.pts[p] = {(a.x + (p / 3 - 1) * 15) * 1e-3f, 0.75f - (p / 3 == 1 ? z : -30) * 1e-3f, a.y * 1e-3f};
            for (int i = 0; i < 21; ++i) hand.lm[i] = hand.pts[i % 15];
            k.push(t += 30'000'000, h, Pose{}, place == Place::Alone);  // there it's never run
            const std::vector<SK::Key> keys = k.take();
            k.sent(keys);
            for (const SK::Key& e : keys)
                if (e.kind != SK::Key::kUp) out += e.vk == 8 ? "<" : e.vk == 32 ? "_" : e.vk == 16 ? "" : std::string(1, static_cast<char>(e.vk));
        };
        auto lift = [&](float x, float y) {
            for (int i = 0; i < 8; ++i) frame(x, y, -20, 0);
            return std::exchange(out, "");
        };
        auto tap = [&](float x, float y) {
            for (int i = 0; i < 4; ++i) frame(x, y, 0, 1);
            return lift(x, y);
        };
        const float px = 80.75f, ax = -85.5f, tx = -14.25f;  // P, A, T
        CHECK(k.has_small() && !k.small() && tap(ax, 0).empty() && !k.small());  // still the touchpad
        CHECK(tap(-85, -49).empty() && k.small());
        CHECK(tap(-90, -36) == "1" && tap(-71, -36) == "2" && tap(81, -36) == "0" && tap(tx, -20) == "T");
        CHECK(tap(ax, 0) == "A" && tap(0, 35) == "_" && tap(65, 19) == "<");
        auto swipe = [&](bool breaks) {
            for (int i = 0; i < 4; ++i) frame(px, -19, 0, 1);
            for (int i = 0; i <= 20; ++i) frame(px + (ax - px) * i / 20, -19 + 19 * i / 20.0f, 0, breaks && (i == 9 || i == 10) ? 0 : 1);
            for (int i = 0; i <= 10; ++i) frame(ax + (tx - ax) * i / 10, -19 * i / 10.0f, 0, 1);
            CHECK(k.swiping() && std::fabs(k.on_desk(k.swiping()->back().mm).x - on_pad(place, {tx, 0, 0, 0}).x) < 0.1f);
            return lift(tx, -19);
        };
        CHECK(swipe(false) == "P<_PAT");
        CHECK(std::fabs(path.front().mm.x - px) < 0.1f && std::fabs(path.back().mm.x - tx) < 0.1f && std::fabs(path.back().mm.y + 19) < 0.1f);
        CHECK(swipe(true) == "P<_PAT");  // the touch breaking off for two frames
        const Area word = small_suggestion_area(0);
        CHECK(tap(word.x, word.y) == "<<<PUT" && tap(word.x + word.w, word.y).empty());
        CHECK(tap(65, 19) == "<<<<");  // the word and its space
        CHECK(tap(-85, -49).empty() && !k.small() && tap(ax, 0).empty());
    }
    CHECK(runs == 0);  // Meta's keyboard model isn't needed for it
}

// The dash's buttons, and the handle that carries the keyboard.
static void test_keyboard_dash() {
    using SK = SurfaceKeyboard;
    using namespace keyboardview;
    for (const Place place : {Place::None, Place::Right, Place::Alone}) {
        SK k;
        int64_t t = 1'000'000'000;
        SK::Board b;
        b.valid = true;
        b.origin = {0, 0.75f, -0.4f};
        b.x = {1, 0, 0}; b.y = {0, 0, 1}; b.z = {0, -1, 0};
        int sym = 0;
        k.set_runner([&](const float*, const float*, float* out, SK::State&) {
            std::fill_n(out, SK::kKeys + 4, 0.0f);
            out[sym] = 10;
            out[SK::kKeys] = out[SK::kKeys + 2] = 10;
            return true;
        });
        k.set_pad(place);
        k.set_board(b);
        SK::Hand h[2];
        auto frame = [&](float x, float y, float up) {  // the right hand's index fingertip, the others higher
            h[1].present = true;
            h[1].confidence = 0.9f;
            for (int d = 0; d < 5; ++d)
                for (int j = 0; j < 3; ++j)
                    h[1].pts[3 * d + j] = h[1].lm[d] = b.origin + Vec3{x + 19.0f * (d - 1), up + (d == 1 ? 0 : 20), y} * 0.001f;
            k.push(t, h, Pose{});
            t += 30'000'000;
        };
        std::string typed;
        auto press = [&](int i, float from) {
            const Area a = dash_area(place, i);
            for (int n = 0; n < 12; ++n) frame(a.x, a.y, from);
            sym = 20;  // what Meta's model makes of it
            for (int n = 0; n < 6; ++n) frame(a.x, a.y, 0);
            sym = 0;
            for (int n = 0; n < 12; ++n) frame(a.x, a.y, from);
            for (const SK::Key& key : k.take()) typed += std::to_string(key.vk);
            return k.button();
        };
        for (int i = 0; i < dash_count(place); ++i)
            if (dash_button(place, i) < kFullPad) CHECK(press(i, 25) == dash_button(place, i) && k.button() == -1);
        CHECK(press(1, 120) == -1);  // a hand landing there from above
        CHECK(typed.empty());

        // Pinched at the handle: it follows, level, and stays at the desk's height.
        float tip = 0;
        auto pinch = [&](Vec3 at, float gap_mm, float turn) {  // in the keyboard's first frame, mm, y up
            SK::Landmarks lm{};
            const Vec3 p = b.origin + at * 0.001f, along = Vec3{std::sin(turn), 0, std::cos(turn)}, side = Vec3{along.z, 0, -along.x};
            lm.fill(p);
            lm[0] = p + side * (gap_mm * 0.0005f);
            lm[1] = p - side * (gap_mm * 0.0005f);
            // The hand behind it, tipped back by `tip` about the pinch.
            const Vec3 up{0, 1, 0}, back = along * std::cos(tip) + up * std::sin(tip);
            lm[5] = p - back * 0.12f;
            lm[8] = p - back * 0.04f - side * 0.03f;
            lm[17] = p - back * 0.04f + side * 0.03f;
            k.watch_handle(t, {nullptr, &lm});
            const bool there = k.hand_at(lm, false);
            t += 30'000'000;
            return there;
        };
        const Area a = handle_area(place);
        const float pi = 3.14159265f;  // away from you
        auto drag = [&](Vec3 by, float turn) {
            for (int i = 0; i < 5; ++i) CHECK(pinch({a.x, 10, a.y}, 60, pi));
            for (int i = 0; i <= 20; ++i) pinch(Vec3{a.x, 10, a.y} + by * (i / 20.0f), 8, pi + turn * i / 20.0f);
            for (int i = 0; i < 20; ++i) pinch(Vec3{a.x, 10, a.y} + by, 8, pi + turn);
        };
        for (int i = 0; i < 5; ++i) pinch({a.x, 10, a.y}, 8, pi);  // already pinching when it got there
        CHECK(k.grabbed_by() == -1);
        drag({200, 12, -100}, 0);
        CHECK(k.grabbed_by() == 1 && distance(k.board().origin, b.origin + Vec3{0.2f, 0, -0.1f}) < 0.002f && k.board().x.x > 0.9999f);
        for (int i = 0; i < 3; ++i) pinch({a.x + 200, 10, a.y - 100}, 60, pi);
        CHECK(k.grabbed_by() == -1 && k.board().valid);
        b = k.board();
        drag({0, 100, 0}, 0.5f);  // lifted, and turned: the pinched point stays in the fingers
        const SK::Board& now = k.board();
        const Vec3 held = now.origin + (now.x * a.x + now.y * a.y) * 0.001f, was = b.origin + (b.x * a.x + b.y * a.y) * 0.001f;
        CHECK(std::fabs(now.origin.y - b.origin.y - 0.085f) < 0.002f && std::hypot(held.x - was.x, held.z - was.z) < 0.002f);
        CHECK(std::fabs(std::acos(now.x.x) - (0.5f - 0.0873f)) < 0.01f && std::fabs(dot(now.x, now.y)) < 1e-4f && now.x.y == 0);
        auto lose = [&] { for (int i = 0; i < 20; ++i, t += 30'000'000) k.watch_handle(t, {nullptr, nullptr}); };
        lose();  // the hand is lost: let go
        CHECK(k.grabbed_by() == -1);

        // Tipped with the hand: near the desk it stays level, up in the air it takes the hand's angle, and it's level again
        // once it's nearly so.
        const auto tilt = [&] { return std::acos(-k.board().z.y); };
        const SK::Board level = b;
        for (const float up : {0.0f, 100.0f}) {
            k.set_board(b = level);
            for (int i = 0; i < 5; ++i) pinch({a.x, 10, a.y}, 60, pi);
            for (int i = 0; i <= 60; ++i) tip = 0.6f * std::min(1.0f, i / 40.0f), pinch({a.x, 10 + up * std::min(1.0f, i / 20.0f), a.y}, 8, pi);
            CHECK(std::fabs(tilt() - (up ? 0.6f : 0)) < 0.01f);
            const SK::Board& c = k.board();
            CHECK(std::fabs(dot(c.x, c.y)) < 1e-4f && distance(cross(c.x, c.y), c.z) < 1e-4f && std::fabs(length(c.y) - 1) < 1e-4f);
            if (up) CHECK(c.y.y > 0.5f || c.y.y < -0.5f);
            const Vec3 pinched = c.origin + (c.x * a.x + c.y * a.y) * 0.001f;
            CHECK(std::hypot(pinched.x - level.origin.x - a.x * 0.001f, pinched.z - level.origin.z - a.y * 0.001f) < 0.012f);
            if (up)
                for (int i = 0; i <= 80; ++i) tip = 0.6f - 0.5f * std::min(1.0f, i / 40.0f), pinch({a.x, 10 + up, a.y}, 8, pi);
            CHECK(tilt() < 0.001f);
            tip = 0;
            lose();
        }

        // Up in the air it stays there, level, and knows it; tilted there without lifting it again; and back on the desk.
        k.set_board(b = level);
        auto carry = [&](Vec3 from, float up, float tipped) {
            for (int i = 0; i < 5; ++i) pinch(from, 60, pi);
            for (int i = 0; i <= 60; ++i) tip = tipped * std::min(1.0f, i / 40.0f), pinch(from + Vec3{0, up * std::min(1.0f, i / 20.0f), 0}, 8, pi);
            tip = 0;
            lose();
        };
        carry({a.x, 10, a.y}, 30, 0);
        CHECK(!k.in_air());
        k.set_board(level);
        carry({a.x, 10, a.y}, 100, 0);
        CHECK(k.in_air() && tilt() < 0.001f && std::fabs(k.board().origin.y - level.origin.y - 0.085f) < 0.001f);
        carry({a.x, 95, a.y}, 5, 0.6f);
        CHECK(k.in_air() && std::fabs(tilt() - 0.6f) < 0.01f);
        k.set_board(level);
        carry({a.x, 10, a.y}, 100, 0);
        carry({a.x, 95, a.y}, -90, 0.6f);
        CHECK(!k.in_air() && tilt() < 0.001f && std::fabs(k.board().origin.y - level.origin.y) < 0.001f);

        // Locked, the handle and pats do nothing; Close takes the lock off too.
        b = k.board();
        int lock = 0, close = 0;
        for (int i = 0; i < dash_count(place); ++i) (dash_button(place, i) == kLock ? lock : dash_button(place, i) == kClose ? close : sym) = i;
        sym = 0;
        k.set_board(b = [&] { SK::Board l = b; l.x = {1, 0, 0}; l.y = {0, 0, 1}; return l; }());
        CHECK(press(lock, 25) == kLock && k.locked());
        drag({200, 0, 0}, 0);
        CHECK(k.grabbed_by() == -1 && distance(k.board().origin, b.origin) < 1e-6f);
        CHECK(press(lock, 25) == kLock && !k.locked());
        if (place == Place::Right) {  // the keys turn into a touchpad and back; typing there does nothing
            CHECK(press(kFullPad, 25) == kFullPad && k.pad() == Place::Full && k.board().valid && !k.has_small());
            const int runs = k.runs;
            sym = 20;
            for (float up : {25.0f, 0.0f}) for (int n = 0; n < 12; ++n) frame(0, 0, up);
            sym = 0;
            CHECK(k.take().empty() && k.runs == runs);
            CHECK(press(kFullPad, 25) == kFullPad && k.pad() == Place::Right && k.runs > runs);
        }
        CHECK(press(lock, 25) == kLock && press(close, 25) == kClose && !k.board().valid && !k.locked());
    }
}

// Held keys: down while the fingertip that typed them stays on the desk, and always let go in the end.
static void test_keyboard_hold() {
    using SK = SurfaceKeyboard;
    using K = SK::Key;
    KeyboardSettings ks;
    CHECK(fht::parse_hold("Backspace, space arrows", ks) && !ks.hold_all && ks.hold == (std::vector<int>{8, 32, 37, 38, 39, 40}));
    CHECK(fht::parse_hold("off", ks) && ks.hold.empty() && fht::parse_hold("all", ks) && ks.hold_all);
    CHECK(!fht::parse_hold("enter, wasd", ks) && ks.hold == std::vector<int>{13} && !ks.hold_all);

    struct Rig {
        SK k;
        int sym = 0;       // what the model says this frame
        int64_t t = 1'000'000'000;
        SK::Board b;
        SK::Hand h[2];
        Vec3 tip[2][5];    // mm in the keyboard's frame, z up here
        explicit Rig(const char* hold) {
            KeyboardSettings s;
            fht::parse_hold(hold, s);
            s.swipe_backspace = false;  // with it Backspace waits (test_keyboard_swipes)
            k.configure(s);
            k.set_runner([this](const float*, const float*, float* out, SK::State&) {
                std::fill_n(out, SK::kKeys + 4, 0.0f);
                out[sym] = 10;
                out[SK::kKeys] = out[SK::kKeys + 2] = 10;  // no Shift, no Alt
                return true;
            });
            b.valid = true;
            b.origin = {0, 0.75f, -0.4f};
            b.x = {1, 0, 0}; b.y = {0, 0, 1}; b.z = {0, -1, 0};
            k.set_board(b);
            for (int s2 = 0; s2 < 2; ++s2) {
                h[s2].present = true;
                h[s2].confidence = 0.9f;
                for (int d = 0; d < 5; ++d) tip[s2][d] = {(s2 ? 1.0f : -1.0f) * (10.0f + 19 * d), d ? 0.0f : 45.0f, 15};
            }
        }
        std::string frame(int s = 0) {  // "+8" down, "-8" up, "8" a tap
            sym = s;
            for (int s2 = 0; s2 < 2; ++s2)
                for (int p = 0; p < 15; ++p) {
                    Vec3 v = tip[s2][p / 3];
                    h[s2].pts[p] = b.origin + Vec3{v.x, v.z, v.y} * 0.001f;
                }
            k.push(t, h, Pose{});
            t += 30'000'000;
            return keys();
        }
        std::string keys() {
            std::string r;
            for (const K& x : k.take()) r += (x.kind == K::kDown ? "+" : x.kind == K::kUp ? "-" : "") + std::to_string(x.vk) + " ";
            return r;
        }
    };
    auto sym_of = [](int vk) {
        for (int i = 0; i < SK::kKeys; ++i) if (SK::alphabet()[i] == vk) return i;
        return 0;
    };
    const int bksp = sym_of(8), a = sym_of('A'), w = sym_of('W'), d = sym_of('D'), right = sym_of(39);
    auto press_bksp = [&](Rig& r) {  // the right little finger reaches up to Backspace
        r.frame();
        r.tip[1][4] = {135, -38, 0};
        r.frame();
        return r.frame(bksp);  // named a frame after it landed
    };
    {
        Rig r("backspace, enter, arrows");
        CHECK(press_bksp(r) == "+8 ");
        for (int i = 0; i < 40; ++i) { r.tip[1][4].z = i % 2 ? 3.0f : -2.0f; CHECK(r.frame() == ""); }  // wobbling 5 mm: held
        r.tip[1][4].z = 12;
        CHECK(r.frame() == "" && r.frame() == "-8 ");  // up for two frames: not a glitch
        CHECK(r.frame() == "");
        r.tip[0][4] = {-85, 0, 0};
        r.frame();
        CHECK(r.frame(a) == "65 ");  // letters stay taps
    }
    {  // held for 20 s while the tracking wanders: noise of a few mm, a spike now and then, a slow drift of 6 mm up
        Rig r("backspace");
        CHECK(press_bksp(r) == "+8 ");
        unsigned seed = 7;
        auto noise = [&](float mm) { seed = seed * 1103515245u + 12345u; return ((seed >> 16 & 1023) / 511.5f - 1) * mm; };
        std::string out;
        for (int i = 0; i < 660; ++i) {
            r.tip[1][4].z = 6.0f * static_cast<float>(i) / 660 + noise(3) + (i % 90 == 50 ? 11.0f : i % 90 == 70 ? -9.0f : 0.0f);
            out += r.frame();
        }
        CHECK(out == "" && r.k.held_vk() == 8);
        r.tip[1][4].z = 20;
        out = r.frame() + r.frame();
        CHECK(out == "-8 " && r.k.held_vk() == 0 && r.k.last_release.find("lifted") != std::string::npos);
    }
    {  // lifted slowly: let go in the end
        Rig r("backspace");
        CHECK(press_bksp(r) == "+8 ");
        std::string out;
        for (int i = 0; i < 60; ++i) { r.tip[1][4].z = 0.4f * static_cast<float>(i); out += r.frame(); }
        CHECK(out == "-8 ");
    }
    {  // a quick tap, over before the model names it
        Rig r("backspace");
        r.frame();
        r.tip[1][4] = {135, -38, 0};
        r.frame();
        r.tip[1][4].z = 15;
        CHECK(r.frame(bksp) == "8 ");
    }
    {  // typed again, typing something else, sliding away
        Rig r("backspace");
        CHECK(press_bksp(r) == "+8 ");
        r.frame();
        CHECK(r.frame(bksp) == "-8 +8 ");
        CHECK(r.frame(a) == "-8 65 ");
        r.frame();
        CHECK(r.frame(bksp) == "+8 ");
        r.tip[1][4].y -= 30;  // sideways, it's a swipe
        CHECK(r.frame() == "" && r.frame() == "-8 ");
    }
    {  // the hand goes: let go after 100 ms; both gone, or the keyboard moved: at once
        Rig r("backspace");
        CHECK(press_bksp(r) == "+8 ");
        r.h[1].present = false;
        CHECK(r.frame() == "" && r.frame() == "" && r.frame() == "");
        CHECK(r.frame() == "-8 ");
        Rig r2("backspace");
        press_bksp(r2);
        r2.k.lost();
        CHECK(r2.keys() == "-8 ");
        Rig r3("backspace");
        press_bksp(r3);
        r3.k.set_board(r3.b);
        CHECK(r3.keys() == "-8 ");
    }
    {  // arrows (their place isn't known): the right hand's finger that came down
        Rig r("arrows");
        r.frame();
        r.tip[1][3] = {170, 40, 0};
        r.frame();
        CHECK(r.frame(right) == "+39 ");
        r.tip[1][3].z = 15;
        CHECK(r.frame() == "" && r.frame() == "-39 ");
    }
    {  // an arrow pressed by a finger that was still sliding in: held where it ends up
        Rig r("arrows");
        r.frame();
        r.tip[1][3] = {130, 40, 0};
        r.frame();
        r.tip[1][3] = {165, 40, -1};
        CHECK(r.frame(right) == "+39 ");
        for (int i = 0; i < 20; ++i) CHECK(r.frame() == "");
    }
    {  // the keyboard moved to the desk's height with a key down: still held, and lifting still lets go
        Rig r("backspace");
        CHECK(press_bksp(r) == "+8 ");
        r.k.shift_height(12);
        for (int i = 0; i < 10; ++i) CHECK(r.frame() == "");
        r.tip[1][4].z = 14;
        CHECK(r.frame() == "" && r.frame() == "-8 ");
    }
    {  // games: W and D together, each let go by its own finger
        Rig r("all");
        r.frame();
        r.tip[0][3] = {-71, -19, 0};
        r.frame();
        CHECK(r.frame(w) == "+87 ");
        r.tip[0][1] = {-47, 0, 0};
        r.frame();
        CHECK(r.frame(d) == "+68 ");
        r.tip[0][3].z = 15;
        CHECK(r.frame() == "" && r.frame() == "-87 ");
        r.tip[0][1].z = 15;
        CHECK(r.frame() == "" && r.frame() == "-68 ");
        CHECK(r.frame(sym_of(32)) == "32 ");  // Space is a tap even so (a resting thumb held it down)
        KeyboardSettings both;
        CHECK(fht::parse_hold("all, space", both) && both.hold_all && both.hold == std::vector<int>{32});
    }
    {  // off
        Rig r("off");
        CHECK(press_bksp(r) == "8 ");
    }
}

// Keeping the keyboard at the desk's height.
static void test_keyboard_desk() {
    using SK = SurfaceKeyboard;
    constexpr float desk = 0.75f;
    auto two = [](float tips_y, bool curled, SK::Hand h[2], float aside = 0) {  // both hands, fingertips at this height; curled: home row
        for (int s = 0; s < 2; ++s) {
            h[s].present = true;
            h[s].confidence = 0.9f;
            h[s].lm = flat_hand_room(tips_y, 0, false, s ? 0.10f : -0.10f);
            if (s == 0)  // a left hand is the mirror image
                for (Vec3& p : h[s].lm) p.x = -0.10f - (p.x + 0.10f);
            if (curled)
                for (int f = 0; f < 4; ++f) h[s].lm[9 + 3 * f].y += 0.025f;
            for (Vec3& p : h[s].lm) p.x += aside;  // not a long rest, which would place it again
            for (int p = 0; p < 15; ++p) h[s].pts[p] = h[s].lm[p / 3];
        }
    };
    struct Rig {
        SK k;
        SK::Hand h[2];
        int64_t t = 1'000'000'000;
        Rig() {
            k.set_runner([](const float*, const float*, float* out, SK::State&) { std::fill_n(out, SK::kKeys + 4, 0.0f); out[0] = 10; return true; });
        }
        void frame() {
            for (int s = 0; s < 2; ++s) k.watch_desk(t, s, h[s].lm);
            k.push(t, h, Pose{});
            t += 28'000'000;
        }
        float y() const { return k.board().origin.y * 1000; }
    };
    // Where the fingertips press is the desk: the keyboard follows, up and down, and stays there after two odd ones.
    for (float off : {12.0f, -8.0f}) {
        Rig r;
        for (int i = 0; i < 45; ++i) { two(desk + 0.007f, false, r.h); r.frame(); }
        const float y = r.y();
        r.k.shift_height(off);
        bool press = false;
        r.k.set_runner([&](const float*, const float*, float* out, SK::State&) {
            std::fill_n(out, SK::kKeys + 4, 0.0f);
            out[press ? 1 : 0] = 10;  // Space
            return true;
        });
        auto type = [&](int n, float at) {
            for (int i = 0; i < n * 14; ++i) {
                two(at + (i % 14 < 5 ? 0.0f : 0.012f), true, r.h, i / 14 % 2 * 0.02f);
                press = i % 14 == 3;
                r.frame();
            }
        };
        type(20, desk + 0.007f);
        CHECK(std::fabs(r.y() - y) < 4.1f && r.k.placements == 1);
        const float settled = r.y();
        type(2, desk - 0.015f);
        type(20, desk + 0.007f);
        CHECK(r.y() == settled);
    }
    // Locked, or at an angle (in the air), its height is what it is: not from presses, hands below it or flat ones on it.
    for (const bool angle : {false, true}) {
        Rig r;
        for (int i = 0; i < 45; ++i) { two(desk + 0.007f, false, r.h); r.frame(); }
        if (angle) {
            SK::Board b = r.k.board();
            b.y = {b.y.x * std::cos(0.3f), std::sin(-0.3f), b.y.z * std::cos(0.3f)};
            b.z = cross(b.x, b.y);
            r.k.set_board(b);
        } else {
            const keyboardview::Area a = keyboardview::dash_area(keyboardview::Place::None, keyboardview::kDashButtons - 3);
            const SK::Board b = r.k.board();
            for (float up : {25.0f, 0.0f, 25.0f})
                for (int i = 0; i < 8; ++i) {
                    r.h[0].present = false;
                    for (int p = 0; p < 15; ++p) r.h[1].pts[p] = b.origin + (b.x * (a.x + p / 3 * 19.0f - 19) + b.y * a.y - b.z * (up + (p / 3 == 1 ? 0 : 20))) * 0.001f;
                    for (Vec3& p : r.h[1].lm) p = r.h[1].pts[3];
                    r.frame();
                }
            CHECK(r.k.locked());
        }
        r.k.shift_height(10);
        const float y = r.y();
        bool press = false;
        r.k.set_runner([&](const float*, const float*, float* out, SK::State&) {
            std::fill_n(out, SK::kKeys + 4, 0.0f);
            out[press ? 1 : 0] = 10;
            return true;
        });
        for (int i = 0; i < 400; ++i) {
            two(desk + (i < 200 ? 0.007f : -0.025f) + (i % 14 < 5 ? 0.0f : 0.012f), true, r.h, i / 14 % 2 * 0.02f);
            press = i % 14 == 3;
            r.frame();
        }
        for (int i = 0; i < 45; ++i) { two(desk + 0.007f, false, r.h); r.frame(); }
        CHECK(r.y() == y);
    }
    for (const bool pats : {false, true}) {  // closed: a short rest doesn't bring it back, a long one or two pats do
        Rig r;
        auto rest = [&](int frames) { for (int i = 0; i < frames; ++i) { two(desk + 0.007f, false, r.h); r.frame(); } };
        rest(45);
        CHECK(r.k.board().valid);
        const keyboardview::Area a = keyboardview::dash_area(keyboardview::Place::None, keyboardview::kDashButtons - 2);
        const SK::Board b = r.k.board();
        for (float up : {25.0f, 0.0f})  // one finger on Close
            for (int i = 0; i < 8; ++i) {
                r.h[0].present = false;
                for (int p = 0; p < 15; ++p) r.h[1].pts[p] = b.origin + (b.x * (a.x + p / 3 * 19.0f - 19) + b.y * a.y - b.z * (up + (p / 3 == 1 ? 0 : 20))) * 0.001f;
                for (Vec3& p : r.h[1].lm) p = r.h[1].pts[3];
                r.frame();
            }
        CHECK(!r.k.board().valid);
        rest(60);
        CHECK(!r.k.board().valid);
        if (pats) {
            for (int n = 0; n < 2; ++n)
                for (float up : {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.0f, 0.0f, 0.0f}) { two(desk + 0.007f + up, false, r.h); r.frame(); }
            rest(30);
        } else {
            rest(60);
        }
        CHECK(r.k.board().valid);
    }
    {  // a hand on each thigh, level and flat: too far apart for a keyboard
        Rig r;
        for (int i = 0; i < 90; ++i) {
            two(desk + 0.007f, false, r.h);
            const float more = 0.17f - length(r.h[0].lm[0] - r.h[1].lm[0]);
            for (Vec3& p : r.h[1].lm) p.x += more;
            r.frame();
        }
        CHECK(!r.k.board().valid && r.k.rest_check.find("thumbs 170 mm apart (<= 150)") != std::string::npos);
        for (int i = 0; i < 45; ++i) { two(desk + 0.007f, false, r.h); r.frame(); }
        CHECK(r.k.board().valid);
    }
    {  // hands coming down slowly, still flat: placed on the desk, not on the way
        Rig r;
        for (int i = 0; i < 130; ++i) { two(desk + 0.007f + std::max(0.0f, 0.040f - 0.0006f * i), false, r.h); r.frame(); }
        CHECK(r.k.board().valid && std::fabs(r.y() - 757) < 3);
        CHECK(r.k.placements == 1);
    }
    {  // hovering 20 mm over the desk for a second places it too high; typing pulls it down
        Rig r;
        for (int i = 0; i < 45; ++i) { two(desk + 0.027f, false, r.h); r.frame(); }
        CHECK(r.k.board().valid && std::fabs(r.y() - 777) < 1);
        for (int i = 0; i < 200; ++i) { two(desk + (i % 9 < 5 ? 0.004f : 0.016f), true, r.h); r.frame(); }
        CHECK(r.y() > 750 && r.y() < 763);
        CHECK(r.k.placements == 1);
        const float y = r.y();
        for (int i = 0; i < 300; ++i) { two(desk + (i % 9 < 5 ? 0.004f : 0.016f), true, r.h); r.frame(); }
        CHECK(r.y() == y);  // and stays
    }
    {  // placed right: typing, curled rests, odd wrong poses, hovering and hands under the desk leave it alone
        Rig r;
        for (int i = 0; i < 45; ++i) { two(desk + 0.007f, false, r.h); r.frame(); }
        const float y = r.y();
        for (int i = 0; i < 400; ++i) { two(desk + (i % 40 == 7 ? -0.02f : i % 9 < 5 ? 0.001f : 0.016f), true, r.h); r.frame(); }
        for (int i = 0; i < 200; ++i) { two(desk + 0.002f, true, r.h); r.frame(); }
        for (int i = 0; i < 200; ++i) { two(desk + 0.060f, true, r.h, i / 40 % 2 * 0.02f); r.frame(); }
        for (int i = 0; i < 200; ++i) { two(desk - 0.080f, true, r.h, i / 40 % 2 * 0.02f); r.frame(); }
        CHECK(r.y() == y);
        // Too low by 12 mm: resting flat for a second lifts it, without placing it again.
        r.k.shift_height(12);
        for (int i = 0; i < 45; ++i) { two(desk + 0.007f, false, r.h); r.frame(); }
        CHECK(std::fabs(r.y() - y) < 1 && r.k.placements == 1);
        // Flat hands tracked 17 mm higher than typing ones (the Frame, 2026-12-22): once typing has shown where the desk
        // is, they don't pull the keyboard up again.
        Rig q;
        for (int i = 0; i < 45; ++i) { two(desk + 0.022f, false, q.h); q.frame(); }
        for (int i = 0; i < 200; ++i) { two(desk + (i % 9 < 5 ? 0.0f : 0.016f), true, q.h); q.frame(); }
        const float typing = q.y();
        CHECK(typing < 760);
        for (int i = 0; i < 60; ++i) { two(desk + 0.022f, false, q.h); q.frame(); }
        CHECK(q.y() == typing && q.k.placements == 1);
        // At the keyboard (typing, hovering just above, on the touchpad beside it) or not: raised, off the desk's edge.
        auto at = [&](float up, float aside, float back, bool was) {
            SK::Landmarks lm = r.h[0].lm;
            two(r.k.board().origin.y + up, true, r.h);
            lm = r.h[0].lm;
            for (Vec3& p : lm) p = p + Vec3{aside, 0, back};
            return r.k.hand_at(lm, was);
        };
        CHECK(at(0, 0, 0, false) && at(0.04f, 0, 0, false) && at(0, 0.30f, 0, false));
        CHECK(!at(0.12f, 0, 0, true) && !at(0, 0.60f, 0, true) && !at(0, 0, 0.25f, true));
        CHECK(!at(0.075f, 0, 0, false) && at(0.075f, 0, 0, true));  // a little slack on the way out
    }
}

// Pressing Space or Backspace and sliding: the text cursor moves, words are highlighted.
static void test_keyboard_swipes() {
    using SK = SurfaceKeyboard;
    struct Rig {
        SK k;
        SK::Hand h[2];
        int64_t t = 1'000'000'000;
        int types = 0;  // the key code the model names now
        std::string out;
        explicit Rig(const KeyboardSettings& s = {}) {
            k.configure(s);
            k.set_runner([this](const float*, const float*, float* o, SK::State&) {
                std::fill_n(o, SK::kKeys + 4, 0.0f);
                for (int i = 0; i < SK::kKeys; ++i)
                    if (SK::alphabet()[i] == types) o[i] = 10;
                o[SK::kKeys] = o[SK::kKeys + 2] = 10;  // Shift and Alt off
                return true;
            });
            SK::Board b;
            b.valid = true;
            b.origin = {0, 0.75f, 0}, b.x = {1, 0, 0}, b.y = {0, 0, 1}, b.z = {0, -1, 0};
            k.set_board(b);
        }
        void frame(float x, float y, float z) {  // the right thumb, mm on the keyboard; the other fingers above it
            h[1].present = true;
            h[1].confidence = 0.9f;
            for (int p = 0; p < 15; ++p) h[1].pts[p] = {(x + (p < 3 ? 0 : 30.0f)) * 1e-3f, 0.75f - (p < 3 ? z : -60.0f) * 1e-3f, y * 1e-3f};
            for (int i = 0; i < 21; ++i) h[1].lm[i] = h[1].pts[i % 15];
            k.push(t, h, Pose{});
            t += 30'000'000;
            const std::vector<SK::Key> keys = k.take();
            k.sent(keys);
            for (const SK::Key& e : keys) {
                const char* n = e.vk == 8 ? "B" : e.vk == 32 ? "_" : e.vk == 37 ? "<" : e.vk == 39 ? ">" : e.vk == 17 ? "C" : e.vk == 16 ? "S" : "a";
                out += std::string(e.kind == SK::Key::kDown ? "+" : e.kind == SK::Key::kUp ? "-" : "") + n;
            }
        }
        void press(int vk, float x, float y) {
            for (int i = 0; i < 8; ++i) frame(x, y, -20);
            for (int i = 0; i < 3; ++i) frame(x, y, 0);
            types = vk;
            frame(x, y, 0);
            types = 0;
            for (int i = 0; i < 6; ++i) frame(x, y, 0);
        }
        void slide(float x0, float x1, float y, float mm_s, float z = 0) {
            const int n = std::max(1, static_cast<int>(std::fabs(x1 - x0) / (mm_s * 0.03f)));
            for (int i = 1; i <= n; ++i) frame(x0 + (x1 - x0) * i / n, y, z);
        }
        void lift(float x, float y) {
            for (int i = 1; i < 8; ++i) frame(x - 4.0f * i, y, -6.0f * i);  // off to the side, as thumbs do
        }
        std::string take() {
            std::string s;
            s.swap(out);
            return s;
        }
    };
    auto count = [](const std::string& s, char c) { return std::count(s.begin(), s.end(), c); };
    {  // along the space bar and back: the Space is taken back, and lifting moves nothing
        Rig r;
        r.press(32, 0, 40);
        CHECK(r.take() == "_");
        r.slide(0, 50, 40, 90);
        std::string s = r.take();
        CHECK(s[0] == 'B' && count(s, '>') >= 7 && count(s, '>') <= 10 && !count(s, '<'));
        CHECK(r.k.held_vk() == 32);
        const auto there = count(s, '>');
        r.slide(50, 20, 40, 90);
        s = r.take();
        CHECK(count(s, '<') >= 9 && count(s, '<') <= 10 && !count(s, '>') && there > 0);
        r.lift(20, 40);
        CHECK(r.take().empty() && r.k.held_vk() == 0);
        r.press('A', 0, 0);  // and typing goes on
        CHECK(r.take() == "a");
    }
    {  // far enough to start, but it ends there: the cursor hasn't moved, so it was a Space
        Rig r;
        r.press(32, 0, 40);
        r.slide(0, 23, 40, 200);
        r.frame(24, 40, 0);
        CHECK(r.k.held_vk() == 32);
        r.lift(24, 40);
        CHECK(r.take() == "_");
    }
    {  // Backspace tapped, the finger already lifting on its way back: nothing is highlighted
        Rig r;
        r.press(8, 137, -38);
        r.frame(137, -38, 7);
        for (float x : {131.0f, 122.0f, 115.0f, 107.0f, 98.0f}) r.frame(x, -36, -2);
        CHECK(r.take() == "B");
    }
    {  // it erases on lifting; kept down, after half a second and then on and on; typing on, at once
        Rig r;
        r.press(8, 137, -38);
        CHECK(r.take().empty() && r.k.held_vk() == 8);
        r.lift(137, -38);
        CHECK(r.take() == "B" && r.k.held_vk() == 0);
        r.press(8, 137, -38);
        for (int i = 0; i < 9; ++i) r.frame(137, -38, 0);
        CHECK(r.take().empty());
        for (int i = 0; i < 40; ++i) r.frame(137, -38, 0);
        const auto n = r.take();
        CHECK(n == std::string(n.size(), 'B') && n.size() >= 27 && n.size() <= 31);
        r.lift(137, -38);
        CHECK(r.take().size() <= 3 && r.k.held_vk() == 0);
        Rig q;
        q.press(8, 137, -38);
        q.types = 'A';
        q.frame(137, -38, 0);
        CHECK(q.take() == "Ba");
    }
    {  // one frame far off is a glitch
        Rig r;
        r.press(32, 0, 40);
        r.frame(40, 40, 0);
        r.frame(0, 40, 0);
        CHECK(r.take() == "_");
    }
    {  // not a swipe: a slow drift, a short slide, a thumb leaving the bar, a lifted one
        Rig r;
        r.press(32, 0, 40);
        r.slide(0, 45, 40, 7);
        CHECK(r.take() == "_");
        Rig q;
        q.press(32, 0, 40);
        q.slide(0, 17, 40, 100);
        CHECK(q.take() == "_");
        Rig u;
        u.press(32, 0, 40);
        for (int i = 1; i <= 10; ++i) u.frame(3.0f * i, 40 - 2.5f * i, 0);
        CHECK(u.take() == "_");
        Rig w;
        w.press(32, 0, 40);
        w.slide(0, 40, 40, 100, -15);
        CHECK(w.take() == "_");
    }
    {  // Backspace: goes up, then a word per 12 mm; back again, fewer; back at the start, none
        Rig r;
        r.press(8, 137, -38);
        CHECK(r.take().empty());
        r.slide(137, 95, -38, 100);
        std::string s = r.take();
        CHECK(s == "+C+S<-S-C+C+S<-S-C+C+S<-S-C");
        r.types = 187;  // passing over the number row types nothing
        r.frame(97, -38, 0);
        r.types = 0;
        CHECK(count(r.take(), 'a') == 0);
        r.slide(97, 137, -38, 100);
        s = r.take();
        CHECK(s.size() > 1 && s.back() == '>' && s[s.size() - 2] == 'C');  // a plain right arrow drops the highlight
        r.press(8, 137, -38);  // sliding right isn't a swipe
        r.take();
        r.slide(137, 158, -38, 100);
        CHECK(count(r.take(), 'C') == 0);
    }
    {  // a word: typed on lifting, a space between two, Backspace takes the last one back
        Rig r;
        std::string next = "it's", other;
        size_t points = 0;
        r.k.set_word_reader([&](const std::vector<SK::Tip>& p) {
            points = p.size();
            std::vector<std::string> words;
            for (const std::string& w : {next, other})
                if (!w.empty()) words.push_back(w);
            return words;
        });
        auto swipe = [&](float to) {
            r.press('A', -80, 0);
            r.slide(-80, to, 0, 200);
            const std::string before = r.take();
            CHECK((r.k.swiping() != nullptr) == (to == 0));  // the trail: only once it's long enough for a word
            CHECK(to != 0 || std::fabs(r.k.swiping()->back().mm.x - to) < 8);
            r.lift(to, 0);
            CHECK(!r.k.swiping());
            return before;
        };
        CHECK(swipe(0) == "a");  // its first letter shows meanwhile
        CHECK(r.take() == "Baaaa" && points > 10);
        next = "i'm";
        CHECK(swipe(0) == "a");
        CHECK(r.take() == "B_+Sa-Saa");
        r.press(8, 137, -38);
        CHECK(r.take().empty());
        r.lift(137, -38);
        CHECK(r.take() == "BBBB");
        r.press('A', -80, 0);  // typed after a swiped word: no space, so an s can be added
        r.lift(-80, 0);
        CHECK(r.take() == "a");
        CHECK(swipe(0) == "a" && r.take()[1] == '_');  // ...but one before the next swiped word
        r.k.cursor_moved();
        CHECK(swipe(0) == "a" && r.take()[1] != '_');  // elsewhere: who knows what's before it
        // Corrected by hand, back to the space before it: that's enough space.
        CHECK(swipe(0) == "a" && r.take() == "B_+Sa-Saa");
        r.press('A', -80, 0);
        for (int i = 0; i < 4; ++i) r.press(8, 137, -38), r.lift(137, -38);
        r.take();
        CHECK(swipe(0) == "a" && r.take()[1] != '_');
        r.press(32, 0, 40);  // and after a space
        r.lift(0, 40);
        r.take();
        CHECK(swipe(0) == "a" && r.take()[1] != '_');
        CHECK(swipe(-50) == "a" && r.take().empty());  // too short
        next.clear();
        CHECK(swipe(0) == "a" && r.take().empty());  // no word fits: the letter stays
        next = "at";
        auto named = [&](float to) {  // the model names another key on the way
            r.press('A', -80, 0);
            r.slide(-80, -40, 0, 300);
            r.types = 'D';
            r.frame(-40, 0, 0);
            r.types = 0;
            r.slide(-40, to, 0, 300);
            r.lift(to, 0);
            return r.take();
        };
        CHECK(named(-15) == "aa");    // a short slide to it: typing
        CHECK(named(60) == "aB_aa");  // going on: a word turns there
        r.k.cursor_moved();
        r.press('A', -80, 0);  // the tracked height wanders; it isn't a lift
        r.slide(-80, -40, 0, 200, -4);
        r.slide(-40, 0, 0, 200, -11);
        r.slide(0, 40, 0, 200, 2);
        CHECK(r.take() == "a" && r.k.swiping());
        r.lift(40, 0);
        CHECK(r.take() == "Baa" && r.k.suggestions().empty());
        // Other words it may have been, above the keys: a tap swaps the word, another swaps it back.
        other = "ate";
        CHECK(swipe(0) == "a" && r.take() == "B_aa");
        CHECK(r.k.suggestions() == std::vector<std::string>{"ate"});
        const auto cell = keyboardview::suggestion_area(0);
        auto tap = [&](float x) {
            for (int i = 0; i < 8; ++i) r.frame(x, cell.y, -20);
            r.types = '5';  // what Meta's model makes of it
            for (int i = 0; i < 6; ++i) r.frame(x, cell.y, 0);
            r.types = 0;
            for (int i = 0; i < 8; ++i) r.frame(x, cell.y, -20);
            return r.take();
        };
        CHECK(tap(cell.x) == "BBaaa" && r.k.suggestions() == std::vector<std::string>{"at"});
        CHECK(tap(cell.x + cell.w) == "");  // nothing there
        CHECK(tap(cell.x) == "BBBaa");
        r.press(8, 137, -38);
        r.lift(137, -38);
        CHECK(r.take() == "BBB" && r.k.suggestions().empty());  // the word and its space
        CHECK(swipe(0) == "a" && !r.take().empty());
        r.press(8, 137, -38);
        r.slide(137, 124, -38, 100);  // highlighting it instead erases nothing
        CHECK(r.take() == "+C+S<-S-C");
        r.lift(124, -38);
        CHECK(r.take().empty());
        r.k.offer({"teh", "ten"});  // autocorrect's: only says which
        CHECK(tap(cell.x + cell.w) == "" && r.k.picked() == 1 && r.k.picked() == -1);
    }
    {  // switched off, or every key can be held
        KeyboardSettings off;
        off.swipe_space = false;
        Rig r(off);
        r.press(32, 0, 40);
        r.slide(0, 50, 40, 90);
        CHECK(r.take() == "_");
        KeyboardSettings all;
        all.hold_all = true;
        Rig q(all);
        q.press(32, 0, 40);
        q.slide(0, 50, 40, 90);
        CHECK(q.take() == "_");
    }
}

// A word traced over the keys: which one, and how it's typed.
static void test_swiped_words() {
    SwipeWords w;
    std::string e;
    CHECK(!w.load("/nonexistent", FHT_WORDS, "", e) && !e.empty() && !w.loaded());
    CHECK(w.load(FHT_SWIPE_MODEL, FHT_WORDS, "Lumince, minty", e) && w.loaded());
    auto trace = [](const std::string& word) {  // from key to key at 200 mm/s, a little off
        std::vector<SwipeWords::Point> p;
        float ms = 0;
        for (char c : word)
            for (const keyboardview::Key& k : keyboardview::kKeys) {
                if (k.vk != c - 'a' + 'A') continue;
                const SwipeWords::Point to{k.x + (k.vk % 3 - 1) * 3.0f, k.y + (k.vk % 5 - 2) * 2.0f, 0};
                const SwipeWords::Point from = p.empty() ? to : p.back();
                const int n = std::max(1, static_cast<int>(std::hypot(to.x - from.x, to.y - from.y) / 6));
                for (int i = 1; i <= n; ++i) p.push_back({from.x + (to.x - from.x) * i / n, from.y + (to.y - from.y) * i / n, ms += 30});
            }
        return p;
    };
    for (const char* word : {"the", "hello", "keyboard", "quick", "steam", "typing", "because", "lumince", "tomorrow"}) {
        const auto got = w.read(trace(word));
        if (got.empty() || got[0] != word) std::printf("  swiped \"%s\", read \"%s\"\n", word, got.empty() ? "" : got[0].c_str());
        CHECK(!got.empty() && got[0] == word);
    }
    const auto dont = w.read(trace("dont"));
    CHECK(!dont.empty() && dont[0] == "don't");
    CHECK(w.read({}).empty() && w.read({{0, 0, 0}}).empty());
}

// A hand typing on the desk: tracked and drawn as ever, but it points and pinches nothing.
static void test_quiet_hand() {
    HandFrame f;
    f.hand = flat_hand(Side::Right, {0.1f, -0.3f, -0.4f}, 0);
    f.pinch[0] = 1;
    f.grip = 1;
    f.buttons = wire::kIndexPinch | wire::kGrip;
    f.gestures = wire::kThumbTap;
    wire::Packet p = make_packet({}, f, 1, 1);
    const wire::Hand was = p.hands[1];
    quiet_hand(p.hands[1]);
    const wire::Hand& h = p.hands[1];
    CHECK(h.tracked && !h.buttons && !h.gestures && h.pinch[0] == 0 && h.grip == 0);
    const Vec3 dir = rotate(Quat{h.aim.qw, h.aim.qx, h.aim.qy, h.aim.qz}, {0, 0, -1});
    CHECK(dir.y < -0.999f);
    CHECK(h.aim.px == was.aim.px && h.aim.py < was.aim.py - 50);  // out of sight under the floor
    CHECK(std::memcmp(h.joints, was.joints, sizeof(h.joints)) == 0);
}

#ifdef __linux__
// A settings change is seen at once, also when the file is replaced (as the settings page saves).
static void test_file_watch() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("fht_watch_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    { std::ofstream(dir / "driver.txt") << "a = 1\n"; }
    FileWatch w(dir / "driver.txt");
    CHECK(w.ok() && !w.changed());
    { std::ofstream(dir / "other.txt") << "x\n"; }
    CHECK(!w.changed());
    { std::ofstream(dir / "driver.txt") << "a = 2\n"; }
    CHECK(w.changed() && !w.changed());
    { std::ofstream(dir / "driver.tmp") << "a = 3\n"; }
    fs::rename(dir / "driver.tmp", dir / "driver.txt");
    CHECK(w.changed() && !w.changed());
    fs::remove_all(dir);
}
#endif

static void test_surface_touchpad() {
    TouchpadSettings ts;
    // Input row: landmarks in the touchpad's frame (mm), confidence, hand scale, features.
    SurfaceTouchpad::Surface surf;  // the desk's top, below the palm center
    surf.valid = true;
    surf.origin = {flat_hand_room(0.75f, 8)[20].x, 0.751f, flat_hand_room(0.75f, 8)[20].z};
    surf.x = {1, 0, 0}, surf.y = {0, 0, -1}, surf.z = {0, 1, 0};
    float f128[128];
    for (int i = 0; i < 128; ++i) f128[i] = 0.01f * i;
    float in[SurfaceTouchpad::kInput], inl[SurfaceTouchpad::kInput];
    SurfaceTouchpad::Landmarks lm = flat_hand_room(0.75f, 20);
    SurfaceTouchpad::features(surf, lm, false, 0.9f, f128, in);
    SurfaceTouchpad::features(surf, lm, true, 0.9f, nullptr, inl);
    CHECK(std::fabs(in[3 * 1 + 2] + 19) < 0.01f);                   // index tip 19 mm above the desk: z points down
    CHECK(std::fabs(in[3 * 1 + 1] + 120) < 0.01f);                  // 12 cm ahead of the palm center: y towards you
    CHECK(std::fabs(in[3 * 1 + 0] + 25) < 0.01f && std::fabs(inl[3] - 25) < 0.01f);  // left hand: x mirrored
    CHECK(in[63] == 0.9f && in[64] == 1.0f && in[65 + 5] == f128[5] && inl[65 + 5] == 0);

    // Once it's placed the runner sees each frame near the desk, and the state carries over.
    SurfaceTouchpad tp;
    tp.configure(ts);
    int calls = 0;
    float conf_seen = -1;
    tp.set_runner([&](const float* x, float* out, SurfaceTouchpad::State& st) {
        ++calls;
        conf_seen = x[63];
        st.k[0] += 1;  // shows whether the state came back
        for (int i = 0; i < 20; ++i) out[i] = 0;
        out[5] = st.k[0] > 100 ? 0.9f : 0.1f;  // index contact
        return true;
    });
    int64_t t = 1'000'000'000;
    for (int i = 0; i < 60; ++i, t += 33'000'000) tp.push(t, flat_hand_room(0.75f, 8), 0.8f, f128);
    CHECK(!tp.surface().valid && calls == 0);  // resting doesn't place it: the keyboard does
    tp.set_surface(surf);
    tp.push(t, flat_hand_room(0.75f, 8), 0.8f, f128);
    CHECK(calls == 1 && conf_seen == 0.8f);
    int before = calls;
    for (int i = 0; i < 5; ++i, t += 33'000'000) tp.push(t, flat_hand_room(0.75f, 20), 0.8f, f128);
    CHECK(calls == before + 5);
    tp.push(t, flat_hand_room(0.75f + 0.5f, 20), 0.8f, f128);  // hand lifted far off the desk: not run
    CHECK(calls == before + 5 && !tp.running());
    auto beside = [&](float mm) {  // on the desk, that far to the right of it
        SurfaceTouchpad::Landmarks l = flat_hand_room(0.75f, 20);
        for (Vec3& p : l) p.x += mm * 0.001f;
        tp.push(t, l, 0.8f, f128);
        return tp.running();
    };
    CHECK(beside(200) && calls == before + 6 && !beside(350) && calls == before + 6);  // resting elsewhere on the desk: not run
    // The model's axes both ways: its contact and its speed (y towards you, mm/s) come back as a touch that moves the
    // pointer right and up; a finger the model calls lifted touches nothing, however low it's tracked.
    {
        SurfaceTouchpad g;
        TouchpadSettings fixed = ts;
        fixed.steady_mm_s = 0;
        fixed.smooth_ms = 0;
        g.configure(fixed);
        float contact = 0.95f;
        g.set_runner([&](const float*, float* out, SurfaceTouchpad::State&) {
            std::fill_n(out, 20, 0.0f);
            out[5] = contact, out[6] = 100, out[7] = -50;
            return true;
        });
        g.set_surface(surf);
        for (int i = 0; i <= 20; ++i) g.push(1'000'000'000 + i * 30'000'000LL, flat_hand_room(0.75f, 8), 0.8f, f128);
        const SurfaceTouchpad::Mouse m = g.take();  // 0.6 s: 60 mm right, 30 mm away, the hand's own landmarks still
        CHECK(std::abs(m.dx - 60 * ts.gain) <= 1 && std::abs(m.dy + 30 * ts.gain) <= 1 && m.left.empty());
        contact = 0.02f;
        for (int i = 21; i <= 30; ++i) g.push(1'000'000'000 + i * 30'000'000LL, flat_hand_room(0.75f, 2), 0.8f, f128);
        CHECK(!g.touching[1] && !g.take().any());
    }

    // In the air: past the surface is a touch, whatever Meta's model would say, until the finger starts to rise.
    {
        SurfaceTouchpad g;
        g.configure(TouchpadSettings{});
        g.set_runner([](const float*, float*, SurfaceTouchpad::State&) { CHECK(false); return false; });
        g.set_surface(surf);
        g.in_air = true;
        int64_t u = 1'000'000'000;
        int x = 0, wheel = 0, right = 0;
        std::string left;
        auto frame = [&](float deep, float across, float middle_up) {  // mm past where fingertips touch
            SurfaceTouchpad::Landmarks l;
            const Vec3 at = surf.origin + (surf.z * (ts.surface_offset_mm - deep) + surf.x * across) * 0.001f;
            l.fill(at + surf.z * 0.03f);
            l[1] = at;
            l[2] = at + surf.z * (middle_up * 0.001f) - surf.x * 0.02f;
            g.push(u, l, 0.8f, nullptr);
            const SurfaceTouchpad::Mouse m = g.take(u);
            x += m.dx, wheel += m.wheel, right += m.right_clicks, left += m.left;
            u += 30'000'000;
        };
        auto tap = [&](float from, float to, float seconds, float middle_up) {  // down and up again, swinging 4 mm
            const int n = static_cast<int>(seconds / 0.03f);
            for (int i = 0; i <= n; ++i) {
                const float k = 0.5f - 0.5f * std::cos(6.2831853f * static_cast<float>(i) / static_cast<float>(n));
                frame(from + (to - from) * k, 4 * k, middle_up);
            }
            for (int i = 0; i < 12; ++i) frame(from, 0, middle_up);
        };
        for (int i = 0; i < 20; ++i) frame(-25, 0, 13);
        for (const float deep : {3.0f, 10.0f, 20.0f, 30.0f})
            for (const float seconds : {0.3f, 0.5f, 0.7f}) {
                left.clear(), x = 0;
                tap(-25, deep, seconds, 13);
                CHECK(left == "du" && std::abs(x) <= 2);  // and the pointer is where it was
            }
        left.clear();
        tap(-25, -3, 0.4f, 13);  // it stopped short of it
        CHECK(left.empty() && right == 0);
        tap(-25, 10, 0.4f, 2);  // both fingers
        CHECK(left.empty() && right == 1 && wheel == 0);
        // Sliding, the hand sinking 20 mm meanwhile and rising again: one touch.
        x = 0;
        for (int i = 0; i <= 10; ++i) frame(-25 + 3 * i, 0, 13);
        for (int i = 0; i <= 60; ++i) frame(5 + 20 * std::sin(3.14159f * i / 60), i, 13);
        for (int i = 0; i <= 12; ++i) frame(5 - 4 * i, 60, 13);
        CHECK(left.empty() && x > 0.6f * 60 * ts.gain && x < 0.85f * 60 * ts.gain);
        // Not up through the surface: rising 10 mm lets go, going down as much touches again.
        for (int i = 0; i <= 10; ++i) frame(-25 + 5 * i, 0, 13);
        for (int i = 0; i < 15; ++i) frame(25, 0, 13);
        CHECK(g.touching[1]);
        for (int i = 0; i < 4; ++i) frame(25 - 4 * i, 0, 13);
        CHECK(!g.touching[1]);
        for (int i = 0; i < 4; ++i) frame(13 + 4 * i, 0, 13);
        CHECK(g.touching[1]);
    }

    // Steadying and gliding, at the default settings: the model's speeds in, pointer pixels and 120ths of wheel steps out.
    {
        struct Pad {
            SurfaceTouchpad g;
            int64_t u = 1'000'000'000;
            int x = 0, wheel = 0, clicks = 0;
            int64_t dt = 30'000'000;
            Pad() { g.configure(TouchpadSettings{}); }
            void run(int frames, float index, float middle, float vx, float vy) {
                for (int i = 0; i < frames; ++i, u += dt) {
                    g.gesture(u, {0, index, middle, 0}, {{{0, 0}, {vx, vy}, {vx, vy}, {0, 0}}});
                    const SurfaceTouchpad::Mouse m = g.take(u);
                    x += m.dx, wheel += m.wheel, clicks += m.left_clicks + m.right_clicks;
                }
            }
        };
        const float gain = TouchpadSettings{}.gain;
        Pad p;  // slide, then rest with a tremor of 2 mm/s: the pointer stays put
        p.run(20, 1, 0, 120, 0);
        CHECK(p.x > 0.9f * 72 * gain && p.x < 72 * gain);
        p.run(5, 1, 0, 0, 0);
        p.x = 0;
        p.run(33, 1, 0, 2, 0);
        CHECK(p.x <= 2);
        p.run(20, 0, 0, 0, 0);  // lifted from rest: no glide
        CHECK(p.x <= 2 && !p.g.gliding() && p.clicks == 0);
        p.run(10, 1, 0, 150, 0);  // a flick: rolls on, slower and slower, about 150 mm/s x 0.3 s further
        p.x = 0;
        p.run(10, 0, 0, 0, 0);
        const int first = p.x;
        p.run(60, 0, 0, 0, 0);
        CHECK(first > 0.5f * p.x && p.x > 0.8f * 45 * gain && p.x < 45 * gain && !p.g.gliding());
        p.run(10, 1, 0, 150, 0);  // touching stops it, and that tap isn't a click; the next one is
        p.run(3, 0, 0, 0, 0);
        CHECK(p.g.gliding());
        p.x = 0;
        p.run(4, 1, 0, 0, 0);
        p.run(3, 0, 0, 0, 0);
        CHECK(p.x == 0 && p.clicks == 0 && !p.g.gliding());
        p.run(4, 1, 0, 0, 0);
        p.run(1, 0, 0, 0, 0);
        CHECK(p.clicks == 1);
        {  // coming off: a finger that had stopped rolls a little; that's undone, so a tap lands where the pointer was
            Pad a;
            a.run(10, 1, 0, 100, 0);
            a.run(10, 1, 0, 0, 0);
            const int aimed = a.x;
            a.run(3, 1, 0, 20, 0);
            CHECK(a.x > aimed + 5);
            a.run(10, 0, 0, 0, 0);
            CHECK(std::abs(a.x - aimed) <= 1 && a.clicks == 0);
            a.run(3, 1, 0, 40, 0);  // a hard tap rocks 3.6 mm and back: still a click, at the same spot
            a.run(3, 1, 0, -35, 0);
            a.run(1, 0, 0, 0, 0);
            CHECK(std::abs(a.x - aimed) <= 1 && a.clicks == 1);
            a.run(20, 0, 0, 0, 0);
            a.run(3, 1, 0, 60, 0);  // a quick nudge isn't a tap, and a finger still moving keeps all of it
            a.run(10, 0, 0, 0, 0);
            CHECK(a.x > aimed + 35 && a.clicks == 1);
        }
        for (int64_t dt : {30'000'000, 16'000'000}) {  // the same at 60 Hz, and when it comes off quicker
            Pad a;
            a.dt = dt;
            a.run(static_cast<int>(300'000'000 / dt), 1, 0, 100, 0);
            a.run(static_cast<int>(300'000'000 / dt), 1, 0, 0, 0);
            const int aimed = a.x;
            a.run(static_cast<int>(120'000'000 / dt), 1, 0, 35, 0);
            CHECK(a.x > aimed + 15);
            a.run(10, 0, 0, 0, 0);
            CHECK(std::abs(a.x - aimed) <= 1 && a.clicks == 0);
        }
        {  // slow motion whose speed wobbles from frame to frame moves the pointer more evenly than the finger
            float wobble[2];
            for (int on = 0; on < 2; ++on) {
                Pad a;
                TouchpadSettings t;
                t.smooth_ms = on ? 150 : 0;
                a.g.configure(t);
                a.run(20, 1, 0, 20, 0);
                int step[2] = {0, 0};
                for (int i = 0; i < 40; ++i) {
                    const int before = a.x;
                    a.run(1, 1, 0, i % 2 ? 12 : 28, 0);
                    step[i % 2] += a.x - before;
                }
                wobble[on] = static_cast<float>(step[0] - step[1]) / static_cast<float>(step[0] + step[1]);
            }
            CHECK(wobble[1] < 0.6f * wobble[0]);
        }
        {  // the middle finger alone points, taps and flicks just as the index finger does
            Pad a[2];
            for (int k = 0; k < 2; ++k) {
                const float index = k == 0, middle = k == 1;
                a[k].run(10, index, middle, 100, 0);
                a[k].run(5, index, middle, 0, 0);
                a[k].run(5, 0, 0, 0, 0);
                a[k].run(4, index, middle, 0, 0);
                a[k].run(20, 0, 0, 0, 0);
                a[k].run(10, index, middle, 150, 0);
                a[k].run(60, 0, 0, 0, 0);
            }
            CHECK(a[1].x > 300 && a[1].clicks == 1 && a[1].wheel == 0 && a[1].x == a[0].x && a[0].clicks == 1);
            // After scrolling, a finger that stays down longer doesn't point until it's been up.
            a[1].run(10, 1, 1, 0, 0);
            const int x = a[1].x;
            a[1].run(10, 0, 1, 100, 0);
            CHECK(a[1].x == x);
            a[1].run(3, 0, 0, 0, 0);
            a[1].run(10, 0, 1, 100, 0);
            CHECK(a[1].x > x + 100);
        }
        Pad s;  // two fingers: the page rolls on, also when they leave one after the other; the pointer never moves
        s.run(10, 1, 1, 0, 120);
        s.wheel = 0;
        s.run(1, 0, 1, 0, 0);
        s.run(80, 0, 0, 0, 0);
        const float slow = 120 * 0.5f / TouchpadSettings{}.scroll_mm * 120;  // 120 mm/s x 0.5 s, in 120ths of a step
        CHECK(s.wheel > 0.8f * slow && s.wheel < slow && s.x == 0 && s.clicks == 0);
        Pad quick;  // twice as fast a flick: more than twice as far
        quick.run(10, 1, 1, 0, 240);
        quick.wheel = 0;
        quick.run(80, 0, 0, 0, 0);
        CHECK(quick.wheel > 2.5f * s.wheel && quick.wheel < 5 * s.wheel);
        Pad mac;  // natural_scroll: the other way, the glide too
        TouchpadSettings natural;
        natural.natural_scroll = true;
        mac.g.configure(natural);
        mac.run(10, 1, 1, 0, 120);
        const int slid = mac.wheel;
        mac.run(1, 0, 1, 0, 0);
        mac.run(80, 0, 0, 0, 0);
        CHECK(slid < 0 && mac.wheel - slid == -s.wheel);
    }

    // Gestures, without steadying, smoothing and gliding: each frame's motion in, in mm
    ts.steady_mm_s = 0;
    ts.smooth_ms = 0;
    ts.tap_mm = 6;
    ts.glide_ms = ts.scroll_glide_ms = 0;
    auto frame = [](SurfaceTouchpad& g, int64_t ts2, float index, float middle, float x = 0, float y = 0) {
        const std::array<float, 2> v{x / 0.033f, y / 0.033f};
        g.gesture(ts2, {0, index, middle, 0}, {{{0, 0}, v, v, {0, 0}}});
    };
    {  // tap: a short touch, barely moving -> one click, no pointer motion
        SurfaceTouchpad g;
        g.configure(ts);
        int64_t u = 0;
        for (int i = 0; i < 4; ++i, u += 33'000'000) frame(g, u, 0.9f, 0, 0.3f);
        frame(g, u, 0.1f, 0);
        SurfaceTouchpad::Mouse m = g.take();
        CHECK(m.left_clicks == 1 && m.left == "d" && m.right_clicks == 0 && m.dx == 0 && m.dy == 0);
        frame(g, u + 100'000'000, 0.1f, 0);
        CHECK(!g.take().any());  // could still become a drag
        frame(g, u + 300'000'000, 0.1f, 0);
        CHECK(g.take().left == "u");
    }
    {  // drag_ms = 0: a click at once
        TouchpadSettings now = ts;
        now.drag_ms = 0;
        SurfaceTouchpad g;
        g.configure(now);
        frame(g, 0, 0.9f, 0);
        frame(g, 33'000'000, 0.1f, 0);
        CHECK(g.take().left == "du");
    }
    {  // tap, touch again and slide: drags with the button down until the finger lifts; a double tap: two clicks
        for (int how = 0; how < 5; ++how) {
            SurfaceTouchpad g;
            g.configure(ts);
            int64_t u = 0;
            auto step = [&](float pi, float pm, float x) { frame(g, u, pi, pm, x); u += 33'000'000; };
            step(0.9f, 0, 0); step(0.9f, 0, 0); step(0.1f, 0, 0); step(0.1f, 0, 0);
            CHECK(g.take().left == "d");
            if (how == 0) {
                step(0.9f, 0, 0); step(0.1f, 0, 0);
                CHECK(g.take().left == "ud");
                for (int i = 0; i < 10; ++i) step(0.1f, 0, 0);
                CHECK(g.take().left == "u");
                continue;
            }
            for (int i = 0; i < 20; ++i) step(0.9f, 0, 1);
            SurfaceTouchpad::Mouse m = g.take();
            CHECK(m.left.empty() && m.dx == static_cast<int>(19 * ts.gain));
            if (how == 1) step(0.1f, 0, 0);
            if (how == 2) step(0.9f, 0.9f, 0);  // a second finger: scrolling
            if (how == 3) g.lost();
            if (how == 4) g.end_gesture();  // off the pad, or a guessed frame
            CHECK(g.take().left == "u");
        }
    }
    {  // slide right and away: pointer right and up, no click
        SurfaceTouchpad g;
        g.configure(ts);
        int64_t u = 1'000'000'000;
        for (int i = 0; i < 20; ++i, u += 33'000'000) frame(g, u, 0.9f, 0, 1, 0.5f);
        frame(g, u, 0.1f, 0);
        SurfaceTouchpad::Mouse m = g.take();
        CHECK(m.left_clicks == 0 && std::abs(m.dx - 19 * ts.gain) <= 1 && std::abs(m.dy + 9.5f * ts.gain) <= 1);
    }
    {  // two-finger tap -> right click
        SurfaceTouchpad g;
        g.configure(ts);
        int64_t u = 0;
        for (int i = 0; i < 4; ++i, u += 33'000'000) frame(g, u, 0.9f, 0.9f);
        frame(g, u, 0.1f, 0.1f);
        SurfaceTouchpad::Mouse m = g.take();
        CHECK(m.right_clicks == 1 && m.left_clicks == 0);
    }
    {  // taps with two and three fingers, landing and leaving a frame apart
        struct {
            std::vector<std::array<float, 4>> down;  // thumb, index, middle, ring
            int right, middle;
        } taps[] = {
            {{{0, 1, 1, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}}, 1, 0},
            {{{0, 1, 0, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}, {0, 0, 1, 0}}, 1, 0},
            {{{0, 1, 1, 1}, {0, 1, 1, 1}, {0, 1, 1, 1}}, 0, 1},
            {{{0, 0, 1, 0}, {0, 1, 1, 0}, {0, 1, 1, 1}, {0, 1, 1, 1}, {0, 1, 0, 0}}, 0, 1},
            {{{0, 1, 0, 0}, {0, 1, 0, 1}, {0, 1, 1, 1}, {0, 1, 1, 1}, {0, 0, 1, 1}}, 0, 1},
            {{{0, 0, 1, 0}, {0, 0, 1, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}, {0, 0, 1, 0}, {0, 0, 1, 0}}, 1, 0},  // middle first and last
            {{{0, 1, 1, 0}, {0, 1, 1, 0}, {0, 1, 1, 0}, {0, 1, 1, 1}}, 1, 0},                 // the ring finger only brushes it
            {{{0, 1, 0, 0}, {0, 1, 0, 0}, {0, 1, 0, 0}, {0, 1, 0, 0}, {0, 1, 1, 1}}, 0, 0},   // joined late: not a tap
        };
        for (const auto& tap : taps) {
            SurfaceTouchpad g;
            g.configure(TouchpadSettings{});
            int64_t u = 1'000'000'000;
            for (const auto& p : tap.down) g.gesture(u, p, {}), u += 30'000'000;
            for (int i = 0; i < 20; ++i, u += 30'000'000) g.gesture(u, {}, {});
            const SurfaceTouchpad::Mouse m = g.take(u);
            CHECK(m.right_clicks == tap.right && m.middle_clicks == tap.middle && m.left_clicks == 0 && !m.dx && !m.wheel);
        }
    }
    {  // two fingers slide 30 mm away from you -> scroll up (30 - 6 mm held back) / 6 mm = 4 steps
        SurfaceTouchpad g;
        TouchpadSettings six = ts;
        six.scroll_mm = 6;
        g.configure(six);
        int64_t u = 1'000'000'000;
        for (int i = 0; i <= 30; ++i, u += 33'000'000) frame(g, u, 0.9f, 0.9f, 0, 1);
        frame(g, u, 0.1f, 0.1f);
        SurfaceTouchpad::Mouse m = g.take();
        CHECK(std::abs(m.wheel - 4 * 120) <= 1 && m.right_clicks == 0 && m.dx == 0);
    }
    {  // scrolling, the model unsure of the middle finger for a frame: goes on
        SurfaceTouchpad g;
        g.configure(ts);
        int64_t u = 0;
        for (int i = 0; i <= 40; ++i, u += 33'000'000) frame(g, u, 0.9f, i % 12 == 5 ? 0.1f : 0.9f, 0, 1);
        CHECK(g.take().wheel / 120 >= 4);
    }
    {  // as a section of the keyboard: the keyboard's frame (x right, y towards you, z down) -> the touchpad's (z up,
       // y away from you), centered 108 mm towards you from G/H and the desk offset below the fingertips
        auto near = [](float x, float y) { return std::fabs(x - y) < 1e-4f; };
        Vec3 o{0.1f, 0.75f, -0.3f}, kx{1, 0, 0}, ky{0, 0, 1}, kz{0, -1, 0};
        SurfaceTouchpad::Surface p = SurfaceTouchpad::on_keyboard(o, kx, ky, kz, 0, 108, 7);
        CHECK(p.valid && near(p.z.y, 1) && near(p.y.z, -1) && near(p.x.x, 1));
        CHECK(near(p.origin.x, 0.1f) && near(p.origin.y, 0.743f) && near(p.origin.z, -0.192f));
        CHECK(near(length(cross(p.y, p.z) - p.x), 0));  // still right-handed
        Vec3 tip = p.origin + Vec3{0.05f, 0.012f, 0.03f};  // 50 mm right, 12 mm up, 30 mm towards you
        CHECK(SurfaceTouchpad::over(p, tip, 110, 68, 0, 50));
        CHECK(!SurfaceTouchpad::over(p, tip + Vec3{0.01f, 0, 0}, 110, 68, 0, 50));   // past the right edge...
        CHECK(SurfaceTouchpad::over(p, tip + Vec3{0.01f, 0, 0}, 110, 68, 20, 50));   // ...within the slack
        CHECK(!SurfaceTouchpad::over(p, tip + Vec3{0, 0.05f, 0}, 110, 68, 0, 50));   // lifted 62 mm
        SurfaceTouchpad g;
        g.configure(ts);
        g.set_runner([](const float*, float* out, SurfaceTouchpad::State&) { std::fill_n(out, 20, 0.0f); return true; });
        g.set_surface(p);
        g.push(61 * 33'000'000LL, flat_hand_room(0.75f, 8), 0.9f, nullptr);
        CHECK(g.runs == 1);
        // Off the pad: the model still runs and keeps its memory, but a finger down does nothing until it's on the pad.
        float memory = 0;
        g.set_runner([&](const float*, float* out, SurfaceTouchpad::State& st) {
            memory = st.k[0] += 1;
            std::fill_n(out, 20, 0.0f);
            out[5] = 0.9f;
            return true;
        });
        g.set_surface(p);
        int64_t u = 62 * 33'000'000LL;
        for (int i = 0; i < 20; ++i, u += 33'000'000) g.push(u, flat_hand_room(0.75f, 8, false, 0.002f * i), 0.9f, nullptr, nullptr, false);
        CHECK(g.running() && memory == 20 && !g.touching[1] && !g.take().any());
        g.push(u, flat_hand_room(0.75f, 8), 0.9f, nullptr);
        CHECK(memory == 21 && g.touching[1]);
        g.end_gesture();  // a guessed frame: lets go without a click, memory kept
        CHECK(!g.touching[1] && !g.take().any());
        g.push(u + 33'000'000, flat_hand_room(0.75f, 8), 0.9f, nullptr);
        CHECK(memory == 22);
        g.lost();
        CHECK(!g.running());
        g.push(u + 66'000'000, flat_hand_room(0.75f, 8), 0.9f, nullptr);
        CHECK(memory == 1);  // the hand was gone: a fresh start
    }
}

static void test_conf_file() {
    using namespace fht::settings;
    namespace fs = std::filesystem;
    std::string k, v;
    CHECK(parse_line("  backend = meta   # Meta's", k, v) && k == "backend" && v == "meta");
    CHECK(!parse_line("# backend = meta", k, v) && !parse_line("   ", k, v));
    CHECK(parse_line("hand_color = #8CC7FF", k, v) && v.empty());  // " #" starts a comment, as in Config (writes 8CC7FF)
    Config ref;
    ref.parse("hand_color = #8CC7FF\n");
    CHECK(ref.get_string("hand_color", "x").empty() || ref.get_string("hand_color", "x") == "x");
    CHECK(replace_value("hand_color = auto", "4FE0C8") == "hand_color = 4FE0C8");
    CHECK(replace_value("x = 1   # note", "0") == "x = 0  # note");
    fs::path p = fs::temp_directory_path() / "fht_test_conf.txt";
    {
        std::ofstream f(p);
        f << "# top comment\nenabled = 1\n# umetrack_model = int8\npassthrough_pinch = 1  # live\n";
    }
    ConfFile c(p);
    CHECK(c.load());
    CHECK(c.get("enabled", "") == "1" && c.get("missing", "dflt") == "dflt");
    c.set("enabled", "0");
    c.set("umetrack_model", "meta_int8");  // only an example in the file: goes under it
    c.set("new_key", "5");                  // not in the file at all: at the end
    c.set("passthrough_pinch", "1");        // unchanged
    std::string err;
    CHECK(c.save(err));
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    f.close();  // Windows needs the reader closed before replacing this file.
    CHECK(ss.str() == "# top comment\nenabled = 0\n# umetrack_model = int8\numetrack_model = meta_int8\n"
                      "passthrough_pinch = 1  # live\nnew_key = 5\n");
    ConfFile again(p);
    CHECK(again.load() && again.get("umetrack_model", "") == "meta_int8" && !again.poll());
    // Someone else edits the file while the page has it open: saving keeps their line and writes only ours.
    c.set("enabled", "1");
    {
        std::ofstream o(p);
        o << "# top comment\nenabled = 0\npassthrough_pinch = 0  # edited elsewhere\n";
    }
    fs::last_write_time(p, fs::last_write_time(p) + std::chrono::seconds(2));
    CHECK(c.poll() && c.get("passthrough_pinch", "") == "0" && c.get("enabled", "") == "1");  // ours stays on top
    CHECK(c.save(err));
    std::ifstream f2(p);
    std::stringstream s2;
    s2 << f2.rdbuf();
    f2.close();
    CHECK(s2.str() == "# top comment\nenabled = 1\npassthrough_pinch = 0  # edited elsewhere\n");
    fs::remove(p);
}

// The PC's announce goes to each of its networks: the interfaces' own addresses, never loopback.
static void test_local_ipv4() {
    for (uint32_t ip : UdpSocket::local_ipv4()) CHECK((ip >> 24) != 127);
}

// NV12 lower cameras: rows are 1152 bytes though bytesperline says 1056, with or without a metadata plane.
static void test_camtap_stride() {
    camtap::BufferMsg b{};
    b.width = 1056; b.height = 1024; b.pixelformat = 0x3231564e; b.bytesperline[0] = 1056;
    b.num_planes = 2; b.length[0] = 1769472; b.length[1] = 151552;
    CHECK(camtap::luma_stride(b) == 1152);
    b.num_planes = 1;
    CHECK(camtap::luma_stride(b) == 1152);
    b.length[0] = 1056 * 1024 * 3 / 2;
    CHECK(camtap::luma_stride(b) == 1056);
    b.pixelformat = 0x59455247;  // GREY trusts bytesperline
    b.length[0] = 1769472;
    CHECK(camtap::luma_stride(b) == 1056);
}

// The display-time reconstructor, fed a simulated stream: 90 Hz hand samples that arrive 25 ms after capture, shown
// on a 120 Hz display that asks for the hand 20 ms ahead. Checks what PR #20 promises rather than exact numbers.
static void test_hand_reconstructor() {
    using namespace upsampler;
    const int64_t frame = 11'111'111, display = 8'333'333, arrive = 25'000'000, ahead = 20'000'000;
    const double speed = 0.5, spin = 2.0;  // m/s along x, rad/s about y
    auto body_at = [&](int64_t t) {
        Body b;
        b.position = {speed * t * 1e-9, 0, 0};
        b.rotation = exp_rotation({0, spin * t * 1e-9, 0});
        b.aim = exp_rotation({spin * t * 1e-9, 0, 0});
        return b;
    };
    auto sample_at = [&](int64_t t) {
        Sample s;
        s.t_ns = t;
        s.pose = body_at(t);
        s.v = {speed, 0, 0};
        s.w = {0, spin, 0};
        return s;
    };
    // Runs `seconds` of the stream and returns the last few shown poses with their display times and leads.
    struct Shown { int64_t t; Body body; double lead; };
    auto run = [&](HandReconstructor& r, double seconds) {
        std::vector<Shown> shown;
        int64_t next_sample = 0, latest = -1;
        for (int64_t now = 0; now < static_cast<int64_t>(seconds * 1e9); now += display) {
            while (next_sample + arrive <= now) {
                CHECK(r.on_sample(sample_at(next_sample)));
                latest = next_sample;
                next_sample += frame;
            }
            if (latest < 0) continue;
            const int64_t t = now + ahead;
            if (auto b = r.query(t)) shown.push_back({t, *b, (t - latest) * 1e-9});
        }
        return shown;
    };

    // Moving hand at 0%, 50% and 100% prediction: the hand is shown as it was `lag` seconds before display time,
    // where lag goes from the whole delay (base: the largest recent lead) at 0% to 15 ms at 100%.
    for (const double strength : {0.0, 0.5, 1.0}) {
        HandReconstructor r;
        r.set_prediction_strength(strength);
        const auto shown = run(r, 3.0);
        CHECK(shown.size() > 300);
        double base = 0;
        for (size_t i = shown.size() - 7; i < shown.size(); ++i) base = std::max(base, shown[i].lead);
        const double lag = base - strength * (base - 0.015);
        const auto& last = shown.back();
        CHECK_NEAR(last.body.position.x, speed * (last.t * 1e-9 - lag), 0.0005);
        const Quatd want = exp_rotation({0, spin * (last.t * 1e-9 - lag), 0});
        CHECK(norm(rotvec(conj(want) * last.body.rotation)) < 0.002);
        // The laser turns on display frames too, blended between samples without prediction (base behind).
        const Quatd want_aim = exp_rotation({spin * (last.t * 1e-9 - base), 0, 0});
        CHECK(norm(rotvec(conj(want_aim) * last.body.aim)) < 0.002);
        // Smooth on a display faster than the samples: every displayed frame moves by the same step (no 90/120 Hz
        // judder, which shows up as alternating short and long steps).
        for (size_t i = shown.size() - 24; i < shown.size(); ++i) {
            const double step = shown[i].body.position.x - shown[i - 1].body.position.x;
            CHECK_NEAR(step, speed * display * 1e-9, 0.0001);
            const double turn = norm(rotvec(conj(shown[i - 1].body.aim) * shown[i].body.aim));
            CHECK_NEAR(turn, spin * display * 1e-9, 0.0002);
        }
    }

    // A still laser with tracking noise (0.5 degrees either way each sample) shakes no more than it's measured to.
    {
        HandReconstructor r;
        r.set_prediction_strength(0.5);
        const double deg = kPi / 180;
        double worst = 0;
        for (int i = 0; i < 300; ++i) {
            Sample s;
            s.t_ns = i * frame;
            s.pose.aim = exp_rotation({(i % 2 ? 0.5 : -0.5) * deg, 0, 0});
            CHECK(r.on_sample(s));
            for (int64_t q = s.t_ns + arrive; q < s.t_ns + arrive + frame; q += display) {
                auto b = r.query(q + ahead);
                if (i > 30) worst = std::max(worst, norm(rotvec(b->aim)) / deg);
            }
        }
        CHECK(worst <= 0.5 + 1e-6);
    }

    // A click pins the laser back to where it pointed before the pinch: that has to show with the click, not blend in
    // over the next frame. The frames after it blend as usual.
    {
        const double deg = kPi / 180;
        for (const bool click : {false, true}) {
            HandReconstructor r;
            Body b;
            double shown = 0;
            for (int i = 0; i < 12; ++i) {
                Sample s;
                s.t_ns = i * frame;
                s.pose.aim = exp_rotation({(i < 10 ? 2.0 : i == 10 ? 0.0 : 1.0) * deg, 0, 0});
                s.snap_aim = click && i == 10;
                CHECK(r.on_sample(s));
                for (int64_t q = s.t_ns + arrive; q < s.t_ns + arrive + frame; q += display) {
                    b = *r.query(q + ahead);
                    shown = norm(rotvec(b.aim)) / deg;
                    if (i == 10 && click) CHECK(shown < 1e-6);
                    if (i == 10 && !click && q == s.t_ns + arrive) CHECK(shown > 0.5);
                    if (i == 11 && q == s.t_ns + arrive) CHECK(shown < 0.9);
                }
            }
        }
    }

    // A still hand stays exactly where it is, joints included, whatever the prediction strength.
    {
        HandReconstructor r;
        r.set_prediction_strength(1.0);
        Sample s;
        s.pose.position = {0.1, -0.2, -0.3};
        s.pose.rotation = exp_rotation({0.3, 0.2, 0.1});
        s.pose.locals[7] = exp_rotation({0.4, 0, 0});
        std::optional<Body> b;
        for (int i = 0; i < 90; ++i) {
            s.t_ns = i * frame;
            CHECK(r.on_sample(s));
            b = r.query(s.t_ns + 45'000'000);
        }
        CHECK(b.has_value());
        CHECK(norm(b->position - s.pose.position) < 1e-6);
        CHECK(norm(rotvec(conj(s.pose.rotation) * b->rotation)) < 1e-6);
        CHECK(norm(rotvec(conj(s.pose.locals[7]) * b->locals[7])) < 1e-6);
    }

    // No hand before the first sample, after untracked(), or after a reset; the first sample after any of them is
    // shown as measured, with nothing carried over from the old motion.
    {
        HandReconstructor r;
        CHECK(!r.query(0).has_value());
        run(r, 1.0);
        r.untracked();
        CHECK(!r.query(2'000'000'000).has_value());
        auto s = sample_at(2'000'000'000);
        CHECK(r.on_sample(s));
        auto b = r.query(s.t_ns + 45'000'000);
        CHECK(b.has_value() && norm(b->position - s.pose.position) < 1e-9);
    }

    // A gap in the samples (over 80 ms) restarts the same way: the hand jumps to where it is now instead of
    // sliding there along a stale segment.
    {
        HandReconstructor r;
        r.set_prediction_strength(1.0);
        for (int i = 0; i < 30; ++i) {
            CHECK(r.on_sample(sample_at(i * frame)));
            r.query(i * frame + 45'000'000);
        }
        auto s = sample_at(29 * frame + 100'000'000);
        s.pose.position = {1.0, 0, 0};
        CHECK(r.on_sample(s));
        auto b = r.query(s.t_ns + 45'000'000);
        CHECK(b.has_value() && norm(b->position - s.pose.position) < 1e-9);
    }

    // Old or repeated samples are refused.
    {
        HandReconstructor r;
        CHECK(r.on_sample(sample_at(10 * frame)));
        CHECK(!r.on_sample(sample_at(10 * frame)));
        CHECK(!r.on_sample(sample_at(9 * frame)));
    }

    // When samples stop coming, prediction stops at 100 ms past the last one: the hand freezes instead of flying off.
    {
        HandReconstructor r;
        r.set_prediction_strength(1.0);
        int64_t t = 0;
        for (int i = 0; i < 60; ++i, t = i * frame) {
            CHECK(r.on_sample(sample_at(t)));
            r.query(t + 45'000'000);
        }
        const int64_t last = 59 * frame;
        const auto at120 = r.query(last + 120'000'000);
        const auto at150 = r.query(last + 150'000'000);
        CHECK(at120.has_value() && at150.has_value());
        CHECK(norm(at150->position - at120->position) < 1e-4);
        CHECK(at150->position.x < speed * (last * 1e-9 + 0.1) + 1e-6);
    }

    // A finger joint already at its limit (tau 0) isn't predicted past it; one with room (no limit) is.
    {
        HandReconstructor r;
        r.set_prediction_strength(1.0);
        Sample s;
        s.joint_rates[7] = {3, 0, 0};
        s.joint_rates[8] = {3, 0, 0};
        s.tau_ms[7] = 0;
        std::optional<Body> b;
        for (int i = 0; i < 90; ++i) {
            s.t_ns = i * frame;
            CHECK(r.on_sample(s));
            b = r.query(s.t_ns + 45'000'000);
        }
        CHECK(b.has_value());
        CHECK(norm(rotvec(b->locals[7])) < 1e-6);
        CHECK(norm(rotvec(b->locals[8])) > 0.02);
    }
}

// The tracker-side motion filter (smooths UmeTrack's measured pose and estimates its velocities).
static void test_hand_motion_filter() {
    using namespace hand_motion;
    using upsampler::Preset;
    using upsampler::Vec3d;
    const int64_t frame = 11'111'111;
    auto moving = [&](int i, double speed, double spin, double bend) {
        MotionPose p;
        p.pos = {speed * i * frame * 1e-9, 0, 0};
        p.rot = upsampler::exp_rotation({0, spin * i * frame * 1e-9, 0});
        p.angles.fill(bend * i * frame * 1e-9);
        return p;
    };

    // A still hand: passed through unchanged, no velocity.
    {
        HandMotionFilter f;
        std::optional<MotionSample> s;
        for (int i = 0; i < 60; ++i) s = f.add(i * frame, moving(10, 0, 0, 0), Preset::Vr);
        CHECK(s.has_value() && s->tracked && !s->restart);
        CHECK(upsampler::norm(s->pose.pos - moving(10, 0, 0, 0).pos) < 1e-9);
        CHECK(upsampler::norm(s->velocity) < 1e-9 && upsampler::norm(s->angular_velocity) < 1e-9);
    }

    // Steady motion: the velocities settle on the true ones and the smoothed pose stays close behind.
    {
        HandMotionFilter f;
        std::optional<MotionSample> s;
        for (int i = 0; i < 90; ++i) s = f.add(i * frame, moving(i, 0.5, 2.0, 1.0), Preset::Vr);
        CHECK_NEAR(s->velocity.x, 0.5, 0.01);
        CHECK_NEAR(s->angular_velocity.y, 2.0, 0.04);
        CHECK_NEAR(s->angle_rates[3], 1.0, 0.02);
        CHECK(std::fabs(s->pose.pos.x - moving(89, 0.5, 0, 0).pos.x) < 0.005);
    }

    // Speeds past the preset's caps are sent at the cap (3.5 m/s, 8 rad/s, 8 rad/s per joint for VR).
    {
        HandMotionFilter f;
        std::optional<MotionSample> s;
        for (int i = 0; i < 60; ++i) s = f.add(i * frame, moving(i, 6.0, 12.0, 20.0), Preset::Vr);
        CHECK_NEAR(upsampler::norm(s->velocity), 3.5, 1e-3);
        CHECK_NEAR(upsampler::norm(s->angular_velocity), 8.0, 1e-3);
        CHECK_NEAR(s->angle_rates[3], 8.0, 1e-9);
    }

    // Jitter on a still hand is calmed: deterministic +-1 mm noise comes out with well under half its spread.
    {
        HandMotionFilter f;
        uint32_t seed = 12345;
        auto noise = [&] { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) / double(1 << 24) - 0.5) * 0.002; };
        double in_sq = 0, out_sq = 0;
        int n = 0;
        for (int i = 0; i < 300; ++i) {
            MotionPose p;
            p.pos = {noise(), noise(), noise()};
            auto s = f.add(i * frame, p, Preset::Vr);
            if (i < 60) continue;
            in_sq += upsampler::dot(p.pos, p.pos);
            out_sq += upsampler::dot(s->pose.pos, s->pose.pos);
            ++n;
        }
        CHECK(std::sqrt(out_sq / n) < 0.5 * std::sqrt(in_sq / n));
    }

    // A repeated timestamp gives nothing; a gap over 80 ms or a preset change starts over (restart, no velocity).
    {
        HandMotionFilter f;
        for (int i = 0; i < 30; ++i) f.add(i * frame, moving(i, 0.5, 0, 0), Preset::Vr);
        CHECK(!f.add(29 * frame, moving(29, 0.5, 0, 0), Preset::Vr).has_value());
        CHECK(!f.has_gap(30 * frame) && f.has_gap(29 * frame + 81'000'000));
        auto s = f.add(29 * frame + 100'000'000, moving(40, 0.5, 0, 0), Preset::Vr);
        CHECK(s.has_value() && s->restart && upsampler::norm(s->velocity) == 0);
        for (int i = 41; i < 60; ++i) f.add(29 * frame + 100'000'000 + (i - 40) * frame, moving(i, 0.5, 0, 0), Preset::Vr);
        s = f.add(29 * frame + 100'000'000 + 20 * frame, moving(60, 0.5, 0, 0), Preset::Fmm);
        CHECK(s.has_value() && s->restart && upsampler::norm(s->velocity) == 0);
    }
}

// The PC's UmeFrame version check for the settings page (from the version in the PC driver's hello).
static void test_pc_mismatch() {
    CHECK(pc_mismatch(0, 5).empty());                // no PC heard: nothing to say
    CHECK(pc_mismatch(5, 5).empty());                // same version
    CHECK(pc_mismatch(1, 5) == "pc_older");          // drivers before v5 packets send 1
    CHECK(pc_mismatch(6, 5) == "pc_newer");
    CHECK(pc_mismatch_note("pc_older").find("older") != std::string::npos);
    CHECK(pc_mismatch_note("pc_newer").find("newer") != std::string::npos);
    CHECK(pc_mismatch_note("").empty());
    CHECK(pc_mismatch_note("pc_missing").find("menus") != std::string::npos);
}

// Finding Steam Link's client among the Frame's processes, from a made-up /proc.
static void test_steam_link_watch() {
    namespace fs = std::filesystem;
    const fs::path proc = fs::temp_directory_path() / ("fht_proc_" + std::to_string(getpid()));
    fs::remove_all(proc);
    auto process = [&](int pid, const std::string& args) {
        fs::create_directories(proc / std::to_string(pid));
        std::ofstream(proc / std::to_string(pid) / "cmdline", std::ios::trunc | std::ios::binary) << args;
    };
    const std::string client = std::string("/opt/steamvr/tools/vrlink/bin/linuxarm64/vrlink") + '\0' + "-I" + '\0' + "1";
    const auto t0 = SteamLinkWatch::Clock::now();
    auto at = [&](int ms) { return t0 + std::chrono::milliseconds(ms); };
    process(1, "/sbin/init");
    process(40, "");  // a kernel thread
    process(700, std::string("/usr/bin/tail") + '\0' + "/home/steamos/vrlink");  // only the program's own name counts
    SteamLinkWatch w(proc.string());
    CHECK(w.poll(at(0)) == 0);
    process(800, "/opt/steamvr/bin/vrserver");  // forked, still its parent's name
    CHECK(w.poll(at(100)) == 0);
    process(800, client);
    CHECK(w.poll(at(200)) == 800);
    CHECK(w.poll(at(300)) == 800);
    process(800, "");  // ended, not yet collected by its parent
    CHECK(w.poll(at(400)) == 0);
    fs::remove_all(proc / "800");
    CHECK(w.poll(at(60'000)) == 0);
    process(801, client);  // the next stream, long after
    CHECK(w.poll(at(60'100)) == 801);
    fs::remove_all(proc / "801");
    process(802, client);  // restarted between two looks
    CHECK(w.poll(at(60'200)) == 802);
    SteamLinkWatch late(proc.string());  // started in the middle of a stream
    CHECK(late.poll(at(0)) == 802);
    fs::remove_all(proc);
    CHECK(w.poll(at(60'300)) == 0);
}

// When the Frame's hands stay out because the PC streaming to it has no UmeFrame (#42).
static void test_steam_link_stream() {
    const HandoverClock::time_point t0{std::chrono::hours(1)};
    auto at = [&](int ms) { return t0 + std::chrono::milliseconds(ms); };
    SteamLinkStream s;
    s.update(at(0), 0, false);
    CHECK(!s.pc_missing() && !s.starting(at(0), 5000));
    s.update(at(100), 7, false);  // no UmeFrame on the PC: out for the whole stream, told after a while
    CHECK(s.pc_missing() && !s.pc_missing_for(at(100), 30'000));
    s.update(at(40'000), 7, false);
    CHECK(s.pc_missing() && s.pc_missing_for(at(40'000), 30'000));
    s.update(at(41'000), 0, false);
    CHECK(!s.pc_missing() && !s.pc_missing_for(at(41'000), 30'000));
    s.update(at(50'000), 8, false);  // the PC's SteamVR starts with the stream, 16 s in
    CHECK(s.pc_missing());
    s.update(at(66'000), 8, true);
    CHECK(!s.pc_missing() && s.starting(at(66'000), 5000) && !s.starting(at(71'100), 5000));
    s.update(at(80'000), 8, false);  // quiet for a moment
    CHECK(!s.pc_missing());
    s.update(at(81'000), 0, true);  // the stream ended, the PC's SteamVR is still open
    CHECK(!s.pc_missing());
    s.update(at(200'000), 9, true);  // so the next stream has the PC from the start, and starts over
    CHECK(!s.pc_missing() && s.starting(at(200'100), 5000));
    s.update(at(300'000), 10, false);  // another stream right after, from a PC without it
    CHECK(s.pc_missing());
}

static void test_display_velocity() {
    using upsampler::Quatd;
    using upsampler::Vec3d;
    const int64_t frame = 11'111'111;  // 90 Hz
    // Steady motion: converges to the true velocity.
    {
        DisplayVelocity d;
        DisplayVelocity::Result r;
        for (int i = 0; i < 60; ++i) r = d.update({1.0 * i * frame * 1e-9, 0, 0}, {}, i * frame);
        CHECK_NEAR(r.v.x, 1.0, 1e-6);
        CHECK_NEAR(upsampler::norm(r.w), 0.0, 1e-9);
    }
    // Steady rotation about y at 2 rad/s.
    {
        DisplayVelocity d;
        DisplayVelocity::Result r;
        for (int i = 0; i < 60; ++i) r = d.update({}, upsampler::exp_rotation({0, 2.0 * i * frame * 1e-9, 0}), i * frame);
        CHECK_NEAR(r.w.y, 2.0, 1e-3);  // rotvec's small-angle shortcut (Meta's) is ~2e-5 off
    }
    // A one-frame 5 mm glitch at rest is damped to about a fifth (0.8 / 0.2 per frame at 90 Hz).
    {
        DisplayVelocity d;
        for (int i = 0; i < 30; ++i) d.update({}, {}, i * frame);
        const auto r = d.update({0.005, 0, 0}, {}, 30 * frame);
        const double raw = 0.005 / (frame * 1e-9);
        CHECK(r.v.x > 0.15 * raw && r.v.x < 0.25 * raw);
    }
    // A reversal: the sent velocity turns over smoothly instead of flipping in one frame.
    {
        DisplayVelocity d;
        DisplayVelocity::Result r;
        double x = 0;
        int i = 0;
        for (; i < 30; ++i, x += 1.0 * frame * 1e-9) r = d.update({x, 0, 0}, {}, i * frame);
        CHECK_NEAR(r.v.x, 1.0, 1e-3);
        x -= 2.0 * frame * 1e-9;
        r = d.update({x, 0, 0}, {}, i++ * frame);  // first frame moving back at 1 m/s
        CHECK(r.v.x > 0.5);                         // still mostly forward: no overshoot spike backward
        for (int k = 0; k < 30; ++k, ++i) {
            x -= 1.0 * frame * 1e-9;
            r = d.update({x, 0, 0}, {}, i * frame);
        }
        CHECK_NEAR(r.v.x, -1.0, 1e-2);
    }
    // Speed caps, gaps and resets.
    {
        DisplayVelocity d;
        d.update({}, {}, 0);
        auto r = d.update({1.0, 0, 0}, {}, frame);  // 90 m/s: capped
        CHECK_NEAR(r.v.x, DisplayVelocity::kMaxSpeed, 1e-9);
        r = d.update({2.0, 0, 0}, {}, frame + 200'000'000);  // 200 ms gap: starts over
        CHECK_NEAR(r.v.x, 0.0, 1e-12);
        d.reset();
        r = d.update({5.0, 0, 0}, {}, frame + 210'000'000);  // after reset: no velocity from the jump
        CHECK_NEAR(r.v.x, 0.0, 1e-12);
    }
}

// A clip gives back what the tracker got: cameras, head poses and every pixel (rows without their padding).
static void test_clip_round_trip() {
    char dir[] = "/tmp/fht_clip_XXXXXX";
    CHECK(mkdtemp(dir) != nullptr);
    const char* old = std::getenv("XDG_RUNTIME_DIR");
    const std::string before = old ? old : "", path = std::string(dir) + "/test.clip";
    setenv("XDG_RUNTIME_DIR", dir, 1);
    CameraRig rig;
    rig.cameras.resize(2);
    for (int c = 0; c < 2; ++c) {
        rig.cameras[c].name = c ? "slam_right" : "slam_left";
        rig.cameras[c].width = 8, rig.cameras[c].height = 4, rig.cameras[c].calibrated = true;
        rig.cameras[c].kb4.fx = 400 + c;
        rig.cameras[c].head_from_camera.position = {0.05f * c, 0, 0};
    }
    {
        std::ofstream(clip::request_path()) << "0.5 " << path << "\n";
        ClipRecorder rec;
        std::vector<uint8_t> px(2 * 10 * 4);
        std::string note;
        for (int i = 0; i < 40; ++i) {  // starts at the 10th set (looks for a request now and then), 0.5 s = 15 sets at 34 ms
            BackendInput in;
            in.head_valid = in.motion_valid = true;
            in.head.position = {0, static_cast<float>(i), 0};
            for (int c = 0; c < 2; ++c) {
                uint8_t* p = px.data() + c * 40;
                for (int k = 0; k < 40; ++k) p[k] = k % 10 < 8 ? static_cast<uint8_t>(i + k + c) : 255;  // 2 bytes padding a row
                CameraFrame f;
                f.camera_index = c, f.width = 8, f.height = 4, f.stride = 10, f.data = p;
                f.timestamp_ns = 1 + i * 34'000'000LL;
                in.frames.push_back(f);
            }
            note = rec.add(rig, in);
            if (note.find("saved") != std::string::npos) break;
        }
        CHECK(note.find("clip: 15 camera moments") == 0);
    }
    CameraRig back;
    ClipReader reader;
    std::string err;
    CHECK(reader.open(path, back, err));
    CHECK(back.cameras.size() == 2 && back.cameras[1].name == "slam_right" && back.cameras[1].kb4.fx == 401 && back.cameras[1].calibrated);
    BackendInput in;
    int sets = 0;
    bool same = true;
    while (reader.next(in)) {
        const int i = 9 + sets++;
        same &= in.head_valid && in.head.position.y == i && in.frames.size() == 2;
        for (const auto& f : in.frames)
            for (int y = 0; y < 4; ++y)
                for (int x = 0; x < 8; ++x) same &= f.data[y * f.stride + x] == static_cast<uint8_t>(i + y * 10 + x + f.camera_index);
    }
    CHECK(sets == 15 && same);
    old ? setenv("XDG_RUNTIME_DIR", before.c_str(), 1) : unsetenv("XDG_RUNTIME_DIR");
    std::remove(path.c_str());
    rmdir(dir);
}

// By ppeau (UmeFrame #22).
static void test_crop_equalize() {
    using mediapipe::equalize_gray;
    const int n = 224;
    std::vector<uint8_t> flat(n * n, 77), g(n * n), g0;
    equalize_gray(flat.data(), n);
    uint8_t f0 = flat[0];
    bool same = true;
    for (uint8_t v : flat) same &= v == f0;
    CHECK(same);  // a flat picture stays flat (no noise blown up into structure)
    // A dim, low-contrast texture (50-70) next to a bright striped patch: the blob's contrast must grow, the order of
    // grey levels inside a tile must stay, and nothing may depend on the bright patch's exact level.
    auto scene = [&](int bright) {
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                int v = 50 + (x * 3 + y * 5) % 21;
                if (x > 150) v = (y / 6) % 2 ? bright : 40;
                g[y * n + x] = static_cast<uint8_t>(v);
            }
    };
    auto spread = [&](const std::vector<uint8_t>& im) {
        int lo = 255, hi = 0;
        for (int y = 60; y < 110; ++y)
            for (int x = 20; x < 100; ++x) { lo = std::min<int>(lo, im[y * n + x]); hi = std::max<int>(hi, im[y * n + x]); }
        return hi - lo;
    };
    scene(250);
    g0 = g;
    CHECK(spread(g0) == 20);
    equalize_gray(g.data(), n);
    CHECK(spread(g) >= 40);  // at least twice the contrast on the dim part
    bool order = true;
    for (int y = 60; y < 110; ++y)
        for (int x = 21; x < 100; ++x) {
            int d0 = g0[y * n + x] - g0[y * n + x - 1], d1 = g[y * n + x] - g[y * n + x - 1];
            order &= d0 > 0 ? d1 >= 0 : d0 < 0 ? d1 <= 0 : true;
        }
    CHECK(order);
    std::vector<uint8_t> a = g;
    scene(200);
    equalize_gray(g.data(), n);
    int diff = 0;
    for (int y = 60; y < 110; ++y)
        for (int x = 20; x < 60; ++x) diff = std::max(diff, std::abs(a[y * n + x] - g[y * n + x]));
    CHECK(diff == 0);  // far from the patch: the same whether it's saturated or not
    std::vector<uint8_t> odd(10 * 10, 5);
    equalize_gray(odd.data(), 10);  // not a multiple of the grid: left alone
    CHECK(odd[0] == 5 && odd[99] == 5);
    std::vector<float> t(n * n * 3);
    for (int i = 0; i < n * n; ++i) t[3 * i] = t[3 * i + 1] = t[3 * i + 2] = g0[i] / 255.0f;
    mediapipe::equalize_tensor(t.data(), n);
    scene(250);
    equalize_gray(g.data(), n);
    bool tensor_ok = true;
    for (int i = 0; i < n * n; ++i) tensor_ok &= std::fabs(t[3 * i] * 255.0f - g[i]) < 0.01f && t[3 * i] == t[3 * i + 2];
    CHECK(tensor_ok);
}

// brighten_dark: dark pictures up to the target, at most 4x, bright ones untouched.
static void test_brighten() {
    std::vector<float> a = {0.1f, 0.1f, 0.2f, 0.0f}, b = {0.5f, 0.7f}, c = {0.01f, 0.03f}, d = {0, 0};
    brighten(a.data(), a.size(), 0.2f);
    CHECK(std::fabs(a[0] - 0.2f) < 1e-6f && std::fabs(a[2] - 0.4f) < 1e-6f && a[3] == 0);
    brighten(b.data(), b.size(), 0.2f);
    CHECK(b[0] == 0.5f && b[1] == 0.7f);
    brighten(c.data(), c.size(), 0.4f);
    CHECK(std::fabs(c[0] - 0.04f) < 1e-6f && std::fabs(c[1] - 0.12f) < 1e-6f);
    brighten(d.data(), d.size(), 0.4f);
    CHECK(d[0] == 0 && d[1] == 0);
}

int main() {
    test_local_ipv4();
    test_conf_file();
    test_keyboard_dash();
    test_keyboard_hold();
    test_touchpad_place();
    test_autocorrect();
    test_hand_photo();
    test_keyboard_look();
    test_keyboard_desk();
    test_quiet_hand();
#ifdef __linux__
    test_file_watch();
#endif
    test_surface_touchpad();
    test_surface_keyboard();
    test_small_keyboard();
    test_keyboard_swipes();
    test_swiped_words();
    test_pick_pc();
    test_two_hand_pinch();
    test_config();
    test_config_threads();
    test_tracking_model();
    test_pinch();
    test_meta_pinch();
    test_aim();
    test_aim_roll();
    test_aim_steep();
    test_pinch_scroll();
    test_laser_hold();
    test_dashboard();
    test_one_euro();
    test_hand_reconstructor();
    test_hand_motion_filter();
    test_pc_mismatch();
    test_steam_link_watch();
    test_steam_link_stream();
    test_display_velocity();
    test_synthetic_hand();
    test_skeleton();
    test_packet();
    test_processor_dashboard();
    test_processor_gestures();
    test_processor_grip_needs_a_fist();
    test_processor_tap_vs_swipe();
    test_aim_pin();
    test_palm_roll();
    test_finger_frames_curl();
    test_palm_shape_keeps_spread();
    test_palm_keep_knuckles();
    test_wrist_fit();
    test_palm_offset();
    test_index_device_pose();
    test_wrist_turn();
    test_skeleton_anchor();
    test_thumb_knuckle_and_twist_fit();
    test_processor_pose_only_keeps_pinch();
    test_sender_clock();
    test_processor_hybrid_pinch();
    test_processor_hybrid_without_model();
    test_frame_sets();
    test_media_walk();
    test_json();
    test_cpu_place();
    test_kb4();
    test_frame_calibration();
    test_mediapipe_fusion();
    test_umetrack_geometry();
    test_exposure_sorting();
    test_thumb_scale();
    test_head_history();
    test_clock_map();
    test_one_euro_quat();
    test_velocity_one_euro();
    test_controller_handover();
    test_hand_skin();
    test_hand_model_glb();
    test_hand_rig();
    test_camtap_stride();
    test_clip_round_trip();
    test_crop_equalize();
    test_brighten();
    if (g_failed) {
        std::printf("%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
