// UmeTrack backend: MediaPipe finds hands, UmeTrack follows them.
//
// Per followed hand and frame: the last pose gives crop points (current, neutral and open hand at the same wrist,
// like UmeTrack's tracker); the (up to) two cameras that see the hand best each get a 96x96 pinhole crop, rolled so
// "head up" is up and mirrored for right hands; the network (both hands batched) returns joint angles, a wrist pose
// and memory for the next frame. Every few frames MediaPipe's landmark model checks the hand is still there.
// While a side has no hand, the MediaPipe backend runs (every few frames) to find one.
#include <sys/stat.h>

#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "backends/backend.h"
#include "backends/hand_visibility.h"
#include "backends/mediapipe/hand_fusion.h"
#include "backends/umetrack/hand_motion_filter.h"
#include "backends/brighten.h"
#include "backends/mediapipe/mp_hands.h"
#include "backends/ort_session.h"
#include "backends/split_net.h"
#include "backends/umetrack/microgestures.h"
#include "backends/umetrack/auto_correct.h"
#include "backends/umetrack/swipe_words.h"
#include "backends/umetrack/surface_keyboard.h"
#include "backends/umetrack/surface_touchpad.h"
#include "common/udp.h"
#include "fht/keyboard_view.h"
#include "backends/umetrack/ume_geometry.h"
#include "common/cpu_place.h"
#include "common/latency_window.h"
#include "common/png_writer.h"
#include "gestures/one_euro.h"
#include "output/virtual_keyboard.h"
#include "output/virtual_mouse.h"
#include "daemon/emulation_gate.h"

namespace fht {

std::unique_ptr<Backend> make_mediapipe_backend();

namespace {

using namespace umetrack;
using mediapipe::Hand3D;
using mediapipe::kMpJoints;
using Clock = std::chrono::steady_clock;

constexpr int kMem = 18 * 6 * 6;  // UmeTrack's memory; Meta's DPE uses 18x4x4 (mem_size_ follows the model)
constexpr int kPx = kCropSize * kCropSize;
constexpr int kIndexTip = 1;  // UmeTrack landmark order: 0-4 the fingertips, thumb first

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Closest the thumb tip (MediaPipe 4) comes to the index finger (5-8: knuckle to tip), mm. Taps and swipes touch it.
float thumb_to_index_mm(const std::array<Vec3, kMpJoints>& mp) {
    Vec3 p = mp[4];
    float best = 1e9f;
    for (int i = 5; i < 8; ++i) {
        Vec3 a = mp[i], ab = mp[i + 1] - a;
        float L = dot(ab, ab), t = L > 1e-12f ? clamp01(dot(p - a, ab) / L) : 0.0f;
        best = std::min(best, distance(p, a + ab * t));
    }
    return best * 1000.0f;
}

struct SelectedCrop {
    CropCamera geometry;
    int camera;
};

struct Track {
    bool active = false;
    bool right = false;
    std::array<float, kJoints> angles{};
    Mat4 wrist;                                // head frame, includes the mirror for a right hand
    std::array<Vec3, kLandmarks> seed_points{};  // MediaPipe landmarks for the first frame's crops
    bool seeded = false;                        // first frame: crops from seed_points, no memory
    bool guess = false;                         // started from Meta's box alone: hidden until the model is sure
    bool probe = false;                         // one camera measurement at a proposed location, never a pose itself
    std::array<float, 128> mv{};                // this frame's image features (Meta V32), for microgestures
    bool mv_fresh = false;
    std::vector<float> mem;  // input is zero-filled until the first successful estimate
    Mat4 prev_cam0;
    bool has_mem = false;
    bool invalid_output = false;
    bool implausible = false;
    int frames = 0, misses = 0, lost_views = 0;
    uint64_t gen = 0;              // changes when a new hand starts in this slot (stale check results are ignored)
    int last_check_frame = -1000;
    float last_presence = 1;
    int64_t presence_ts = 0;  // timestamp of a real independent landmark check
    std::array<Vec3, kMpJoints> mp{};          // last output, MediaPipe order, head frame
    std::array<Vec3, kLandmarks> landmarks_ume{};  // last output, UmeTrack order
    std::array<Vec3, kKeyboardPoints> kb_points{};  // surface keyboard points for the same pose (only with the keyboard on)
    float sigma = 0;                           // network's mean landmark uncertainty
    std::array<float, 2> crop_mean{};          // mean pixel of each view's crop (surface inputs' recordings only)
    float existence = 1;                       // Meta DPE's hand_existence score (1 with UmeTrack's models)
    int doubt = 0;                             // consecutive frames with high uncertainty (probably lost)
    std::array<Vec3, kMpJoints> good_mp{};     // last confident pose (tracking frame), its velocity and time
    Vec3 good_vel{};
    int64_t good_ts = 0;
    int64_t strict_ts = 0;  // only a normal, confident image can renew continuity
    bool pose_only = false;
    bool emulated = false;                     // controller-seeded finger-bones track (no detector search)
    int good_frames = 0;                       // confident frames in a row before it (Meta caps at 5)
    bool hiding = false;                       // currently hidden from the output (unsure past the bridge); for the log
    int64_t hide_ts = 0;                       // when it was hidden
    Vec3 pos{}, vel{};                         // hand center (tracking frame) and its velocity, m/s
    int64_t pos_ts = 0;
    // Half-rate (umetrack_half_rate): how far the fingers moved against the wrist between the last two runs, and
    // whether this frame skipped the network for this hand.
    std::array<Vec3, kMpJoints> prev_rel{};
    float finger_move = 1;
    bool skip = false;
    int skip_run = 0;
    // Easing the jump when the hand goes from two camera views to one or back (umetrack_view_change_ease_ms).
    int last_views = 0;
    Vec3 view_off{}, out_c{}, out_vel{};
    int64_t view_off_ts = 0, out_ts = 0;
    // this frame's work
    std::vector<SelectedCrop> crops;
    std::array<int, 2> prev_cams{-1, -1};  // the cameras the last network run used (for the log)
    std::vector<float> debug_pixels;
};

// The cameras' view of a tracked hand, for the surface inputs' recordings.
HandViews views_of(const Track& t) {
    HandViews h;
    h.views = static_cast<float>(t.crops.size());
    h.fresh = t.mv_fresh ? 1.0f : 0.0f;
    h.sigma = t.sigma;
    for (size_t v = 0; v < t.crops.size() && v < 2; ++v) {
        const CropCamera& g = t.crops[v].geometry;
        h.view[v].camera = static_cast<float>(t.crops[v].camera);
        h.view[v].focal = static_cast<float>(g.f);
        for (int k = 0; k < 3; ++k) h.view[v].axis[k] = static_cast<float>(g.world_to_eye.m[2][k]);
        h.view[v].mean = t.crop_mean[v];
    }
    return h;
}

struct PoseTensors {
    explicit PoseTensors(int views) : images{"images", {0, views, kCropSize, kCropSize}, {}},
                                      xf_view{"xf_view", {0, views, 4, 4}, {}} {
        inputs.reserve(7);
        outputs.reserve(6);
    }

    void prepare(int64_t hands, int64_t mem_hw, bool existence, bool gesture_features) {
        inputs.assign({&images, &xf_view, &mem_in, &xf_mem, &axes, &rest});
        if (images.shape[1] == 2) inputs.insert(inputs.begin() + 2, &xf_canon);
        mem_in.shape[2] = mem_in.shape[3] = mem_hw;
        for (auto* t : inputs) {
            t->shape[0] = hands;
            if (t != &images) t->data.clear();  // the crops were written directly into images
        }
        outputs.assign({&ja, &wp, &sg, &mo});
        if (existence) outputs.push_back(&he);
        if (gesture_features) outputs.push_back(&mvf);
    }

    Tensor images, xf_view, xf_canon{"xf_canon", {0, 4, 4}, {}},
        mem_in{"mem_in", {0, 18, 0, 0}, {}}, xf_mem{"xf_mem", {0, 4, 4}, {}},
        axes{"skel_axes", {0, 22, 3}, {}}, rest{"skel_rest", {0, 22, 3}, {}};
    Tensor ja{"joint_angles", {}, {}}, wp{"wrist_pts", {}, {}}, sg{"sigmas", {}, {}}, mo{"mem_out", {}, {}},
        he{"hand_existence", {}, {}}, mvf{"mv_img_features", {}, {}};
    std::vector<Tensor*> inputs, outputs;
};

class UmeTrackBackend : public Backend {
public:
    std::string name() const override { return "umetrack"; }

    bool init(const CameraRig& rig, const Config& cfg, std::string& error) override {
        std::string root = cfg.get_path("models_dir", "~/.local/share/frame-hand-tracking/models");
        std::string dir = cfg.get_path("umetrack_models", root + "/umetrack");
        std::string mp_dir = cfg.get_path("mediapipe_models", root + "/mediapipe");
        // int8: fastest. int8_fine: the backbone's last stage stays full precision (steadier, a little slower). float.
        // meta / meta_int8: Meta's own DPE (Quest firmware: V30, or V32 with an extra mv_img_features output) rebuilt by
        // Lumince's tools (docs/meta_runtime/tools; fwdpe_*.onnx, private: Meta's weights). Same inputs as UmeTrack,
        // plus a hand_existence output.
        std::string model = cfg.get_string("umetrack_model", "int8");
        if (model != "float" && model != "int8_fine" && model != "meta" && model != "meta_int8") model = "int8";
        bool meta = model == "meta" || model == "meta_int8";
        int threads = cfg.get_int("umetrack_threads", 2);
        // 0 = no MediaPipe presence checks. Meta's model scores hand existence itself, so no checks by default.
        check_every_ = std::max(0, cfg.get_int("umetrack_check_every", meta ? 0 : 4));
        existence_min_ = static_cast<float>(cfg.get_double("umetrack_existence_min", 0.5));  // Meta's gate
        search_interval_ms_ = cfg.get_double("umetrack_search_interval_ms", 1000);
        reacquire_ms_ = std::clamp(cfg.get_double("umetrack_reacquire_ms", 125), 50.0, 1000.0);
        independent_recovery_ = cfg.get_bool("umetrack_independent_recovery", true);
        // Right after a hand is found the other one is usually coming up too: search faster for a few seconds.
        after_find_s_ = cfg.get_double("umetrack_search_after_find_s", 3);
        after_find_ms_ = cfg.get_double("umetrack_search_after_find_ms", 250);
        // Idle (power): no hand seen for idle_search_after_s -> search only every idle_search_ms (0 = keep searching
        // back to back). A hand coming back is then found within about idle_search_ms plus one search (~20 ms with
        // Meta's detector in ncnn: 100 ms costs less CPU than 200 ms did with the ~60 ms ONNX Runtime search).
        // Half-rate when steady: a hand that is sure, slow (< umetrack_half_rate_speed m/s)
        // and with still fingers (< umetrack_half_rate_finger_mm per frame) runs the network every other frame; in
        // between it's moved on by its velocity. Back to every frame as soon as it moves.
        half_rate_ = cfg.get_bool("umetrack_half_rate", true);  // on by default since 2026-11-24 (Minty's tuning)
        half_speed_ = static_cast<float>(cfg.get_double("umetrack_half_rate_speed", 0.10));
        half_finger_ = static_cast<float>(cfg.get_double("umetrack_half_rate_finger_mm", 3.0)) * 0.001f;
        // Resting hands (power): a hand low in your view (wrist more than umetrack_low_hand_m below your eyes, in
        // the head's frame: at your side or in your lap while you look ahead) with the thumb away from the index
        // may skip only while the wrist and fingers are steady. 0 = off.
        // 0.40: Minty's hand resting on her lap read 0.44-0.49 m below the eyes; in use, 0.20-0.35 (log, 2026-11-24).
        low_hand_m_ = static_cast<float>(cfg.get_double("umetrack_low_hand_m", 0.40));
        low_thumb_mm_ = static_cast<float>(cfg.get_double("microgesture_thumb_mm", 30));  // the same "thumb near" as taps
        idle_after_s_ = cfg.get_double("idle_search_after_s", 5);
        idle_search_ms_ = cfg.get_double("idle_search_ms", 100);
        held_search_ms_ = cfg.get_double("idle_search_held_ms", 500);
        // A find closer than this (degrees, seen from the head) to a hand already followed is that hand.
        dup_deg_ = static_cast<float>(cfg.get_double("umetrack_duplicate_deg", 10));
        // A guessed hand whose existence score is below this on its first frames is dropped at once (0 = wait the
        // usual umetrack_doubt_frames).
        guess_reject_ = static_cast<float>(cfg.get_double("umetrack_guess_reject_below", 0.1));
        // Background hand search and checks run at a lower CPU priority (Linux nice, 0-19; 0 = same as tracking), so
        // a search (tens of ms) doesn't delay the tracking frames or SteamVR when cores are busy (choppiness).
        bg_nice_ = std::clamp(cfg.get_int("umetrack_search_nice", 10), 0, 19);
        // New hands further than this from your head (wrist, meters) are someone else's: ignored.
        max_reach_m_ = static_cast<float>(cfg.get_double("umetrack_max_reach_m", 0.8));
        min_presence_ = static_cast<float>(cfg.get_double("umetrack_min_presence", 0.3));
        misses_to_drop_ = std::max(1, cfg.get_int("umetrack_misses_to_drop", 3));
        confident_sigma_ = static_cast<float>(cfg.get_double("umetrack_confident_unc", 0.011));
        confident_factor_ = std::max(1, cfg.get_int("umetrack_confident_miss_factor", 10));
        // Being tried for dim rooms (UmeFrame #31), both off. The check's crop with its contrast spread out, when the
        // plain one says "no hand"; and dark pictures scaled up to this average brightness (0-255) for the networks.
        check_equalize_ = cfg.get_bool("umetrack_check_equalize", false);
        brighten_ = std::clamp(static_cast<float>(cfg.get_double("brighten_dark", 0)), 0.0f, 128.0f) / 255.0f;
        crop_lead_ = static_cast<float>(cfg.get_double("umetrack_crop_lead", 1.0));
        // auto: Meta's own sigma limit (palm / fingertip 0.035) with Meta's models; 0.017 with UmeTrack's. At 0.017 Meta's
        // model put hands resting on a desk in doubt every few seconds (unc 0.017-0.024, existence 0.95+; Minty's log
        // 2026-11-30); a lost hand reads 0.09+.
        {
            std::string v = cfg.get_string("umetrack_doubt_unc", "auto");
            doubt_sigma_ = v == "auto" || v.empty() ? (meta ? 0.035f : 0.017f) : static_cast<float>(std::atof(v.c_str()));
        }
        doubt_frames_ = std::max(1, cfg.get_int("umetrack_doubt_frames", 3));
        bridge_ms_ = cfg.get_double("umetrack_bridge_ms", 150);
        confident_check_factor_ = std::max(1, cfg.get_int("umetrack_confident_check_factor", 2));
        size_final_ = std::max(size_samples_, cfg.get_int("umetrack_size_samples_final", 500));
        min_visible_ = cfg.get_int("umetrack_min_visible_landmarks", 11);
        view_ease_ms_ = static_cast<float>(cfg.get_double("umetrack_view_change_ease_ms", 250));
        strayed_m_ = static_cast<float>(cfg.get_double("umetrack_strayed_m", 0.15));
        // A spot where a new hand turned out not to be one (implausible pose, or Meta's model clearly saw no hand) is
        // rested this long (seconds, 0 = off): finds there are skipped. Short on purpose: a long memory (Meta's
        // false-positive memory, removed) kept real hands away for minutes (Minty, 2026-11-22).
        rest_s_ = static_cast<float>(cfg.get_double("umetrack_rest_s", cfg.get_double("umetrack_implausible_rest_s", 1.5)));
        // A hand hidden as unsure for this long (ms, 0 = never) is dropped: Meta drops a hand as soon as its gate fails;
        // keeping a hidden one ran the network and back-to-back searches until something else replaced it.
        hidden_drop_ms_ = cfg.get_double("umetrack_hidden_drop_ms", 1000);
        // "auto": measure the hand with UmeTrack's sizing network (2 cameras) for the first few seconds of tracking.
        std::string scale_s = cfg.get_string("umetrack_hand_scale", "auto");
        auto_scale_ = scale_s == "auto";
        float scale = auto_scale_ ? 1.0f : static_cast<float>(cfg.get_double("umetrack_hand_scale", 1.0));
        size_samples_ = std::max(5, cfg.get_int("umetrack_size_samples", 40));
        shape_target_ = std::max(0, cfg.get_int("hand_shape_samples", 200));
        // Once the hand shape check has its samples: 1 = set each digit's length from it (and, with
        // umetrack_hand_scale = auto, the hand's size too, in place of the sizing network); 0 = only log it.
        // hand_shape_auto: size (default) = the measurement sets only the hand's size, the proportions stay Meta's
        // default profile, as Meta's runtime does (one scale, never per-finger lengths: its pose network bends the
        // fingers for those proportions). shape = finger lengths too (the old 1; a run that measured the thumb
        // short left a nub of a thumb and ring pinches that didn't close, Minty 2026-12-09). 0 = log only.
        // "1" reads as size: it was the default in every config written before.
        {
            std::string m = cfg.get_string("hand_shape_auto", "size");
            shape_auto_ = !(m == "0" || m == "off" || m == "false");
            shape_digits_ = m == "shape" || m == "full";
        }
        debug_dir_ = cfg.get_path("umetrack_debug_dir", "");
        still_test_ = cfg.get_bool("umetrack_still_test", false);
        calib_dir_ = cfg.get_path("umetrack_calib_dir", "");
        calib_every_ = std::max(1, cfg.get_int("umetrack_calib_every", 6));
        calib_max_ = cfg.get_int("umetrack_calib_samples", 600);
        if (!calib_dir_.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(calib_dir_, ec);
            std::fprintf(stderr, "fht-trackerd: umetrack: saving up to %d calibration samples to %s\n", calib_max_, calib_dir_.c_str());
        }

        // UmeTrack's skeleton has its own name so it can sit next to Meta's hand_model.json (older installs: either).
        std::string skel_file = dir + "/hand_model.json";
        if (!meta && access((dir + "/umetrack_hand_model.json").c_str(), R_OK) == 0) skel_file = dir + "/umetrack_hand_model.json";
        HandSkeleton skel;
        if (!skel.load(skel_file, error)) {
            error += " (UmeTrack files go in " + dir + "; see third_party/umetrack/README.md)";
            return false;
        }
        thumb_scale_ = static_cast<float>(std::clamp(cfg.get_double("umetrack_thumb_scale", 1.0), 0.6, 1.4));
        digits_[0] = thumb_scale_;
        generic_ = skel;
        scale_ = scale;
        update_skeleton();
        std::string suffix = model == "float" || model == "meta" ? ".onnx" : model == "int8_fine" ? "_int8_fine.onnx" : "_int8.onnx";
        std::string prefix = dir + (meta ? "/fwdpe_" : "/umetrack_");
        // umetrack_backbone: the image backbone in ncnn and the rest in ONNX Runtime (split_net.h; files from
        // tools/umetrack/split_backbone.py, the 8-bit one made by frame_install.sh; default ncnn_int8), or the whole
        // network in ONNX Runtime ("onnx", also what runs when ncnn or those files aren't there).
        backbone_mode_ = cfg.get_string("umetrack_backbone", "ncnn_int8");
        if (backbone_mode_ != "onnx") {
            std::string e;
            Backbone::Precision p = Backbone::Precision::Int8;
            auto bb = std::make_shared<Backbone>();
            bool ok = false;
            if (!Backbone::precision_of(backbone_mode_, p))
                e = "not onnx, ncnn_fp16 or ncnn_int8";
            else
                ok = bb->load(prefix + (p == Backbone::Precision::Int8 ? "backbone_int8" : "backbone"), p, threads, e) &&
                     net_[0].load_split(bb, prefix + "1view_head.onnx", threads, e) &&
                     net_[1].load_split(bb, prefix + "2view_head.onnx", threads, e);
            if (ok) {
                std::fprintf(stderr, "fht-trackerd: umetrack: image backbone in ncnn (%s), the rest in ONNX Runtime\n",
                             backbone_mode_.c_str());
            } else {
                std::fprintf(stderr, "fht-trackerd: umetrack: umetrack_backbone = %s: %s; the whole network runs in ONNX Runtime\n",
                             backbone_mode_.c_str(), e.c_str());
                backbone_mode_ = "onnx";
            }
        }
        if (backbone_mode_ == "onnx" &&
            (!net_[0].load(prefix + "1view" + suffix, threads, error) || !net_[1].load(prefix + "2view" + suffix, threads, error))) {
            error += meta ? " (Meta's model files: build them with the release installer, \"Meta's models\", or docs/meta_runtime/tools; they go in " + dir + ")"
                          : " (UmeTrack files go in " + dir + ")";
            return false;
        }
        // 100 ms idle searches suit ncnn's ~20 ms search; in ONNX Runtime alone (~60 ms) keep the old 200 ms, so a
        // headset without ncnn doesn't spend more while idle than before (unless idle_search_ms is set).
        if (backbone_mode_ == "onnx" && !cfg.has("idle_search_ms")) idle_search_ms_ = 200;
        check_every_n_ = backbone_mode_ == "onnx" ? 0 : std::max(0, cfg.get_int("umetrack_backbone_check", 0));
        if (check_every_n_) {
            std::string e;
            base_is_ref_ = suffix == ".onnx";
            bool ok = ref_[0].load(prefix + "1view.onnx", 1, e) && ref_[1].load(prefix + "2view.onnx", 1, e) &&
                      (base_is_ref_ || (base_[0].load(prefix + "1view" + suffix, 1, e) && base_[1].load(prefix + "2view" + suffix, 1, e)));
            if (ok)
                std::fprintf(stderr, "fht-trackerd: umetrack: checking every %d network runs against the float network\n", check_every_n_);
            else
                std::fprintf(stderr, "fht-trackerd: umetrack: backbone check off (%s)\n", e.c_str());
            if (!ok) check_every_n_ = 0;
        }
        {
            std::vector<int64_t> ms = net_[0].input_shape("mem_in");
            int hw = ms.size() == 4 && ms[2] > 0 ? static_cast<int>(ms[2]) : 6;
            mem_hw_ = hw;
            mem_size_ = 18 * hw * hw;
            has_existence_ = net_[0].has_output("hand_existence") && net_[1].has_output("hand_existence");
            has_mv_ = net_[0].has_output("mv_img_features") && net_[1].has_output("mv_img_features");
            // Meta's microgestures (MGV32): need V32's image features. Model private like the DPE (mg_v32.onnx).
            std::string mg = cfg.get_path("umetrack_microgesture_model", dir + "/mg_v32.onnx");
            if (has_mv_ && cfg.get_bool("umetrack_microgestures", true) && access(mg.c_str(), R_OK) == 0) {
                std::string e;
                if (mg_.load(mg, e)) {
                    mg_.set_threshold(static_cast<float>(cfg.get_double("umetrack_microgesture_on", 0.5)));
                    mg_.set_tap_margin(static_cast<float>(cfg.get_double("thumb_tap_margin", 0.4)));
                    mg_.set_gating(static_cast<float>(cfg.get_double("microgesture_thumb_mm", 30)),
                                   cfg.get_int("microgesture_lookback_ms", 300));
                    mg_.set_hold(cfg.get_bool("swipe_hold", true),
                                 static_cast<float>(cfg.get_double("swipe_hold_still", 1.0)),
                                 static_cast<float>(cfg.get_double("swipe_hold_move", 2.5)),
                                 cfg.get_int("swipe_hold_still_ms", 700), cfg.get_int("swipe_hold_window_ms", 1200));
                    std::string rec = cfg.get_path("umetrack_microgesture_record", "");
                    if (!rec.empty() && !mg_.record_to(rec))
                        std::fprintf(stderr, "fht-trackerd: umetrack: can't write %s\n", rec.c_str());
                    std::fprintf(stderr, "fht-trackerd: umetrack: Meta's microgestures on (%s)%s%s\n", mg.c_str(),
                                 rec.empty() ? "" : ", recording to ", rec.c_str());
                } else {
                    std::fprintf(stderr, "fht-trackerd: umetrack: microgesture model didn't load (%s)\n", e.c_str());
                }
            }
            surface_log_ = cfg.get_bool("surface_log", false);
            // Meta's surface keyboard (SKBV32_Day0, experimental, on by default): both hands on a desk as a keyboard; and
            // the touchpad beside or below its keys (STPV32_Day0): one hand as a mouse. They need V32's image features and
            // room space. Models private like the DPE.
            if (cfg.get_bool("surface_keyboard", true)) init_keyboard(cfg, dir);
            if (cfg.get_bool("surface_touchpad", false)) init_touchpad(cfg, dir);
            char ex[96] = "";
            if (has_existence_) std::snprintf(ex, sizeof(ex), ", hand existence score (unsure below %.2f)", existence_min_);
            const char* which = !meta ? "UmeTrack" : net_[0].has_output("mv_img_features") ? "Meta DPE V32" : "Meta DPE V30";
            std::fprintf(stderr, "fht-trackerd: umetrack: %s models, memory 18x%dx%d%s\n", which, hw, hw, ex);
        }
        if (auto_scale_ && !scale_net_.load(prefix + "scale" + suffix, threads, error)) {
            error += " (hand sizing model; set umetrack_hand_scale to a number to skip it)";
            return false;
        }
        if (!checker_.load(mp_dir, cfg.get_string("mediapipe_model", "lite") != "full", 1, error,
                           cfg.get_string("mediapipe_engine", "ncnn")))
            return false;
        finder_ = make_mediapipe_backend();
        Config fcfg = cfg;
        // Pure Meta (the default when its models are installed): with Meta's tracking model (it scores whether a
        // hand is there), Meta's detector hands its finds straight over, without MediaPipe's landmark check.
        // mediapipe_hand_finder = palm turns it off; without det_v81 the palm detector is used as before.
        {
            std::string det = cfg.get_path("mediapipe_meta_detector_model", root + "/umetrack/det_v81_int8.onnx");
            guess_seeds_ = has_existence_ && cfg.get_string("mediapipe_hand_finder", "auto") != "palm" &&
                           access(det.c_str(), R_OK) == 0;
        }
        if (guess_seeds_) fcfg.set("mediapipe_meta_direct", "1");
        // Its false-find memory (5 s) kept skipping a hand rejected while half in view (404 skips in two of Minty's
        // logs). Off here, as in Meta's runtime and as UmeTrack's own was on 2026-11-24 (rest spots cover non-hands);
        // umetrack_finder_false_find_s turns it back on (configs copied from older examples set the MediaPipe key).
        fcfg.set("mediapipe_false_find_s", std::to_string(cfg.get_double("umetrack_finder_false_find_s", 0)));
        if (!finder_ || !finder_->init(rig, fcfg, error)) {
            error = "MediaPipe (hand finder): " + error;
            return false;
        }
        cfg.note_requested(fcfg);
        for (size_t i = 0; i < rig.cameras.size(); ++i) {
            const CameraCalibration& c = rig.cameras[i];
            if (!c.calibrated) continue;
            SourceCamera s;
            s.index = static_cast<int>(i);
            s.kb4 = c.kb4;
            s.width = c.width;
            s.height = c.height;
            s.head_from_camera = Mat4::from_pose(c.head_from_camera);
            cams_.push_back(s);
            visibility_.cameras.push_back(c);
            projections_.emplace_back(s.kb4);
            names_.push_back(c.name);
        }
        if (cams_.empty()) {
            error = "no calibrated cameras";
            return false;
        }
        if (!debug_dir_.empty()) mkdir(debug_dir_.c_str(), 0755);
        std::fprintf(stderr, "fht-trackerd: umetrack: %s model, %d thread(s), hand size %s, %zu cameras\n",
                     model.c_str(), threads, auto_scale_ ? "auto (measured once both cameras see a hand)" : scale_s.c_str(),
                     cams_.size());
        return true;
    }

    ~UmeTrackBackend() override {
        if (bg_.valid()) bg_.wait();
        if (size_job_.valid()) size_job_.wait();
    }

    bool idle() const override { return !tracks_[0].active && !tracks_[1].active && !bg_.valid() && finder_->idle(); }

    // A key or button still down would stay down: the desktop then repeats a held Backspace until the cameras are back.
    void no_frames() override {
        if (tp_.loaded()) {
            tp_.lost();
            mouse_.send(0, 0, 0, tp_.take(cur_ts_).left, 0, 0);
        }
        if (!kb_.loaded()) return;
        kb_.lost();
        const std::vector<SurfaceKeyboard::Key> keys = kb_.take();
        send_keys(ac_.loaded() ? ac_.feed(cur_ts_, keys) : keys);
    }

    BackendOutput process(const BackendInput& in) override {
        // Experimental controller-held finger emulation: controller-seeded sides replace detector searches while
        // the controller is held. They are never "paused" in the backend (the tracker keeps them out of paused).
        uint8_t emu = in.finger_emulation ? static_cast<uint8_t>(in.controller_pose_valid & 3) : 0;
        if (emu != emu_) {
            for (int s = 0; s < 2; ++s) {
                if (!((emu ^ emu_) & (1u << s))) continue;
                drop(s, (emu & (1u << s)) ? "controller finger emulation started" : "controller finger emulation ended");
                recovery_[s] = {};
                rejected_seeds_ &= ~(1u << s);
            }
            if (emu) last_search_ = Clock::time_point{};
            emu_ = emu;
        }
        for (int s = 0; s < 2; ++s)
            if (emu_ & (1u << s)) {
                emu_pos_[s] = in.controller[s];
                emu_rot_[s] = in.controller_rot[s];
            }
        // Preserve the last controller position while a resting controller is being checked. The new sample
        // deliberately masks positions of unpaused hands, so remember this before replacing ctl_valid_.
        if (in.paused != paused_) {
            for (int s = 0; s < 2; ++s) {
                bool now = in.paused & (1 << s), was = paused_ & (1 << s);
                if (now == was) continue;
                ++search_epoch_;
                priority_start_[s] = {};
                if (now) drop(s, "controller in hand");
                if (independent_recovery_) recovery_[s] = {};
                rejected_seeds_ &= ~(1u << s);
                // Controller resting (maybe put down): look for the hand at once (then every idle_search_ms while
                // it rests, start_background()).
                if (!now && was) {
                    auto t = Clock::now();
                    last_search_ = Clock::time_point{};
                    // While held, finds of the hand around the controller were turned down by the model, and their
                    // spots rested: the hand that just let go was then skipped there for up to 1.5 s (Minty,
                    // 2026-12-06: dozens of "recent non-hand spot" skips right before each switch). Forget the
                    // spots around the controller (others stay), and treat it as where this hand was just lost
                    // (no new rest spots there for 3 s), also when the same controller rests twice in quick succession.
                    if (room_ && (ctl_valid_ & (1 << s))) {
                        Vec3 c = ctl_[s];
                        rest_spots_.erase(std::remove_if(rest_spots_.begin(), rest_spots_.end(),
                                                         [&](const Spot& sp) { return distance(sp.pos, c) < 0.30f; }),
                                          rest_spots_.end());
                        lost_pos_[s] = c;
                        lost_at_[s] = t;
                        lost_valid_[s] = true;
                    }
                }
            }
            paused_ = static_cast<uint8_t>(in.paused & ~emu_);
        } else {
            paused_ = static_cast<uint8_t>(paused_ & ~emu_);
        }
        ctl_valid_ = in.controller_valid;
        ctl_[0] = in.controller[0];
        ctl_[1] = in.controller[1];
        BackendOutput o = process_frame(in);
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            if (emu_ & (1u << s)) at_surface_[s] = false;
            else if (!kb_.loaded() || !room_ || !t.active) at_surface_[s] = false;
            else if (!t.guess) at_surface_[s] = kb_.hand_at(t.landmarks_ume, at_surface_[s]);
            o.at_surface[s] = at_surface_[s];
        }
        // Frame time with and without a hand search running beside it (the one-hand stutter check).
        double ms = ms_since(frame_t0_);
        int k = frame_searching_ ? 1 : 0;
        if (tracks_[0].active || tracks_[1].active) {
            frame_ms_[k] += ms;
            frame_max_[k] = std::max(frame_max_[k], ms);
            ++frame_n_[k];
        }
        return o;
    }

    BackendOutput process_frame(const BackendInput& in) {
        frame_t0_ = Clock::now();
        frame_searching_ = bg_.valid();  // a search/check from an earlier frame is still running
        ++frame_;
        int64_t ts = in.frames.empty() ? 0 : in.frames[0].timestamp_ns;
        if (ts && cur_ts_ && (ts - cur_ts_ > 500'000'000 || ts + 50'000'000 < cur_ts_)) {
            // After a camera interruption or re-enabling tracking, old crops and temporal model state can
            // follow empty space. Keep the last confirmed locations as hints, then look on the new frames.
            for (int s = 0; s < 2; ++s) {
                drop(s, "camera stream interrupted");
                // Deadlines and timestamps from the old camera clock cannot order new images.
                if (ts < cur_ts_) recovery_[s] = {};
                else recovery_[s].next = 0;
                priority_start_[s] = {};
            }
            priority_side_ = -1;
            ++search_epoch_;
            last_search_ = {};
            rest_spots_.clear();
            rejected_seeds_ = 0;
            frame_dt_ = 0;
        }
        if (cur_ts_ && ts > cur_ts_ && ts - cur_ts_ < 100'000'000) {  // the cameras' frame interval, smoothed
            float dt = static_cast<float>(ts - cur_ts_) * 1e-9f;
            frame_dt_ = frame_dt_ > 0 ? frame_dt_ + 0.05f * (dt - frame_dt_) : dt;
        }
        cur_ts_ = ts;
        update_finger_scale();
        // Room space when the SteamVR driver sends head poses: hands stay put when the head turns, so crops land on
        // them and UmeTrack's memory sees real hand motion. Without head poses, everything is head-relative.
        if (in.head_valid != room_) {
            ++search_epoch_;
            rest_spots_.clear();
            last_search_ = {};
            rejected_seeds_ = 0;
            for (int s2 = 0; s2 < 2; ++s2) drop(s2, in.head_valid ? "switching to room space" : "head poses stopped");
            // These positions were measured in the old coordinate system.
            for (int s = 0; s < 2; ++s) {
                seen_valid_[s] = lost_valid_[s] = false;
                recovery_[s] = {};
                priority_start_[s] = {};
            }
            std::fprintf(stderr, "fht-trackerd: umetrack: tracking %s\n",
                         in.head_valid ? "in room space (head poses from SteamVR)" : "relative to the headset (no head poses)");
            room_ = in.head_valid;
        }
        world_from_head_ = room_ ? in.head : Pose{};
        head_from_world_ = inverse(world_from_head_);
        world_cams(world_from_head_, fcams_);
        up_world_ = rotate(world_from_head_.orientation, {0, 1, 0});
        auto& img = frame_images_;
        map_frames(in, img);
        if (emu_) seed_emulated();

        // 1. Results from the background work (MediaPipe search and presence checks), then start the next batch.
        //    It runs beside the tracking so its 15-50 ms never delay a frame.
        collect_background();
        start_background(in);
        if (independent_recovery_) try_recovery_crops();
        collect_size();

        // 2. Crops for every followed hand.
        auto t_crop = Clock::now();
        for (auto& sides : view_hands_) sides.clear();
        for (int s = 0; s < 2; ++s) {
            Track& t = tracks_[s];
            t.skip = false;
            if (!t.active) continue;
            ++stats_.hand_frames;
            const float hf = half_finger_ * finger_scale_;
            const float speed = length(t.vel);
            const bool steady_now = speed < half_speed_ && t.finger_move < hf;
            bool settled = !t.skip_run && !t.guess && t.frames > 10 && t.doubt == 0 && !t.pose_only;
            // Not while Meta's gesture model runs and the thumb is near the index: a tap or swipe starts with small
            // movements (under the finger threshold), and the model wants every frame (as resting hands, below).
            bool gesture_ready = mg_.active() && !at_surface_[s] && thumb_to_index_mm(t.mp) <= std::max(low_thumb_mm_, 1.0f);
            // Nor on the surface keyboard: its model wants every frame, and a key press starts from a still hand
            // (2026-11-30: skipped frames left 16% of its frames 60 ms apart).
            // Unless both hands have been lying there a while: then every other frame does until one moves.
            if (kb_.loaded() && kb_.board().valid && kb_.hand_valid[s] > 0 && !desk_rest_) settled = false;
            // The touchpad's too (a finger about to tap is a still hand).
            if (s == tp_side_ && tp_.running() && !desk_rest_) settled = false;
            if (settled && half_rate_ && !(emu_ & (1u << s)) && !gesture_ready && t.sigma > 0 &&
                t.sigma < confident_sigma_ && steady_now) {
                t.skip = true;
                ++t.skip_run;
                ++stats_.half_skipped;
                continue;
            }
            if (settled && steady_now && !(emu_ & (1u << s)) && low_hand_m_ > 0 && is_low(t)) {
                t.skip = true;
                ++t.skip_run;
                ++stats_.low_skipped;
                continue;
            }
            t.skip_run = 0;
            if (!place_crops(t, img)) {
                if (t.probe) { t.active = false; continue; }
                if (++t.lost_views >= 3) drop(s, "out of view");
                continue;
            }
            t.lost_views = 0;
            ++stats_.net_frames;
            const std::array<int, 2> cameras{t.crops.front().camera, t.crops.size() == 2 ? t.crops.back().camera : -1};
            if (t.prev_cams[0] >= 0 && cameras != t.prev_cams) ++stats_.cam_changes;
            t.prev_cams = cameras;
            view_hands_[t.crops.size() - 1].push_back(s);
        }
        for (size_t vi = 0; vi < view_hands_.size(); ++vi) {
            const auto& sides = view_hands_[vi];
            if (sides.empty()) continue;
            const size_t views = vi + 1;
            auto& pixels = pose_tensors_[vi].images.data;
            pixels.resize(sides.size() * views * kPx);
            for (size_t b = 0; b < sides.size(); ++b) {
                Track& t = tracks_[sides[b]];
                auto dst = pixels.data() + b * views * kPx;
                for (size_t v = 0; v < views; ++v) {
                    const auto& crop = t.crops[v];
                    const int k = crop.camera;
                    warp_crop(fcams_[k], projections_[k], crop.geometry, img[k]->data, img[k]->stride, dst + v * kPx);
                    if (brighten_ > 0) brighten(dst + v * kPx, kPx, brighten_);
                    if (surface_recording_) {
                        double sum = 0;
                        for (size_t i = 0; i < kPx; ++i) sum += dst[v * kPx + i];
                        t.crop_mean[v] = static_cast<float>(sum / kPx);
                    }
                }
                if (!debug_dir_.empty()) t.debug_pixels.assign(dst, dst + views * kPx);
            }
        }
        const double crop_ms = ms_since(t_crop);
        stats_.crop_ms += crop_ms;

        // 3. Network: hands batched by how many views they have (1 or 2), both batches at once.
        auto t_net = Clock::now();
        const auto& by_views = view_hands_;
        std::string net_error[2];
        SplitNet::Timing timing[2];
        std::future<std::string> other;
        if (!by_views[0].empty() && !by_views[1].empty())
            other = std::async(std::launch::async, [this, &by_views, &timing] { return run_net(0, by_views[0], timing[0]); });
        else if (!by_views[0].empty())
            net_error[0] = run_net(0, by_views[0], timing[0]);
        if (!by_views[1].empty()) net_error[1] = run_net(1, by_views[1], timing[1]);
        if (other.valid()) net_error[0] = other.get();
        const double net_ms = ms_since(t_net);
        if (by_views[0].size() + by_views[1].size() == 2 && net_error[0].empty() && net_error[1].empty()) {
            stats_.two_hand_crop.add(crop_ms);
            stats_.two_hand_net.add(net_ms);
            stats_.two_hand_backbone.add(std::max(timing[0].backbone_ms, timing[1].backbone_ms));
            stats_.two_hand_head.add(std::max(timing[0].head_ms, timing[1].head_ms));
        }
        for (int v = 0; v < 2; ++v) {
            for (int s : by_views[v])
                if (tracks_[s].invalid_output) drop(s, "invalid pose output");
            if (net_error[v].empty()) continue;
            if (net_error[v] != last_err_) std::fprintf(stderr, "fht-trackerd: umetrack: %s\n", net_error[v].c_str());
            last_err_ = std::move(net_error[v]);
            for (int s : by_views[v]) drop(s, "network error");
        }
        stats_.net_ms += net_ms;
        ++stats_.frames;

        // Only the pose network's measurement on this image can end a loss. A speculative crop
        // gets one try, never trains the false-find cache and cannot displace the other hand.
        for (int s = 0; s < 2; ++s) {
            Track& t = tracks_[s];
            if (!t.active || !t.probe) continue;
            const Track& other = tracks_[1 - s];
            const auto measured = to_head(t.mp);
            // A close match to a recent, confirmed wrist can use the normal tracking
            // uncertainty limit. A new location still needs the tighter probe limit.
            const auto& prior = recovery_[s];
            const bool near = prior.ts > 0 && cur_ts_ >= prior.ts && cur_ts_ - prior.ts < 2'000'000'000 &&
                              t.existence >= 0.90f && distance(t.mp[0], prior.mp[0]) < 0.06f;
            if (!t.good_ts || t.good_ts != cur_ts_ || !(near || (t.existence >= 0.80f && t.sigma < 0.014f)) ||
                t.implausible || length(measured[0]) > max_reach_m_ ||
                (other.active && distance(t.mp[0], other.mp[0]) < 0.08f)) {
                t.active = false;
                continue;
            }
            t.probe = false;
        }

        // 4. Hands outside the calibrated side views, out of reach or the wrong size.
        for (int s2 = 0; s2 < 2; ++s2) {
            const Track& t = tracks_[s2];
            if (!t.active || t.frames == 0) continue;
            const bool implausible = t.pos_ts == cur_ts_ ? t.implausible : !plausible_hand(to_head(t.mp), visibility_);
            if (implausible) {
                // A new hand that's implausible from the start was probably never a hand: the same spot was found
                // and dropped again every search (Minty's log: 13 times in 2 s at the edge of one camera). Rest that
                // spot for a moment (it's retried after umetrack_rest_s, so a real hand there comes back).
                if (tracks_[s2].frames < 10) rest_spot(tracks_[s2]);
                drop(s2, "implausible pose");
            }
        }
        // Two tracks on one hand (Meta's rule): wrists within 50 mm while either is new (< 5 frames) -> drop the
        // newer; both established and within 25 mm -> drop the less certain one.
        if (tracks_[0].active && tracks_[1].active && tracks_[0].frames > 0 && tracks_[1].frames > 0) {
            float d = distance(tracks_[0].mp[0], tracks_[1].mp[0]);
            bool fresh = tracks_[0].frames < 5 || tracks_[1].frames < 5;
            if (fresh && d < 0.05f)
                drop(tracks_[0].frames < tracks_[1].frames ? 0 : 1, "same hand as the other side");
            else if (!fresh && d < 0.025f)
                drop(tracks_[0].sigma > tracks_[1].sigma ? 0 : 1, "same hand as the other side");
        }

        watch_desk_rest();

        // 4a. Surface touchpad: the touchpad hand's frames that ran the network, in room space. It moves and clicks only
        // while that hand's index or middle fingertip is over it.
        if (tp_.loaded() && !(emu_ & (1u << tp_side_))) {
            Track& t = tracks_[tp_side_];
            const SurfaceKeyboard::Board& b = kb_.board();
            if (!b.valid) {
                if (tp_.surface().valid) tp_.set_surface(SurfaceTouchpad::Surface{});
                tp_on_pad_ = false;
            } else {
                const keyboardview::Area a = keyboardview::touchpad_area(tp_place_);
                if (!tp_.surface().valid || distance(b.origin, tp_board_origin_) > 1e-6f || distance(b.y, tp_board_y_) > 1e-6f) {
                    const SurfaceTouchpad::Surface s = SurfaceTouchpad::on_keyboard(b.origin, b.x, b.y, b.z, a.x, a.y,
                                                                                    tp_.settings().surface_offset_mm);
                    // The desk's height corrected by a few mm: the model goes on (Meta resets it past 5 mm).
                    if (tp_.surface().valid && distance(b.y, tp_board_y_) < 1e-6f && distance(b.origin, tp_board_origin_) <= 0.005f)
                        tp_.nudge_surface(s);
                    else
                        tp_.set_surface(s);
                    tp_board_origin_ = b.origin;
                    tp_board_y_ = b.y;
                }
                // A little slack once on it, so a finger near the edge doesn't flicker on and off.
                const float margin = tp_on_pad_ ? 20 : 0, above = tp_on_pad_ ? 80 : 50;
                auto over = [&](int tip) { return SurfaceTouchpad::over(tp_.surface(), t.landmarks_ume[tip], a.w, a.h, margin, above); };
                // Pressing Enter, the middle finger is over the pad: that's typing, unless a finger is sliding on the pad.
                const bool sliding = tp_on_pad_ && tp_.finger();
                tp_on_pad_ = room_ && t.active && !t.guess && (over(kIndexTip) || over(kIndexTip + 1)) &&
                             (sliding || !kb_.over_keys(t.landmarks_ume));
            }
            // Off the pad the model keeps running (as Meta's does), so a finger coming down on it has a past.
            if (!room_ || !t.active) tp_.lost();
            else if (t.guess) tp_.end_gesture();  // a guessed pose: skip it, but keep the model's memory
            else if (t.mv_fresh) {
                HandViews seen = views_of(t);
                tp_.push(cur_ts_, t.landmarks_ume, t.doubt == 0 ? t.existence : 0.0f, t.mv.data(), &seen, tp_on_pad_ && !kb_.small());
            }
            if (!tp_.last_gesture.empty()) {
                if (surface_log_) std::fprintf(stderr, "fht-trackerd: touchpad: %s\n", tp_.last_gesture.c_str());
                tp_.last_gesture.clear();
            }
            SurfaceTouchpad::Mouse m = tp_.take(cur_ts_);
            if (m.any()) mouse_.send(m.dx, m.dy, m.wheel, m.left, m.right_clicks, m.middle_clicks);
            tp_clicks_ += m.left_clicks + m.right_clicks + m.middle_clicks;
            if (!m.left.empty() || m.left_clicks || m.right_clicks || m.middle_clicks) cursor_moved();
        }

        // 4b. Surface keyboard: both hands, every frame the network ran for either, in room space.
        if (kb_.loaded()) {
            SurfaceKeyboard::Hand hs[2];
            bool fresh = false, pad_fresh = false;
            for (int s2 = 0; s2 < 2; ++s2) {
                Track& t = tracks_[s2];
                if ((emu_ & (1u << s2)) || !room_ || !t.active || t.guess) continue;
                if (t.mv_fresh && t.doubt == 0) kb_.watch_desk(cur_ts_, s2, t.landmarks_ume);  // also on the touchpad
                hs[s2].lm = t.landmarks_ume;
                hs[s2].pts = t.kb_points;
                hs[s2].confidence = t.doubt == 0 ? t.existence : 0.0f;
                hs[s2].latent = t.mv.data();
                hs[s2].seen = views_of(t);
                hs[s2].on_pad = tp_on_pad_ && s2 == tp_side_;  // on the touchpad section: not typing
                hs[s2].present = !hs[s2].on_pad;
                if (hs[s2].on_pad) hs[s2].touch = tp_.finger();
                (hs[s2].on_pad ? pad_fresh : fresh) |= t.mv_fresh;
            }
            const bool small = kb_.small();
            if (!hs[0].present && !hs[1].present && !hs[0].on_pad && !hs[1].on_pad) kb_.lost();
            else if ((fresh || pad_fresh) && kb_seen_) kb_.push(cur_ts_, hs, world_from_head_, fresh);
            if (tp_.loaded() && (kb_.patting(cur_ts_) || kb_.small() != small)) tp_.ignore_touch();  // a pat or the button, not a click
            if (!kb_.last_event.empty()) {
                std::fprintf(stderr, "fht-trackerd: keyboard: %s\n", kb_.last_event.c_str());
                kb_.last_event.clear();
            }
            if (!kb_.last_release.empty()) {
                if (surface_log_) std::fprintf(stderr, "fht-trackerd: keyboard: %s\n", kb_.last_release.c_str());
                kb_.last_release.clear();
            }
            std::vector<SurfaceKeyboard::Key> keys = kb_.take();
            for (const SurfaceKeyboard::Key& k : keys)
                if (k.kind != SurfaceKeyboard::Key::kUp && k.vk != 16) kb_last_vk_ = k.vk;
            if (ac_.loaded() || sw_.loaded()) watch_cursor();
            if (ac_.loaded()) {
                ac_.caps = keyboard_.caps();
                keys = ac_.feed(cur_ts_, keys);
                if (!ac_.last_fix.empty() && surface_log_)
                    std::fprintf(stderr, "fht-trackerd: keyboard: autocorrect: %s\n", ac_.last_fix.c_str());
                ac_.last_fix.clear();
                if (const int i = kb_.picked(); i >= 0)
                    for (const SurfaceKeyboard::Key& k : ac_.choose(static_cast<size_t>(i))) keys.push_back(k);
                if (kb_.settings().suggestions) kb_.offer(ac_.others());
            }
            send_keys(keys);
            send_keyboard_view(!keys.empty());
        }
        if ((tp_.loaded() || kb_.loaded()) && !mg_.active())
            for (Track& t2 : tracks_) t2.mv_fresh = false;

        // 4c. Microgestures: every hand Meta's model is sure of adds this frame to its history.
        if (mg_.active()) {
            for (int s = 0; s < 2; ++s) {
                Track& t = tracks_[s];
                if (emu_ & (1u << s)) {
                    t.mv_fresh = false;
                    continue;
                }
                bool ok = t.active && t.mv_fresh && t.doubt == 0 && !t.pose_only;
                if (at_surface_[s]) {
                    mg_.lost(s);  // its gestures don't count there: don't work them out
                } else if (ok) {
                    mg_.push(s, cur_ts_, t.angles.data(), t.mv.data());
                    mg_.support(s, thumb_to_index_mm(t.mp));
                } else if (!t.active || t.doubt >= doubt_frames_) {
                    mg_.lost(s);
                } else if (t.doubt > 0 || t.pose_only) {
                    // Only a doubtful pose is unsure: a frame half-rate skipped isn't (that blocked nearly every tap).
                    mg_.unsure(s, cur_ts_);
                }
                t.mv_fresh = false;
            }
            mg_.run();
            for (const auto& r : mg_.rejected)
                std::fprintf(stderr, "fht-trackerd: microgesture: %s hand, %s (%.2f) ignored: %s\n",
                             r.side ? "right" : "left", MicroGestures::name(r.gesture), r.prob,
                             r.unsure ? "the hand pose was unsure" :
                             ("the thumb stayed " + std::to_string(static_cast<int>(r.thumb_mm)) + " mm from the finger").c_str());
            for (const auto& e : mg_.events) {
                std::fprintf(stderr, "fht-trackerd: microgesture: %s hand, %s (%.2f, thumb %.0f mm)\n",
                             e.side ? "right" : "left", MicroGestures::name(e.gesture), e.prob, mg_.thumb_mm(e.side));
                gesture_[e.side] = e.gesture;
                if (e.gesture == 5) cursor_moved();  // a thumb tap clicks
            }
        }

        // 5. Output.
        BackendOutput o;
        std::array<Vec3, 2> view_shift{};
        o.hands[0].side = Side::Left;
        o.hands[1].side = Side::Right;
        for (int s = 0; s < 2; ++s) {
            Track& t = tracks_[s];
            if (!t.active || t.frames == 0) continue;
            if (t.guess) {
                if (t.good_frames == 0) {
                    // A guess Meta's model scores as clearly not a hand is dropped early instead of after
                    // doubt_frames. Give it two runs unless we have a confirmed location to try next.
                    const auto& hint = recovery_[s];
                    const bool returning = hint.ts && cur_ts_ >= hint.ts && cur_ts_ - hint.ts < 2'000'000'000;
                    if (t.doubt >= doubt_frames_ || ((returning || t.frames >= 2) && t.existence < guess_reject_)) {
                        ++stats_.guesses_rejected;
                        rejected_seeds_ |= 1u << s;
                        if (t.existence < guess_reject_) rest_spot(t);  // clearly no hand there (not just slow to be sure)
                        // It replaced an unsure hand: put that one back rather than lose a hand that was probably
                        // still there (a hand flat on a desk often goes unsure, and finds elsewhere aren't hands).
                        if (stash_ts_[s] && (cur_ts_ - stash_ts_[s]) * 1e-9 < 1.0) {
                            uint64_t gen = t.gen + 1;
                            t = stash_[s];
                            t.gen = gen;
                            last_ns_[s] = stash_ns_[s];
                            stash_ts_[s] = 0;
                            ++stats_.restored;
                            continue;
                        }
                        drop(s, "Meta's model saw no hand at the detector's find");
                    }
                    continue;  // not shown until Meta's model is sure
                }
                stash_ts_[s] = 0;
                t.guess = false;
                ++stats_.guesses_kept;
            }
            const bool missing = t.lost_views || t.doubt > 0;
            const auto strict_age = cur_ts_ - t.strict_ts;
            const bool bridge = missing && t.strict_ts && can_predict_missing_hand(t.good_frames, strict_age, bridge_ms_);
            if (missing && !bridge) {
                if (t.lost_views || t.doubt < doubt_frames_) continue;
                ++stats_.hidden;
                if (t.hiding && hidden_drop_ms_ > 0 && (cur_ts_ - t.hide_ts) * 1e-6 > hidden_drop_ms_) {
                    ++stats_.hidden_dropped;
                    drop(s, "unsure for too long");
                    continue;
                }
                if (!t.hiding) {
                    // Restart a drifting crop from the last reliable location.
                    if (guess_seeds_) {
                        drop(s, "retrying last confirmed crop");
                        continue;
                    }
                    remember_confirmed(s);
                    t.hiding = true;
                    t.hide_ts = cur_ts_;
                    std::fprintf(stderr, "fht-trackerd: umetrack: hiding the %s hand (unc %.3f, limit %.3f)\n",
                                 s ? "right" : "left", t.sigma, doubt_sigma_);
                }
                continue;
            }
            if (t.hiding && !bridge) {
                t.hiding = false;
                std::fprintf(stderr, "fht-trackerd: umetrack: showing the %s hand again\n", s ? "right" : "left");
            }
            Hand3D h;
            h.right = s == 1;
            h.presence = t.last_presence;
            h.cameras = static_cast<int>(t.crops.size());
            if (bridge) {
                float age = static_cast<float>(cur_ts_ - t.good_ts) * 1e-9f;
                auto predicted = t.good_mp;
                Vec3 move = t.good_vel * age;
                const float reach = length(move);
                if (reach > 0.045f) move = move * (0.045f / reach);
                for (auto& joint : predicted) joint = joint + move;
                h.joints = to_head(predicted);
                ++stats_.bridged;
            } else if (t.skip) {
                // Half-rate frame: the last pose moved on by the hand's velocity.
                float age = std::clamp(static_cast<float>(cur_ts_ - t.pos_ts) * 1e-9f, 0.0f, 0.1f);
                std::array<Vec3, kMpJoints> w = t.mp;
                for (auto& q : w) q = q + t.vel * age;
                h.joints = to_head(w);
            } else {
                std::array<Vec3, kMpJoints> w = t.mp;
                view_shift[s] = ease_view_change(t, w);
                h.joints = to_head(w);
            }
            last_ns_[s] = ts;
            o.hands[s] = mediapipe::to_openxr(h, ts);
            o.hands[s].predicted = bridge || t.skip;
            o.hands[s].pose_only = t.pose_only || bridge;
            o.emulated[s] = t.emulated && (emu_ & (1u << s)) != 0;
        }
        filter_motion(o, ts, in.motion_valid, view_shift);
        if (independent_recovery_ && finish_recovery_frame()) start_background(in);
        debug_dump();
        still_test();
        report();
        for (int s = 0; s < 2; ++s) {
            o.hands[s].gesture = gesture_[s];
            o.hands[s].gesture_model = mg_.loaded();
            gesture_[s] = 0;
        }
        return o;
    }

private:
    void filter_motion(BackendOutput& output, int64_t timestamp_ns, bool valid,
                       const std::array<Vec3, 2>& view_shift) {
        const auto preset = cadence_.observe(timestamp_ns, output.hands[0].tracked || output.hands[1].tracked);
        for (int side = 0; side < 2; ++side) {
            auto& filter = motion_[side];
            const auto& hand = output.hands[side];
            const auto& track = tracks_[side];
            if (!valid || !room_ || !hand.tracked || hand.pose_only || track.guess || (emu_ & (1u << side))) {
                filter.reset();
                continue;
            }
            if (hand.predicted || track.good_ts != cur_ts_) {
                if (track.skip && filter.active()) output.held_sample[side] = true;
                else filter.reset();
                continue;
            }
            // Remove the local reflection before converting to a proper rotation.
            const Mat4 wrist = track.right ? track.wrist * Mat4::scale(-1, 1, 1) : track.wrist;
            const auto p = wrist.translation() + view_shift[side];
            const auto rotation = quat_from_basis(wrist.rotate({1, 0, 0}), wrist.rotate({0, 1, 0}), wrist.rotate({0, 0, 1}));
            hand_motion::MotionPose pose{{p.x, p.y, p.z}, {rotation.w, rotation.x, rotation.y, rotation.z}};
            std::copy(track.angles.begin(), track.angles.end(), pose.angles.begin());
            const auto sample = filter.add(timestamp_ns, pose, preset);
            if (!sample) continue;
            const auto joints = motion_skinner_.sample(skel_, *sample, world_from_head_, side == 1);
            auto to_float = [](upsampler::Vec3d v) { return Vec3{float(v.x), float(v.y), float(v.z)}; };
            BackendMotionSample result;
            result.joints_head = joints.joints_head;
            const auto q = sample->pose.rot;
            result.root_room = {to_float(sample->pose.pos), {float(q.w), float(q.x), float(q.y), float(q.z)}};
            result.v_room = to_float(sample->velocity);
            result.w_room = to_float(sample->angular_velocity);
            result.tau_ms = joints.tau_ms;
            for (int k = 0; k < kJointCount; ++k) {
                result.joint_rates_local[k] = to_float(joints.joint_rates_local[k]);
            }
            result.preset = static_cast<uint8_t>(preset);
            result.restart = sample->restart;
            output.motion[side] = result;
        }
    }

    void world_cams(const Pose& world_from_head, std::vector<SourceCamera>& out) const {
        out = cams_;
        Mat4 w = Mat4::from_pose(world_from_head);
        for (auto& c : out) c.head_from_camera = w * c.head_from_camera;  // now world-from-camera
    }

    void map_frames(const BackendInput& in, std::vector<const CameraFrame*>& out) const {
        out.assign(cams_.size(), nullptr);
        for (size_t k = 0; k < cams_.size(); ++k)
            for (const auto& frame : in.frames)
                if (frame.camera_index == cams_[k].index) out[k] = &frame;
    }
    // Resting hand (umetrack_low_hand_m): wrist that far below the eyes in the head's frame, and the thumb tip
    // further than microgesture_thumb_mm from the index finger: not starting a pinch, not in a microgesture pose
    // (thumb swipes on the index with the hand in your lap stay at full rate; the gesture model needs every frame).
    bool is_low(const Track& t) const {
        Vec3 wrist = transform(head_from_world_, t.mp[0]);
        return wrist.y < -low_hand_m_ && thumb_to_index_mm(t.mp) > std::max(low_thumb_mm_, 1.0f);
    }

    std::array<Vec3, kMpJoints> to_head(const std::array<Vec3, kMpJoints>& world) const {
        std::array<Vec3, kMpJoints> out{};
        for (int j = 0; j < kMpJoints; ++j) out[j] = transform(head_from_world_, world[j]);
        return out;
    }

    struct BgJob {
        BackendInput in;
        bool search = false;
        struct Check {
            int side;
            uint64_t gen;
            std::array<Vec3, kMpJoints> mp;
            float presence = -1;
        };
        std::vector<Check> checks;
        // Hand shape: MediaPipe's landmarks on the two cameras that see the hand best, triangulated (meters, world).
        struct Measure {
            int side;
            uint64_t gen;
            std::array<Vec3, kMpJoints> mp;
            bool ok = false;
            std::array<Vec3, kMpJoints> pts{};
        };
        std::vector<Measure> measures;
        BackendOutput found;
        double search_ms = 0, check_ms = 0;
        int search_on = 0;  // where the search ran (sampled at its start and end): 0 fast cores, 1 slow, 2 both
        Pose world_from_head;  // at this job's frame
        bool room = false;
        uint64_t search_epoch = 0;
        unsigned search_sides = 0;
    };

    // " (fast cores 24 ms x7, slow cores 52 ms x3, both 30 ms x1)": where searches ran (the Frame's slow cores are
    // cpu0-1; searches may use them so tracking keeps the fast ones). Empty when every search ran on fast cores.
    std::string search_where() const {
        if (!stats_.where_n[1] && !stats_.where_n[2]) return "";
        static const char* name[3] = {"fast cores", "slow cores", "both"};
        std::string out;
        for (int k = 0; k < 3; ++k) {
            if (!stats_.where_n[k]) continue;
            char b[64];
            std::snprintf(b, sizeof b, "%s%s %.0f ms x%d", out.empty() ? " (" : ", ", name[k],
                          stats_.where_ms[k] / stats_.where_n[k], stats_.where_n[k]);
            out += b;
        }
        return out + ")";
    }

    void collect_background() {
        if (!bg_.valid() || bg_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        std::unique_ptr<BgJob> job = bg_.get();
        if (job->search) {
            stats_.search_ms += job->search_ms;
            ++stats_.searches;
            stats_.where_ms[job->search_on] += job->search_ms;
            ++stats_.where_n[job->search_on];
        }
        stats_.check_ms += job->check_ms;
        for (const auto& c : job->checks) {
            ++stats_.checks;
            if (emu_ & (1u << c.side)) continue;
            Track& t = tracks_[c.side];
            if (!t.active || t.gen != c.gen) continue;
            // A delayed landmark check can miss a curled or edge-on hand right
            // next to the lens. Do not let it evict a current verified track.
            if (has_existence_ && t.existence >= 0.80f && t.doubt == 0 && t.good_frames >= 3) {
                t.misses = 0;
                continue;
            }
            t.last_presence = c.presence;
            t.presence_ts = job->in.frames.empty() ? 0 : job->in.frames.front().timestamp_ns;
            if (c.presence >= 0 && c.presence < min_presence_) {
                // MediaPipe's check is weak on some poses (palm towards you, fist, edge-on). When UmeTrack itself
                // is confident about the hand, ask for more misses in a row before believing it's gone.
                int need = t.sigma > 0 && t.sigma < confident_sigma_ ? misses_to_drop_ * confident_factor_ : misses_to_drop_;
                if (++t.misses >= need) drop(c.side, "not a hand any more");
            } else {
                t.misses = 0;
            }
        }
        for (const auto& m : job->measures) {
            const Track& t = tracks_[m.side];
            if (emu_ & (1u << m.side)) continue;
            if (!m.ok || !t.active || t.gen != m.gen) {
                ++shape_rejected_;
                continue;
            }
            shape_.push_back(shape_lengths(m.pts));
            size_t n = shape_.size();
            if (n == 30 || n == 100 || n == static_cast<size_t>(shape_target_)) log_shape();
            if (n == static_cast<size_t>(shape_target_) && shape_auto_) apply_shape();
        }
        // Your own hands first: closest found hand first, and nothing beyond arm's reach (other people's hands are
        // almost always further away than your wrist can get from your head).
        if (job->search_epoch != search_epoch_) return;
        struct SearchFind {
            const HandState* hand;
            bool landmark_verified;
            bool detector_fallback = false;
        };
        std::vector<SearchFind> found;
        for (const HandState& h : job->found.hands)
            if (h.tracked) found.push_back({&h, job->in.verify_detector_seeds});
        auto wrist_dist = [](const HandState* h) { return length(h->joints[static_cast<int>(Joint::Wrist)].pose.position); };
        std::sort(found.begin(), found.end(), [&](const SearchFind& a, const SearchFind& b) {
            return wrist_dist(a.hand) < wrist_dist(b.hand);
        });
        for (const HandState& candidate : job->found.recovery_candidates)
            found.push_back({&candidate, job->in.verify_detector_seeds});
        for (const HandState& candidate : job->found.recovery_detector_fallbacks)
            found.push_back({&candidate, false, true});
        if (found.empty()) return;
        std::vector<SourceCamera> wc;
        world_cams(job->world_from_head, wc);
        unsigned cache_rechecks = 0;
        for (const SearchFind& find : found) {
            const HandState& h = *find.hand;
            int side = h.side == Side::Right ? 1 : 0;
            if (emu_ & (1u << side)) continue;
            if (job->room != room_) continue;  // switched frames since this job started
            auto mp_head = mediapipe::from_openxr(h);
            if (!plausible_hand(mp_head, visibility_)) continue;
            if (length(mp_head[0]) > max_reach_m_) {
                ++stats_.out_of_reach;
                continue;
            }
            std::array<Vec3, kMpJoints> mp{};
            for (int j = 0; j < kMpJoints; ++j) mp[j] = transform(job->world_from_head, mp_head[j]);
            // The hand holding a controller (not tracked while held) is still seen by the detector, often labeled
            // as the other side; Meta's model then rejected it, a wasted tracking run each time. Skip finds there.
            {
                bool near = false;
                Vec3 fcen = center_of(mp);
                for (int k = 0; k < 2; ++k)
                    if (room_ && (paused_ & ctl_valid_ & (1 << k)) && distance(fcen, ctl_[k]) < 0.20f) near = true;
                if (near) {
                    ++stats_.near_controller;
                    continue;
                }
            }
            // MediaPipe sometimes calls a hand the wrong side when re-finding it. If it's where the *other* hand
            // was just lost (and not where this side's was), it's the other hand.
            if (!independent_recovery_ || job->in.missing_side < 0) {
                auto now = Clock::now();
                auto recent = [&](int sd, float r) {
                    return seen_valid_[sd] && std::chrono::duration<double>(now - seen_at_[sd]).count() < 2.0 &&
                           distance(seen_pos_[sd], mp[0]) < r;
                };
                int other = 1 - side;
                if (!tracks_[other].active && !(paused_ & (1 << other)) && recent(other, 0.12f) && !recent(side, 0.12f)) {
                    side = other;
                    ++stats_.relabels;
                }
            }
            if (independent_recovery_ && !(job->search_sides & (1u << side))) continue;
            if (paused_ & (1 << side)) continue;  // holding a controller
            const Track& track = tracks_[side];
            // A directed result is new camera evidence for this slot. Wait
            // through one doubtful frame on its own, then try that candidate.
            const bool directed_reinit = independent_recovery_ && job->in.missing_side == side &&
                                         !track.guess && (track.lost_views || track.doubt >= 2);
            bool replace = track.active && (track.doubt >= doubt_frames_ || directed_reinit);
            // A track that strayed off the hand (Minty's log: the right hand ran 30 cm down and left while UmeTrack
            // stayed sure of it): MediaPipe's check on it fails, and a fresh find of that side is somewhere else.
            bool strayed = false;
            if (tracks_[side].active && !replace && strayed_m_ > 0) {
                const Track& t = tracks_[side];
                bool failing = t.misses >= 2;  // two of MediaPipe's checks in a row (a fist or palm can fail one)
                if (failing && distance(center_of(t.mp), center_of(mp)) > strayed_m_) strayed = replace = true;
            }
            if (tracks_[side].active && !replace) continue;
            bool taken = false;  // already followed under the other side?
            for (int k = 0; k < 2; ++k)
                if (k != side && tracks_[k].active && distance(tracks_[k].mp[0], mp[0]) < 0.05f) taken = true;
            // Meta's detector finds come with a guessed depth (from the box size), so a find of the hand we already
            // follow can land well over 5 cm from it, become a guessed "other" hand, and cost extra tracking runs
            // until it's rejected. With one hand up that happened at every search and made frames late (Minty's log:
            // ~90 hitches per 10 s). Depth is what's uncertain, not direction from the camera that found it, so a find
            // lying along a camera's line of sight to a hand we follow is that hand.
            Vec3 fc = center_of(mp);
            for (int k = 0; k < 2 && !taken; ++k) {
                if (!tracks_[k].active || (k == side && replace)) continue;
                if (same_spot(fc, center_of(tracks_[k].mp), wc)) {
                    taken = true;
                    ++stats_.dupes;
                }
            }
            if (!taken && !find.landmark_verified) {
                auto now = Clock::now();
                rest_spots_.erase(std::remove_if(rest_spots_.begin(), rest_spots_.end(),
                                                 [&](const Spot& sp) { return now >= sp.until; }),
                                  rest_spots_.end());
                // Rejected guesses have estimated depth. Restrict this cache to the actual rejected region and
                // never let it hide a hand returning near its last confirmed position.
                bool returning = lost_valid_[side] && now - lost_at_[side] < std::chrono::seconds(3) &&
                                 distance(fc, lost_pos_[side]) < 0.20f;
                for (const Spot& sp : rest_spots_)
                    if (!returning && distance(sp.pos, fc) < 0.08f) {
                        ++stats_.rest_skipped;
                        if (independent_recovery_ && side == job->in.missing_side)
                            cache_rechecks |= 1u << side;
                        taken = true;
                        break;
                    }
            }
            if (!taken && strayed) ++stats_.strayed;
            if (!taken && replace) ++stats_.refound;
            if (taken) continue;
            if (replace && !strayed) {  // kept aside: if this find isn't a hand, the unsure track comes back
                stash_[side] = tracks_[side];
                stash_ts_[side] = cur_ts_;
                stash_ns_[side] = last_ns_[side];
            }
            if (replace) remember_confirmed(side);
            start_track(side, mp);
            cache_rechecks &= ~(1u << side);
            if (job->in.keep_recovery_candidates && find.hand != &job->found.hands[side])
                ++stats_.recovery_alternatives[side];
            if (find.detector_fallback) ++stats_.recovery_detector_fallbacks[side];
            ++stats_.seeds;
            last_seed_ = Clock::now();
            if (job->in.missing_side == side) break;
        }
        for (int side = 0; side < 2; ++side)
            if ((cache_rechecks & ~rejected_seeds_) & (1u << side)) ++stats_.recovery_rechecks[side];
        // A cached box can hide a real hand after it moves. Verify this side
        // on a newer image when every available candidate was blocked.
        rejected_seeds_ |= cache_rechecks;
    }

    void start_background(const BackendInput& in) {
        if (bg_.valid()) return;  // still busy
        const uint8_t unavailable = static_cast<uint8_t>(paused_ | emu_);
        if (unavailable == 3) return;  // both sides paused or controller-emulated: no detector work
        std::unique_ptr<BgJob> job;
        auto check_failing = [&](const Track& t) {
            return strayed_m_ > 0 && t.misses >= 2;
        };
        // Start looking on the first miss, while the old crop still has a chance to recover.
        // An unconfirmed seed never replaces a settled hand, or triggers a second search of its own.
        unsigned missing = 0, reliable = 0;
        for (int s = 0; s < 2; ++s) {
            if (unavailable & (1 << s)) continue;
            const Track& t = tracks_[s];
            if (!t.active || (!t.guess && (t.doubt || t.lost_views || check_failing(t)))) missing |= 1u << s;
            else if (!t.guess && t.good_ts) reliable |= 1u << s;
        }
        const int target = !independent_recovery_ ? -1 :
                           (missing == 1 && reliable == 2) ? 0 : (missing == 2 && reliable == 1) ? 1 : -1;
        const bool free_side = missing != 0;
        bool any = tracks_[0].active || tracks_[1].active;
        auto now = Clock::now();
        // Only a reliable pose resets its side's burst, never a succession of rejected crops.
        for (int s = 0; s < 2; ++s) if (reliable & (1u << s)) priority_start_[s] = {};
        priority_side_ = target;
        if (target >= 0 && priority_start_[target] == Clock::time_point{}) {
            priority_start_[target] = now;
            last_search_ = {};
        }
        const bool burst = target >= 0 && now - priority_start_[target] < std::chrono::seconds(2);
        const bool urgent = independent_recovery_ && target >= 0 && recovery_[target].search_pending;
        double since = std::chrono::duration<double, std::milli>(now - last_search_).count();
        // A doubtful hand (UmeTrack's uncertainty jumped: fast move, occlusion) gets an immediate search, so it's
        // re-found from the image instead of waiting out the presence checks.
        // Only a hand the model is sure of counts as seen: a guess from Meta's detector that hasn't been confirmed
        // (often a hand-like spot in the room) kept the search from ever going idle, searching back to back while
        // the headset sat on a desk (2026-12-06: 9 searches/s, 6 guesses rejected per 2 s, no hand in view).
        if ((tracks_[0].active && !tracks_[0].guess) || (tracks_[1].active && !tracks_[1].guess)) last_hand_ = now;
        bool quiet = idle_search_ms_ > 0 && std::chrono::duration<double>(now - last_hand_).count() > idle_after_s_;
        bool idle = !any && quiet;  // a guess being checked is looked after at the normal pace
        // How often to look with no hand followed (0 = back to back). A controller moving in a hand: every
        // idle_search_held_ms (finding the other hand can wait; ~1 W of searching otherwise, about half a watt
        // with it, Minty 2026-12-06). A held controller resting (maybe put down): every idle_search_ms for as long
        // as it rests. (A 1.5 s window after each rest, at most once every 5 s, missed put-downs that came soon
        // after a rest in the hand: 4.9 and 10.5 s to the hands, against ~2 s otherwise.)
        bool resting = (in.held & ~unavailable & 3) != 0;
        bool holding = held_search_ms_ > 0 && (in.held & ~emu_ & 3) && !resting;
        double pace = 0;
        if (!any) {
            if (resting) pace = idle_search_ms_;
            else if (holding) pace = std::max(held_search_ms_, idle ? idle_search_ms_ : 0.0);
            else if (idle) pace = idle_search_ms_;
        }
        bool any_held = held_search_ms_ > 0 && (in.held & ~emu_ & 3);  // logged per pick-up, not per rest in the hand
        if (any_held != holding_logged_) {
            holding_logged_ = any_held;
            if (any_held) std::fprintf(stderr, "fht-trackerd: umetrack: a controller is in a hand: searching every %.0f ms "
                                       "while no hand is followed (%.0f ms while it rests)\n", held_search_ms_, idle_search_ms_);
        }
        if (quiet != idle_logged_) {  // logged when real hands go and come, not for every guess in between
            idle_logged_ = quiet;
            if (quiet) std::fprintf(stderr, "fht-trackerd: umetrack: no hands for %.0f s: searching every %.0f ms (idle)\n",
                                    idle_after_s_, idle_search_ms_);
        }
        double interval = search_interval_ms_;
        if (target >= 0) interval = std::min(interval, reacquire_ms_);
        if (after_find_s_ > 0 && std::chrono::duration<double>(now - last_seed_).count() < after_find_s_)
            interval = std::min(interval, after_find_ms_);
        if (burst) interval = std::min(interval, 60.0);
        const bool search = free_side && (urgent || (pace > 0 ? since >= pace : !any || missing == 3 || since >= interval));
        // A settled pair often needs no background work. Allocate the job only when work is due.
        if (search) {
            job = std::make_unique<BgJob>();
            job->search = true;
        }
        const bool directed = search && target >= 0;
        if (directed) {
            job->in.missing_side = target;
            job->in.keep_recovery_candidates = true;
            job->in.followed_wrist = transform(head_from_world_, tracks_[1 - target].good_mp[0]);
            if (!guess_seeds_) {
                // A public UmeTrack model has no existence output. Ask the
                // landmark finder to verify the region before starting a track.
                auto& hint = recovery_[target];
                const bool recent = hint.ts && cur_ts_ >= hint.ts && cur_ts_ - hint.ts < 2'000'000'000;
                const unsigned phase = recent ? hint.attempts++ % 4 : 1;
                if (phase % 2 == 0) {
                    job->in.search_hint = to_head(hint.mp);
                } else {
                    auto across = to_head(tracks_[1 - target].good_mp);
                    for (auto& p : across) p.x = -p.x;
                    if (distance(across[0], job->in.followed_wrist) >= 0.12f) job->in.search_hint = across;
                }
            }
        }
        // Deliver the find before doing optional checks or shape measurements.
        for (int side = 0; !directed && side < 2; ++side) {
            if (unavailable & (1u << side)) continue;
            Track& t = tracks_[side];
            // Meta's tracker has no separate presence model (the pose network says whether there's a hand). We keep
            // MediaPipe's check as a second opinion, but ask it less often while UmeTrack is confident.
            int every = t.sigma > 0 && t.sigma < confident_sigma_ ? check_every_ * confident_check_factor_ : check_every_;
            if (check_every_ == 0 || !t.active || t.frames == 0 || t.frames - t.last_check_frame < every) continue;
            if (independent_recovery_ && t.guess) continue;
            if (has_existence_ && t.existence >= 0.80f && t.doubt == 0 && t.good_frames >= 3) continue;
            t.last_check_frame = t.frames;
            if (!job) job = std::make_unique<BgJob>();
            job->checks.push_back({side, t.gen, t.mp});
        }
        // Hand shape measurement: one hand per job, four times a second, until enough samples.
        if (!directed && shape_target_ > 0 && static_cast<int>(shape_.size()) < shape_target_ &&
            std::chrono::duration<double>(now - last_shape_).count() >= 0.25) {
            for (int k = 0; k < 2; ++k) {
                int side = (shape_turn_ + k) % 2;
                if (unavailable & (1u << side)) continue;
                const Track& t = tracks_[side];
                if (!t.active || t.frames < 5 || t.guess) continue;
                if (!job) job = std::make_unique<BgJob>();
                job->measures.push_back({side, t.gen, t.mp});
                shape_turn_ = side + 1;
                last_shape_ = now;
                break;
            }
        }
        if (!job) return;
        if (job->search) {
            last_search_ = now;
            job->search_sides = missing;
            for (int s = 0; s < 2; ++s)
                if (missing & (1u << s)) recovery_[s].search_pending = false;
        }
        job->in.head = in.head;
        job->in.head_valid = in.head_valid;
        // A rejected detector box can be a real hand seen at a poor angle. Occasionally give the pose
        // network actual landmarks for the crop, instead of repeatedly trying the same guessed pose.
        const bool check_last_pose = directed && recovery_[target].lost &&
                                     cur_ts_ >= recovery_[target].ts &&
                                     cur_ts_ - recovery_[target].ts <= 6'000'000'000;
        const unsigned verify_sides = (rejected_seeds_ & missing) | (check_last_pose ? (1u << target) : 0u);
        const auto verify_interval = std::chrono::milliseconds(check_last_pose ? 300 : directed ? 140 : quiet ? 1500 : 400);
        if (independent_recovery_ && job->search && guess_seeds_ && verify_sides && now - last_verified_search_ >= verify_interval) {
            job->in.verify_detector_seeds = true;
            if (check_last_pose) {
                job->in.search_hint = to_head(recovery_[target].mp);
                ++stats_.recovery_local_checks[target];
            }
            last_verified_search_ = now;
            rejected_seeds_ &= ~verify_sides;
            for (int side = 0; side < 2; ++side)
                if (verify_sides & (1u << side)) ++stats_.recovery_verified[side];
        }
        job->world_from_head = world_from_head_;
        job->room = room_;
        job->search_epoch = search_epoch_;
        job->in.frames.reserve(in.frames.size());
        for (const CameraFrame& f : in.frames) job->in.frames.push_back(f.retain());
        bg_ = std::async(std::launch::async, [this, j = std::move(job)]() mutable {
            // This thread and the per-camera threads it starts (they inherit it) yield to tracking, and leave the
            // fast cores to it (common/cpu_place.h).
            unpin_thread();
#ifdef __linux__
            if (bg_nice_ > 0) setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), bg_nice_);
#endif
            if (j->search) {
                auto t0 = Clock::now();
                bool slow0 = is_slow_cpu(current_cpu());
                j->found = finder_->process(j->in);
                j->search_ms = ms_since(t0);
                bool slow1 = is_slow_cpu(current_cpu());
                j->search_on = slow0 && slow1 ? 1 : slow0 || slow1 ? 2 : 0;
            }
            if (!j->checks.empty() || !j->measures.empty()) {
                std::vector<const CameraFrame*> img;
                map_frames(j->in, img);
                auto t0 = Clock::now();
                std::vector<SourceCamera> wc;
                world_cams(j->world_from_head, wc);
                for (auto& c : j->checks) c.presence = check_presence(c.mp, img, wc);
                for (auto& m : j->measures) m.ok = measure_shape(m.mp, img, wc, m.pts);
                j->check_ms = ms_since(t0);
            }
            return std::move(j);
        });
    }

    // Controller-held finger emulation: seed each emulated side from its controller pose (no detector). The open
    // hand's landmarks are moved onto the wrist pose implied by the controller (the inverse of index_device_pose).
    void seed_emulated() {
        for (int s = 0; s < 2; ++s) {
            if (!(emu_ & (1u << s))) continue;
            Pose ctl{emu_pos_[s], emu_rot_[s]};
            Pose wrist = controller_to_wrist_pose(ctl, s == 1 ? Side::Right : Side::Left);
            std::array<Vec3, kMpJoints> mp{};
            for (int j = 0; j < kMpJoints; ++j) mp[j] = transform(wrist, open_mp_[j]);
            Track& t = tracks_[s];
            bool reseed = !t.active || t.probe || t.guess || t.lost_views || t.doubt >= doubt_frames_;
            if (t.active && t.frames > 0 && distance(t.mp[0], mp[0]) > emu_reseed_m_) reseed = true;
            if (reseed) {
                start_track(s, mp);
                Track& nt = tracks_[s];
                nt.guess = false;
                nt.probe = false;
                nt.emulated = true;
                nt.seeded = true;
            } else {
                t.emulated = true;
            }
        }
    }

    void start_track(int side, const std::array<Vec3, kMpJoints>& mp) {
        Track& t = tracks_[side];
        uint64_t gen = t.gen + 1;
        t = Track{};
        t.gen = gen;
        t.active = true;
        t.right = side == 1;
        t.wrist = wrist_from_mediapipe(open_crop_, mp, t.right);
        t.angles = neutral_angles_;
        t.seed_points = mp;
        t.seeded = true;
        t.guess = guess_seeds_;
        t.mp = mp;
        last_ns_[side] = 0;
    }

    static Vec3 center_of(const std::array<Vec3, kMpJoints>& m) {
        Vec3 c{};
        for (const Vec3& v : m) c = c + v;
        return c * (1.0f / kMpJoints);
    }
    // Require two perspectives when available. Separate hands can overlap along one camera's line of sight.
    bool same_spot(const Vec3& a, const Vec3& b, const std::vector<SourceCamera>& wc) const {
        float lim = std::cos(dup_deg_ * 3.14159265f / 180.0f);
        size_t matches = 0;
        for (const SourceCamera& c : wc) {
            Vec3 p = c.head_from_camera.apply(Vec3{0, 0, 0});
            if (dot(normalize(a - p, {0, 0, -1}), normalize(b - p, {0, 0, -1})) > lim &&
                ++matches >= std::min<size_t>(2, wc.size())) return true;
        }
        return false;
    }
    // Rest the spot a new hand was found at: both where the find said it was and where the model put it (they can be
    // far apart: the find's depth is a guess), so the next find of that spot matches.
    void rest_spot(const Track& t) {
        if (rest_s_ <= 0) return;
        // Not where a real hand was just lost: that's where it comes back, and resting it kept two hands held together
        // gone for ~4 s while the model rejected the first finds (Minty's recording, 2026-12-02).
        for (int k = 0; k < 2; ++k)
            if (lost_valid_[k] && Clock::now() - lost_at_[k] < std::chrono::seconds(3) &&
                (distance(center_of(t.seed_points), lost_pos_[k]) < 0.15f || distance(center_of(t.mp), lost_pos_[k]) < 0.15f))
                return;
        if (rest_spots_.size() >= 16) rest_spots_.erase(rest_spots_.begin(), rest_spots_.begin() + 2);
        auto until = Clock::now() + std::chrono::milliseconds(static_cast<int>(rest_s_ * 1000));
        rest_spots_.push_back({center_of(t.seed_points), until});
        rest_spots_.push_back({center_of(t.mp), until});
    }

    void remember_confirmed(int side) {
        const Track& t = tracks_[side];
        if (t.guess || t.hiding || !t.good_ts || t.good_frames < 2) return;
        seen_pos_[side] = t.good_mp[0];
        lost_pos_[side] = center_of(t.good_mp);
        seen_at_[side] = lost_at_[side] = Clock::now();
        seen_valid_[side] = lost_valid_[side] = true;
        if (!independent_recovery_) {
            recovery_[side].mp = t.good_mp;
            recovery_[side].ts = t.good_ts;
            recovery_[side].next = 0;
            recovery_[side].attempts = 0;
        }
    }

    bool finish_recovery_frame() {
        bool new_loss = false;
        for (int s = 0; s < 2; ++s) {
            if (emu_ & (1u << s)) continue;
            const Track& t = tracks_[s];
            auto& hint = recovery_[s];
            if (t.active && !t.guess && !t.probe && t.strict_ts && t.strict_ts == cur_ts_ &&
                t.good_frames >= 2 && !t.doubt && !t.lost_views) {
                hint.mp = t.good_mp;
                hint.vel = t.good_vel;
                hint.ts = cur_ts_;
                hint.next = 0;
                hint.attempts = 0;
                hint.lost = false;
                hint.search_pending = false;
                rejected_seeds_ &= ~(1u << s);
            } else if (!hint.lost && hint.ts && !(paused_ & (1 << s)) &&
                       (!t.active || t.doubt || t.lost_views)) {
                // Queue a search on the image that first lost this side. A
                // rejected candidate cannot restart the burst.
                hint.lost = hint.search_pending = true;
                new_loss = true;
            }
        }
        return new_loss;
    }

    // The detector runs alongside normal inference. In the meantime an empty slot in the
    // two-hand batch can test a recent crop, or the corresponding region across the head.
    // Both are image search hints only. No joint position gets copied into the output.
    void try_recovery_crops() {
        if (!guess_seeds_) return;
        for (int s = 0; s < 2; ++s) {
            if (tracks_[s].active || ((paused_ | emu_) & (1 << s))) continue;
            const Track& other = tracks_[1 - s];
            auto& hint = recovery_[s];
            if (cur_ts_ < hint.next) continue;
            const bool recent = hint.ts > 0 && cur_ts_ >= hint.ts && cur_ts_ - hint.ts < 2'000'000'000;
            const bool paired = other.active && other.good_ts && !other.guess && !other.doubt;
            if (!recent && !paired) continue;
            // Keep the usual first attempt, then alternate local and mirrored crops.
            const bool mirror = paired && hint.attempts % 2 == 1;
            auto mp = hint.mp;
            if (paired && recent && cur_ts_ - hint.ts <= 150'000'000 && !hint.attempts) {
                Vec3 motion = hint.vel * (static_cast<float>(cur_ts_ - hint.ts) * 1e-9f);
                if (float d = length(motion); d > 0.06f) motion = motion * (0.06f / d);
                for (auto& p : mp) p = p + motion;
            } else if (!recent || mirror) {
                mp = to_head(other.good_mp);
                for (auto& v : mp) {
                    v.x = -v.x;
                    v = transform(world_from_head_, v);
                }
            }
            ++hint.attempts;
            const bool quick = recent || (priority_side_ == s &&
                Clock::now() - priority_start_[s] < std::chrono::seconds(2));
            // Check up to 30 fresh images per second during recovery, then back off for power.
            hint.next = cur_ts_ + (quick ? 30'000'000 : 180'000'000);
            if (paired && distance(mp[0], other.good_mp[0]) < 0.12f) continue;
            start_track(s, mp);
            tracks_[s].probe = true;
        }
    }

    void drop(int side, const char* why) {
        motion_[side].reset();
        if (!tracks_[side].active) return;
        bool confirmed = !tracks_[side].guess && tracks_[side].frames > 0;
        if (confirmed) remember_confirmed(side);
        tracks_[side].active = false;
        if (confirmed) last_search_ = {};
        ++stats_.drops;
        last_drop_ = std::string(side ? "right" : "left") + ": " + why;
    }

    // Going from two camera views to one (or back) moves the network's answer a little: one view judges depth less
    // well (Minty: the hand jumps a tad). At that frame, keep the hand where it was heading and let the difference fade
    // out over view_ease_ms_. Jumps over 6 cm are real (a re-found hand) and are shown at once.
    Vec3 ease_view_change(Track& t, std::array<Vec3, kMpJoints>& w) {
        int views = static_cast<int>(t.crops.size());
        Vec3 c = center_of(w);
        // At 60 Hz the upper and lower pairs can alternate between one and two usable
        // views. Decay the previous correction before a new handoff, even if the count
        // changes again on the very next frame. Never feed the full offset back in.
        Vec3 off{};
        if (t.view_off_ts && view_ease_ms_ > 0 && cur_ts_ >= t.view_off_ts) {
            float k = 1.0f - static_cast<float>(cur_ts_ - t.view_off_ts) * 1e-6f / view_ease_ms_;
            if (k > 0) off = t.view_off * (k * k);
            else t.view_off_ts = 0;
        }
        if (view_ease_ms_ > 0 && views > 0) {
            if (t.last_views > 0 && views != t.last_views && t.out_ts && cur_ts_ > t.out_ts) {
                float dt = static_cast<float>(cur_ts_ - t.out_ts) * 1e-9f;
                off = dt < 0.1f ? t.out_c + off + t.out_vel * dt - c : Vec3{};
                if (length(off) < 0.06f) {
                    // A fast sweep should not spend a quarter second easing out a stale correction.
                    float limit = 0.06f - 0.05f * std::clamp((length(t.vel) - 0.15f) / 0.85f, 0.0f, 1.0f);
                    if (float d = length(off); d > limit) off = off * (limit / d);
                    t.view_off = off;
                    t.view_off_ts = cur_ts_;
                } else {
                    off = {};
                    t.view_off_ts = 0;
                }
            }
            t.last_views = views;
        }
        for (auto& q : w) q = q + off;
        t.out_c = c;
        t.out_vel = t.vel;
        t.out_ts = cur_ts_;
        return off;
    }

    // Picks up to 2 cameras and builds their crops + pixels. False if no camera sees the hand well enough.
    bool place_crops(Track& t, const std::vector<const CameraFrame*>& img) {
        t.crops.clear();
        // (seed points are in MediaPipe order; order doesn't matter for crops or visibility)
        Mat4 wrist = t.wrist;
        const auto& current = t.seeded ? t.seed_points : t.landmarks_ume;
        std::array<Vec3, 3 * kLandmarks> pts;
        auto out = std::copy(current.begin(), current.end(), pts.begin());
        for (const auto& p : neutral_crop_) *out++ = wrist.apply(p);
        for (const auto& p : open_crop_) *out++ = wrist.apply(p);
        // At higher tracking frequencies, aim the crops where the hand will be (constant velocity since the last frame)
        // and widen them, so a quick move doesn't leave the hand outside its crop.
        const auto& hint = recovery_[t.right ? 1 : 0];
        const bool recent = hint.ts > 0 && cur_ts_ >= hint.ts && cur_ts_ - hint.ts < 2'000'000'000;
        float focal = t.probe && !recent ? 0.75f : 0.95f;
        if (!t.seeded && t.pos_ts && cur_ts_ > t.pos_ts) {
            float dt = std::min(static_cast<float>(cur_ts_ - t.pos_ts) * 1e-9f, 0.1f);
            Vec3 ahead = t.vel * (dt * crop_lead_);
            for (auto& p : pts) p = p + ahead;
            focal -= 0.2f * std::min(length(t.vel), 1.0f);
        }
        // Rank cameras by how much of the hand they see.
        auto& ranked = crop_rank_;
        ranked.clear();
        for (size_t k = 0; k < cams_.size(); ++k) {
            if (!img[k]) continue;
            int v = visible_points(fcams_[k], pts.data(), kLandmarks);
            if (v >= min_visible_) ranked.push_back({v, static_cast<int>(k)});
        }
        std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.first > b.first; });
        const Vec3 reference = crop_up(up_world_, world_from_head_.orientation,
                                       center_of(t.mp) - world_from_head_.position, ranked.size() >= 2);
        for (const auto& [visible, camera] : ranked) {
            (void)visible;
            const SourceCamera& source = fcams_[camera];
            CropCamera c;
            bool valid = make_crop(source, pts.data(), static_cast<int>(pts.size()), t.right, reference, focal, c);
            if (!valid) continue;
            t.crops.push_back({c, camera});
            if (t.crops.size() == 2) break;
        }
        if (t.crops.empty()) return false;
        // The first crop is the model's reference and memory coordinate frame.
        if (t.crops.size() == 2 && t.crops[0].camera > t.crops[1].camera)
            std::swap(t.crops[0], t.crops[1]);
        return true;
    }

    // Runs the 1- or 2-view network on the given hands (batched) and updates them.
    std::string run_net(int vi, const std::vector<int>& sides, SplitNet::Timing& timing) {
        const int V = vi + 1;
        // The image features: for microgestures, and Meta's surface touchpad and keyboard models.
        const bool gesture_features = mg_.loaded() || tp_.loaded() || kb_.loaded();
        auto& batch = pose_tensors_[vi];
        batch.prepare(static_cast<int64_t>(sides.size()), mem_hw_, has_existence_, gesture_features);
        auto& images = batch.images;
        auto& xf_view = batch.xf_view;
        auto& xf_canon = batch.xf_canon;
        auto& mem_in = batch.mem_in;
        auto& xf_mem = batch.xf_mem;
        auto& axes = batch.axes;
        auto& rest = batch.rest;
        std::array<Mat4, 2> cam0;
        mem_in.data.reserve(sides.size() * mem_size_);
        for (size_t b = 0; b < sides.size(); ++b) {
            Track& t = tracks_[sides[b]];
            std::array<Mat4, 2> S, E;
            for (int v = 0; v < V; ++v) {
                const auto& crop = t.crops[v].geometry;
                S[v] = Mat4::scale(1, 1, crop.f / 200.0);
                E[v] = crop.world_to_eye;
            }
            float m[16];
            if (V == 1) {
                S[0].to_floats(m);
                xf_view.data.insert(xf_view.data.end(), m, m + 16);
            } else {
                Mat4 s0inv_e0 = S[0].inverse() * E[0];
                for (int v = 0; v < V; ++v) {
                    (s0inv_e0 * (E[v].inverse() * S[v])).to_floats(m);
                    xf_view.data.insert(xf_view.data.end(), m, m + 16);
                }
                S[0].to_floats(m);
                xf_canon.data.insert(xf_canon.data.end(), m, m + 16);
            }
            cam0[b] = E[0];
            if (t.has_mem && static_cast<int>(t.mem.size()) == mem_size_) {
                mem_in.data.insert(mem_in.data.end(), t.mem.begin(), t.mem.end());
                (E[0] * t.prev_cam0.inverse()).to_floats(m);
            } else {
                mem_in.data.insert(mem_in.data.end(), mem_size_, 0.0f);
                Mat4{}.to_floats(m);
            }
            xf_mem.data.insert(xf_mem.data.end(), m, m + 16);
            for (int j = 0; j < kJoints; ++j) {
                Vec3 a = skel_.axes[j], r = skel_.rest[j];
                axes.data.insert(axes.data.end(), {a.x, a.y, a.z});
                rest.data.insert(rest.data.end(), {r.x, r.y, r.z});
            }
        }
        // Hand size: a quick estimate first (umetrack_size_samples), then keep refining, more slowly, up to Meta's
        // 500 samples (their tracker: provisional after 100, final after 500).
        if (V == 2 && auto_scale_ && !shape_applied_ && size_.size() < static_cast<size_t>(size_final_) &&
            (size_.size() < static_cast<size_t>(size_samples_) || ++size_calls_ % 4 == 0))
            measure_size(images, xf_view, xf_canon, mem_in, xf_mem);
        save_calibration(V, batch.inputs);
        std::string err;
        if (!net_[vi].run(batch.inputs, batch.outputs, err, nullptr, &timing))
            return err.empty() ? "hand model inference failed" : err;
        const auto& ja = batch.ja;
        const auto& wp = batch.wp;
        const auto& sg = batch.sg;
        const auto& mo = batch.mo;
        const auto& he = batch.he;
        const auto& mvf = batch.mvf;
        if (ja.data.size() < sides.size() * 20 || wp.data.size() < sides.size() * 21 ||
            mo.data.size() < sides.size() * mem_size_ || sg.data.size() < sides.size() * 21)
            return "hand model returned incomplete outputs";
        maybe_check(vi, batch.inputs, ja, wp, sides.size());
        for (size_t b = 0; b < sides.size(); ++b) {
            Track& t = tracks_[sides[b]];
            // Reject the affected batch slot before touching its last good pose or recurrent state.
            // An absent score is only valid for a model with no existence output.
            auto finite_row = [b](const Tensor& x, size_t n) {
                auto first = x.data.begin() + b * n;
                return std::all_of(first, first + n, [](float f) { return std::isfinite(f); });
            };
            t.invalid_output = (has_existence_ && (he.data.size() <= b || !std::isfinite(he.data[b]))) ||
                               !finite_row(ja, 20) || !finite_row(wp, 21) || !finite_row(sg, 21) ||
                               !finite_row(mo, mem_size_);
            if (t.invalid_output) continue;
            for (int j = 0; j < 20; ++j) t.angles[j] = ja.data[b * 20 + j];
            t.angles[20] = t.angles[21] = 0;
            Vec3 pts[7];
            for (int i = 0; i < 7; ++i)
                pts[i] = {wp.data[b * 21 + i * 3], wp.data[b * 21 + i * 3 + 1], wp.data[b * 21 + i * 3 + 2]};
            t.wrist = cam0[b].inverse() * procrustes(skel_.wrist_rigid_points.data(), pts, 7);
            t.mem.assign(mo.data.begin() + b * mem_size_, mo.data.begin() + (b + 1) * mem_size_);
            t.existence = has_existence_ && he.data.size() > b ? he.data[b] : 1.0f;
            if (gesture_features && mvf.data.size() >= (b + 1) * MicroGestures::kFeatures) {
                std::copy_n(mvf.data.begin() + b * MicroGestures::kFeatures, MicroGestures::kFeatures, t.mv.begin());
                t.mv_fresh = true;
            }
            t.prev_cam0 = cam0[b];
            t.has_mem = true;
            t.seeded = false;
            t.landmarks_ume = skel_.skin(t.angles, t.wrist);
            if (kb_.loaded()) t.kb_points = skel_.skin_keyboard(t.angles, t.wrist);
            {  // hand velocity, for aiming next frame's crops ahead of fast movement
                Vec3 c{};
                for (const Vec3& q : t.landmarks_ume) c = c + q;
                c = c * (1.0f / static_cast<float>(t.landmarks_ume.size()));
                float dt = t.pos_ts ? static_cast<float>(cur_ts_ - t.pos_ts) * 1e-9f : 0;
                if (dt > 0.005f && dt < 0.2f) {
                    Vec3 raw = (c - t.pos) * (1.0f / dt);
                    float l = length(raw);
                    if (l > 3.0f) raw = raw * (3.0f / l);
                    t.vel = t.vel + (raw - t.vel) * 0.6f;
                } else {
                    t.vel = {};
                }
                t.pos = c;
                t.pos_ts = cur_ts_;
            }
            t.mp = to_mediapipe_order(t.landmarks_ume, skel_.thumb_base(t.wrist));
            t.implausible = !plausible_hand(to_head(t.mp), visibility_);
            if (t.implausible) {
                // A rejected pose must not replace the last image-confirmed
                // recovery hint, even when the network was confident.
                ++t.frames;
                continue;
            }
            {
                float m = 0;
                for (int j = 0; j < kMpJoints; ++j) {
                    Vec3 rel = t.mp[j] - t.mp[0];
                    m = std::max(m, distance(rel, t.prev_rel[j]));
                    t.prev_rel[j] = rel;
                }
                t.finger_move = t.frames > 0 ? m : 1.0f;
            }
            float sigma = 0;
            for (int i = 0; i < 21; ++i) sigma += sg.data[b * 21 + i];
            t.sigma = sigma / 21;
            // Unsure: high landmark uncertainty, or (Meta's model) a low hand existence score, Meta's own gate.
            bool unsure = t.sigma > doubt_sigma_ || t.existence < existence_min_;
            t.pose_only = false;
            if (!unsure) {
                t.strict_ts = cur_ts_;
            } else if (!t.guess && !t.probe && t.strict_ts && t.existence >= existence_min_) {
                const bool verified = t.presence_ts > 0 && cur_ts_ >= t.presence_ts &&
                                      cur_ts_ - t.presence_ts <= 150'000'000 && t.misses == 0;
                const float evidence = has_existence_ ? t.existence : verified ? t.last_presence : 0.0f;
                const int64_t step = cur_ts_ - t.good_ts;
                const Vec3 expected = t.good_mp[0] + t.good_vel * (static_cast<float>(step) * 1e-9f);
                t.pose_only = continue_measured_pose(t.sigma, doubt_sigma_, evidence, t.good_frames,
                                                     cur_ts_ - t.strict_ts, step, distance(t.mp[0], expected));
                if (t.pose_only) unsure = false;
            }
            t.doubt = unsure ? t.doubt + 1 : 0;
            if (!unsure) {
                t.good_mp = t.mp;
                t.good_vel = t.vel;
                t.good_ts = cur_ts_;
                t.good_frames = std::min(t.good_frames + 1, 5);
            } else if (t.doubt >= doubt_frames_) {
                t.good_frames = std::min(t.good_frames, 5);
            }
            ++t.frames;
        }
        return {};
    }

    // UmeTrack's sizing head on this frame's two-view crops: one sample per hand. The skeleton follows the median.
    // Hand sizing runs beside the tracking (it used to add its run to every 4th tracking frame for the first minute
    // or so: ~85 hitches / 10 s in the pacing log after each start, Minty 2026-11-22). Takes this frame's inputs; the
    // result is used at a later frame. Skipped while the previous one is still running.
    void measure_size(const Tensor& images, const Tensor& xf_view, const Tensor& xf_canon, const Tensor& mem_in,
                      const Tensor& xf_mem) {
        if (size_job_.valid() || !auto_scale_) return;
        size_job_ = std::async(std::launch::async, [this, in = std::array<Tensor, 5>{images, xf_view, xf_canon, mem_in, xf_mem}]() mutable {
            unpin_thread();
#ifdef __linux__
            if (bg_nice_ > 0) setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), bg_nice_);
#endif
            SizeResult r;
            Tensor out{"scale", {}, {}};
            std::vector<Tensor*> ins = {&in[0], &in[1], &in[2], &in[3], &in[4]};
            std::vector<Tensor*> outs = {&out};
            r.ok = scale_net_.run(ins, outs, r.err);
            r.values = std::move(out.data);
            return r;
        });
    }
    void collect_size() {
        if (!size_job_.valid() || size_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        SizeResult r = size_job_.get();
        if (!r.ok) {
            std::fprintf(stderr, "fht-trackerd: umetrack: hand sizing failed (%s); using the generic hand\n", r.err.c_str());
            auto_scale_ = false;
            return;
        }
        for (float v : r.values)
            if (v > 0.6f && v < 1.5f) size_.push_back(v);
        size_t n = size_.size(), first = static_cast<size_t>(size_samples_);
        bool update = n > 0 && ((n < first && n % 10 == 0) || n == first || (n > first && n % 100 == 0) ||
                                n >= static_cast<size_t>(size_final_));
        if (!update || n > static_cast<size_t>(size_final_) + 1) return;
        std::vector<float> sorted = size_;
        std::sort(sorted.begin(), sorted.end());
        float median = sorted[sorted.size() / 2];
        if (shape_applied_) return;  // the two-camera measurement has taken over
        scale_ = median;
        update_skeleton();
        if (n >= first) {
            const float lm = distance(open_crop_[5], open_crop_[2]);
            std::fprintf(stderr, "fht-trackerd: umetrack: hand size %s: %.2f x generic (wrist to middle fingertip %.0f mm, %zu samples)\n",
                         n == first ? "measured" : n >= static_cast<size_t>(size_final_) ? "final" : "refined", median,
                         lm * 1000, n);
        }
    }

    // Lengths along the hand, MediaPipe order: wrist to middle fingertip (via the middle knuckle), palm (wrist to
    // middle knuckle), then each digit from its knuckle to its tip, bone by bone (so bending doesn't count). The thumb
    // starts at its knuckle (MCP), not its base: MediaPipe's and the tracker's thumb bases (CMC) are different points
    // inside the palm (2026-11-26: the thumb read 92-112 mm across runs, against 104).
    static std::array<float, 7> shape_lengths(const std::array<Vec3, kMpJoints>& p) {
        auto chain = [&](int a) { return distance(p[a], p[a + 1]) + distance(p[a + 1], p[a + 2]) + distance(p[a + 2], p[a + 3]); };
        float palm = distance(p[0], p[9]);
        float thumb = distance(p[2], p[3]) + distance(p[3], p[4]);
        return {palm + chain(9), palm, thumb, chain(5), chain(9), chain(13), chain(17)};
    }

    // Hand shape from two cameras: MediaPipe's landmarks on the two cameras that see the hand best, each landmark
    // triangulated (midpoint of the closest points of the two rays). Only clear views: both presences 0.8+, the rays
    // meeting within 1 cm (median) and the wrist within 6 cm of the tracked one.
    bool measure_shape(const std::array<Vec3, kMpJoints>& joints, const std::vector<const CameraFrame*>& img,
                       const std::vector<SourceCamera>& cams, std::array<Vec3, kMpJoints>& out) {
        std::vector<std::pair<int, int>> ranked;
        for (size_t k = 0; k < cams.size(); ++k)
            if (img[k]) {
                int v = visible_points(cams[k], joints.data(), kMpJoints);
                if (v >= 18) ranked.push_back({v, static_cast<int>(k)});
            }
        if (ranked.size() < 2) return false;
        std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.first > b.first; });
        Vec3 o[2], d[kMpJoints][2];
        for (int r = 0; r < 2; ++r) {
            int k = ranked[r].second;
            mediapipe::HandLandmarks proj;
            Mat4 cam_from_head = cams[k].head_from_camera.inverse();
            for (int j = 0; j < kMpJoints; ++j) {
                double u = -1, v = -1;
                cams[k].kb4.project(cam_from_head.apply(joints[j]), u, v);
                proj.px[2 * j] = static_cast<float>(u);
                proj.px[2 * j + 1] = static_cast<float>(v);
            }
            const CameraFrame* f = img[k];
            mediapipe::Image im{f->data, f->width, f->height, f->stride};
            mediapipe::HandLandmarks lm = checker_.landmarks(im, mediapipe::rect_from_landmarks(proj));
            if (!lm.valid || lm.presence < 0.8f) return false;
            o[r] = cams[k].head_from_camera.translation();
            for (int j = 0; j < kMpJoints; ++j)
                d[j][r] = normalize(cams[k].head_from_camera.rotate(cams[k].kb4.unproject(lm.px[2 * j], lm.px[2 * j + 1])));
        }
        std::array<float, kMpJoints> gap{};
        for (int j = 0; j < kMpJoints; ++j) {
            // Closest points of o0 + s d0 and o1 + t d1.
            Vec3 w = o[0] - o[1];
            float a = dot(d[j][0], d[j][0]), b = dot(d[j][0], d[j][1]), c = dot(d[j][1], d[j][1]);
            float e = dot(d[j][0], w), f = dot(d[j][1], w), den = a * c - b * b;
            if (den < 1e-6f) return false;  // parallel rays
            float sp = (b * f - c * e) / den, tp = (a * f - b * e) / den;
            if (sp <= 0 || tp <= 0) return false;  // behind a camera
            Vec3 p0 = o[0] + d[j][0] * sp, p1 = o[1] + d[j][1] * tp;
            out[j] = (p0 + p1) * 0.5f;
            gap[j] = distance(p0, p1);
        }
        std::nth_element(gap.begin(), gap.begin() + kMpJoints / 2, gap.end());
        return gap[kMpJoints / 2] < 0.01f && distance(out[0], joints[0]) < 0.06f;
    }

    float shape_median(int i) const {
        std::vector<float> v;
        for (auto& s : shape_) v.push_back(s[i]);
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2] * 1000.0f;
    }
    std::array<float, 7> model_shape() const {
        std::array<float, kJoints> zero{};
        return shape_lengths(to_mediapipe_order(skel_.skin(zero, Mat4{}), skel_.thumb_base(Mat4{})));
    }
    void log_shape() {
        auto median = [&](int i) { return shape_median(i); };
        auto model = model_shape();
        std::fprintf(stderr,
                     "fht-trackerd: umetrack: hand shape from two cameras (MediaPipe, %zu samples, %d rejected), mm, "
                     "tracker's hand in brackets: wrist to middle fingertip %.0f (%.0f) | palm %.0f (%.0f) | thumb (from its knuckle) %.0f "
                     "(%.0f), index %.0f (%.0f), middle %.0f (%.0f), ring %.0f (%.0f), little %.0f (%.0f)\n",
                     shape_.size(), shape_rejected_, median(0), model[0] * 1000, median(1), model[1] * 1000,
                     median(2), model[2] * 1000, median(3), model[3] * 1000, median(4), model[4] * 1000, median(5),
                     model[5] * 1000, median(6), model[6] * 1000);
    }


    // Hand shape check done: set each digit's length from it. Each digit is compared with the middle finger, not with
    // the whole hand: where MediaPipe puts the knuckles moves with the pose (2026-11-26: palm 80-87 mm one run, 93 the
    // next, the fingers 8 mm shorter, the total the same), and that shift is the same for every finger, so it cancels.
    // The middle finger and palm follow the hand's size, which only follows the measurement (wrist to middle fingertip)
    // with umetrack_hand_scale = auto. Differences under 5% are left alone (about the measurement's noise); each digit
    // stays within 0.8-1.2 of the generic hand's proportions. A umetrack_thumb_scale other than 1 keeps the thumb.
    void apply_shape() {
        auto model = model_shape();
        float whole = shape_median(0) / (model[0] * 1000.0f);
        float middle = shape_median(4) / (model[4] * 1000.0f);
        if (!(whole > 0.7f && whole < 1.4f) || !(middle > 0.6f && middle < 1.6f)) return;
        std::array<float, 5> k = digits_;
        std::string changed;
        static const char* names[5] = {"thumb", "index", "middle", "ring", "little"};
        for (int d = 0; d < 5 && shape_digits_; ++d) {
            if (d == 2 || (d == 0 && thumb_scale_ != 1.0f)) continue;
            float rel = shape_median(2 + d) / (model[2 + d] * 1000.0f) / middle;
            if (std::fabs(rel - 1.0f) < 0.05f) continue;
            k[d] = std::clamp(digits_[d] * rel, 0.8f, 1.2f);
            char buf[48];
            std::snprintf(buf, sizeof buf, "%s%s x%.2f", changed.empty() ? "" : ", ", names[d], k[d] / digits_[d]);
            changed += buf;
        }
        float scale = auto_scale_ ? scale_ * whole : scale_;
        digits_ = k;
        if (auto_scale_) {
            scale_ = scale;
            shape_applied_ = true;  // the sizing network's later results no longer change the size
        }
        update_skeleton();
        std::fprintf(stderr, "fht-trackerd: umetrack: hand shape applied: size %.2f x generic (%s), digits: %s\n", scale_,
                     auto_scale_ ? "from the measurement" : "umetrack_hand_scale, unchanged",
                     !shape_digits_ ? "Meta's proportions (hand_shape_auto = size)" : changed.empty() ? "unchanged" : changed.c_str());
    }

    void update_skeleton() {
        skel_ = generic_.scaled(scale_).with_digits(digits_);
        motion_skinner_.initialize(skel_);
        neutral_angles_ = skel_.neutral_angles();
        neutral_crop_ = skel_.skin(neutral_angles_, Mat4{});
        open_crop_ = skel_.skin({}, Mat4{});
        open_mp_ = to_mediapipe_order(open_crop_, skel_.thumb_base(Mat4{}));
    }

    // MediaPipe landmark model on the camera that sees the hand best, then (if it says "no hand") the second best, then
    // both again with the crop's contrast spread out (umetrack_check_equalize): highest presence 0-1, or -1 if it
    // couldn't run.
    float check_presence(const std::array<Vec3, kMpJoints>& joints, const std::vector<const CameraFrame*>& img,
                         const std::vector<SourceCamera>& cams) {
        std::vector<std::pair<int, int>> ranked;  // (visible joints, camera)
        for (size_t k = 0; k < cams.size(); ++k) {
            if (!img[k]) continue;
            int v = visible_points(cams[k], joints.data(), kMpJoints);
            if (v >= 10) ranked.push_back({v, static_cast<int>(k)});
        }
        std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.first > b.first; });
        float best = -1;
        const size_t views = std::min<size_t>(ranked.size(), 2);
        for (size_t n = 0; n < views * (check_equalize_ ? 2 : 1); ++n) {
            const bool equalize = n >= views;
            int k = ranked[n % views].second;
            mediapipe::HandLandmarks proj;
            Mat4 cam_from_head = cams[k].head_from_camera.inverse();
            for (int j = 0; j < kMpJoints; ++j) {
                double u = -1, v = -1;
                cams[k].kb4.project(cam_from_head.apply(joints[j]), u, v);
                proj.px[2 * j] = static_cast<float>(u);
                proj.px[2 * j + 1] = static_cast<float>(v);
            }
            const CameraFrame* f = img[k];
            mediapipe::Image im{f->data, f->width, f->height, f->stride};
            mediapipe::HandLandmarks lm = checker_.landmarks(im, mediapipe::rect_from_landmarks(proj), 0, equalize);
            if (lm.valid) best = std::max(best, lm.presence);
            if (best >= min_presence_) {
                if (equalize) ++equalized_;
                break;
            }
        }
        return best;
    }

    void debug_dump() {
        if (debug_dir_.empty()) return;
        auto now = Clock::now();
        if (std::chrono::duration<double>(now - last_debug_).count() < 3.0) return;
        if (!tracks_[0].active && !tracks_[1].active) return;
        last_debug_ = now;
        char stamp[32];
        std::time_t tt = std::time(nullptr);
        std::strftime(stamp, sizeof(stamp), "%H%M%S", std::localtime(&tt));
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            if (!t.active || t.crops.empty()) continue;
            for (size_t v = 0; v < t.crops.size(); ++v) {
                const auto& crop = t.crops[v].geometry;
                std::vector<uint8_t> px(kPx);
                for (int i = 0; i < kPx; ++i)
                    px[i] = static_cast<uint8_t>(std::clamp(t.debug_pixels[v * kPx + i] * 200.0f, 0.0f, 200.0f));
                // The predicted joints (this frame's output) as white dots.
                for (const Vec3& p : t.landmarks_ume) {
                    Vec3 e = crop.world_to_eye.apply(p);
                    if (e.z <= 0) continue;
                    int x = static_cast<int>(std::lround(crop.f * e.x / e.z + crop.c));
                    int y = static_cast<int>(std::lround(crop.f * e.y / e.z + crop.c));
                    if (x >= 0 && y >= 0 && x < kCropSize && y < kCropSize) px[y * kCropSize + x] = 255;
                }
                std::string path = debug_dir_ + "/ume_" + stamp + (s ? "_right_" : "_left_") + names_[t.crops[v].camera] + ".png";
                png::write_png(path, px.data(), kCropSize, kCropSize, 1);
            }
        }
    }

    // Still-hand test: rest a hand on something and turn your head. In room space the wrist should stay put; this
    // logs where it lands against where you're looking and how far off-center each camera sees it.
    void still_test() {
        if (!still_test_) return;
        auto now = Clock::now();
        if (std::chrono::duration<double>(now - last_still_).count() < 0.5) return;
        last_still_ = now;
        Vec3 f = rotate(world_from_head_.orientation, {0, 0, -1});
        double yaw = std::atan2(-f.x, -f.z) * 57.2958, pitch = std::asin(std::clamp(f.y, -1.0f, 1.0f)) * 57.2958;
        std::string line;
        char b[160];
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            if (!t.active || t.frames == 0) continue;
            Vec3 w = t.mp[0];
            std::snprintf(b, sizeof(b), " | %s room (%+.3f %+.3f %+.3f)", s ? "right" : "left", w.x, w.y, w.z);
            line += b;
            for (size_t k = 0; k < fcams_.size(); ++k) {
                Vec3 c = fcams_[k].head_from_camera.inverse().apply(w);  // camera frame, z forward
                double off = std::atan2(std::sqrt(c.x * c.x + c.y * c.y), c.z) * 57.2958;
                bool used = std::any_of(t.crops.begin(), t.crops.end(), [k](const SelectedCrop& c) {
                    return c.camera == static_cast<int>(k);
                });
                std::snprintf(b, sizeof(b), " %s%s %.0fdeg", used ? "*" : "", names_[k].c_str(), off);
                line += b;
            }
        }
        if (line.empty()) return;
        std::fprintf(stderr, "fht-trackerd: still test: head yaw %+.0f pitch %+.0f%s\n", yaw, pitch, line.c_str());
    }

    // Saves the network inputs now and then (umetrack_calib_dir) so the 8-bit model can be re-calibrated on this
    // user's own hands and cameras (tools/umetrack/quantize.py --from-frame). Binary: "FHTC", u32 views, u32 count,
    // then per tensor: u32 name length, name, u32 ndim, i64 dims, float32 data.
    void save_calibration(int V, const std::vector<Tensor*>& ins) {
        if (calib_dir_.empty()) return;
        std::lock_guard<std::mutex> lock(calib_m_);
        if (calib_saved_ >= calib_max_) return;
        if (++calib_tick_ % calib_every_ != 0) return;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/calib_%dv_%05d.bin", calib_dir_.c_str(), V, calib_saved_);
        FILE* f = std::fopen(path, "wb");
        if (!f) return;
        auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
        std::fwrite("FHTC", 1, 4, f);
        u32(static_cast<uint32_t>(V));
        u32(static_cast<uint32_t>(ins.size()));
        for (const Tensor* t : ins) {
            u32(static_cast<uint32_t>(t->name.size()));
            std::fwrite(t->name.data(), 1, t->name.size(), f);
            u32(static_cast<uint32_t>(t->shape.size()));
            std::fwrite(t->shape.data(), 8, t->shape.size(), f);
            std::fwrite(t->data.data(), 4, t->data.size(), f);
        }
        std::fclose(f);
        if (++calib_saved_ == calib_max_)
            std::fprintf(stderr, "fht-trackerd: umetrack: saved %d calibration samples to %s\n", calib_saved_, calib_dir_.c_str());
    }

    // Meta's surface models: the int8 one (Meta's own int8 weights, about twice as fast) when the installer built it,
    // else the float one.
    static std::string surface_model(const std::string& dir, const std::string& name) {
        std::string int8 = dir + "/" + name + "_int8.onnx";
        return access(int8.c_str(), R_OK) == 0 ? int8 : dir + "/" + name + ".onnx";
    }

    void init_touchpad(const Config& cfg, const std::string& dir) {
        std::string path = surface_model(dir, "stp_v32"), e;
        if (!kb_.loaded()) {
            std::fprintf(stderr, "fht-trackerd: touchpad: off: it's a part of the surface keyboard, which is off (surface_keyboard)\n");
            return;
        }
        if (access(path.c_str(), R_OK) != 0) {
            std::fprintf(stderr, "fht-trackerd: touchpad: off: %s not found (the installer builds it from Meta's firmware)\n",
                         path.c_str());
            return;
        }
        if (!tp_.load(path, e)) {
            std::fprintf(stderr, "fht-trackerd: touchpad: model didn't load (%s)\n", e.c_str());
            return;
        }
        TouchpadSettings ts;
        std::string hand = cfg.get_string("surface_touchpad_hand", "right");
        ts.side = tp_side_ = hand == "left" ? 0 : 1;
        auto f = [&](const char* k, float def) { return static_cast<float>(cfg.get_double(k, def)); };
        ts.gain = f("surface_touchpad_speed", ts.gain);
        ts.tap_ms = cfg.get_int("surface_touchpad_tap_ms", ts.tap_ms);
        ts.tap_mm = f("surface_touchpad_tap_mm", ts.tap_mm);
        ts.drag_ms = cfg.get_int("surface_touchpad_drag_ms", ts.drag_ms);
        ts.scroll_mm = f("surface_touchpad_scroll_mm", ts.scroll_mm);
        ts.natural_scroll = cfg.get_bool("surface_touchpad_natural_scroll", ts.natural_scroll);
        ts.steady_mm_s = f("surface_touchpad_steady_mm_s", ts.steady_mm_s);
        ts.smooth_ms = f("surface_touchpad_smooth_ms", ts.smooth_ms);
        ts.glide_ms = cfg.get_int("surface_touchpad_glide_ms", ts.glide_ms);
        ts.scroll_glide_ms = cfg.get_int("surface_touchpad_scroll_glide_ms", ts.scroll_glide_ms);
        const std::string place = cfg.get_string("surface_touchpad_position", "beside");
        tp_place_ = place == "below" ? keyboardview::Place::Below : place == "alone" ? keyboardview::Place::Alone
                  : tp_side_ == 0 ? keyboardview::Place::Left : keyboardview::Place::Right;
        kb_.set_pad(tp_place_);
        tp_.configure(ts);
        std::string rec = cfg.get_path("surface_touchpad_record", "");
        if (!rec.empty() && !tp_.record_to(rec)) std::fprintf(stderr, "fht-trackerd: touchpad: can't write %s\n", rec.c_str());
        else if (!rec.empty()) surface_recording_ = true;
        std::string me;
        const bool mouse = mouse_.open(me);
        std::fprintf(stderr, "fht-trackerd: touchpad: on (experimental, %s hand, %s keys, %s)%s%s%s\n",
                     ts.side ? "right" : "left", place == "below" ? "below the" : place == "alone" ? "without" : "beside the", path.c_str(),
                     mouse ? ", virtual mouse ready" : ", no virtual mouse: ", mouse ? "" : me.c_str(),
                     rec.empty() ? "" : (", recording to " + rec).c_str());
    }

    void init_keyboard(const Config& cfg, const std::string& dir) {
        // Every setting first, so none is reported as unread when the keyboard can't start.
        std::string path = surface_model(dir, "skb_v32"), e;
        KeyboardSettings ks;
        auto f = [&](const char* k, float def) { return static_cast<float>(cfg.get_double(k, def)); };
        ks.place_s = f("surface_keyboard_place_s", ks.place_s);
        ks.move_s = f("surface_keyboard_move_s", ks.move_s);
        std::string hold = cfg.get_string("surface_keyboard_hold", "backspace, enter, arrows");
        if (!parse_hold(hold, ks))
            std::fprintf(stderr, "fht-trackerd: keyboard: surface_keyboard_hold = %s: only all, off, backspace, enter, space "
                         "and arrows are known\n", hold.c_str());
        std::string swipe = cfg.get_string("surface_keyboard_swipe", "space, backspace");
        const size_t back = swipe.find("backspace");
        ks.swipe_backspace = back != std::string::npos;
        if (ks.swipe_backspace) swipe.erase(back, 9);
        ks.swipe_space = swipe.find("space") != std::string::npos;
        ks.swipe_words = cfg.get_bool("surface_keyboard_swipe_typing", true) && !ks.hold_all;
        ks.suggestions = cfg.get_bool("surface_keyboard_suggestions", true);
        ks.swipe_start_mm = f("surface_keyboard_swipe_start_mm", ks.swipe_start_mm);
        ks.swipe_mm = std::max(0.5f, f("surface_keyboard_swipe_mm", ks.swipe_mm));
        std::string rec = cfg.get_path("surface_keyboard_record", "");
        const bool correct = cfg.get_bool("surface_keyboard_autocorrect", false);
        const std::string own_words = cfg.get_string("surface_keyboard_words", "");
        if (!has_mv_) {
            std::fprintf(stderr, "fht-trackerd: keyboard: off: it needs Meta's tracking model V32 (its image features)\n");
            return;
        }
        if (!skel_.has_keyboard_points) {
            std::fprintf(stderr, "fht-trackerd: keyboard: off: hand_model.json has no surface_keyboard_points (rebuild "
                         "Meta's models with the installer)\n");
            return;
        }
        if (access(path.c_str(), R_OK) != 0) {
            std::fprintf(stderr, "fht-trackerd: keyboard: off: %s not found (the installer builds it from Meta's firmware)\n",
                         path.c_str());
            return;
        }
        if (!kb_.load(path, e)) {
            std::fprintf(stderr, "fht-trackerd: keyboard: model didn't load (%s)\n", e.c_str());
            return;
        }
        kb_.configure(ks);
        // Installed next to bin/, or in the repo this was built in.
        std::error_code ec;
        const std::string exe = std::filesystem::read_symlink("/proc/self/exe", ec).parent_path().string();
        std::string we;
        if (ks.swipe_words) {
            const std::string share = exe + "/../share/", repo = exe + "/../third_party/";
            if (!sw_.load(share + "swipe_typing/swipe-model.bin", share + "autocorrect/words_en.txt", own_words, we) &&
                !sw_.load(repo + "swipe_typing/swipe-model.bin", repo + "symspell/words_en.txt", own_words, we)) {
                std::fprintf(stderr, "fht-trackerd: keyboard: swiped words: off: %s (install again)\n", we.c_str());
            } else {
                std::fprintf(stderr, "fht-trackerd: keyboard: swiped words: on: press a word's first letter, slide over the others, lift\n");
                kb_.set_word_reader([this](const std::vector<SurfaceKeyboard::Tip>& path) {
                    std::vector<SwipeWords::Point> p;
                    for (const auto& t : path) p.push_back({t.mm.x, t.mm.y, static_cast<float>(t.ts - path.front().ts) * 1e-6f});
                    return sw_.read(p, 1 + keyboardview::kSuggestions);
                });
            }
        }
        if (correct) {
            if (!ac_.load(exe + "/../share/autocorrect/words_en.txt", we) && !ac_.load(exe + "/../third_party/symspell/words_en.txt", we))
                std::fprintf(stderr, "fht-trackerd: keyboard: autocorrect: off: %s (install again)\n", we.c_str());
            else
                std::fprintf(stderr, "fht-trackerd: keyboard: autocorrect: on: Space fixes the word before it, Backspace right after "
                             "undoes that\n");
            ac_.leave_alone(own_words);
        }
        std::string ve;
        kb_view_ok_ = kb_view_.connect("127.0.0.1", keyboardview::kPort, ve);
        if (!rec.empty() && !kb_.record_to(rec)) std::fprintf(stderr, "fht-trackerd: keyboard: can't write %s\n", rec.c_str());
        else if (!rec.empty()) surface_recording_ = true;
        std::string ke;
        const bool keys = keyboard_.open(ke);
        std::fprintf(stderr, "fht-trackerd: keyboard: on (experimental, %s)%s%s%s. Rest both hands flat on a "
                     "desk for %g s to place it\n", path.c_str(),
                     keys ? ", virtual keyboard ready" : ", no virtual keyboard: ", keys ? "" : ke.c_str(),
                     rec.empty() ? "" : (", recording to " + rec).c_str(), ks.place_s);
    }

    // Both hands lying still at the keyboard (or one, with the other away): every fingertip and the wrist within 6 mm for
    // 2 s, no key held and no finger on the touchpad. The network and the surface models then run on every other frame.
    // On Minty's recording of 2026-12-23 that's 27% of the time, and what it types is the same to the letter.
    void watch_desk_rest() {
        bool rest = kb_.loaded() && kb_.board().valid && !kb_.held_vk() && !(tp_on_pad_ && tp_.finger()), any = false;
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            if (!t.active) {
                desk_since_[s] = 0;
                continue;
            }
            any = any || at_surface_[s] || kb_.hand_valid[s] > 0;
            if (t.guess || t.skip) {
                rest = rest && desk_since_[s] && cur_ts_ - desk_since_[s] > kDeskRestNs;
                continue;
            }
            bool moved = !desk_since_[s];
            for (size_t j = 0; j < desk_at_[s].size() && !moved; ++j)  // the fingertips and the wrist
                moved = distance(t.landmarks_ume[j], desk_at_[s][j]) > 0.006f;
            if (moved) {
                std::copy_n(t.landmarks_ume.begin(), desk_at_[s].size(), desk_at_[s].begin());
                desk_since_[s] = cur_ts_;
            }
            rest = rest && cur_ts_ - desk_since_[s] > kDeskRestNs;
        }
        desk_rest_ = rest && any;
        ++(desk_rest_ ? stats_.desk_rest : stats_.desk_busy);
    }

    void send_keys(const std::vector<SurfaceKeyboard::Key>& keys) {
        kb_.sent(keys);
        for (const SurfaceKeyboard::Key& k : keys) {
            if (k.kind == SurfaceKeyboard::Key::kTap) keyboard_.tap(k.vk);  // Shift is already down
            else keyboard_.key(k.vk, k.kind == SurfaceKeyboard::Key::kDown);  // Shift latched on or off, or a held key: down until up
        }
    }

    void cursor_moved() {
        ac_.moved();
        kb_.cursor_moved();
    }

    // The text cursor may have moved without a key: a raised hand clicked with the laser, or no hand was here for a while.
    void watch_cursor() {
        bool here = false;
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            here = here || at_surface_[s];
            // A hand that opened and closed again up there, not one that's just relaxed.
            const bool up = t.active && !t.guess && !at_surface_[s] && kb_.board().valid && !kb_.hand_at(t.landmarks_ume, false);
            const float gap = up ? thumb_to_index_mm(t.mp) : 0;
            if (up_open_[s] && up && gap < 25) cursor_moved();
            up_open_[s] = up && (gap > 35 || (up_open_[s] && gap >= 25));
        }
        if (here) ac_here_ = cur_ts_;
        else if (cur_ts_ - ac_here_ > 10'000'000'000) cursor_moved();
        else if (cur_ts_ - ac_here_ > 700'000'000) ac_.moved();
    }

    // Tells fht_handview where the keyboard lies and what was typed, so it can draw the keys on the desk: on every key,
    // every move, every frame of a swiped word, and 5 times a second.
    void send_keyboard_view(bool now) {
        if (!kb_view_ok_) return;
        auto t = std::chrono::steady_clock::now();
        const SurfaceKeyboard::Board& b = kb_.board();
        bool placed = room_ && b.valid;
        bool moved = placed && distance(b.origin, kb_view_origin_) > 1e-6f;
        uint8_t pad = 0;
        if (placed && tp_.loaded()) {
            const int touching = tp_.touching[1] + tp_.touching[2];  // the fingers that do something
            pad = static_cast<uint8_t>(1 | keyboardview::place_bits(tp_place_) | (tp_on_pad_ ? 2 : 0) | (tp_on_pad_ && touching >= 1 ? 4 : 0) |
                                       (tp_on_pad_ && touching >= 2 ? 8 : 0) | (kb_.has_small() ? 64 : 0) | (kb_.small() ? 128 : 0));
        }
        const std::vector<SurfaceKeyboard::Tip>* trail = kb_.swiping();
        if (!now && !moved && !trail && pad == kb_view_pad_ && t - kb_view_sent_ < std::chrono::milliseconds(200)) return;
        keyboardview::Packet p;
        p.touchpad = kb_view_pad_ = pad;
        p.placed = placed ? 1 : 0;
        p.hands = static_cast<uint8_t>((kb_.hand_valid[0] > 0 ? 1 : 0) | (kb_.hand_valid[1] > 0 ? 2 : 0));
        p.shift = kb_.shift ? 1 : 0;
        p.caps = keyboard_.caps() ? 1 : 0;
        p.last_vk = kb_last_vk_;
        p.held_vk = static_cast<uint8_t>(kb_.held_vk());
        p.typed = static_cast<uint32_t>(kb_.keys_typed);
        const Vec3* v[4] = {&b.origin, &b.x, &b.y, &b.z};
        float* o[4] = {p.origin, p.x, p.y, p.z};
        for (int i = 0; i < 4; ++i) {
            o[i][0] = v[i]->x;
            o[i][1] = v[i]->y;
            o[i][2] = v[i]->z;
        }
        if (trail)
            for (auto it = trail->rbegin(); it != trail->rend() && p.trail_n < keyboardview::kTrail; ++it)
            {
                const Vec3 at = kb_.on_desk(it->mm) * 10.0f;
                p.trail[p.trail_n++] = {static_cast<int16_t>(std::lround(at.x)), static_cast<int16_t>(std::lround(at.y)),
                                        static_cast<uint16_t>(std::clamp<int64_t>((cur_ts_ - it->ts) / 1'000'000, 0, 60000))};
            }
        p.bar = kb_.settings().suggestions && (sw_.loaded() || ac_.loaded());
        for (size_t i = 0; i < kb_.suggestions().size() && i < keyboardview::kSuggestions; ++i)
            std::snprintf(p.words[i], sizeof(p.words[i]), "%s", kb_.suggestions()[i].c_str());
        // Nobody listening (the hand model is off): the send after the next says so. Then there's no keyboard: one that can't be
        // seen would only take your laser away.
        if (!kb_view_.send(&p, sizeof(p))) kb_unseen_ = t;
        const bool seen = t - kb_unseen_ > std::chrono::seconds(1);
        if (seen != kb_seen_) {
            kb_seen_ = seen;
            std::fprintf(stderr, "fht-trackerd: keyboard: %s\n", seen ? "ready" : "off for now: nothing draws it (it needs the hand model)");
            if (!seen) kb_.set_board({});
        }
        kb_view_sent_ = t;
        kb_view_origin_ = b.origin;
    }

    // A hand's 21 points from one network output (hand `b` of the batch), with skeleton `sk`.
    static std::array<Vec3, kLandmarks> hand_points(const HandSkeleton& sk, const Tensor& ja, const Tensor& wp, size_t b) {
        std::array<float, kJoints> a{};
        for (int j = 0; j < 20; ++j) a[j] = ja.data[b * 20 + j];
        Vec3 p[7];
        for (int i = 0; i < 7; ++i) p[i] = {wp.data[b * 21 + i * 3], wp.data[b * 21 + i * 3 + 1], wp.data[b * 21 + i * 3 + 2]};
        return sk.skin(a, procrustes(sk.wrist_rigid_points.data(), p, 7));
    }

    // umetrack_backbone_check: every Nth network run, the same inputs go through the whole float network (and the one
    // ONNX Runtime would run, e.g. int8) in the background; the log says how far each puts the hand's points from the
    // float network's, so the ncnn backbone's error can be compared with ONNX Runtime's on real hands.
    void maybe_check(int vi, const std::vector<Tensor*>& ins, const Tensor& ja, const Tensor& wp, size_t hands) {
        if (!check_every_n_) return;
        std::lock_guard<std::mutex> lk(check_m_);
        if (++check_tick_ % check_every_n_ != 0) return;
        if (check_job_.valid()) {
            if (check_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
            check_job_.get();
        }
        std::vector<Tensor> in;
        for (const Tensor* t : ins) in.push_back(*t);
        check_job_ = std::async(std::launch::async, [this, vi, hands, in = std::move(in), ja, wp, sk = skel_]() mutable {
            unpin_thread();
#ifdef __linux__
            setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), std::max(bg_nice_, 10));
#endif
            std::vector<Tensor*> ip;
            for (Tensor& t : in) ip.push_back(&t);
            auto run = [&](OrtSession& s, Tensor& a, Tensor& w) {
                std::vector<Tensor*> outs = {&a, &w};
                std::string e;
                return s.run(ip, outs, e) && a.data.size() >= hands * 20 && w.data.size() >= hands * 21;
            };
            Tensor ra{"joint_angles", {}, {}}, rw{"wrist_pts", {}, {}}, ba{"joint_angles", {}, {}}, bw{"wrist_pts", {}, {}};
            if (!run(ref_[vi], ra, rw) || (!base_is_ref_ && !run(base_[vi], ba, bw))) return;
            for (size_t b = 0; b < hands; ++b) {
                auto ref = hand_points(sk, ra, rw, b), split = hand_points(sk, ja, wp, b);
                auto base = base_is_ref_ ? ref : hand_points(sk, ba, bw, b);
                double es = 0, eb = 0;
                for (int k = 0; k < kLandmarks; ++k) {
                    es = std::max(es, 1000.0 * distance(split[k], ref[k]));
                    eb = std::max(eb, 1000.0 * distance(base[k], ref[k]));
                }
                std::lock_guard<std::mutex> lk2(check_m_);
                ++check_.n;
                check_.split += es;
                check_.split_max = std::max(check_.split_max, es);
                check_.base += eb;
                check_.base_max = std::max(check_.base_max, eb);
            }
        });
    }

    void report() {
        auto now = Clock::now();
        if (std::chrono::duration<double>(now - last_report_).count() < 2.0) return;
        last_report_ = now;
        std::string hands;
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            if (!t.active) continue;
            char b[256];
            std::string cams;
            for (const auto& crop : t.crops) cams += (cams.empty() ? "" : "+") + names_[crop.camera];
            Vec3 w = to_head(t.mp)[0];
            char exs[24] = "";
            if (has_existence_) std::snprintf(exs, sizeof(exs), " exists %.2f", t.existence);
            std::snprintf(b, sizeof(b), " %s [%s] wrist (%+.2f %+.2f %+.2f) thumb-index %.0f mm check %.2f unc %.3f%s |",
                          s ? "right" : "left", cams.c_str(), w.x, w.y, w.z, distance(t.mp[4], t.mp[8]) * 1000,
                          t.last_presence, t.sigma, exs);
            hands += b;
        }
        if (tp_.loaded()) {
            const char* where = !room_                ? "waiting for head poses (room space)"
                                : !kb_.board().valid    ? "not placed yet"
                                : tp_on_pad_            ? "hand on it"
                                                        : "hand off it";
            char b[200];
            std::snprintf(b, sizeof(b), " touchpad %s, contact thumb %.2f index %.2f middle %.2f ring %.2f, %.1f ms, %d clicks |",
                          where, tp_.prob[0], tp_.prob[1], tp_.prob[2], tp_.prob[3], tp_.runs ? tp_.total_ms / tp_.runs : 0.0,
                          tp_clicks_);
            if (hands.empty()) hands = " no hands |";
            hands += b;
        }
        if (kb_.loaded()) {
            const char* where = !room_ ? "waiting for head poses (room space)" : kb_.board().valid ? "placed" : "not placed yet";
            char fixed[64] = "", b[640];
            const int rest = 100 * stats_.desk_rest / std::max(1, stats_.desk_rest + stats_.desk_busy);
            if (ac_.loaded()) std::snprintf(fixed, sizeof(fixed), ", autocorrect fixed %d (%d undone)", ac_.fixes, ac_.undone);
            std::snprintf(b, sizeof(b), " keyboard %s, hands on it L%d R%d, shift %.2f, %.1f ms, hands at rest %d%% of the time, %d keys \"%s\"%s%s%s |", where,
                          int(kb_.hand_valid[0]), int(kb_.hand_valid[1]), kb_.shift_prob,
                          kb_.runs ? kb_.total_ms / kb_.runs : 0.0, rest, kb_.keys_typed, surface_log_ ? kb_.typed.c_str() : "",
                          kb_.board().valid || kb_.rest_check.empty() ? "" : "; not resting flat: ",
                          kb_.board().valid ? "" : kb_.rest_check.c_str(), fixed);
            if (hands.empty()) hands = " no hands |";
            hands += b;
        }
        int n = std::max(1, stats_.frames);
        std::fprintf(stderr,
                     "fht-trackerd: umetrack:%s crops %.1f ms, network %.1f ms | background: checks %.1f ms x%d, search %.1f ms x%d%s, "
                     "new %d%s%s%s, dropped %d%s%s%s%s%s\n",
                     hands.empty() ? " no hands |" : hands.c_str(), stats_.crop_ms / n, stats_.net_ms / n,
                     stats_.checks ? stats_.check_ms / stats_.checks : 0.0, stats_.checks,
                     stats_.searches ? stats_.search_ms / stats_.searches : 0.0, stats_.searches, search_where().c_str(), stats_.seeds,
                     stats_.relabels ? (" (" + std::to_string(stats_.relabels) + " side corrected)").c_str() : "",
                     stats_.refound ? (" (" + std::to_string(stats_.refound) + " re-found while doubtful)").c_str() : "",
                     ((stats_.dupes ? ", " + std::to_string(stats_.dupes) + " finds of a hand already followed skipped" : std::string()) +
                      (stats_.restored ? ", " + std::to_string(stats_.restored) + " unsure hands put back after a find that wasn't a hand" : std::string()) +
                      (stats_.hidden_dropped ? ", " + std::to_string(stats_.hidden_dropped) + " dropped after being unsure too long" : std::string()))
                         .c_str(),
                     stats_.drops, last_drop_.empty() ? "" : " (last: ", last_drop_.empty() ? "" : (last_drop_ + ")").c_str(),
                     stats_.bridged ? (", gaps bridged " + std::to_string(stats_.bridged) + " frames").c_str() : "",
                     stats_.hidden ? (", hidden while unsure " + std::to_string(stats_.hidden) + " frames").c_str() : "",
                     (std::string(stats_.out_of_reach ? ", ignored out of reach " + std::to_string(stats_.out_of_reach) : "") +
                      (stats_.near_controller ? ", " + std::to_string(stats_.near_controller) + " finds next to a held controller skipped" : "") +
                      (stats_.strayed ? ", " + std::to_string(stats_.strayed) + " strayed hands moved back to where MediaPipe sees them" : "") +
                      (stats_.rest_skipped ? ", " + std::to_string(stats_.rest_skipped) + " finds at a recent non-hand spot skipped" : "") +
                      [&] {
                          const int n = equalized_.exchange(0);
                          return n ? ", " + std::to_string(n) + " checks passed with the contrast spread out" : std::string();
                      }() +
                      (stats_.half_skipped || stats_.low_skipped
                           ? ", network skipped on " +
                                 std::to_string(100 * (stats_.half_skipped + stats_.low_skipped) /
                                                std::max(1, stats_.hand_frames)) +
                                 "% of hand frames (steady " + std::to_string(stats_.half_skipped) +
                                 ", resting low " + std::to_string(stats_.low_skipped) + ")"
                           : ""))
                         .c_str());
        if (mg_.loaded() && mg_.runs) {
            std::string c;
            for (int g = 1; g < MicroGestures::kGestures; ++g)
                if (mg_.counts[g]) c += ", " + std::string(MicroGestures::name(g)) + " " + std::to_string(mg_.counts[g]);
            std::fprintf(stderr, "fht-trackerd: microgestures: %.1f ms per run x%d, a hand frame every %.0f ms%s\n",
                         mg_.total_ms / mg_.runs, mg_.runs, mg_.gap_ms_avg, c.c_str());
            mg_.total_ms = 0;
            mg_.runs = 0;
            mg_.counts = {};
        }
        if (guess_seeds_ && (stats_.guesses_kept || stats_.guesses_rejected))
            std::fprintf(stderr, "fht-trackerd: umetrack: Meta's detector finds: %d became hands, %d weren't hands\n",
                         stats_.guesses_kept, stats_.guesses_rejected);
        for (int s = 0; s < 2; ++s) {
            if (stats_.recovery_alternatives[s] || stats_.recovery_rechecks[s] || stats_.recovery_verified[s])
                std::fprintf(stderr, "fht-trackerd: umetrack: %s recovery: %d alternate seeds, %d cached-box rechecks requested, "
                             "%d landmark verification searches (%d at the last pose), %d detector fallbacks seeded\n",
                             s ? "right" : "left",
                             stats_.recovery_alternatives[s], stats_.recovery_rechecks[s], stats_.recovery_verified[s],
                             stats_.recovery_local_checks[s], stats_.recovery_detector_fallbacks[s]);
        }
        if (stats_.net_frames)
            std::fprintf(stderr, "fht-trackerd: umetrack: the cameras a hand was seen with changed on %d%% of network runs (x%d)\n",
                         100 * stats_.cam_changes / stats_.net_frames, stats_.net_frames);
        if (stats_.two_hand_net.count())
            std::fprintf(stderr, "fht-trackerd: umetrack: two-hand p95: crops %.1f ms, inference %.1f ms "
                                 "(longest backbone %.1f ms, longest model head or whole model %.1f ms; %u frames)\n",
                         stats_.two_hand_crop.p95(), stats_.two_hand_net.p95(), stats_.two_hand_backbone.p95(),
                         stats_.two_hand_head.p95(), static_cast<unsigned>(stats_.two_hand_net.count()));
        if (frame_n_[0] + frame_n_[1] > 0)
            std::fprintf(stderr, "fht-trackerd: umetrack: tracking frames while a search ran %.1f ms avg / %.1f max (x%d), "
                                 "with none %.1f ms avg / %.1f max (x%d)\n",
                         frame_n_[1] ? frame_ms_[1] / frame_n_[1] : 0.0, frame_max_[1], frame_n_[1],
                         frame_n_[0] ? frame_ms_[0] / frame_n_[0] : 0.0, frame_max_[0], frame_n_[0]);
        for (int k = 0; k < 2; ++k) frame_ms_[k] = frame_max_[k] = 0, frame_n_[k] = 0;
        {
            std::lock_guard<std::mutex> lk(check_m_);
            if (check_.n)
                std::fprintf(stderr, "fht-trackerd: umetrack: backbone check (x%d hands), furthest point from the float network's: "
                                     "%s %.1f mm avg (%.1f max), ONNX Runtime %s %.1f mm avg (%.1f max)\n",
                             check_.n, backbone_mode_.c_str(), check_.split / check_.n, check_.split_max,
                             base_is_ref_ ? "float" : "int8", check_.base / check_.n, check_.base_max);
            check_ = {};
        }
        stats_ = {};
        last_drop_.clear();
    }

    struct Stats {
        double crop_ms = 0, net_ms = 0, check_ms = 0, search_ms = 0;
        LatencyWindow two_hand_crop, two_hand_net, two_hand_backbone, two_hand_head;
        double where_ms[3] = {0, 0, 0};  // search time by where it ran: fast cores, slow cores, both
        int where_n[3] = {0, 0, 0};
        int guesses_kept = 0, guesses_rejected = 0;
        int recovery_alternatives[2]{}, recovery_rechecks[2]{}, recovery_verified[2]{};
        int recovery_local_checks[2]{}, recovery_detector_fallbacks[2]{};
        int frames = 0, checks = 0, searches = 0, seeds = 0, drops = 0, relabels = 0, refound = 0, bridged = 0, hidden = 0,
            out_of_reach = 0, dupes = 0, hidden_dropped = 0, half_skipped = 0, low_skipped = 0, desk_rest = 0, desk_busy = 0, hand_frames = 0, near_controller = 0, strayed = 0,
            rest_skipped = 0, restored = 0, net_frames = 0, cam_changes = 0;
    } stats_;

    HandSkeleton skel_, generic_;
    std::array<float, kJoints> neutral_angles_{};
    std::array<Vec3, kLandmarks> neutral_crop_{}, open_crop_{};
    OrtSession scale_net_;
    bool auto_scale_ = true;
    int size_samples_ = 40;
    float thumb_scale_ = 1.0f;  // umetrack_thumb_scale
    float scale_ = 1.0f;        // current size, x the generic hand
    std::array<float, 5> digits_{1, 1, 1, 1, 1};  // each digit's length, x the generic hand's (thumb first)
    bool shape_auto_ = true, shape_applied_ = false;  // hand_shape_auto; the measurement set the size
    bool shape_digits_ = false;                        // hand_shape_auto = shape: finger lengths too
    // Hand shape measurement (hand_shape_samples): per sample, the lengths from shape_lengths().
    int shape_target_ = 200, shape_rejected_ = 0, shape_turn_ = 0;
    std::vector<std::array<float, 7>> shape_;
    Clock::time_point last_shape_{};
    std::vector<float> size_;
    SplitNet net_[2];
    PoseTensors pose_tensors_[2]{PoseTensors{1}, PoseTensors{2}};  // The view batches can run side by side.
    std::array<std::vector<int>, 2> view_hands_;  // hands grouped by one or two camera views
    std::vector<std::pair<int, int>> crop_rank_;  // visible landmarks, camera index
    std::string backbone_mode_ = "onnx";  // umetrack_backbone
    // umetrack_backbone_check (maybe_check): every Nth network run, 0 = off.
    int check_every_n_ = 0, check_tick_ = 0;
    OrtSession ref_[2], base_[2];  // the whole network: float; as ONNX Runtime would run it (base_is_ref_: the same)
    bool base_is_ref_ = false;
    std::mutex check_m_;
    struct CheckStats {
        int n = 0;
        double split = 0, split_max = 0, base = 0, base_max = 0;
    } check_;
    std::future<void> check_job_;  // after the sessions it uses, so it finishes before they go
    mediapipe::HandModels checker_;
    std::unique_ptr<Backend> finder_;
    bool guess_seeds_ = false;
    CameraRig visibility_;
    std::vector<SourceCamera> cams_;   // head-from-camera (factory calibration)
    std::vector<CropProjection> projections_;
    std::vector<SourceCamera> fcams_;  // this frame: world-from-camera (= cams_ when head-relative)
    std::vector<const CameraFrame*> frame_images_;  // reset before each foreground frame
    Pose world_from_head_{};
    Pose head_from_world_{};
    Vec3 up_world_{0, 1, 0};
    upsampler::UpsamplerPresetChooser cadence_;
    std::array<hand_motion::HandMotionFilter, 2> motion_;
    hand_motion::MotionSkinner motion_skinner_;
    bool room_ = false;
    std::vector<std::string> names_;
    Track tracks_[2];
    int64_t last_ns_[2] = {0, 0};
    Track stash_[2];                     // an unsure hand replaced by a find, until the find proves to be a hand
    int64_t stash_ts_[2] = {0, 0}, stash_ns_[2] = {0, 0};
    int64_t frame_ = 0;
    int check_every_ = 4, min_visible_ = 11;
    float view_ease_ms_ = 250;
    float strayed_m_ = 0.15f, rest_s_ = 1.5f;
    double hidden_drop_ms_ = 1000;
    struct Spot {
        Vec3 pos;
        Clock::time_point until;
    };
    std::vector<Spot> rest_spots_;
    double search_interval_ms_ = 250;
    double reacquire_ms_ = 125;
    int priority_side_ = -1;
    bool independent_recovery_ = true;
    struct RecoveryCrop {
        std::array<Vec3, kMpJoints> mp{};
        Vec3 vel{};
        int64_t ts = 0, next = 0;
        unsigned attempts = 0;
        bool lost = false, search_pending = false;
    } recovery_[2];
    Clock::time_point priority_start_[2]{};
    uint64_t search_epoch_ = 0;
    unsigned rejected_seeds_ = 0;
    Clock::time_point last_verified_search_{};
    double idle_after_s_ = 5, idle_search_ms_ = 100, held_search_ms_ = 500;
    uint8_t paused_ = 0;  // sides holding a controller (BackendInput::paused)
    uint8_t ctl_valid_ = 0;  // ... and where those controllers are (tracking space), when known
    Vec3 ctl_[2]{};
    uint8_t emu_ = 0;        // sides tracked from controller poses (finger emulation)
    Vec3 emu_pos_[2]{};
    Quat emu_rot_[2]{};
    float emu_reseed_m_ = 0.18f;
    std::array<Vec3, kMpJoints> open_mp_{};  // open hand, MediaPipe order, hand frame (for emulation seeds)
    bool half_rate_ = false;
    float low_hand_m_ = 0.40f, low_thumb_mm_ = 30.0f;
    float half_speed_ = 0.10f, half_finger_ = 0.003f;
    // Frame interval and what follows from it: the half-rate finger limit is per frame (set for 30 a second), so it
    // shrinks with faster frames.
    float frame_dt_ = 0, finger_scale_ = 1.0f;
    void update_finger_scale() {
        bool fast = frame_dt_ > 0 && frame_dt_ < 0.025f;
        finger_scale_ = fast ? std::clamp(frame_dt_ / 0.0333f, 0.25f, 1.0f) : 1.0f;
    }
    Clock::time_point last_hand_ = Clock::now();
    bool idle_logged_ = false, holding_logged_ = false;
    int bg_nice_ = 10;
    float dup_deg_ = 10;
    Clock::time_point frame_t0_{};
    bool frame_searching_ = false;
    double frame_ms_[2] = {}, frame_max_[2] = {};
    int frame_n_[2] = {};
    float guess_reject_ = 0.1f;

    // The cores with the lowest top clock (a phone-style chip's efficiency cores); empty if all are the same.
    float max_reach_m_ = 0.8f;
    std::future<std::unique_ptr<BgJob>> bg_;
    Clock::time_point last_search_{};
    Clock::time_point last_seed_{};  // last new hand found (searching faster for after_find_s_ after it)
    double after_find_s_ = 3, after_find_ms_ = 250;
    float min_presence_ = 0.3f;
    int misses_to_drop_ = 3;
    float confident_sigma_ = 0.011f;
    bool check_equalize_ = false;
    std::atomic<int> equalized_{0};  // checks that passed only that way (counted on the background thread)
    float brighten_ = 0;
    float crop_lead_ = 1.0f, doubt_sigma_ = 0.017f;
    int doubt_frames_ = 3, size_final_ = 500, size_calls_ = 0;
    struct SizeResult {
        bool ok = false;
        std::string err;
        std::vector<float> values;
    };
    std::future<SizeResult> size_job_;
    int mem_size_ = kMem;
    bool has_existence_ = false, has_mv_ = false;
    MicroGestures mg_;
    SurfaceTouchpad tp_;  // Meta's surface touchpad (experimental, surface_touchpad = 1)
    VirtualMouse mouse_;
    int tp_side_ = 1, tp_clicks_ = 0;
    keyboardview::Place tp_place_ = keyboardview::Place::Right;  // where it is on the keyboard
    bool tp_on_pad_ = false;      // its hand is on it now
    static constexpr int64_t kDeskRestNs = 2'000'000'000;
    bool desk_rest_ = false;                    // the hands lie still at the keyboard (watch_desk_rest)
    std::array<std::array<Vec3, 6>, 2> desk_at_{};  // where each hand's fingertips and wrist came to rest...
    int64_t desk_since_[2] = {0, 0};            // ...and when, 0: not known
    bool at_surface_[2] = {false, false};  // this hand is at the keyboard or touchpad...
    bool surface_log_ = false;    // log every key by name and every touch (surface_log): off, since it logs what's typed
    Vec3 tp_board_origin_{}, tp_board_y_{};
    bool surface_recording_ = false;  // a surface input records: measure each crop's brightness
    SurfaceKeyboard kb_;  // Meta's surface keyboard (experimental, surface_keyboard = 1)
    VirtualKeyboard keyboard_;
    UdpSocket kb_view_;   // to fht_handview, which draws the keys on the desk
    bool kb_view_ok_ = false;
    bool kb_seen_ = true;  // it's running
    std::chrono::steady_clock::time_point kb_unseen_{};  // when it last wasn't
    int kb_last_vk_ = 0;
    AutoCorrect ac_;       // surface_keyboard_autocorrect
    SwipeWords sw_;
    bool up_open_[2] = {false, false};  // a raised hand's thumb and index are apart
    int64_t ac_here_ = 0;  // when a hand was last at the keyboard
    std::chrono::steady_clock::time_point kb_view_sent_{};
    Vec3 kb_view_origin_{};
    uint8_t kb_view_pad_ = 0;
    int gesture_[2] = {0, 0};  // this frame's microgesture per side, for the output
    float existence_min_ = 0.5f;
    int mem_hw_ = 6;
    double bridge_ms_ = 150;
    int confident_check_factor_ = 2;
    int64_t cur_ts_ = 0;
    int confident_factor_ = 10;
    std::string debug_dir_, last_err_, last_drop_;
    bool still_test_ = false;
    Vec3 seen_pos_[2]{};
    Clock::time_point seen_at_[2]{};
    bool seen_valid_[2] = {false, false};
    Vec3 lost_pos_[2]{};  // where a real hand was last lost (no rest spots there for 3 s)
    Clock::time_point lost_at_[2]{};
    bool lost_valid_[2] = {false, false};
    std::string calib_dir_;
    std::mutex calib_m_;
    int calib_every_ = 6, calib_max_ = 600, calib_saved_ = 0, calib_tick_ = 0;
    Clock::time_point last_still_{};
    Clock::time_point last_report_ = Clock::now(), last_debug_{};
};

}  // namespace

std::unique_ptr<Backend> make_umetrack_backend() { return std::make_unique<UmeTrackBackend>(); }

}  // namespace fht
