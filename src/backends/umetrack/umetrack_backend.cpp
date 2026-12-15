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
#include "backends/mediapipe/hand_fusion.h"
#include "backends/mediapipe/mp_hands.h"
#include "backends/ort_session.h"
#include "backends/split_net.h"
#include "backends/umetrack/microgestures.h"
#include "backends/umetrack/ume_geometry.h"
#include "common/cpu_place.h"
#include "common/png_writer.h"
#include "gestures/one_euro.h"

namespace fht {

std::unique_ptr<Backend> make_mediapipe_backend();

namespace {

using namespace umetrack;
using mediapipe::Hand3D;
using mediapipe::kMpJoints;
using Clock = std::chrono::steady_clock;

constexpr int kMem = 18 * 6 * 6;  // UmeTrack's memory; Meta's DPE uses 18x4x4 (mem_size_ follows the model)
constexpr int kPx = kCropSize * kCropSize;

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

struct Track {
    bool active = false;
    bool right = false;
    std::array<float, kJoints> angles{};
    Mat4 wrist;                                // head frame, includes the mirror for a right hand
    std::array<Vec3, kLandmarks> seed_points{};  // MediaPipe landmarks for the first frame's crops
    bool seeded = false;                        // first frame: crops from seed_points, no memory
    bool guess = false;                         // started from Meta's box alone: hidden until the model is sure
    std::array<float, 128> mv{};                // this frame's image features (Meta V32), for microgestures
    bool mv_fresh = false;
    std::vector<float> mem = std::vector<float>(kMem, 0.0f);
    Mat4 prev_cam0;
    bool has_mem = false;
    int frames = 0, misses = 0, lost_views = 0;
    uint64_t gen = 0;              // changes when a new hand starts in this slot (stale check results are ignored)
    int last_check_frame = -1000;
    float last_presence = 1;
    std::array<Vec3, kMpJoints> mp{};          // last output, MediaPipe order, head frame
    std::array<Vec3, kLandmarks> landmarks_ume{};  // last output, UmeTrack order
    float sigma = 0;                           // network's mean landmark uncertainty
    float existence = 1;                       // Meta DPE's hand_existence score (1 with UmeTrack's models)
    int doubt = 0;                             // consecutive frames with high uncertainty (probably lost)
    std::array<Vec3, kMpJoints> good_mp{};     // last confident pose (tracking frame), its velocity and time
    Vec3 good_vel{};
    int64_t good_ts = 0;
    int good_frames = 0;                       // confident frames in a row before it (Meta caps at 5)
    bool hiding = false;                       // currently hidden from the output (unsure past the bridge); for the log
    int64_t hide_ts = 0;                       // when it was hidden
    // Meta's motion model (EMM, experimental): its GRU state, the last confident frame, and its 6 predicted frames.
    std::array<float, 256> emm_h{};
    int emm_n = 0;  // confident frames fed (capped at 5, as Meta's bridging allowance)
    std::array<float, 20> emm_ja_prev{};
    Mat4 emm_w_prev;
    std::array<std::array<float, 20>, 6> emm_ja{};
    std::array<Mat4, 6> emm_w{};
    int64_t emm_ts = 0;
    float emm_dt = 0.033f;  // time per predicted step (the tracking interval)
    bool emm_real = false;  // the last run's input was the network's result (not a filled-in prediction)
    // The run before the last, kept to measure how good two frames ahead is (logged; nothing uses it yet).
    std::array<std::array<float, 20>, 6> emm_ja_old{};
    std::array<Mat4, 6> emm_w_old{};
    int64_t emm_ts_old = 0;
    bool emm_real_old = false;
    // A half-rate frame filled in by the motion model: its prediction for this frame, fed back to it as this frame's
    // input (so it still sees one frame per camera frame) and shown instead of the velocity guess.
    std::array<Vec3, kMpJoints> fill_mp{};
    bool fill_ok = false;
    Vec3 pos{}, vel{};                         // hand center (tracking frame) and its velocity, m/s
    int64_t pos_ts = 0;
    // Half-rate (umetrack_half_rate): how far the fingers moved against the wrist between the last two runs, and
    // whether this frame skipped the network for this hand.
    std::array<Vec3, kMpJoints> prev_rel{};
    float finger_move = 1;
    bool skip = false, skipped_last = false;
    int skip_run = 0;  // frames skipped in a row (half-rate: 1; with umetrack_emm_third_rate: up to 2)
    // Easing the jump when the hand goes from two camera views to one or back (umetrack_view_change_ease_ms).
    int last_views = 0;
    Vec3 view_off{}, out_c{}, out_vel{};
    int64_t view_off_ts = 0, out_ts = 0;
    // this frame's work
    std::vector<CropCamera> crops;
    std::vector<int> crop_cams;
    std::vector<int> prev_cams;  // the cameras the last network run used (for the log)
    std::vector<float> pixels;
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
        // Right after a hand is found the other one is usually coming up too: search faster for a few seconds.
        after_find_s_ = cfg.get_double("umetrack_search_after_find_s", 3);
        after_find_ms_ = cfg.get_double("umetrack_search_after_find_ms", 250);
        // Idle (power): no hand seen for idle_search_after_s -> search only every idle_search_ms (0 = keep searching
        // back to back). A hand coming back is then found within about idle_search_ms plus one search (~20 ms with
        // Meta's detector in ncnn: 100 ms costs less CPU than 200 ms did with the ~60 ms ONNX Runtime search).
        // Half-rate when steady (power, off by default): a hand that is sure, slow (< umetrack_half_rate_speed m/s)
        // and with still fingers (< umetrack_half_rate_finger_mm per frame) runs the network every other frame; in
        // between it's moved on by its velocity. Back to every frame as soon as it moves.
        half_rate_ = cfg.get_bool("umetrack_half_rate", true);  // on by default since 2026-11-24 (Minty's tuning)
        half_speed_ = static_cast<float>(cfg.get_double("umetrack_half_rate_speed", 0.10));
        half_finger_ = static_cast<float>(cfg.get_double("umetrack_half_rate_finger_mm", 3.0)) * 0.001f;
        // Fast camera mode (no dark frames, 45-90 a second): a steady hand needs a real frame only this often; the
        // motion model fills the frames between (more frames skipped in a row at higher rates). 0 = as at 30 a second.
        fast_steady_ms_ = static_cast<float>(cfg.get_double("umetrack_fast_steady_ms", 33.0));
        // With the motion model: a hand under this speed (m/s; fingers under twice the half-rate limit) skips every
        // other frame, the model filling the one between (at 30 a second and in fast camera mode). 0 = off.
        mid_speed_ = static_cast<float>(cfg.get_double("umetrack_mid_rate_speed", 0.30));
        // Resting hands (power): a hand low in your view (wrist more than umetrack_low_hand_m below your eyes, in
        // the head's frame: at your side or in your lap while you look ahead) with the thumb away from the index
        // runs the network every other frame even while it moves. Looking at the hand, raising it, or bringing the
        // thumb to the index (pinch, microgestures) puts it straight back on every frame. 0 = off.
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
        crop_lead_ = static_cast<float>(cfg.get_double("umetrack_crop_lead", 1.0));
        doubt_sigma_ = static_cast<float>(cfg.get_double("umetrack_doubt_unc", 0.017));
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
        skel_ = skel.scaled(scale).with_digits(digits_);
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
                e = "not onnx, ncnn_fp16, ncnn_int8 or cdsp_hmx";
            else
                ok = bb->load(prefix + (p == Backbone::Precision::Int8 ? "backbone_int8" : "backbone"), p, threads, e) &&
                     net_[0].load_split(bb, prefix + "1view_head.onnx", threads, e) &&
                     net_[1].load_split(bb, prefix + "2view_head.onnx", threads, e);
            if (ok) {
                std::fprintf(stderr, "fht-trackerd: umetrack: image backbone in %s (%s), the rest in ONNX Runtime\n",
                             p == Backbone::Precision::CdspHmx ? "CDSP HMX" : "ncnn", backbone_mode_.c_str());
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
            // Meta's External Motion Model (experimental, off by default; Meta ships it only in an experimental folder).
            std::string emm = cfg.get_path("umetrack_emm_model", dir + "/emm_v1_q.onnx");
            if (cfg.get_bool("umetrack_emm", false)) {
                std::string e;
                if (access(emm.c_str(), R_OK) != 0) {
                    std::fprintf(stderr, "fht-trackerd: umetrack: umetrack_emm is on but %s isn't there\n", emm.c_str());
                } else if (!emm_.load(emm, 1, e)) {
                    std::fprintf(stderr, "fht-trackerd: umetrack: motion model didn't load (%s)\n", e.c_str());
                } else {
                    emm_on_ = true;
                    emm_bridge_ = cfg.get_bool("umetrack_emm_bridge", true);
                    emm_crops_ = cfg.get_bool("umetrack_emm_crops", true);
                    emm_ahead_ = cfg.get_bool("umetrack_emm_lookahead", true);
                    // Half-rate and resting hands stay on: the skipped frames are the motion model's prediction.
                    emm_fill_ = cfg.get_bool("umetrack_emm_half_rate", true);
                    // Experimental (off by default): skip a second frame in a row while the prediction says the hand
                    // stays steady (measured 2026-11-29: steady hands 2.0 mm off two frames ahead, 1.7 one ahead).
                    third_rate_ = emm_fill_ && cfg.get_bool("umetrack_emm_third_rate", false);
                    std::fprintf(stderr, "fht-trackerd: umetrack: Meta's motion model on (experimental): %s%s\n",
                                 emm_crops_ ? "aims crops" : "", emm_bridge_ ? (emm_crops_ ? ", bridges gaps" : "bridges gaps") : "");
                }
            }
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
        // The finder is only called when this backend wants a search, which already follows idle_search_ms; its own
        // idle timer on top skipped about every other idle search (the two clocks drift by a few ms).
        fcfg.set("idle_search_ms", "0");
        // The finder is called once per search (every 0.25-1 s), not every frame, and UmeTrack follows the hands
        // itself. Its own every-3rd-frame detection while it follows a hand meant one look per camera about every
        // 6 s with one hand up (the slow second hand, 2026-11-25): look on every call.
        fcfg.set("mediapipe_detect_every_n_when_tracking", "1");
        // Its false-find memory (5 s) kept skipping a hand rejected while half in view (404 skips in two of Minty's
        // logs). Off here, as in Meta's runtime and as UmeTrack's own was on 2026-11-24 (rest spots cover non-hands);
        // umetrack_finder_false_find_s turns it back on (configs copied from older examples set the MediaPipe key).
        fcfg.set("mediapipe_false_find_s", std::to_string(cfg.get_double("umetrack_finder_false_find_s", 0)));
        fcfg.set("mediapipe_false_find_memory_s", "0");  // the old key, from an older example config: no note here
        if (!finder_ || !finder_->init(rig, fcfg, error)) {
            error = "MediaPipe (hand finder): " + error;
            return false;
        }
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

    BackendOutput process(const BackendInput& in) override {
        if (in.paused != paused_) {
            for (int s = 0; s < 2; ++s) {
                bool now = in.paused & (1 << s), was = paused_ & (1 << s);
                if (now && !was) drop(s, "controller in hand");
                // Controller resting (maybe put down): look for the hand at once (then every idle_search_ms while
                // it rests, start_background()).
                if (!now && was) {
                    auto t = Clock::now();
                    last_search_ = Clock::time_point{};
                    bool first = t - last_fast_[s] > std::chrono::seconds(5);
                    if (first) last_fast_[s] = t;
                    // While held, finds of the hand around the controller were turned down by the model, and their
                    // spots rested: the hand that just let go was then skipped there for up to 1.5 s (Minty,
                    // 2026-12-06: dozens of "recent non-hand spot" skips right before each switch). Forget the
                    // spots around the controller (others stay), and treat it as where this hand was just lost
                    // (no new rest spots there for 3 s). Same once-per-5 s limit: in a game it would otherwise
                    // keep the model re-checking the gripping hand at every rest.
                    if (first && room_ && (ctl_valid_ & (1 << s))) {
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
            paused_ = in.paused;
        }
        ctl_valid_ = in.controller_valid;
        ctl_[0] = in.controller[0];
        ctl_[1] = in.controller[1];
        BackendOutput o = process_frame(in);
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
        if (cur_ts_ && ts > cur_ts_ && ts - cur_ts_ < 100'000'000) {  // the cameras' frame interval, smoothed
            float dt = static_cast<float>(ts - cur_ts_) * 1e-9f;
            frame_dt_ = frame_dt_ > 0 ? frame_dt_ + 0.05f * (dt - frame_dt_) : dt;
        }
        cur_ts_ = ts;
        update_steady_skips();
        // Room space when the SteamVR driver sends head poses: hands stay put when the head turns, so crops land on
        // them and UmeTrack's memory sees real hand motion. Without head poses, everything is head-relative.
        if (in.head_valid != room_) {
            for (int s2 = 0; s2 < 2; ++s2) drop(s2, in.head_valid ? "switching to room space" : "head poses stopped");
            std::fprintf(stderr, "fht-trackerd: umetrack: tracking %s\n",
                         in.head_valid ? "in room space (head poses from SteamVR)" : "relative to the headset (no head poses)");
            room_ = in.head_valid;
        }
        world_from_head_ = room_ ? in.head : Pose{};
        fcams_ = world_cams(world_from_head_);
        up_world_ = rotate(world_from_head_.orientation, {0, 1, 0});
        std::vector<const CameraFrame*> img(cams_.size(), nullptr);
        for (size_t k = 0; k < cams_.size(); ++k)
            for (auto& f : in.frames)
                if (f.camera_index == cams_[k].index) img[k] = &f;

        // 1. Results from the background work (MediaPipe search and presence checks), then start the next batch.
        //    It runs beside the tracking so its 15-50 ms never delay a frame.
        collect_background();
        start_background(in);
        collect_size();

        // 2. Crops for every followed hand.
        auto t_crop = Clock::now();
        for (int s = 0; s < 2; ++s) {
            Track& t = tracks_[s];
            t.skip = false;
            t.fill_ok = false;
            if (!t.active) continue;
            ++stats_.hand_frames;
            // With the motion model, only once it has a prediction to fill the skipped frame with.
            bool emm_ready = !emm_on_ || (emm_fill_ && t.emm_n >= 2 && t.emm_ts && cur_ts_ > t.emm_ts);
            // More skips in a row (umetrack_emm_third_rate; fast camera mode: up to umetrack_fast_steady_ms between
            // real frames) only while the motion model says the hand stays steady.
            const float hf = half_finger_ * finger_scale_;
            const bool steady_now = length(t.vel) < half_speed_ && t.finger_move < hf;
            // Middle tier (with the motion model): a hand moving at a moderate pace skips one frame, never two in a
            // row; the frame between is the model's prediction one frame ahead.
            const bool mid_now = !steady_now && mid_speed_ > 0 && emm_on_ && emm_fill_ && length(t.vel) < mid_speed_ &&
                                 t.finger_move < 2 * hf;
            bool again = steady_now && t.skip_run >= 1 && t.skip_run < max_skips_ && emm_ready && emm_on_ && emm_still(t);
            bool settled = emm_ready && (t.skip_run == 0 || again) && !t.guess && t.frames > 10 && t.doubt == 0;
            // Not while Meta's gesture model runs and the thumb is near the index: a tap or swipe starts with small
            // movements (under the finger threshold), and the model wants every frame (as resting hands, below).
            bool gesture_ready = mg_.active() && thumb_to_index_mm(t.mp) <= std::max(low_thumb_mm_, 1.0f);
            if (settled && half_rate_ && !gesture_ready && t.sigma > 0 && t.sigma < confident_sigma_ &&
                (steady_now || (mid_now && t.skip_run == 0))) {
                t.skip = t.skipped_last = true;
                if (++t.skip_run >= 2) ++stats_.second_skipped;
                ++(steady_now ? stats_.half_skipped : stats_.mid_skipped);
                continue;
            }
            if (settled && low_hand_m_ > 0 && is_low(t)) {
                t.skip = t.skipped_last = true;
                if (++t.skip_run >= 2) ++stats_.second_skipped;
                ++stats_.low_skipped;
                continue;
            }
            t.skipped_last = false;
            t.skip_run = 0;
            if (!place_crops(t, img)) {
                if (++t.lost_views >= 3) drop(s, "out of view");
                continue;
            }
            t.lost_views = 0;
            ++stats_.net_frames;
            if (!t.prev_cams.empty() && t.crop_cams != t.prev_cams) ++stats_.cam_changes;
            t.prev_cams = t.crop_cams;
        }
        stats_.crop_ms += ms_since(t_crop);

        // 3. Network: hands batched by how many views they have (1 or 2), both batches at once.
        auto t_net = Clock::now();
        std::vector<int> by_views[2];
        for (int s = 0; s < 2; ++s)
            if (tracks_[s].active && !tracks_[s].skip && !tracks_[s].crops.empty())
                by_views[tracks_[s].crops.size() - 1].push_back(s);
        std::future<void> other;
        if (!by_views[0].empty() && !by_views[1].empty())
            other = std::async(std::launch::async, [this, &by_views] { run_net(0, by_views[0]); });
        else if (!by_views[0].empty())
            run_net(0, by_views[0]);
        if (!by_views[1].empty()) run_net(1, by_views[1]);
        if (other.valid()) other.get();
        stats_.net_ms += ms_since(t_net);
        ++stats_.frames;

        // 4. Hands that can't be real (behind the face, out of reach, wrong size).
        for (int s2 = 0; s2 < 2; ++s2)
            if (tracks_[s2].active && tracks_[s2].frames > 0 && !plausible(to_head(tracks_[s2].mp))) {
                // A new hand that's implausible from the start was probably never a hand: the same spot was found
                // and dropped again every search (Minty's log: 13 times in 2 s at the edge of one camera). Rest that
                // spot for a moment (it's retried after umetrack_rest_s, so a real hand there comes back).
                if (tracks_[s2].frames < 10) rest_spot(tracks_[s2]);
                drop(s2, "implausible pose");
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

        // 4a. Meta's motion model (experimental): predict the next 6 frames from this one and the last.
        if (emm_on_) {
            // How far the look-ahead sent last frame was from what the cameras then saw (what the drivers snap by
            // when the real frame replaces the prediction).
            for (int s2 = 0; s2 < 2; ++s2) {
                const Track& t = tracks_[s2];
                if (!t.active || t.good_ts != cur_ts_ || t.emm_n < 2 || !t.emm_ts || cur_ts_ <= t.emm_ts) continue;
                std::array<Vec3, kMpJoints> pred = emm_mp(t, cur_ts_);
                double w = distance(pred[0], t.mp[0]) * 1000.0, tip = distance(pred[8], t.mp[8]) * 1000.0;
                stats_.ahead_err += w;
                stats_.ahead_err_max = std::max(stats_.ahead_err_max, w);
                stats_.ahead_tip_err += tip;
                ++stats_.ahead_err_n;
                // Measurement only (Minty, 2026-11-29: could the second predicted frame be used?): the run two frames
                // back, from a real frame, predicting this one; and both, split by whether the hand was steady (what
                // half-rate skips on), where a "run every third frame, fill two" power saver would apply.
                const bool steady = length(t.vel) < half_speed_ && t.finger_move < half_finger_;
                if (steady) {
                    stats_.ahead_steady += w;
                    ++stats_.ahead_steady_n;
                }
                if (t.emm_real_old && t.emm_ts_old && cur_ts_ > t.emm_ts_old) {
                    int k = emm_step_from(t.emm_ts_old, t.emm_dt, cur_ts_);
                    if (k == 1) {  // two frames on from that run (not a gap)
                        std::array<float, kJoints> a{};
                        std::copy_n(t.emm_ja_old[k].begin(), 20, a.begin());
                        std::array<Vec3, kMpJoints> p2 =
                            to_mediapipe_order(skel_.skin(a, t.emm_w_old[k]), skel_.thumb_base(t.emm_w_old[k]));
                        double w2 = distance(p2[0], t.mp[0]) * 1000.0;
                        stats_.ahead2_err += w2;
                        stats_.ahead2_err_max = std::max(stats_.ahead2_err_max, w2);
                        stats_.ahead2_tip_err += distance(p2[8], t.mp[8]) * 1000.0;
                        ++stats_.ahead2_err_n;
                        if (steady) {
                            stats_.ahead2_steady += w2;
                            stats_.ahead2_steady_max = std::max(stats_.ahead2_steady_max, w2);
                            ++stats_.ahead2_steady_n;
                        }
                    }
                }
            }
            run_emm();
        }

        // 4b. Microgestures: every hand Meta's model is sure of adds this frame to its history.
        if (mg_.active()) {
            for (int s = 0; s < 2; ++s) {
                Track& t = tracks_[s];
                bool ok = t.active && t.mv_fresh && t.doubt == 0;
                if (ok) {
                    mg_.push(s, cur_ts_, t.angles.data(), t.mv.data());
                    mg_.support(s, thumb_to_index_mm(t.mp));
                } else if (!t.active || t.doubt >= doubt_frames_) {
                    mg_.lost(s);
                } else if (t.doubt > 0) {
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
            }
        }

        // 5. Output.
        BackendOutput o;
        o.hands[0].side = Side::Left;
        o.hands[1].side = Side::Right;
        for (int s = 0; s < 2; ++s) {
            Track& t = tracks_[s];
            if (!t.active || t.frames == 0) continue;
            if (t.guess) {
                if (t.good_frames == 0) {
                    // A guess Meta's model scores as clearly not a hand is dropped early instead of after
                    // doubt_frames: each frame it lives costs a full tracking run. Not on its first run: a real hand
                    // seeded from the guessed average pose can score low until the model has seen it twice.
                    if (t.doubt >= doubt_frames_ || (t.frames >= 2 && t.existence < guess_reject_)) {
                        ++stats_.guesses_rejected;
                        if (t.existence < guess_reject_) rest_spot(t);  // clearly no hand there (not just slow to be sure)
                        drop(s, "Meta's model saw no hand at the detector's find");
                    }
                    continue;  // not shown until Meta's model is sure
                }
                t.guess = false;
                ++stats_.guesses_kept;
            }
            bool bridge = false;
            if (t.doubt >= doubt_frames_) {
                // Probably lost. Like Meta's tracker, bridge a short gap with the last good pose moved by its velocity
                // (up to bridge_ms_, less for a hand seen only briefly); after that report nothing rather than guesses.
                double age = static_cast<double>(cur_ts_ - t.good_ts) * 1e-6;
                double allowed = bridge_ms_ * std::min(t.good_frames, 5) / 5.0;
                if (t.good_ts == 0 || age > allowed) {
                    ++stats_.hidden;  // tracked but too unsure to show: an invisible dropout unless counted
                    if (t.hiding && hidden_drop_ms_ > 0 && (cur_ts_ - t.hide_ts) * 1e-6 > hidden_drop_ms_) {
                        ++stats_.hidden_dropped;
                        drop(s, "unsure for too long");
                        continue;
                    }
                    if (!t.hiding) {
                        t.hiding = true;
                        t.hide_ts = cur_ts_;
                        std::fprintf(stderr, "fht-trackerd: umetrack: hiding the %s hand (unsure for %s, unc %.3f, limit %.3f)\n",
                                     s ? "right" : "left", age < 0 || age > 10000 ? "a while" : (std::to_string(static_cast<int>(age)) + " ms").c_str(), t.sigma, doubt_sigma_);
                    }
                    continue;
                }
                bridge = true;
            }
            if (t.hiding && !bridge) {
                t.hiding = false;
                std::fprintf(stderr, "fht-trackerd: umetrack: showing the %s hand again\n", s ? "right" : "left");
            }
            Hand3D h;
            h.right = s == 1;
            h.presence = t.last_presence;
            h.cameras = static_cast<int>(t.crops.size());
            std::array<Vec3, kMpJoints> shift{};  // what view-change easing moved this frame (the look-ahead gets it too)
            if (bridge && emm_on_ && emm_bridge_ && t.emm_n >= 2) {
                // Meta's way: bridge with the motion model's prediction (fingers keep moving too).
                h.joints = to_head(emm_mp(t, cur_ts_));
                ++stats_.bridged;
                ++stats_.emm_bridged;
            } else if (bridge) {
                float age = static_cast<float>(cur_ts_ - t.good_ts) * 1e-9f;
                std::array<Vec3, kMpJoints> w = t.good_mp;
                for (auto& q : w) q = q + t.good_vel * age;
                h.joints = to_head(w);
                ++stats_.bridged;
            } else if (t.skip && t.fill_ok) {
                // Half-rate frame with the motion model: its prediction for this frame (fingers keep moving).
                h.joints = to_head(t.fill_mp);
                ++stats_.emm_filled;
            } else if (t.skip) {
                // Half-rate frame: the last pose moved on by the hand's velocity.
                float age = std::clamp(static_cast<float>(cur_ts_ - t.pos_ts) * 1e-9f, 0.0f, 0.1f);
                std::array<Vec3, kMpJoints> w = t.mp;
                for (auto& q : w) q = q + t.vel * age;
                h.joints = to_head(w);
            } else {
                std::array<Vec3, kMpJoints> w = t.mp;
                ease_view_change(t, w);
                for (int j = 0; j < kMpJoints; ++j) shift[j] = w[j] - t.mp[j];
                h.joints = to_head(w);
            }
            // No smoothing here: the drivers smooth in room space (head turns don't drag the hands).
            last_ns_[s] = ts;
            o.hands[s] = mediapipe::to_openxr(h, ts);
            // Look-ahead (umetrack_emm_lookahead): the motion model's hand one frame later, so the drivers can blend
            // towards it instead of waiting for the next camera frame.
            if (emm_on_ && emm_ahead_ && t.emm_n >= 2 && !t.guess) {
                int64_t dt = static_cast<int64_t>(t.emm_dt * 1e9f);
                std::array<Vec3, kMpJoints> pw = emm_mp(t, cur_ts_ + dt);
                for (int j = 0; j < kMpJoints; ++j) pw[j] = pw[j] + shift[j];
                Hand3D ha = h;
                ha.joints = to_head(pw);
                o.ahead[s] = mediapipe::to_openxr(ha, ts + dt);
                o.has_ahead[s] = true;
                ++stats_.emm_ahead;
            }
        }
        debug_dump(img);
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
    std::vector<SourceCamera> world_cams(const Pose& world_from_head) const {
        std::vector<SourceCamera> out = cams_;
        Mat4 w = Mat4::from_pose(world_from_head);
        for (auto& c : out) c.head_from_camera = w * c.head_from_camera;  // now world-from-camera
        return out;
    }
    // Resting hand (umetrack_low_hand_m): wrist that far below the eyes in the head's frame, and the thumb tip
    // further than microgesture_thumb_mm from the index finger: not starting a pinch, not in a microgesture pose
    // (thumb swipes on the index with the hand in your lap stay at full rate; the gesture model needs every frame).
    bool is_low(const Track& t) const {
        Vec3 wrist = to_head(t.mp)[0];
        return wrist.y < -low_hand_m_ && thumb_to_index_mm(t.mp) > std::max(low_thumb_mm_, 1.0f);
    }

    std::array<Vec3, kMpJoints> to_head(const std::array<Vec3, kMpJoints>& world) const {
        Pose inv = inverse(world_from_head_);
        std::array<Vec3, kMpJoints> out{};
        for (int j = 0; j < kMpJoints; ++j) out[j] = transform(inv, world[j]);
        return out;
    }

    static bool plausible(const std::array<Vec3, kMpJoints>& j) {
        float span = distance(j[0], j[12]);
        return j[0].z < 0.10f && length(j[0]) < 1.1f && span > 0.06f && span < 0.30f;
    }

    struct BgJob {
        std::vector<std::vector<uint8_t>> pixels;  // owned copies of the frames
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
            Track& t = tracks_[c.side];
            if (!t.active || t.gen != c.gen) continue;
            t.last_presence = c.presence;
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
        std::vector<const HandState*> found;
        for (const HandState& h : job->found.hands)
            if (h.tracked) found.push_back(&h);
        auto wrist_dist = [](const HandState* h) { return length(h->joints[static_cast<int>(Joint::Wrist)].pose.position); };
        std::sort(found.begin(), found.end(), [&](auto a, auto b) { return wrist_dist(a) < wrist_dist(b); });
        for (const HandState* hp : found) {
            const HandState& h = *hp;
            int side = h.side == Side::Right ? 1 : 0;
            if (job->room != room_) continue;  // switched frames since this job started
            auto mp_head = mediapipe::from_openxr(h);
            if (!plausible(mp_head)) continue;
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
                    if (room_ && (ctl_valid_ & (1 << k)) && distance(fcen, ctl_[k]) < 0.20f) near = true;
                if (near) {
                    ++stats_.near_controller;
                    continue;
                }
            }
            // MediaPipe sometimes calls a hand the wrong side when re-finding it. If it's where the *other* hand
            // was just lost (and not where this side's was), it's the other hand.
            {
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
            if (paused_ & (1 << side)) continue;  // holding a controller
            bool replace = tracks_[side].active && tracks_[side].doubt >= doubt_frames_;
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
            if (!replace)
                for (int k = 0; k < 2; ++k)
                    if (k == side && tracks_[k].active && distance(tracks_[k].mp[0], mp[0]) < 0.10f) taken = true;
            // Meta's detector finds come with a guessed depth (from the box size), so a find of the hand we already
            // follow can land well over 5 cm from it, become a guessed "other" hand, and cost extra tracking runs
            // until it's rejected. With one hand up that happened at every search and made frames late (Minty's log:
            // ~90 hitches per 10 s). Depth is what's uncertain, not direction from the camera that found it, so a find
            // lying along a camera's line of sight to a hand we follow is that hand.
            std::vector<SourceCamera> wc = world_cams(job->world_from_head);
            Vec3 fc = center_of(mp);
            for (int k = 0; k < 2 && !taken; ++k) {
                if (!tracks_[k].active || (k == side && replace)) continue;
                if (same_spot(fc, center_of(tracks_[k].mp), wc)) {
                    taken = true;
                    ++stats_.dupes;
                }
            }
            if (!taken) {
                auto now = Clock::now();
                rest_spots_.erase(std::remove_if(rest_spots_.begin(), rest_spots_.end(),
                                                 [&](const Spot& sp) { return now >= sp.until; }),
                                  rest_spots_.end());
                for (const Spot& sp : rest_spots_)
                    if (distance(sp.pos, fc) < 0.08f || same_spot(fc, sp.pos, wc)) {
                        ++stats_.rest_skipped;
                        taken = true;
                        break;
                    }
            }
            if (!taken && strayed) ++stats_.strayed;
            if (!taken && replace) ++stats_.refound;
            if (taken) continue;
            start_track(side, mp);
            ++stats_.seeds;
            last_seed_ = Clock::now();
        }
    }

    void start_background(const BackendInput& in) {
        if (bg_.valid()) return;  // still busy
        auto job = std::make_unique<BgJob>();
        auto check_failing = [&](const Track& t) {
            return strayed_m_ > 0 && t.misses >= 2;
        };
        bool doubtful = (tracks_[0].active && (tracks_[0].doubt >= doubt_frames_ || check_failing(tracks_[0]))) ||
                        (tracks_[1].active && (tracks_[1].doubt >= doubt_frames_ || check_failing(tracks_[1])));
        // A side holding a controller isn't looked for; with both paused there's no search at all.
        bool free_side = (!tracks_[0].active && !(paused_ & 1)) || (!tracks_[1].active && !(paused_ & 2)) || doubtful;
        bool any = tracks_[0].active || tracks_[1].active;
        auto now = Clock::now();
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
        bool resting = (in.held & ~in.paused & 3) != 0;
        bool holding = held_search_ms_ > 0 && (in.held & 3) && !resting;
        double pace = 0;
        if (!any) {
            if (resting) pace = idle_search_ms_;
            else if (holding) pace = std::max(held_search_ms_, idle ? idle_search_ms_ : 0.0);
            else if (idle) pace = idle_search_ms_;
        }
        bool any_held = held_search_ms_ > 0 && (in.held & 3);  // logged per pick-up, not per rest in the hand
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
        if (after_find_s_ > 0 && std::chrono::duration<double>(now - last_seed_).count() < after_find_s_)
            interval = std::min(interval, after_find_ms_);
        job->search = free_side && (pace > 0 ? since >= pace : !any || doubtful || since >= interval);
        for (int side = 0; side < 2; ++side) {
            Track& t = tracks_[side];
            // Meta's tracker has no separate presence model (the pose network says whether there's a hand). We keep
            // MediaPipe's check as a second opinion, but ask it less often while UmeTrack is confident.
            int every = t.sigma > 0 && t.sigma < confident_sigma_ ? check_every_ * confident_check_factor_ : check_every_;
            if (check_every_ == 0 || !t.active || t.frames == 0 || t.frames - t.last_check_frame < every) continue;
            t.last_check_frame = t.frames;
            job->checks.push_back({side, t.gen, t.mp});
        }
        // Hand shape measurement: one hand per job, four times a second, until enough samples.
        if (shape_target_ > 0 && static_cast<int>(shape_.size()) < shape_target_ &&
            std::chrono::duration<double>(now - last_shape_).count() >= 0.25) {
            for (int k = 0; k < 2; ++k) {
                int side = (shape_turn_ + k) % 2;
                const Track& t = tracks_[side];
                if (!t.active || t.frames < 5 || t.guess) continue;
                job->measures.push_back({side, t.gen, t.mp});
                shape_turn_ = side + 1;
                last_shape_ = now;
                break;
            }
        }
        if (!job->search && job->checks.empty() && job->measures.empty()) return;
        if (job->search) last_search_ = now;
        job->in.head = in.head;
        job->in.head_valid = in.head_valid;
        job->world_from_head = world_from_head_;
        job->room = room_;
        for (const CameraFrame& f : in.frames) {
            job->pixels.emplace_back(f.data, f.data + static_cast<size_t>(f.stride) * f.height);
            CameraFrame c = f;
            c.data = job->pixels.back().data();
            job->in.frames.push_back(c);
        }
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
                std::vector<const CameraFrame*> img(cams_.size(), nullptr);
                for (size_t k = 0; k < cams_.size(); ++k)
                    for (auto& f : j->in.frames)
                        if (f.camera_index == cams_[k].index) img[k] = &f;
                auto t0 = Clock::now();
                std::vector<SourceCamera> wc = world_cams(j->world_from_head);
                for (auto& c : j->checks) c.presence = check_presence(c.mp, img, wc);
                for (auto& m : j->measures) m.ok = measure_shape(m.mp, img, wc, m.pts);
                j->check_ms = ms_since(t0);
            }
            return std::move(j);
        });
    }

    void start_track(int side, const std::array<Vec3, kMpJoints>& mp) {
        Track& t = tracks_[side];
        uint64_t gen = t.gen + 1;
        t = Track{};
        t.gen = gen;
        t.active = true;
        t.right = side == 1;
        t.wrist = wrist_from_mediapipe(skel_, mp, t.right);
        t.angles = skel_.neutral_angles();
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
    // True if a and b lie within dup_deg_ of each other as seen from any camera (a guessed find sits somewhere along
    // its camera's line of sight; only its distance is a guess).
    bool same_spot(const Vec3& a, const Vec3& b, const std::vector<SourceCamera>& wc) const {
        float lim = std::cos(dup_deg_ * 3.14159265f / 180.0f);
        for (const SourceCamera& c : wc) {
            Vec3 p = c.head_from_camera.apply(Vec3{0, 0, 0});
            if (dot(normalize(a - p, {0, 0, -1}), normalize(b - p, {0, 0, -1})) > lim) return true;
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

    void drop(int side, const char* why) {
        if (!tracks_[side].active) return;
        if (tracks_[side].frames > 0) {  // remember where this hand was, to recognize it when it's found again
            seen_pos_[side] = tracks_[side].mp[0];
            seen_at_[side] = Clock::now();
            seen_valid_[side] = true;
            if (!tracks_[side].guess && tracks_[side].frames >= 10) {  // a real hand, not a find being checked
                lost_pos_[side] = center_of(tracks_[side].mp);
                lost_at_[side] = Clock::now();
                lost_valid_[side] = true;
            }
        }
        tracks_[side].active = false;
        ++stats_.drops;
        last_drop_ = std::string(side ? "right" : "left") + ": " + why;
    }

    // Going from two camera views to one (or back) moves the network's answer a little: one view judges depth less
    // well (Minty: the hand jumps a tad). At that frame, keep the hand where it was heading and let the difference fade
    // out over view_ease_ms_. Jumps over 6 cm are real (a re-found hand) and are shown at once.
    void ease_view_change(Track& t, std::array<Vec3, kMpJoints>& w) {
        int views = static_cast<int>(t.crops.size());
        Vec3 c = center_of(w);
        if (view_ease_ms_ > 0 && views > 0) {
            if (t.last_views > 0 && views != t.last_views && t.out_ts && cur_ts_ > t.out_ts) {
                float dt = static_cast<float>(cur_ts_ - t.out_ts) * 1e-9f;
                Vec3 off = dt < 0.1f ? t.out_c + t.out_vel * dt - c : Vec3{};
                if (length(off) < 0.06f) {
                    t.view_off = off;
                    t.view_off_ts = cur_ts_;
                } else {
                    t.view_off_ts = 0;
                }
            }
            t.last_views = views;
        }
        Vec3 off{};
        if (t.view_off_ts) {
            float k = 1.0f - static_cast<float>(cur_ts_ - t.view_off_ts) * 1e-6f / view_ease_ms_;
            if (k > 0) off = t.view_off * (k * k);
            else t.view_off_ts = 0;
        }
        for (auto& q : w) q = q + off;
        t.out_c = c + off;
        t.out_vel = t.vel;
        t.out_ts = cur_ts_;
    }

    // Picks up to 2 cameras and builds their crops + pixels. False if no camera sees the hand well enough.
    bool place_crops(Track& t, const std::vector<const CameraFrame*>& img) {
        t.crops.clear();
        std::array<float, kJoints> zero{};
        // (seed points are in MediaPipe order; order doesn't matter for crops or visibility)
        bool emm = emm_on_ && emm_crops_ && !t.seeded && t.emm_n >= 2 && cur_ts_ > t.emm_ts;
        Mat4 wrist = t.wrist;
        std::array<Vec3, kLandmarks> predicted{};
        if (emm) {  // Meta's crop prior: where the motion model expects the hand now
            int k = emm_step(t, cur_ts_);
            wrist = t.emm_w[k];
            std::array<float, kJoints> a{};
            std::copy_n(t.emm_ja[k].begin(), 20, a.begin());
            predicted = skel_.skin(a, wrist);
            ++stats_.emm_crops;
        }
        const auto& current = emm ? predicted : t.seeded ? t.seed_points : t.landmarks_ume;
        std::vector<Vec3> pts(current.begin(), current.end());
        auto neutral = skel_.skin(skel_.neutral_angles(), wrist);
        auto open = skel_.skin(zero, wrist);
        pts.insert(pts.end(), neutral.begin(), neutral.end());
        pts.insert(pts.end(), open.begin(), open.end());
        // Fast hands: aim the crops where the hand will be (constant velocity since the last frame) and widen them,
        // so a quick move doesn't leave the hand outside its crop.
        float speed = 0, focal = 0.95f;
        if (emm) {  // already aimed by the prediction; still widen for fast hands
            float speed_now = length(t.vel);
            speed = speed_now;
            focal = 0.95f - 0.2f * std::clamp(speed_now / 1.0f, 0.0f, 1.0f);
        } else if (!t.seeded && t.pos_ts && cur_ts_ > t.pos_ts) {
            float dt = std::min(static_cast<float>(cur_ts_ - t.pos_ts) * 1e-9f, 0.1f);
            Vec3 ahead = t.vel * (dt * crop_lead_);
            for (auto& q : pts) q = q + ahead;
            speed = length(t.vel);
            focal = 0.95f - 0.2f * std::clamp(speed / 1.0f, 0.0f, 1.0f);
        }
        std::vector<Vec3> vis_pts(pts.begin(), pts.begin() + kLandmarks);
        // Rank cameras by how much of the hand they see.
        std::vector<std::pair<int, int>> ranked;  // (visible, camera)
        for (size_t k = 0; k < cams_.size(); ++k) {
            if (!img[k]) continue;
            int v = visible_points(fcams_[k], vis_pts.data(), kLandmarks);
            if (v >= min_visible_) ranked.push_back({v, static_cast<int>(k)});
        }
        std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.first > b.first; });
        if (ranked.size() > 2) ranked.resize(2);
        std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.second < b.second; });
        t.crop_cams.clear();
        for (auto& r : ranked) {
            CropCamera c;
            if (!make_crop(fcams_[r.second], pts.data(), static_cast<int>(pts.size()), t.right, up_world_, focal, c))
                continue;
            t.crops.push_back(c);
            t.crop_cams.push_back(r.second);
        }
        if (t.crops.empty()) return false;
        t.pixels.assign(t.crops.size() * kPx, 0.0f);
        for (size_t v = 0; v < t.crops.size(); ++v) {
            int k = t.crop_cams[v];
            warp_crop(fcams_[k], t.crops[v], img[k]->data, img[k]->stride, t.pixels.data() + v * kPx);
        }
        return true;
    }

    // Runs the 1- or 2-view network on the given hands (batched) and updates them.
    void run_net(int vi, const std::vector<int>& sides) {
        int V = vi + 1;
        int64_t B = static_cast<int64_t>(sides.size());
        Tensor images{"images", {B, V, kCropSize, kCropSize}, {}}, xf_view{"xf_view", {B, V, 4, 4}, {}},
            xf_canon{"xf_canon", {B, 4, 4}, {}}, mem_in{"mem_in", {B, 18, mem_hw(), mem_hw()}, {}}, xf_mem{"xf_mem", {B, 4, 4}, {}},
            axes{"skel_axes", {B, 22, 3}, {}}, rest{"skel_rest", {B, 22, 3}, {}};
        std::vector<Mat4> cam0(sides.size());
        for (size_t b = 0; b < sides.size(); ++b) {
            Track& t = tracks_[sides[b]];
            images.data.insert(images.data.end(), t.pixels.begin(), t.pixels.end());
            std::vector<Mat4> S(V), E(V);
            for (int v = 0; v < V; ++v) {
                S[v] = Mat4::scale(1, 1, t.crops[v].f / 200.0);
                E[v] = t.crops[v].world_to_eye;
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
        Tensor ja{"joint_angles", {}, {}}, wp{"wrist_pts", {}, {}}, sg{"sigmas", {}, {}}, mo{"mem_out", {}, {}},
            he{"hand_existence", {}, {}};
        std::vector<Tensor*> ins = {&images, &xf_view, &mem_in, &xf_mem, &axes, &rest};
        if (V == 2) ins.insert(ins.begin() + 2, &xf_canon);
        save_calibration(V, ins);
        Tensor mvf{"mv_img_features", {}, {}};
        std::vector<Tensor*> outs = {&ja, &wp, &sg, &mo};
        if (has_existence_) outs.push_back(&he);
        if (mg_.loaded()) outs.push_back(&mvf);
        std::string err;
        if (!net_[vi].run(ins, outs, err) || ja.data.size() < sides.size() * 20 || wp.data.size() < sides.size() * 21) {
            if (err != last_err_) std::fprintf(stderr, "fht-trackerd: umetrack: %s\n", err.c_str());
            last_err_ = err;
            for (int s : sides) drop(s, "network error");
            return;
        }
        maybe_check(vi, ins, ja, wp, sides.size());
        for (size_t b = 0; b < sides.size(); ++b) {
            Track& t = tracks_[sides[b]];
            for (int j = 0; j < 20; ++j) t.angles[j] = ja.data[b * 20 + j];
            t.angles[20] = t.angles[21] = 0;
            Vec3 pts[7];
            for (int i = 0; i < 7; ++i)
                pts[i] = {wp.data[b * 21 + i * 3], wp.data[b * 21 + i * 3 + 1], wp.data[b * 21 + i * 3 + 2]};
            t.wrist = cam0[b].inverse() * procrustes(skel_.wrist_rigid_points.data(), pts, 7);
            t.mem.assign(mo.data.begin() + b * mem_size_, mo.data.begin() + (b + 1) * mem_size_);
            t.existence = has_existence_ && he.data.size() > b ? he.data[b] : 1.0f;
            if (mg_.loaded() && mvf.data.size() >= (b + 1) * MicroGestures::kFeatures) {
                std::copy_n(mvf.data.begin() + b * MicroGestures::kFeatures, MicroGestures::kFeatures, t.mv.begin());
                t.mv_fresh = true;
            }
            t.prev_cam0 = cam0[b];
            t.has_mem = true;
            t.seeded = false;
            t.landmarks_ume = skel_.skin(t.angles, t.wrist);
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
            for (int i = 0; i < 21 && b * 21 + i < sg.data.size(); ++i) sigma += sg.data[b * 21 + i];
            t.sigma = sigma / 21;
            // Unsure: high landmark uncertainty, or (Meta's model) a low hand existence score, Meta's own gate.
            bool unsure = t.sigma > doubt_sigma_ || t.existence < existence_min_;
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
    }

    // UmeTrack's sizing head on this frame's two-view crops: one sample per hand. The skeleton follows the median.
    // Hand sizing runs beside the tracking (it used to add its run to every 4th tracking frame for the first minute
    // or so: ~85 hitches / 10 s in the pacing log after each start, Minty 2026-11-22). Takes this frame's inputs; the
    // result is used at a later frame. Skipped while the previous one is still running.
    void measure_size(const Tensor& images, const Tensor& xf_view, const Tensor& xf_canon, const Tensor& mem_in,
                      const Tensor& xf_mem) {
        collect_size();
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
        skel_ = generic_.scaled(median).with_digits(digits_);
        if (n >= first) {
            float lm = 0;
            std::array<float, kJoints> zero{};
            auto open = skel_.skin(zero, Mat4{});
            lm = distance(open[5], open[2]);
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
        skel_ = generic_.scaled(scale_).with_digits(digits_);
        std::fprintf(stderr, "fht-trackerd: umetrack: hand shape applied: size %.2f x generic (%s), digits: %s\n", scale_,
                     auto_scale_ ? "from the measurement" : "umetrack_hand_scale, unchanged",
                     !shape_digits_ ? "Meta's proportions (hand_shape_auto = size)" : changed.empty() ? "unchanged" : changed.c_str());
    }

    // MediaPipe landmark model on the camera that sees the hand best: presence 0-1, or -1 if it couldn't run.
    // MediaPipe landmark model on the camera that sees the hand best, then (if it says "no hand") the second best:
    // highest presence 0-1, or -1 if it couldn't run.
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
        for (size_t r = 0; r < ranked.size() && r < 2; ++r) {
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
            if (lm.valid) best = std::max(best, lm.presence);
            if (best >= min_presence_) break;
        }
        return best;
    }

    void debug_dump(const std::vector<const CameraFrame*>& img) {
        (void)img;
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
                std::vector<uint8_t> px(kPx);
                for (int i = 0; i < kPx; ++i)
                    px[i] = static_cast<uint8_t>(std::clamp(t.pixels[v * kPx + i] * 200.0f, 0.0f, 200.0f));
                // The predicted joints (this frame's output) as white dots.
                for (const Vec3& p : t.landmarks_ume) {
                    Vec3 e = t.crops[v].world_to_eye.apply(p);
                    if (e.z <= 0) continue;
                    int x = static_cast<int>(std::lround(t.crops[v].f * e.x / e.z + t.crops[v].c));
                    int y = static_cast<int>(std::lround(t.crops[v].f * e.y / e.z + t.crops[v].c));
                    if (x >= 0 && y >= 0 && x < kCropSize && y < kCropSize) px[y * kCropSize + x] = 255;
                }
                std::string path = debug_dir_ + "/ume_" + stamp + (s ? "_right_" : "_left_") + names_[t.crop_cams[v]] + ".png";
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
                bool used = std::find(t.crop_cams.begin(), t.crop_cams.end(), static_cast<int>(k)) != t.crop_cams.end();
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
        if (calib_dir_.empty() || calib_saved_ >= calib_max_) return;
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
            for (int k : t.crop_cams) cams += (cams.empty() ? "" : "+") + names_[k];
            Vec3 w = to_head(t.mp)[0];
            char exs[24] = "";
            if (has_existence_) std::snprintf(exs, sizeof(exs), " exists %.2f", t.existence);
            std::snprintf(b, sizeof(b), " %s [%s] wrist (%+.2f %+.2f %+.2f) thumb-index %.0f mm check %.2f unc %.3f%s |",
                          s ? "right" : "left", cams.c_str(), w.x, w.y, w.z, distance(t.mp[4], t.mp[8]) * 1000,
                          t.last_presence, t.sigma, exs);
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
                      (stats_.hidden_dropped ? ", " + std::to_string(stats_.hidden_dropped) + " dropped after being unsure too long" : std::string()))
                         .c_str(),
                     stats_.drops, last_drop_.empty() ? "" : " (last: ", last_drop_.empty() ? "" : (last_drop_ + ")").c_str(),
                     stats_.bridged ? (", gaps bridged " + std::to_string(stats_.bridged) + " frames").c_str() : "",
                     stats_.hidden ? (", hidden while unsure " + std::to_string(stats_.hidden) + " frames").c_str() : "",
                     (std::string(stats_.out_of_reach ? ", ignored out of reach " + std::to_string(stats_.out_of_reach) : "") +
                      (stats_.near_controller ? ", " + std::to_string(stats_.near_controller) + " finds next to a held controller skipped" : "") +
                      (stats_.strayed ? ", " + std::to_string(stats_.strayed) + " strayed hands moved back to where MediaPipe sees them" : "") +
                      (stats_.rest_skipped ? ", " + std::to_string(stats_.rest_skipped) + " finds at a recent non-hand spot skipped" : "") +
                      (stats_.half_skipped || stats_.low_skipped || stats_.mid_skipped
                           ? ", network skipped on " +
                                 std::to_string(100 * (stats_.half_skipped + stats_.low_skipped + stats_.mid_skipped) /
                                                std::max(1, stats_.hand_frames)) +
                                 "% of hand frames (steady " + std::to_string(stats_.half_skipped) + ", moving slowly " +
                                 std::to_string(stats_.mid_skipped) + ", resting low " + std::to_string(stats_.low_skipped) +
                                 (max_skips_ > 1 ? ", more than one in a row " + std::to_string(stats_.second_skipped) : std::string()) + ")"
                           : ""))
                         .c_str());
        if (emm_on_ && stats_.emm_runs)
            std::fprintf(stderr, "fht-trackerd: umetrack: motion model: %.2f ms per run x%d, crops aimed %d, gaps bridged %d, "
                         "look-aheads sent %d, half-rate frames filled %d; look-ahead off by %.1f mm at the wrist (%.0f max), "
                         "%.1f at the index tip\n",
                         stats_.emm_ms / stats_.emm_runs, stats_.emm_runs, stats_.emm_crops, stats_.emm_bridged, stats_.emm_ahead,
                         stats_.emm_filled, stats_.ahead_err_n ? stats_.ahead_err / stats_.ahead_err_n : 0.0,
                         stats_.ahead_err_max, stats_.ahead_err_n ? stats_.ahead_tip_err / stats_.ahead_err_n : 0.0);
        if (emm_on_ && stats_.ahead2_err_n) {
            auto avg = [](double sum, int n) { return n ? sum / n : 0.0; };
            std::fprintf(stderr, "fht-trackerd: umetrack: motion model, two frames ahead (measured only): off by %.1f mm at the "
                         "wrist (%.0f max), %.1f at the index tip, x%d; steady hand: one ahead %.1f mm (x%d), two ahead %.1f "
                         "(%.0f max, x%d)\n",
                         avg(stats_.ahead2_err, stats_.ahead2_err_n), stats_.ahead2_err_max,
                         avg(stats_.ahead2_tip_err, stats_.ahead2_err_n), stats_.ahead2_err_n,
                         avg(stats_.ahead_steady, stats_.ahead_steady_n), stats_.ahead_steady_n,
                         avg(stats_.ahead2_steady, stats_.ahead2_steady_n), stats_.ahead2_steady_max, stats_.ahead2_steady_n);
        }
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
        if (stats_.net_frames)
            std::fprintf(stderr, "fht-trackerd: umetrack: the cameras a hand was seen with changed on %d%% of network runs (x%d)\n",
                         100 * stats_.cam_changes / stats_.net_frames, stats_.net_frames);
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
        double where_ms[3] = {0, 0, 0};  // search time by where it ran: fast cores, slow cores, both
        int where_n[3] = {0, 0, 0};
        int guesses_kept = 0, guesses_rejected = 0;
        int emm_bridged = 0, emm_crops = 0, emm_runs = 0, emm_ahead = 0, emm_filled = 0, ahead_err_n = 0;
        double ahead_err = 0, ahead_err_max = 0, ahead_tip_err = 0;
        double ahead2_err = 0, ahead2_err_max = 0, ahead2_tip_err = 0, ahead_steady = 0, ahead2_steady = 0, ahead2_steady_max = 0;
        int ahead2_err_n = 0, ahead_steady_n = 0, ahead2_steady_n = 0, second_skipped = 0, mid_skipped = 0;
        double emm_ms = 0;
        int frames = 0, checks = 0, searches = 0, seeds = 0, drops = 0, relabels = 0, refound = 0, bridged = 0, hidden = 0,
            out_of_reach = 0, dupes = 0, hidden_dropped = 0, half_skipped = 0, low_skipped = 0, hand_frames = 0, near_controller = 0, strayed = 0,
            rest_skipped = 0, net_frames = 0, cam_changes = 0;
    } stats_;

    HandSkeleton skel_, generic_;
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
    std::vector<SourceCamera> cams_;   // head-from-camera (factory calibration)
    std::vector<SourceCamera> fcams_;  // this frame: world-from-camera (= cams_ when head-relative)
    Pose world_from_head_{};
    Vec3 up_world_{0, 1, 0};
    bool room_ = false;
    std::vector<std::string> names_;
    Track tracks_[2];
    int64_t last_ns_[2] = {0, 0};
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
    Clock::time_point last_fast_[2]{};  // last time a held controller's rest cleared rest spots (once per 5 s)
    double search_interval_ms_ = 250;
    double idle_after_s_ = 5, idle_search_ms_ = 100, held_search_ms_ = 500;
    uint8_t paused_ = 0;  // sides holding a controller (BackendInput::paused)
    uint8_t ctl_valid_ = 0;  // ... and where those controllers are (tracking space), when known
    Vec3 ctl_[2]{};
    bool half_rate_ = false;
    float low_hand_m_ = 0.40f, low_thumb_mm_ = 30.0f;
    float half_speed_ = 0.10f, half_finger_ = 0.003f;
    // Frame interval and what follows from it: the half-rate finger limit is per frame (set for 30 a second), so it
    // shrinks with faster frames; in fast camera mode a steady hand may skip several frames in a row.
    float frame_dt_ = 0, fast_steady_ms_ = 33.0f, finger_scale_ = 1.0f, mid_speed_ = 0.30f;
    int max_skips_ = 1;
    bool fast_logged_ = false;
    void update_steady_skips() {
        bool fast = frame_dt_ > 0 && frame_dt_ < 0.025f;
        finger_scale_ = fast ? std::clamp(frame_dt_ / 0.0333f, 0.25f, 1.0f) : 1.0f;
        int base = third_rate_ ? 2 : 1;
        int m = base;
        if (fast && emm_on_ && emm_fill_ && fast_steady_ms_ > 0)
            m = std::clamp(static_cast<int>(std::lround(fast_steady_ms_ * 0.001f / frame_dt_)) - 1, 1, 5);
        if (m != max_skips_ || fast != fast_logged_) {
            if (fast && m > 1)
                std::fprintf(stderr, "fht-trackerd: umetrack: fast camera mode (a frame every %.1f ms): a steady hand gets "
                             "a real frame every %d (about every %.0f ms), the motion model fills the rest "
                             "(umetrack_fast_steady_ms)\n", frame_dt_ * 1000, m + 1, frame_dt_ * 1000 * (m + 1));
            else if (fast_logged_ && !fast)
                std::fprintf(stderr, "fht-trackerd: umetrack: normal camera rate again (a frame every %.1f ms)\n", frame_dt_ * 1000);
            max_skips_ = m;
            fast_logged_ = fast;
        }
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
    OrtSession emm_;
    bool emm_on_ = false, emm_bridge_ = true, emm_crops_ = true, emm_ahead_ = true, emm_fill_ = true, third_rate_ = false;

    // Which predicted step (0-5 = 1-6 frames ahead) is closest to `ts`.
    static int emm_step(const Track& t, int64_t ts) { return emm_step_from(t.emm_ts, t.emm_dt, ts); }
    static int emm_step_from(int64_t run_ts, float dt, int64_t ts) {
        float k = static_cast<float>(ts - run_ts) * 1e-9f / std::max(dt, 0.005f);
        return std::clamp(static_cast<int>(std::lround(k)) - 1, 0, 5);
    }

    // A skipped frame's prediction: the last run's, or on a second skip in a row the run on the last real frame (two
    // frames ahead, as measured), not the last run, which was fed a prediction itself.
    void fill_pred(const Track& t, int64_t ts, std::array<float, kJoints>& a, Mat4& w) const {
        const bool from_real = t.skip_run >= 2 && !t.emm_real && t.emm_real_old && t.emm_ts_old && ts > t.emm_ts_old;
        int k = from_real ? emm_step_from(t.emm_ts_old, t.emm_dt, ts) : emm_step(t, ts);
        std::copy_n((from_real ? t.emm_ja_old[k] : t.emm_ja[k]).begin(), 20, a.begin());
        w = from_real ? t.emm_w_old[k] : t.emm_w[k];
    }

    // Before a second skip in a row: does the prediction for this frame keep the hand under the half-rate limits
    // (speed and finger movement, per frame) since the last real frame?
    bool emm_still(Track& t) {
        if (!t.emm_real_old || !t.emm_ts_old || cur_ts_ <= t.emm_ts_old || !t.good_ts || cur_ts_ <= t.good_ts) return false;
        std::array<float, kJoints> a{};
        Mat4 w;
        int saved = t.skip_run;
        t.skip_run = 2;  // as fill_pred will see it
        fill_pred(t, cur_ts_, a, w);
        t.skip_run = saved;
        std::array<Vec3, kMpJoints> p = to_mediapipe_order(skel_.skin(a, w), skel_.thumb_base(w));
        float dt = static_cast<float>(cur_ts_ - t.good_ts) * 1e-9f;
        if (dt > 0.2f || distance(p[0], t.mp[0]) / dt >= half_speed_) return false;
        float frames = std::max(1.0f, dt / std::max(t.emm_dt, 0.005f));
        for (int j = 1; j < kMpJoints; ++j)
            if (distance(p[j] - p[0], t.mp[j] - t.mp[0]) / frames >= half_finger_ * finger_scale_) return false;
        return true;
    }

    // The motion model's predicted hand at `ts` (world frame, MediaPipe order).
    std::array<Vec3, kMpJoints> emm_mp(const Track& t, int64_t ts) const {
        int k = emm_step(t, ts);
        std::array<float, kJoints> a{};
        std::copy_n(t.emm_ja[k].begin(), 20, a.begin());
        return to_mediapipe_order(skel_.skin(a, t.emm_w[k]), skel_.thumb_base(t.emm_w[k]));
    }

    // Meta's External Motion Model: from each confident hand's last two frames (20 joint angles + wrist transform, mm)
    // predict its next 6 frames; the GRU state carries over per hand and starts from zero for a new hand.
    void run_emm() {
        bool upd[2];
        bool any = false;
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            upd[s] = t.active && t.frames > 0 && (t.good_ts == cur_ts_ || (t.skip && emm_fill_ && t.emm_n >= 2));
            any |= upd[s];
        }
        if (!any) return;
        // This frame's input: the network's result, or on a skipped frame the prediction made for it last frame.
        std::array<float, kJoints> cur_a[2]{};
        Mat4 cur_w[2];
        for (int s = 0; s < 2; ++s) {
            Track& t = tracks_[s];
            if (!upd[s]) continue;
            if (t.good_ts == cur_ts_) {
                std::copy_n(t.angles.begin(), 20, cur_a[s].begin());
                cur_w[s] = t.wrist;
            } else {
                fill_pred(t, cur_ts_, cur_a[s], cur_w[s]);
                t.fill_mp = to_mediapipe_order(skel_.skin(cur_a[s], cur_w[s]), skel_.thumb_base(cur_w[s]));
                t.fill_ok = true;
            }
        }
        Tensor ja{"joint_angles", {2, 2, 20}, std::vector<float>(80, 0.0f)};
        Tensor wr{"wrist", {2, 2, 4, 4}, std::vector<float>(64, 0.0f)};
        Tensor hd{"hidden", {1, 2, 256}, std::vector<float>(512, 0.0f)};
        auto put_wrist = [&](int time, int s, const Mat4& m) {
            float* w = &wr.data[(time * 2 + s) * 16];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) w[r * 4 + c] = static_cast<float>(m.m[r][c] * (c == 3 && r < 3 ? 1000.0 : 1.0));
        };
        for (int s = 0; s < 2; ++s) {
            const Track& t = tracks_[s];
            if (!upd[s]) {
                for (int time = 0; time < 2; ++time) put_wrist(time, s, Mat4{});
                continue;
            }
            for (int j = 0; j < 20; ++j) {
                ja.data[(0 * 2 + s) * 20 + j] = t.emm_n > 0 ? t.emm_ja_prev[j] : cur_a[s][j];
                ja.data[(1 * 2 + s) * 20 + j] = cur_a[s][j];
            }
            put_wrist(0, s, t.emm_n > 0 ? t.emm_w_prev : cur_w[s]);
            put_wrist(1, s, cur_w[s]);
            std::copy(t.emm_h.begin(), t.emm_h.end(), hd.data.begin() + s * 256);
        }
        Tensor a{"angles", {}, {}}, tr{"translation", {}, {}}, rot{"rotation", {}, {}}, h2{"hidden_out", {}, {}};
        std::vector<Tensor*> ins = {&ja, &wr, &hd}, outs = {&a, &tr, &rot, &h2};
        std::string err;
        auto t0 = Clock::now();
        if (!emm_.run(ins, outs, err) || a.data.size() < 240 || tr.data.size() < 36 || rot.data.size() < 108 ||
            h2.data.size() < 512) {
            if (err != last_err_) std::fprintf(stderr, "fht-trackerd: umetrack: motion model: %s\n", err.c_str());
            last_err_ = err;
            return;
        }
        stats_.emm_ms += ms_since(t0);
        ++stats_.emm_runs;
        for (int s = 0; s < 2; ++s) {
            if (!upd[s]) continue;
            Track& t = tracks_[s];
            t.emm_ja_old = t.emm_ja;
            t.emm_w_old = t.emm_w;
            t.emm_ts_old = t.emm_ts;
            t.emm_real_old = t.emm_real;
            t.emm_real = !t.fill_ok;
            for (int k = 0; k < 6; ++k) {
                int i = k * 2 + s;
                std::copy_n(a.data.begin() + i * 20, 20, t.emm_ja[k].begin());
                Mat4 w;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) w.m[r][c] = rot.data[i * 9 + r * 3 + c];
                    w.m[r][3] = tr.data[i * 3 + r] * 0.001;
                }
                t.emm_w[k] = w;
            }
            std::copy_n(h2.data.begin() + s * 256, 256, t.emm_h.begin());
            if (t.emm_ts && cur_ts_ > t.emm_ts) {
                float dt = static_cast<float>(cur_ts_ - t.emm_ts) * 1e-9f;
                if (dt < 0.2f) t.emm_dt += 0.2f * (dt - t.emm_dt);
            }
            t.emm_ts = cur_ts_;
            std::copy_n(cur_a[s].begin(), 20, t.emm_ja_prev.begin());
            t.emm_w_prev = cur_w[s];
            if (!t.fill_ok) t.emm_n = std::min(t.emm_n + 1, 5);
        }
    }
    int gesture_[2] = {0, 0};  // this frame's microgesture per side, for the output
    float existence_min_ = 0.5f;
    int mem_hw_ = 6;
    int64_t mem_hw() const { return mem_hw_; }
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
    int calib_every_ = 6, calib_max_ = 600, calib_saved_ = 0, calib_tick_ = 0;
    Clock::time_point last_still_{};
    Clock::time_point last_report_ = Clock::now(), last_debug_{};
};

}  // namespace

std::unique_ptr<Backend> make_umetrack_backend() { return std::make_unique<UmeTrackBackend>(); }

}  // namespace fht
