// "mediapipe" backend: MediaPipe palm detection + 21 landmarks in every tracking camera, fused into 3D hands in the
// head frame (one camera: metric hand shape placed along the rays; two or more: triangulated). docs/BACKEND_CHOICE.md.
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <iterator>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <future>
#include <memory>

#include "backends/backend.h"
#include "backends/hand_visibility.h"
#include "backends/mediapipe/hand_fusion.h"
#include "backends/mediapipe/meta_det.h"
#include "backends/mediapipe/mp_hands.h"
#include "backends/mediapipe/search_cadence.h"
#include "common/png_writer.h"
#include "gestures/one_euro.h"

namespace fht {

namespace {

using namespace mediapipe;
using Clock = std::chrono::steady_clock;

struct Track {
    bool active = false;
    bool seeded = false;  // placed from the 3D hand seen by other cameras; confirm with the landmark model
    HandRect rect;
    HandLandmarks lm;
};

// Search by zones (mediapipe_search_zones). The whole image shrinks a hand resting on a keyboard or a
// HOTAS, or far away, below what the palm detector finds; square zones of it keep it big enough. Each search looks at
// one zone of the camera's image at one quarter turn, walking a fixed order per camera.
//   1: every third search is the whole image (turned a quarter more each time, as upstream), the others walk
//      kZones*_v1 (learned on the hands a whole-image search missed in one recording).
//   2: walk kZones*_v2 only (learned on every hand of two 2-minute Frame recordings: keyboard, mouse, HOTAS, near,
//      far, fast; learned on one recording, the first 8 steps found 78-85% of the other's hands, against 61-74%
//      for order 1).
// Zones: 0 whole image, 1-9 half-size tiles (3x3, row-major), 10-13 quadrants of 0.6 (TL, BL, TR, BR), 14-22
// third-size tiles (3x3).
struct ZoneStep {
    int region, turns;
};
constexpr ZoneStep kZonesSlamLeft_v1[] = {{1, 1}, {20, 3}, {18, 2}, {7, 3}, {14, 2}, {20, 0},
                                          {5, 1}, {3, 3},  {2, 3},  {14, 0}, {19, 1}, {1, 3}};
constexpr ZoneStep kZonesSlamRight_v1[] = {{19, 3}, {22, 0}, {5, 2}, {6, 0}, {17, 2}, {12, 1},
                                           {18, 2}, {22, 1}, {5, 0}, {6, 2}, {18, 0}, {16, 3}};
constexpr ZoneStep kZonesSlamLeft_v2[] = {{7, 0}, {5, 0}, {20, 0}, {18, 3}, {8, 3}, {1, 3}, {11, 1}, {7, 2}, {14, 2}, {3, 1}, {4, 3}, {18, 0}, {21, 0}, {7, 1}, {15, 3}, {17, 2}, {20, 2}, {0, 1}};
constexpr ZoneStep kZonesSlamRight_v2[] = {{18, 1}, {6, 2}, {8, 0}, {22, 1}, {9, 1}, {5, 0}, {19, 2}, {3, 3}, {18, 0}, {15, 3}, {10, 1}, {6, 0}, {5, 2}, {22, 3}, {8, 3}, {2, 0}, {15, 0}, {10, 0}, {0, 0}};

// Test only (checking order 2 on a recording it wasn't learned on): 3 = learned on recording 1, 4 = on recording 2.
constexpr ZoneStep kZonesSlamLeft_r1[] = {{7, 0}, {5, 0}, {20, 0}, {18, 3}, {8, 3}, {1, 3}, {7, 1}, {14, 2}, {18, 0}, {4, 3}, {20, 3}, {11, 1}, {21, 0}, {0, 1}, {3, 1}, {2, 3}, {5, 2}, {8, 0}};
constexpr ZoneStep kZonesSlamRight_r1[] = {{18, 1}, {6, 0}, {8, 0}, {22, 1}, {12, 3}, {19, 3}, {5, 0}, {2, 0}, {9, 2}, {10, 0}, {3, 0}, {18, 0}, {22, 3}, {8, 2}, {6, 2}, {15, 3}, {10, 1}, {17, 2}};
constexpr ZoneStep kZonesSlamLeft_r2[] = {{7, 0}, {5, 1}, {18, 3}, {11, 1}, {7, 2}, {20, 0}, {8, 3}, {1, 2}, {3, 1}, {14, 2}, {17, 2}, {15, 1}, {21, 0}, {4, 2}, {10, 2}, {7, 1}, {3, 3}, {6, 1}};
constexpr ZoneStep kZonesSlamRight_r2[] = {{18, 0}, {8, 0}, {9, 1}, {6, 2}, {22, 1}, {19, 2}, {2, 0}, {15, 3}, {18, 1}, {9, 3}, {5, 2}, {15, 0}, {8, 3}, {12, 0}, {11, 2}, {22, 2}, {19, 1}, {21, 1}};

bool zone_region(int id, float W, float H, HandModels::Region& r) {
    const float L = std::max(W, H);
    if (id == 0) {
        r.cx = W / 2, r.cy = H / 2, r.side = L;
    } else if (id >= 1 && id <= 9) {
        r.cx = ((id - 1) % 3 + 1) * W / 4, r.cy = ((id - 1) / 3 + 1) * H / 4, r.side = L / 2;
    } else if (id >= 10 && id <= 13) {
        r.cx = (id <= 11 ? 0.3f : 0.7f) * W, r.cy = ((id - 10) % 2 ? 0.7f : 0.3f) * H, r.side = 0.6f * L;
    } else if (id >= 14 && id <= 22) {
        r.cx = ((id - 14) % 3 + 0.5f) * W / 3, r.cy = ((id - 14) / 3 + 0.5f) * H / 3, r.side = L / 3;
    } else {
        return false;
    }
    return true;
}

struct Cam {
    int index = -1;  // rig index
    std::string name;
    KB4 kb4;
    Pose head_from_camera;
    HandModels models;
    std::shared_ptr<MetaDetector> meta;  // one instance for the batched cameras, otherwise one per searching camera
    MetaDetector::Feed feed;
    Track tracks[2];
    int turn = 0;
    SearchCadence cadence;
    int search_step = 0;  // mediapipe_search_zones
    // stats since the last log line
    double detect_ms = 0, landmark_ms = 0;
    int detect_runs = 0, landmark_runs = 0, seeds = 0;
    bool search = true;  // runs the palm finder (else only follows hands found by other cameras)
    // This frame's finds from the shared detector pass (all searching cameras in one run of Meta's detector).
    bool batched = false;
    std::vector<MetaDetector::Found> batch_finds;
    // Finds the landmark model said weren't hands, remembered while the head stays put (Meta's false-positive
    // memory): the same spot isn't checked again every search.
    struct FalseFind {
        HandRect r;
        Vec3 head;
        Clock::time_point at;
    };
    std::vector<FalseFind> false_finds;
    int false_skipped = 0;
};

struct SearchViews {
    std::vector<CameraHand> hands;
    std::vector<CameraHand> detector_fallbacks;
};

class MediaPipeBackend : public Backend {
public:
    std::string name() const override { return "mediapipe"; }

    bool init(const CameraRig& rig, const Config& cfg, std::string& error) override {
        std::string dir = cfg.get_path("mediapipe_models", "~/.local/share/frame-hand-tracking/models/mediapipe");
        int threads = cfg.get_int("mediapipe_threads_per_camera", 1);
        bool lite = cfg.get_string("mediapipe_model", "lite") != "full";
        std::string search = cfg.get_string("mediapipe_search_cameras", "slam_left,slam_right");
        detect_per_frame_ = std::max(1, cfg.get_int("mediapipe_detect_cameras_per_frame", 1));
        min_palm_ = static_cast<float>(cfg.get_double("mediapipe_min_palm", 0.25));
        search_zones_ = cfg.get_int("mediapipe_search_zones", 0);  // 0 off, 1, 2
        min_presence_ = static_cast<float>(cfg.get_double("mediapipe_min_presence", 0.5));
        keep_presence_ = static_cast<float>(cfg.get_double("mediapipe_keep_presence", 0.4));
        detect_every_ = std::max(1, cfg.get_int("mediapipe_detect_every_n_when_tracking", 3));
        idle_after_s_ = cfg.get_double("idle_search_after_s", 5);
        idle_search_ms_ = cfg.get_double("idle_search_ms", 100);
        held_search_ms_ = cfg.get_double("idle_search_held_ms", 500);
        std::string only = cfg.get_string("mediapipe_cameras", "all");
        debug_dir_ = cfg.get_path("mediapipe_debug_dir", "");
        debug_every_s_ = cfg.get_double("mediapipe_debug_every_s", 3.0);
        // Finding new hands: MediaPipe's palm detector, plus Meta's hand detector (DET_V81) if its model is installed.
        // On the recording the two together found 59% of hands vs 50% for the palm detector alone (Meta's finds
        // alone: 28%, because it gives no hand direction). The landmark model confirms and places each find.
        std::string root = cfg.get_path("models_dir", "~/.local/share/frame-hand-tracking/models");
        std::string meta_path = cfg.get_path("mediapipe_meta_detector_model", root + "/umetrack/det_v81_int8.onnx");
        std::string finder = cfg.get_string("mediapipe_hand_finder", "auto");  // auto (both) | meta | palm
        bool use_meta = finder != "palm" && access(meta_path.c_str(), R_OK) == 0;
        if (finder == "meta" && !use_meta)
            std::fprintf(stderr, "fht-trackerd: mediapipe: mediapipe_hand_finder = meta but %s isn't there; using the palm detector\n",
                         meta_path.c_str());
        min_meta_ = static_cast<float>(cfg.get_double("mediapipe_meta_detector_min_score", 0.6));  // Meta's own cut
        // Batch the two cameras in one pair, alternating pairs when all four can search.
        meta_batch_ = cfg.get_bool("mediapipe_meta_detector_batch", true);
        // Remember finds that turned out not to be hands for this long while the head stays within 5 cm (0 = off).
        // Off by default since 2026-11-26: it kept skipping a real hand that one check had rejected, so a lost hand
        // was slow to come back (Minty). A new key, so configs copied from older examples (which set
        // mediapipe_false_find_memory_s = 5) get it off too; the old key is read and ignored.
        false_find_s_ = cfg.get_double("mediapipe_false_find_s", 0.0);
        if (cfg.has("mediapipe_false_find_memory_s") && !cfg.has("mediapipe_false_find_s") &&
            cfg.get_double("mediapipe_false_find_memory_s", 0) > 0)
            std::fprintf(stderr, "fht-trackerd: mediapipe: mediapipe_false_find_memory_s is no longer used (the "
                                 "false-find memory is off by default; mediapipe_false_find_s turns it on)\n");
        int meta_cams = 0;
        const bool direct = cfg.get_bool("mediapipe_meta_direct", false);
        const bool share_detector = meta_batch_ && (finder == "meta" || direct);
        std::shared_ptr<MetaDetector> shared_detector;
        // Its per-camera convolutions in ncnn like the tracking network's (umetrack_backbone, split_net.h).
        std::string det_backbone = cfg.get_string("umetrack_backbone", "ncnn_int8"), det_how;
        int det_check = std::max(0, cfg.get_int("umetrack_backbone_check", 0));
        bool logged_engine = false;
        for (size_t i = 0; i < rig.cameras.size(); ++i) {
            const CameraCalibration& c = rig.cameras[i];
            if (!c.calibrated) continue;
            if (only != "all" && only.find(c.name) == std::string::npos) continue;
            visibility_.cameras.push_back(c);
            auto cam = std::make_unique<Cam>();
            cam->index = static_cast<int>(i);
            cam->name = c.name;
            cam->kb4 = c.kb4;
            cam->head_from_camera = c.head_from_camera;
            cam->search = search == "all" || search.find(c.name) != std::string::npos;
            if (!cam->models.load(dir, lite, threads, error, cfg.get_string("mediapipe_engine", "ncnn"))) {
                error += " (models are installed into " + dir + ")";
                return false;
            }
            if (!logged_engine) {
                std::fprintf(stderr, "fht-trackerd: mediapipe: palm detector and landmarks in %s\n",
                             cam->models.engine_note().c_str());
                logged_engine = true;
            }
            if (cam->search && use_meta) {
                auto detector = shared_detector ? shared_detector : std::make_shared<MetaDetector>();
                std::string e;
                if (detector->loaded() || detector->load(meta_path, threads, det_backbone, det_check, det_how, e)) {
                    cam->meta = std::move(detector);
                    if (share_detector) shared_detector = cam->meta;
                    cam->feed = MetaDetector::feed_for(c.name);
                    ++meta_cams;
                } else {
                    std::fprintf(stderr, "fht-trackerd: mediapipe: Meta's hand detector didn't load (%s); %s uses the palm detector\n",
                                 e.c_str(), c.name.c_str());
                }
            }
            cams_.push_back(std::move(cam));
        }
        if (cams_.empty()) {
            error = "no calibrated cameras";
            return false;
        }
        if (!debug_dir_.empty()) mkdir(debug_dir_.c_str(), 0755);
        // Set by the UmeTrack backend when it runs Meta's tracking model: Meta's finds go straight to it as guessed
        // hands (no landmark check here), as in Meta's own runtime; its hand-existence score is the check.
        meta_direct_ = meta_cams && direct;
        meta_only_ = meta_cams && (finder == "meta" || meta_direct_);
        std::fprintf(stderr, "fht-trackerd: mediapipe: new hands found by %s%s%s\n",
                     !meta_cams ? "the MediaPipe palm detector"
                     : meta_direct_ ? "Meta's hand detector (DET_V81), straight to Meta's tracking model"
                     : meta_only_ ? "Meta's hand detector (DET_V81) only"
                                  : "the MediaPipe palm detector plus Meta's hand detector (DET_V81)",
                     meta_cams ? "; the detector runs in " : "", meta_cams ? det_how.c_str() : "");
        last_log_ = last_debug_ = Clock::now();
        return true;
    }

    BackendOutput process(const BackendInput& in) override {
        // Idle (power): no hand for idle_search_after_s -> look only every idle_search_ms.
        bool searching_now = true;
        {
            auto now = Clock::now();
            bool any = false;
            for (auto& c : cams_) any = any || c->tracks[0].active || c->tracks[1].active;
            if (any) last_hand_ = now;
            // A controller moving in a hand: look only every idle_search_held_ms; resting in it (maybe put down):
            // every idle_search_ms (as in UmeTrack).
            bool resting = (in.held & ~in.paused & 3) != 0;
            bool idle = !any && idle_search_ms_ > 0 &&
                        std::chrono::duration<double>(now - last_hand_).count() > idle_after_s_;
            double pace = 0;
            if (!any) {
                if (resting) pace = idle_search_ms_;
                else if (held_search_ms_ > 0 && (in.held & 3)) pace = std::max(held_search_ms_, idle ? idle_search_ms_ : 0.0);
                else if (idle) pace = idle_search_ms_;
            }
            if (idle != idle_logged_) {
                idle_logged_ = idle;
                if (idle) std::fprintf(stderr, "fht-trackerd: mediapipe: no hands for %.0f s: searching every %.0f ms (idle)\n",
                                       idle_after_s_, idle_search_ms_);
            }
            if (pace > 0) {
                searching_now = std::chrono::duration<double, std::milli>(now - last_idle_search_).count() >= pace;
                if (searching_now) last_idle_search_ = now;
            }
        }
        if (head_ok_ != in.head_valid) last_seen_ns_[0] = last_seen_ns_[1] = 0;
        head_ok_ = in.head_valid;
        head_pos_ = in.head.position;
        if (searching_now && in.search_hint && (!meta_direct_ || in.verify_detector_seeds)) {
            Hand3D hint{};
            hint.joints = *in.search_hint;
            seed_other_cameras(hint, in, meta_direct_ ? 1 : cams_.size());
        }
        std::vector<Image> imgs(cams_.size());
        for (size_t k = 0; k < cams_.size(); ++k) {
            Cam& cam = *cams_[k];
            cam.batched = false;
            for (const auto& frame : in.frames)
                if (frame.camera_index == cam.index && frame.data) {
                    imgs[k] = {frame.data, frame.width, frame.height, frame.stride};
                    cam.cadence.advance();
                    break;
                }
        }
        auto eligible = [&](size_t k) {
            const Cam& cam = *cams_[k];
            return imgs[k].data && cam.search && cam.cadence.due(cam.tracks[0].active + cam.tracks[1].active, detect_every_);
        };
        std::vector<bool> may_detect(cams_.size(), false);
        const bool batch = meta_batch_ && meta_only_;
        if (searching_now && batch) {
            std::vector<MetaDetector::View> views;
            std::vector<size_t> who;
            bool slot_used[4] = {};
            auto upper = [](const Cam& c) { return c.name == "upper_left" || c.name == "upper_right"; };
            bool have_lower = false, have_upper = false;
            for (size_t k = 0; k < cams_.size(); ++k) {
                if (!eligible(k) || !cams_[k]->meta) continue;
                if (upper(*cams_[k])) have_upper = true;
                else have_lower = true;
            }
            // DET_V81 mixes the inputs. Keeping each pair together also prevents
            // the upper left and lower left from competing for the same input.
            const bool side_pass = pair_search_.choose_upper(have_lower, have_upper);
            size_t start = next_detect_++;
            for (size_t n = 0; n < cams_.size(); ++n) {
                size_t k = (start + n) % cams_.size();  // a camera that lost a shared slot goes first next time
                Cam& cam = *cams_[k];
                if (!eligible(k) || !cam.meta || upper(cam) != side_pass) continue;
                int slot = std::clamp(cam.feed.slot, 0, 3);
                if (slot_used[slot]) continue;
                slot_used[slot] = true;
                views.push_back({&imgs[k], cam.feed});
                who.push_back(k);
            }
            if (!views.empty()) {
                MetaDetector& det = *cams_[who[0]]->meta;
                auto res = det.find_multi(views, min_meta_);
                for (size_t n = 0; n < who.size(); ++n) {
                    Cam& cam = *cams_[who[n]];
                    cam.batched = true;
                    cam.batch_finds = std::move(res[n]);
                    cam.detect_ms += det.last_ms;
                }
            }
        }
        if (searching_now && !batch) {
            // Spend the budget only on present, due cameras. A skipped camera remains due until it gets a turn.
            int budget = detect_per_frame_;
            for (size_t tried = 0; budget > 0 && tried < cams_.size(); ++tried) {
                size_t k = next_detect_++ % cams_.size();
                if (!eligible(k)) continue;
                may_detect[k] = true;
                --budget;
            }
        }
        std::vector<SearchViews> per_cam(cams_.size());
        size_t caller = cams_.size();
        const bool keep_detector_fallbacks = meta_direct_ && in.verify_detector_seeds &&
            in.keep_recovery_candidates && (in.missing_side == 0 || in.missing_side == 1);
        auto run = [&](size_t k) {
            run_camera(*cams_[k], imgs[k], may_detect[k], in.verify_detector_seeds, keep_detector_fallbacks, per_cam[k]);
        };
        std::vector<std::future<void>> jobs;
        for (size_t k = 0; k < cams_.size(); ++k) {
            const Cam& cam = *cams_[k];
            if (!imgs[k].data || (!may_detect[k] && !cam.batched && !cam.tracks[0].active && !cam.tracks[1].active)) continue;
            if (caller == cams_.size()) caller = k;
            else jobs.push_back(std::async(std::launch::async, run, k));
        }
        if (caller != cams_.size()) run(caller);
        for (auto& j : jobs) j.get();
        std::vector<CameraHand> views;
        std::vector<CameraHand> fallbacks;
        for (const auto& v : per_cam) {
            views.insert(views.end(), v.hands.begin(), v.hands.end());
            fallbacks.insert(fallbacks.end(), v.detector_fallbacks.begin(), v.detector_fallbacks.end());
        }
        int64_t ts = in.frames.empty() ? 0 : in.frames[0].timestamp_ns;

        BackendOutput o;
        o.hands[0].side = Side::Left;
        o.hands[1].side = Side::Right;
        last_hands_.clear();
        // Keep each hand's identity: the side it had last frame wins over this frame's left/right guess.
        FusePrevious prev;
        const Pose world_from_head = in.head_valid ? in.head : Pose{};
        const Pose head_from_world = inverse(world_from_head);
        for (int k = 0; k < 2; ++k) {
            prev.valid[k] = last_seen_ns_[k] != 0 && ts >= last_seen_ns_[k] && ts - last_seen_ns_[k] < 300'000'000;
            if (prev.valid[k]) prev.wrist[k] = transform(head_from_world, last_wrist_[k]);
        }
        if (in.missing_side == 0 || in.missing_side == 1) {
            prev.missing_side = in.missing_side;
            prev.keep_recovery_candidates = in.keep_recovery_candidates;
            prev.valid[in.missing_side] = false;
            prev.valid[1 - in.missing_side] = true;
            prev.wrist[1 - in.missing_side] = in.followed_wrist;
        }
        for (Hand3D h : fuse(views, 0.12f, &prev)) {
            if (!plausible_hand(h.joints, visibility_)) continue;
            int side = h.right ? 1 : 0;
            if (o.hands[side].tracked) {
                o.recovery_candidates.push_back(to_openxr(h, ts));
                continue;
            }
            // No smoothing here: the drivers smooth in room space (head turns don't drag the hands).
            last_seen_ns_[side] = ts;
            last_wrist_[side] = transform(world_from_head, h.joints[0]);
            o.hands[side] = to_openxr(h, ts);
            last_hands_.push_back(h);
            if (!meta_direct_) seed_other_cameras(h, in, cams_.size());
        }
        if (!fallbacks.empty()) {
            // Keep detector-only guesses behind real landmarks and leave the
            // finder's tracked-hand history to the landmark pass.
            for (const auto& h : fuse(fallbacks, 0.12f, &prev))
                if (plausible_hand(h.joints, visibility_))
                    o.recovery_detector_fallbacks.push_back(to_openxr(h, ts));
        }
        report(in);
        return o;
    }

    bool idle() const override {
        for (auto& c : cams_)
            if (c->tracks[0].active || c->tracks[1].active) return false;
        return true;
    }

private:
    // A hand found in 3D: start following it in cameras that see it but don't follow it yet (no detector needed).
    void seed_other_cameras(const Hand3D& h, const BackendInput& in, size_t remaining) {
        for (auto& cp : cams_) {
            Cam& cam = *cp;
            int w = 0, ht = 0;
            for (auto& fr : in.frames)
                if (fr.camera_index == cam.index) w = fr.width, ht = fr.height;
            if (!w) continue;
            Track* slot = nullptr;
            HandLandmarks proj;
            int inside = 0;
            Pose cam_from_head = inverse(cam.head_from_camera);
            for (int j = 0; j < kMpJoints; ++j) {
                Vec3 p = transform(cam_from_head, h.joints[j]);
                double u = -1, v = -1;
                if (p.z > 0.05f && cam.kb4.project(p, u, v) && u > 8 && v > 8 && u < w - 8 && v < ht - 8) ++inside;
                proj.px[2 * j] = static_cast<float>(u);
                proj.px[2 * j + 1] = static_cast<float>(v);
            }
            if (inside < 17) continue;  // mostly out of this camera's view
            HandRect r = rect_from_landmarks(proj);
            bool known = false;
            for (Track& t : cam.tracks) {
                if (t.active && std::hypot(t.rect.cx - r.cx, t.rect.cy - r.cy) < 0.4f * std::max(t.rect.size, r.size)) known = true;
                if (!t.active && !slot) slot = &t;
            }
            if (known || !slot) continue;
            slot->active = true;  // checked by the landmark model next frame
            slot->seeded = true;
            slot->rect = r;
            ++cam.seeds;
            if (--remaining == 0) break;
        }
    }

    // Meta's false-positive memory, per camera: a find in nearly the same place and size as one the landmark model
    // rejected is skipped while the head has moved less than 5 cm since, for false_find_s_ seconds.
    bool remembered_false(Cam& cam, const HandRect& r) {
        if (false_find_s_ <= 0 || !head_ok_) return false;
        auto now = Clock::now();
        auto& v = cam.false_finds;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Cam::FalseFind& f) {
                    return std::chrono::duration<double>(now - f.at).count() > false_find_s_ || distance(f.head, head_pos_) > 0.05f;
                }), v.end());
        for (const auto& f : v) {
            float ratio = r.size / std::max(f.r.size, 1.0f);
            if (std::hypot(f.r.cx - r.cx, f.r.cy - r.cy) < 0.25f * std::max(f.r.size, r.size) && ratio > 0.85f && ratio < 1.18f) {
                ++cam.false_skipped;
                return true;
            }
        }
        return false;
    }
    void remember_false(Cam& cam, const HandRect& r) {
        if (false_find_s_ <= 0 || !head_ok_) return;
        if (cam.false_finds.size() >= 4) cam.false_finds.erase(cam.false_finds.begin());
        cam.false_finds.push_back({r, head_pos_, Clock::now()});
    }

    static void append_view(const Cam& cam, const HandLandmarks& lm, std::vector<CameraHand>& out) {
        CameraHand v;
        v.camera = cam.index;
        v.right = lm.is_right();
        v.right_score = lm.right_score;
        v.presence = lm.presence;
        v.origin = cam.head_from_camera.position;
        const Quat& R = cam.head_from_camera.orientation;
        for (int j = 0; j < kMpJoints; ++j)
            v.rays[j] = rotate(R, cam.kb4.unproject(lm.px[2 * j], lm.px[2 * j + 1]));
        // The metric shape is in image axes at the hand: build that local frame from the lens model.
        float cx = lm.px[18], cy = lm.px[19];  // middle-finger base
        Vec3 z = cam.kb4.unproject(cx, cy);
        Vec3 xr = cam.kb4.unproject(cx + 2.0f, cy);
        Vec3 x = normalize(xr - z * dot(xr, z), {1, 0, 0});
        Vec3 y = cross(z, x);
        for (int j = 0; j < kMpJoints; ++j) {
            Vec3 w = lm.world[j];
            v.shape[j] = rotate(R, x * w.x + y * w.y + z * w.z);
        }
        out.push_back(v);
    }

    void run_camera(Cam& cam, const Image& img, bool may_detect, bool verify, bool keep_detector_fallbacks,
                    SearchViews& out) {
        int active = 0;
        // Follow hands from last frame's landmarks (both crops at once when there are two).
        std::future<void> second;
        for (int i = 0; i < 2; ++i) {
            Track& t = cam.tracks[i];
            if (!t.active) continue;
            auto follow = [&cam, &img, &t, i] { t.lm = cam.models.landmarks(img, t.rect, i); };
            if (i == 0 && cam.tracks[1].active)
                second = std::async(std::launch::async, follow);
            else
                follow();
        }
        if (second.valid()) second.get();
        for (int i = 0; i < 2; ++i) {
            Track& t = cam.tracks[i];
            if (!t.active) continue;
            cam.landmark_ms += cam.models.slot_ms[i];
            ++cam.landmark_runs;
            // A near miss on a fast, established hand gets one fresh crop
            // centered on the new landmarks. Never accept the failed sample.
            if (!t.seeded && t.lm.valid && t.lm.presence >= 0.20f && t.lm.presence < keep_presence_) {
                HandRect retry = rect_from_landmarks(t.lm);
                if (retry.size > 0.5f * t.rect.size && retry.size < 2.0f * t.rect.size) {
                    t.lm = cam.models.landmarks(img, retry, i);
                    cam.landmark_ms += cam.models.slot_ms[i];
                    ++cam.landmark_runs;
                }
            }
            t.active = t.lm.valid && t.lm.presence >= (t.seeded ? min_presence_ : keep_presence_);
            t.seeded = false;
            if (t.active) t.rect = rect_from_landmarks(t.lm);
        }
        // Two tracks on the same hand: keep the more confident one.
        Track& a = cam.tracks[0];
        Track& b = cam.tracks[1];
        if (a.active && b.active && std::hypot(a.rect.cx - b.rect.cx, a.rect.cy - b.rect.cy) < 0.4f * std::max(a.rect.size, b.rect.size))
            (a.lm.presence >= b.lm.presence ? b : a).active = false;
        for (const Track& t : cam.tracks) active += t.active;
        // Look for new hands: every frame when none is followed, else every few frames. The image is turned a
        // quarter more each time (hands at the slam cameras' odd angles are often only found turned).
        bool look = cam.batched || (may_detect && active < 2);
        std::vector<HandLandmarks> guesses;  // direct mode: Meta's finds, not followed here
        if (look) {
            cam.cadence.searched();
            std::vector<HandRect> finds;
            if (!cam.meta || !meta_only_) {
                const bool left = cam.name == "slam_left", right = cam.name == "slam_right";
                const ZoneStep* zones = nullptr;
                int nz = 0;
                if (search_zones_ == 1 && (left || right)) {
                    zones = left ? kZonesSlamLeft_v1 : kZonesSlamRight_v1;
                    nz = left ? (int)std::size(kZonesSlamLeft_v1) : (int)std::size(kZonesSlamRight_v1);
                } else if (search_zones_ == 2 && (left || right)) {
                    zones = left ? kZonesSlamLeft_v2 : kZonesSlamRight_v2;
                    nz = left ? (int)std::size(kZonesSlamLeft_v2) : (int)std::size(kZonesSlamRight_v2);
                } else if (search_zones_ == 3 && (left || right)) {
                    zones = left ? kZonesSlamLeft_r1 : kZonesSlamRight_r1;
                    nz = left ? (int)std::size(kZonesSlamLeft_r1) : (int)std::size(kZonesSlamRight_r1);
                } else if (search_zones_ == 4 && (left || right)) {
                    zones = left ? kZonesSlamLeft_r2 : kZonesSlamRight_r2;
                    nz = left ? (int)std::size(kZonesSlamLeft_r2) : (int)std::size(kZonesSlamRight_r2);
                }
                HandModels::Region reg;
                int turns = cam.turn;
                const HandModels::Region* use = nullptr;
                const ZoneStep* z = nullptr;
                if (zones && search_zones_ == 1 && cam.search_step % 3 != 0)
                    z = &zones[(cam.search_step - cam.search_step / 3 - 1) % nz];
                else if (zones && search_zones_ >= 2)
                    z = &zones[cam.search_step % nz];
                if (z && zone_region(z->region, (float)img.width, (float)img.height, reg)) use = &reg, turns = z->turns;
                ++cam.search_step;
                for (const Palm& p : cam.models.detect_palms(img, turns, min_palm_, use)) finds.push_back(rect_from_palm(p));
                cam.detect_ms += cam.models.last_detect_ms;
            }
            if (cam.meta) {
                // Meta's detector gives a center and size but no direction; the landmark model needs the hand
                // roughly upright in its crop, so try this camera's likely directions in turn, one per search.
                const auto& turns = cam.feed.turns_deg;
                float deg = turns.empty() ? 0 : turns[cam.turn % turns.size()];
                if (!cam.batched) {
                    cam.batch_finds = cam.meta->find(img, cam.feed, min_meta_);
                    cam.detect_ms += cam.meta->last_ms;
                }
                for (const auto& h : cam.batch_finds) {
                    if (meta_direct_) {
                        if (verify) {
                            auto lm = cam.models.landmarks(img, {h.cx, h.cy, h.size, deg * 0.01745329f});
                            cam.landmark_ms += cam.models.slot_ms[0];
                            ++cam.landmark_runs;
                            if (lm.valid && lm.presence >= min_presence_) {
                                guesses.push_back(lm);
                                continue;
                            }
                            if (!keep_detector_fallbacks) continue;
                        }
                        HandLandmarks g = guess_hand(h.cx, h.cy, h.size, deg, h.right);
                        g.presence = h.score;
                        if (verify) append_view(cam, g, out.detector_fallbacks);
                        else guesses.push_back(g);
                    } else {
                        finds.push_back({h.cx, h.cy, h.size, deg * 0.01745329f});
                    }
                }
            }
            cam.turn = (cam.turn + 1) % 4;
            ++cam.detect_runs;
            for (const HandRect& r : finds) {
                Track* slot = !cam.tracks[0].active ? &cam.tracks[0] : (!cam.tracks[1].active ? &cam.tracks[1] : nullptr);
                if (!slot) break;
                bool known = false;  // already followed?
                for (const Track& t : cam.tracks)
                    if (t.active && std::hypot(t.rect.cx - r.cx, t.rect.cy - r.cy) < 0.5f * std::max(t.rect.size, r.size) * 0.5f)
                        known = true;
                if (known) continue;
                if (remembered_false(cam, r)) continue;
                HandLandmarks lm = cam.models.landmarks(img, r);
                cam.landmark_ms += cam.models.slot_ms[0];
                ++cam.landmark_runs;
                if (lm.valid && lm.presence >= 0.2f && lm.presence < min_presence_) {
                    // Near miss on a guessed direction: crop again from what the landmark model saw, once.
                    lm = cam.models.landmarks(img, rect_from_landmarks(lm));
                    cam.landmark_ms += cam.models.slot_ms[0];
                    ++cam.landmark_runs;
                }
                if (!lm.valid || lm.presence < min_presence_) {
                    remember_false(cam, r);
                    continue;
                }
                slot->active = true;
                slot->lm = lm;
                slot->rect = rect_from_landmarks(lm);
            }
        }
        for (const Track& t : cam.tracks)
            if (t.active) append_view(cam, t.lm, out.hands);
        for (const HandLandmarks& g : guesses) append_view(cam, g, out.hands);
        // The DPE pose tracker owns temporal state. In direct finder mode,
        // a hint is only a landmark measurement on this image.
        if (meta_direct_)
            for (auto& t : cam.tracks) t.active = false;
    }

    void report(const BackendInput& in) {
        auto now = Clock::now();
        if (std::chrono::duration<double>(now - last_log_).count() > 2.0) {
            std::string line;
            for (auto& c : cams_) {
                char b[400];
                auto st = [](const Track& t) -> std::string {
                    if (!t.active) return "-";
                    char s[16];
                    std::snprintf(s, sizeof(s), "%s%.2f", t.lm.is_right() ? "R" : "L", t.lm.presence);
                    return s;
                };
                std::string a = st(c->tracks[0]), bb = st(c->tracks[1]);
                std::string chk = c->meta ? c->meta->check() : "";
                std::snprintf(b, sizeof(b), " %s: %s %s (search %.1f ms x%d, landmarks %.1f ms x%d, handoffs %d%s%s%s)", c->name.c_str(),
                              a.c_str(), bb.c_str(), c->detect_runs ? c->detect_ms / c->detect_runs : 0.0, c->detect_runs,
                              c->landmark_runs ? c->landmark_ms / c->landmark_runs : 0.0, c->landmark_runs, c->seeds,
                              c->false_skipped ? (", " + std::to_string(c->false_skipped) + " known non-hands skipped").c_str() : "",
                              chk.empty() ? "" : "; ", chk.c_str());
                line += b;
                c->false_skipped = 0;
                c->detect_ms = c->landmark_ms = 0;
                c->detect_runs = c->landmark_runs = c->seeds = 0;
            }
            std::string hands;
            for (auto& h : last_hands_) {
                char b[120];
                std::snprintf(b, sizeof(b), " %s hand %d cam(s) wrist (%+.2f %+.2f %+.2f)", h.right ? "right" : "left", h.cameras,
                              h.joints[0].x, h.joints[0].y, h.joints[0].z);
                hands += b;
            }
            std::printf("fht-trackerd: mediapipe:%s |%s\n", line.c_str(), hands.empty() ? " no hands" : hands.c_str());
            std::fflush(stdout);
            last_log_ = now;
        }
        if (!debug_dir_.empty() && std::chrono::duration<double>(now - last_debug_).count() > debug_every_s_) {
            write_debug(in);
            last_debug_ = now;
        }
    }

    // One PNG: every camera at half size (or 320 wide), landmarks drawn; plus the raw frames for offline work.
    void write_debug(const BackendInput& in) {
        std::time_t tt = std::time(nullptr);
        char stamp[32];
        std::strftime(stamp, sizeof(stamp), "%H%M%S", std::localtime(&tt));
        for (auto& c : cams_) {
            const CameraFrame* f = nullptr;
            for (auto& fr : in.frames)
                if (fr.camera_index == c->index) f = &fr;
            if (!f) continue;
            std::vector<uint8_t> img(static_cast<size_t>(f->width) * f->height);
            for (int y = 0; y < f->height; ++y)
                std::copy(f->data + static_cast<size_t>(y) * f->stride, f->data + static_cast<size_t>(y) * f->stride + f->width,
                          img.begin() + static_cast<size_t>(y) * f->width);
            std::string base = debug_dir_ + "/mp_" + stamp + "_" + c->name + "_" + std::to_string(f->width) + "x" +
                               std::to_string(f->height);
            if (FILE* fp = std::fopen((base + ".raw").c_str(), "wb")) {
                std::fwrite(img.data(), 1, img.size(), fp);
                std::fclose(fp);
            }
            for (const Track& t : c->tracks) {
                if (!t.active) continue;
                for (int j = 0; j < kMpJoints; ++j) {
                    int x = static_cast<int>(t.lm.px[2 * j]), y = static_cast<int>(t.lm.px[2 * j + 1]);
                    for (int dy = -3; dy <= 3; ++dy)
                        for (int dx = -3; dx <= 3; ++dx)
                            if (x + dx >= 0 && x + dx < f->width && y + dy >= 0 && y + dy < f->height)
                                img[static_cast<size_t>(y + dy) * f->width + x + dx] = 255;
                }
            }
            fht::png::write_png((base + ".png").c_str(), img.data(), f->width, f->height, 1);
        }
    }

    CameraRig visibility_;
    std::vector<std::unique_ptr<Cam>> cams_;
    std::vector<Hand3D> last_hands_;
    float min_palm_ = 0.25f, min_presence_ = 0.5f, keep_presence_ = 0.4f, min_meta_ = 0.6f;
    int search_zones_ = 0;  // mediapipe_search_zones
    bool meta_only_ = false, meta_direct_ = false;
    int detect_every_ = 3;
    double idle_after_s_ = 5, idle_search_ms_ = 100, held_search_ms_ = 500;
    Clock::time_point last_hand_ = Clock::now(), last_idle_search_{};

    bool idle_logged_ = false;
    int detect_per_frame_ = 1;
    bool meta_batch_ = true;
    double false_find_s_ = 0.0;
    bool head_ok_ = false;
    Vec3 head_pos_{};
    size_t next_detect_ = 0;
    CameraPairSearch pair_search_;
    int64_t last_seen_ns_[2] = {0, 0};
    Vec3 last_wrist_[2] = {};
    std::string debug_dir_;
    double debug_every_s_ = 3;
    Clock::time_point last_log_, last_debug_;
};

}  // namespace

std::unique_ptr<Backend> make_mediapipe_backend() { return std::make_unique<MediaPipeBackend>(); }

}  // namespace fht
