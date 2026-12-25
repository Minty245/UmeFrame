// Records material for checking Meta's hand detector (DET_V81) on the Frame's cameras: every few frame sets, each
// camera image shrunk 4x (box filter) as a PGM, plus where the tracker put each hand in that camera's full image.
// The detector mixes its 4 camera inputs inside the network, so the camera order and orientation it expects have to
// be found by trying them all against these recordings (dev/det_order_search.py), before it can replace the search.
//   record_det_dir = /home/steamos/fht_det   (empty = off)   record_det_sets = 300   record_det_every = 3
// Output: <dir>/set_NNNN_<camera>.pgm and <dir>/hands.txt, one line per hand and camera:
//   set camera side tracked u v visible   (u, v: 0-1 of the full image, wrist-to-middle-knuckle midpoint)
#pragma once
#include <sys/stat.h>

#include <cstdio>
#include <string>
#include <vector>

#include "backends/backend.h"

namespace fht {

class DetRecorder {
public:
    // false: off. `log` gets one line when recording starts and one when it's done.
    bool start(const std::string& dir, int sets, int every, std::string& msg, int scale = 4) {
        if (dir.empty() || sets <= 0) return false;
        ::mkdir(dir.c_str(), 0755);
        hands_ = std::fopen((dir + "/hands.txt").c_str(), "w");
        if (!hands_) {
            msg = "can't write " + dir + "/hands.txt";
            return false;
        }
        std::fprintf(hands_, "# set camera side tracked u v visible\n");
        dir_ = dir;
        left_ = sets;
        every_ = every < 1 ? 1 : every;
        scale_ = scale < 1 ? 1 : scale;  // record_det_scale: 1, 2 or 4 (default 4, as before)
        msg = "recording " + std::to_string(sets) + " frame sets for the hand detector check to " + dir;
        return true;
    }
    bool active() const { return hands_ != nullptr; }

    // Returns true once, when the last set has been written.
    bool add(const CameraRig& rig, const BackendInput& in, const BackendOutput& out) {
        if (!hands_ || ++count_ % every_ != 0) return false;
        for (const auto& f : in.frames) {
            if (f.camera_index >= static_cast<int>(rig.cameras.size())) continue;
            const CameraCalibration& c = rig.cameras[f.camera_index];
            save_small(c.name, f);
            for (int s = 0; s < 2; ++s) {
                const HandState& h = out.hands[s];
                double u = 0, v = 0;
                bool vis = false;
                if (h.tracked && c.calibrated) {
                    Vec3 mid = lerp(h.pos(Joint::Wrist), h.pos(Joint::MiddleProximal), 0.5f);
                    Vec3 pc = transform(inverse(c.head_from_camera), mid);
                    if (pc.z > 0.05f && c.kb4.project(pc, u, v)) {
                        u /= c.width;
                        v /= c.height;
                        vis = u > 0 && u < 1 && v > 0 && v < 1;
                    }
                }
                std::fprintf(hands_, "%d %s %d %d %.4f %.4f %d\n", set_, c.name.c_str(), s, h.tracked ? 1 : 0, u, v,
                             vis ? 1 : 0);
            }
        }
        std::fflush(hands_);
        ++set_;
        if (--left_ > 0) return false;
        std::fclose(hands_);
        hands_ = nullptr;
        return true;
    }
    int sets_written() const { return set_; }

private:
    void save_small(const std::string& cam, const CameraFrame& f) {
        const int k = scale_;
        int w = f.width / k, h = f.height / k;
        std::vector<uint8_t> px(static_cast<size_t>(w) * h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                unsigned s = 0;
                for (int dy = 0; dy < k; ++dy)
                    for (int dx = 0; dx < k; ++dx) s += f.data[(y * k + dy) * f.stride + x * k + dx];
                px[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(s / (k * k));
            }
        char name[64];
        std::snprintf(name, sizeof(name), "/set_%04d_%s.pgm", set_, cam.c_str());
        if (FILE* o = std::fopen((dir_ + name).c_str(), "wb")) {
            std::fprintf(o, "P5\n%d %d\n255\n", w, h);
            std::fwrite(px.data(), 1, px.size(), o);
            std::fclose(o);
        }
    }

    FILE* hands_ = nullptr;
    std::string dir_;
    int left_ = 0, every_ = 1, count_ = 0, set_ = 0, scale_ = 4;
};

}  // namespace fht
