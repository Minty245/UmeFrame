// fht_psvr2_dump: shows what the PSVR2 Toolkit's shared memory gives us: the calibration blocks (camera configs,
// camera transforms, rotation matrices), image slot headers, camera 0's tracking pose, and saves decoded PNGs of both
// tracking cameras. Run on the PC while SteamVR with the PS VR2 App and the PSVR2 Toolkit is running:
//   fht_psvr2_dump [seconds] [outdir]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <sys/stat.h>
#include <thread>

#include "common/png_writer.h"
#include "common/psvr2_camera.h"
#include "daemon/psvr2_source.h"

using namespace fht;

static void print_quat(const char* what, const Pose& p) {
    std::printf("%s pos (%+.4f %+.4f %+.4f) m  quat (w %+.4f x %+.4f y %+.4f z %+.4f)\n", what, p.position.x,
                p.position.y, p.position.z, p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z);
}

int main(int argc, char** argv) {
    int seconds = argc > 1 ? std::atoi(argv[1]) : 3;
    char stamp[64];
    std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
    std::string dir = argc > 2 ? argv[2] : std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") +
                                                  "/fht_psvr2_dump_" + stamp;
    mkdir(dir.c_str(), 0755);

    Psvr2Source src;
    std::string err;
    if (!src.try_attach(err)) {
        std::printf("No PSVR2 shared memory: %s\n(Is SteamVR running with the PS VR2 App and the PSVR2 Toolkit?)\n",
                    err.c_str());
        return 1;
    }
    std::printf("Attached to SHARE_VRT2_WIN.\n");

    Psvr2Calibration cal;
    float r_raw[2][9] = {};
    bool have_r_raw = false;
    if (src.load_calibration(cal, r_raw, have_r_raw, err)) {
        for (int i = 0; i < 4; ++i) {
            if (!cal.has_config[i]) continue;
            const Psvr2CameraConfig& c = cal.configs[i];
            std::printf("camera %u: %ux%u fx %.3f fy %.3f cx %.3f cy %.3f\n  pxMat:", c.cam_id, c.width_px,
                        c.height_px, c.px_mat[0], c.px_mat[4], c.px_mat[2], c.px_mat[5]);
            for (float v : c.px_mat) std::printf(" %.4g", v);
            std::printf("\n  coeffs:");
            for (double v : c.coeffs) std::printf(" %.6g", v);
            std::printf("\n");
        }
        for (int i = 0; i < 3; ++i) {
            if (!cal.has_transform[i]) continue;
            const Psvr2CameraTransform& t = cal.transforms[i];
            std::printf("transform %u -> %u: pos (%+.4f %+.4f %+.4f) m, mat", t.from_cam_id, t.to_cam_id, t.pos[0],
                        t.pos[1], t.pos[2]);
            for (float v : t.mat) std::printf(" %.4g", v);
            std::printf("\n");
        }
        Pose c0c1;
        if (psvr2_camera0_from_camera1(cal, c0c1)) print_quat("camera 0 from camera 1:", c0c1);
        if (have_r_raw) {
            for (int i = 0; i < 2; ++i) {
                std::printf("r%d_raw:", i);
                for (float v : r_raw[i]) std::printf(" %.5f", v);
                std::printf("\n");
                Pose h = psvr2_head_from_camera_rotation(r_raw[i]);
                print_quat(i == 0 ? "  camera 0 rotation (head_from_camera):" : "  camera 1 rotation (head_from_camera):",
                           h);
                Vec3 fwd = rotate(h.orientation, {0, 0, 1});
                std::printf("  optical axis in head frame: (%+.3f %+.3f %+.3f)\n", fwd.x, fwd.y, fwd.z);
            }
        } else {
            std::printf("0xd0c rotation block not filled in (or not a rotation).\n");
        }
        FrameCalibration fc;
        std::string e;
        if (build_psvr2_calibration(cal, Pose{{0, 0, 0}, {1, 0, 0, 0}}, fc, e)) {
            for (auto& c : fc.cameras) {
                std::printf("rig %-11s %dx%d fx %.2f fy %.2f cx %.2f cy %.2f\n", c.name.c_str(), c.width, c.height,
                            c.kb4.fx, c.kb4.fy, c.kb4.cx, c.kb4.cy);
                print_quat("  head_from_camera:", c.head_from_camera);
            }
        } else {
            std::printf("build_psvr2_calibration: %s\n", e.c_str());
        }
    } else {
        std::printf("Calibration not ready: %s\n", err.c_str());
    }

    uint64_t frames = 0;
    bool got[2] = {false, false};
    int save_round = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        src.poll(100, [&](const TapFrame& f) {
            if (f.node < 0 || f.node > 1) return;
            if (f.node == 0) ++frames;
            if (save_round >= 2) return;
            std::string p = dir + "/cam" + std::to_string(f.node) + "_" + std::to_string(save_round) + ".png";
            if (png::write_png(p, f.luma, f.width, f.height, 1)) got[f.node] = true;
            if (got[0] && got[1]) {
                got[0] = got[1] = false;
                ++save_round;
            }
        });
    }
    std::printf("frames: %llu in %.1f s (%.1f fps), last header: type %u stamp %u\n",
                static_cast<unsigned long long>(frames), static_cast<double>(seconds),
                seconds > 0 ? frames / double(seconds) : 0.0, static_cast<unsigned>(src.last_header().image_type),
                src.last_header().timestamp);
    if (src.last_camera_pose_valid()) print_quat("camera 0 tracking pose:", src.last_camera_pose());
    std::printf("Saved PNGs in %s\n", dir.c_str());
    return 0;
}
