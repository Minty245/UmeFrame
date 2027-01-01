#pragma once
#include <string>
#include <vector>

#include "fht/math.h"

namespace fht {

struct Body3PTTrackerPose {
    float pos[3] = {};    // metres, SteamVR standing world
    float quat[4] = {1, 0, 0, 0};  // w, x, y, z
};

// Forward kinematics for the body skeleton definition exported by
// docs/meta_runtime/tools/body_3pt/export_skeleton.py.
class Body3PTSkeleton {
public:
    bool load(const std::string& path, std::string& error);
    bool loaded() const { return !nodes_.empty(); }
    int find(const std::string& name) const;

    // Computes world transforms (column-vector 4x4, cm) for all nodes from a
    // 69-float FBS_3PT / FBS_IOBT pose. World x/z are head-centred; add head_x_cm/head_z_cm
    // to place them in the tracker world.
    bool compute(const float pose[69], std::vector<float>& world44, std::string& error) const;

    // Eight virtual tracker poses in SteamVR world (metres): waist, chest,
    // left/right foot, left/right knee, left/right elbow.
    bool tracker_poses(const float pose[69], float head_x_cm, float head_z_cm,
                       Body3PTTrackerPose out[8], std::string& error) const;

private:
    struct Weight {
        int param = 0;
        float value = 0.0f;
    };
    struct Node {
        std::string name;
        int parent = -1;
        float t[3] = {0, 0, 0};
        float q[4] = {0, 0, 0, 1};
        std::vector<Weight> w[7];  // tx, ty, tz, rx, ry, rz, sc
    };
    std::vector<Node> nodes_;
    std::vector<std::string> param_names_;
    std::vector<std::string> pose_params_;
    std::vector<int> tracker_nodes_;
    std::vector<float> rest_rot_;  // per node: 3x3 orthonormal rest world rotation, column-major
    std::vector<int> root_param_;  // root_tx,ty,tz,rx,ry,rz indices
    int find_param(const std::string& name) const;
};

}  // namespace fht
