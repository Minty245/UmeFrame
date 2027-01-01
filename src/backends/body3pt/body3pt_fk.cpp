#include "body3pt_fk.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <unordered_map>

#include "common/json.h"

namespace fht {
namespace {

struct Mat3 {
    float m[3][3] = {};
};

Mat3 mat_mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}

Mat3 mat_from_quat_xyzw(const float q[4]) {
    float x = q[0], y = q[1], z = q[2], w = q[3];
    float n = std::sqrt(x * x + y * y + z * z + w * w);
    if (n > 1e-12f) {
        x /= n; y /= n; z /= n; w /= n;
    } else {
        x = y = z = 0; w = 1;
    }
    Mat3 r;
    r.m[0][0] = 1 - 2 * (y * y + z * z);
    r.m[0][1] = 2 * (x * y - z * w);
    r.m[0][2] = 2 * (x * z + y * w);
    r.m[1][0] = 2 * (x * y + z * w);
    r.m[1][1] = 1 - 2 * (x * x + z * z);
    r.m[1][2] = 2 * (y * z - x * w);
    r.m[2][0] = 2 * (x * z - y * w);
    r.m[2][1] = 2 * (y * z + x * w);
    r.m[2][2] = 1 - 2 * (x * x + y * y);
    return r;
}

Mat3 rot_x(float a) {
    float c = std::cos(a), s = std::sin(a);
    return {{{1, 0, 0}, {0, c, -s}, {0, s, c}}};
}
Mat3 rot_y(float a) {
    float c = std::cos(a), s = std::sin(a);
    return {{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}};
}
Mat3 rot_z(float a) {
    float c = std::cos(a), s = std::sin(a);
    return {{{c, -s, 0}, {s, c, 0}, {0, 0, 1}}};
}

Mat3 orthonormal(const Mat3& in) {
    // Gram-Schmidt on columns, matching the FK's proper rotation part.
    float x[3] = {in.m[0][0], in.m[1][0], in.m[2][0]};
    float y[3] = {in.m[0][1], in.m[1][1], in.m[2][1]};
    auto norm = [](float v[3]) {
        float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (l > 1e-12f) { v[0] /= l; v[1] /= l; v[2] /= l; }
    };
    norm(x);
    float d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    for (int i = 0; i < 3; ++i) y[i] -= d * x[i];
    norm(y);
    float z[3] = {x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
    Mat3 r;
    for (int i = 0; i < 3; ++i) {
        r.m[i][0] = x[i];
        r.m[i][1] = y[i];
        r.m[i][2] = z[i];
    }
    return r;
}

Mat3 mat3_transpose(const Mat3& a) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i];
    return r;
}

fht::Quat quat_from_mat3(const Mat3& r) {
    return fht::quat_from_basis({r.m[0][0], r.m[1][0], r.m[2][0]},
                                {r.m[0][1], r.m[1][1], r.m[2][1]},
                                {r.m[0][2], r.m[1][2], r.m[2][2]});
}

}  // namespace

int Body3PTSkeleton::find_param(const std::string& name) const {
    for (size_t i = 0; i < param_names_.size(); ++i)
        if (param_names_[i] == name) return static_cast<int>(i);
    return -1;
}

int Body3PTSkeleton::find(const std::string& name) const {
    int found = -1;
    for (size_t i = 0; i < nodes_.size(); ++i)
        if (nodes_[i].name == name) found = static_cast<int>(i);  // last duplicate wins, like Python dict
    return found;
}

bool Body3PTSkeleton::load(const std::string& path, std::string& error) {
    json::Value root;
    if (!json::parse_file(path, root, error)) return false;
    const json::Value& jn = root["nodes"];
    if (!jn.is_array() || jn.size() == 0) {
        error = "skeleton: missing nodes";
        return false;
    }
    nodes_.clear();
    param_names_.clear();
    pose_params_.clear();
    tracker_nodes_.clear();
    std::unordered_map<std::string, int> param_idx;
    auto get_param = [&](const std::string& name) {
        auto it = param_idx.find(name);
        if (it != param_idx.end()) return it->second;
        int id = static_cast<int>(param_names_.size());
        param_names_.push_back(name);
        param_idx[name] = id;
        return id;
    };
    nodes_.resize(jn.size());
    for (size_t i = 0; i < jn.size(); ++i) {
        const json::Value& n = jn[i];
        Node& node = nodes_[i];
        node.name = n["name"].string();
        node.parent = static_cast<int>(n["parent"].number(-1));
        const json::Value& t = n["t"];
        for (int k = 0; k < 3; ++k) node.t[k] = static_cast<float>(t[k].number(0));
        const json::Value& q = n["q"];
        for (int k = 0; k < 4; ++k) node.q[k] = static_cast<float>(q[k].number(k == 3 ? 1 : 0));
        const json::Value& w = n["w"];
        static const char* axes[7] = {"tx", "ty", "tz", "rx", "ry", "rz", "sc"};
        if (w.is_object()) {
            for (int a = 0; a < 7; ++a) {
                const json::Value& list = w[axes[a]];
                for (size_t j = 0; j < list.size(); ++j) {
                    const json::Value& entry = list[j];
                    if (entry.size() < 2) continue;
                    node.w[a].push_back({get_param(entry[0].string()), static_cast<float>(entry[1].number(0))});
                }
            }
        }
    }
    const json::Value& pp = root["pose_params"];
    for (size_t i = 0; i < pp.size(); ++i) pose_params_.push_back(pp[i].string());
    if (pose_params_.size() != 60) {
        error = "skeleton: expected 60 pose_params";
        return false;
    }
    root_param_.assign(6, -1);
    const char* root_names[6] = {"root_tx", "root_ty", "root_tz", "root_rx", "root_ry", "root_rz"};
    for (int i = 0; i < 6; ++i) root_param_[i] = get_param(root_names[i]);
    const json::Value& tr = root["trackers"];
    for (size_t i = 0; i < tr.size(); ++i) {
        int idx = find(tr[i].string());
        if (idx < 0) {
            error = "skeleton: missing tracker joint " + tr[i].string();
            return false;
        }
        tracker_nodes_.push_back(idx);
    }
    if (tracker_nodes_.size() != 8) {
        error = "skeleton: expected 8 trackers";
        return false;
    }
    // Precompute rest world rotations for the canonical tracker-frame conversion.
    float rest_pose[69] = {};
    rest_pose[3] = 1.0f;
    rest_pose[4] = 0.0f;
    rest_pose[5] = 0.0f;
    rest_pose[6] = 0.0f;
    rest_pose[7] = 1.0f;
    rest_pose[8] = 0.0f;
    std::vector<float> rest_world;
    std::string fk_err;
    if (!compute(rest_pose, rest_world, fk_err)) {
        error = "skeleton rest FK: " + fk_err;
        return false;
    }
    rest_rot_.assign(nodes_.size() * 9, 0.0f);
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const float* m = &rest_world[i * 16];
        Mat3 r;
        for (int rr = 0; rr < 3; ++rr)
            for (int cc = 0; cc < 3; ++cc) r.m[rr][cc] = m[rr * 4 + cc];
        r = orthonormal(r);
        for (int rr = 0; rr < 3; ++rr)
            for (int cc = 0; cc < 3; ++cc) rest_rot_[i * 9 + cc * 3 + rr] = r.m[rr][cc];
    }
    return true;
}

bool Body3PTSkeleton::compute(const float pose[69], std::vector<float>& world44, std::string& error) const {
    if (nodes_.empty()) {
        error = "skeleton not loaded";
        return false;
    }
    std::vector<float> val(param_names_.size(), 0.0f);
    auto setp = [&](int idx, float v) {
        if (idx >= 0 && idx < static_cast<int>(val.size())) val[idx] = v;
    };
    setp(root_param_[0], pose[0]);
    setp(root_param_[1], pose[1]);
    setp(root_param_[2], pose[2]);
    // Root 6D rows -> Gram-Schmidt -> Euler a,b,c matching the service's root mapping.
    float v1[3] = {pose[3], pose[4], pose[5]};
    float v2[3] = {pose[6], pose[7], pose[8]};
    auto norm3 = [](float v[3]) {
        float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (l > 1e-12f) { v[0] /= l; v[1] /= l; v[2] /= l; }
    };
    norm3(v1);
    float d = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    for (int i = 0; i < 3; ++i) v2[i] -= d * v1[i];
    norm3(v2);
    float v3[3] = {v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]};
    float a = std::atan2(-v2[2], v3[2]);
    float b = std::asin(std::max(-1.0f, std::min(1.0f, v1[2])));
    float c = std::atan2(-v1[1], v1[0]);
    setp(root_param_[3], a);
    setp(root_param_[4], b);
    setp(root_param_[5], c);
    for (size_t i = 0; i < pose_params_.size(); ++i) setp(find_param(pose_params_[i]), pose[9 + i]);

    size_t n = nodes_.size();
    world44.assign(n * 16, 0.0f);
    std::vector<uint8_t> done(n, 0);
    auto local_of = [&](size_t i, float out[16]) {
        const Node& node = nodes_[i];
        auto wv = [&](int axis) {
            float s = 0.0f;
            for (const Weight& w : node.w[axis]) s += w.value * val[w.param];
            return s;
        };
        float tx = wv(0), ty = wv(1), tz = wv(2);
        float rx = wv(3), ry = wv(4), rz = wv(5), sc = wv(6);
        Mat3 R = mat_from_quat_xyzw(node.q);
        // Rotation order used by the model: Rz * Ry * Rx applied on the right of rest.
        Mat3 Rp = mat_mul(rot_z(rz), mat_mul(rot_y(ry), rot_x(rx)));
        R = mat_mul(R, Rp);
        float scale = std::pow(2.0f, sc);
        for (int r = 0; r < 3; ++r)
            for (int cc = 0; cc < 3; ++cc) out[r * 4 + cc] = R.m[r][cc] * scale;
        out[3] = node.t[0] + tx;
        out[7] = node.t[1] + ty;
        out[11] = node.t[2] + tz;
        out[12] = out[13] = out[14] = 0.0f;
        out[15] = 1.0f;
    };
    auto mul44 = [](const float a[16], const float b[16], float out[16]) {
        float r[16] = {};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) r[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
        std::memcpy(out, r, sizeof(r));
    };
    std::vector<int> stack;
    for (size_t start = 0; start < n; ++start) {
        if (done[start]) continue;
        stack.clear();
        int cur = static_cast<int>(start);
        while (cur >= 0 && !done[cur]) {
            stack.push_back(cur);
            cur = nodes_[cur].parent;
        }
        while (!stack.empty()) {
            int i = stack.back();
            stack.pop_back();
            float local[16];
            local_of(i, local);
            int p = nodes_[i].parent;
            if (p >= 0 && p < static_cast<int>(n))
                mul44(&world44[p * 16], local, &world44[i * 16]);
            else
                std::memcpy(&world44[i * 16], local, sizeof(local));
            done[i] = 1;
        }
    }
    return true;
}

bool Body3PTSkeleton::tracker_poses(const float pose[69], float head_x_cm, float head_z_cm,
                                    Body3PTTrackerPose out[8], std::string& error) const {
    std::vector<float> world;
    if (!compute(pose, world, error)) return false;
    // Canonical tracker frame at rest: facing +Z in the model world, matching
    // the raw OpenVR HMD convention (+X right -> world -X, +Y up, +Z back -> -Z).
    const Mat3 canonical = {{{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}};
    for (size_t t = 0; t < tracker_nodes_.size() && t < 8; ++t) {
        int idx = tracker_nodes_[t];
        const float* m = &world[idx * 16];
        Mat3 Rw;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rw.m[r][c] = m[r * 4 + c];
        Rw = orthonormal(Rw);
        Mat3 Rrest;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rrest.m[r][c] = rest_rot_[idx * 9 + c * 3 + r];
        Mat3 Rt = mat_mul(Rw, mat_mul(mat3_transpose(Rrest), canonical));
        Rt = orthonormal(Rt);
        fht::Quat q = quat_from_mat3(Rt);
        out[t].pos[0] = (m[3] + head_x_cm) * 0.01f;
        out[t].pos[1] = m[7] * 0.01f;
        out[t].pos[2] = (m[11] + head_z_cm) * 0.01f;
        out[t].quat[0] = q.w;
        out[t].quat[1] = q.x;
        out[t].quat[2] = q.y;
        out[t].quat[3] = q.z;
    }
    return true;
}

}  // namespace fht
