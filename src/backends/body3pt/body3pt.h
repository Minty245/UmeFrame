#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace fht {

// Builds the 9-float per-joint feature [tx,ty,tz,R00,R01,R02,R10,R11,R12] used by FBS_3PT/FBS_IOBT.
// Positions are centimetres; quaternion is (x,y,z,w) and is normalized.
void body3pt_joint_features(float tx_cm, float ty_cm, float tz_cm, float qx, float qy, float qz, float qw,
                            float out[9]);

struct Body3PTResult {
    float contact_classif[4] = {};
    float contact_classif_hip = 0.0f;
    float pose[69] = {};
    float hidden0[64] = {};
    float hidden1[64] = {};
};

class Body3PTModel {
public:
    Body3PTModel();
    ~Body3PTModel();
    Body3PTModel(const Body3PTModel&) = delete;
    Body3PTModel& operator=(const Body3PTModel&) = delete;

    bool load(const std::string& path, std::string& error);

    int time_window() const;
    int n_features() const;
    int n_joints() const;
    int head_offset() const;

    // window_tf: raw feature rows per time step, shape [time][features].
    // Runs recenter + rotation mask + normalize + SG0 + LSTM + SG1 + Conv, matching Meta's runtime.
    // h/c are 64-float hidden state in/out (zero-init for first call).
    bool forward_window(const float* window_tf, float* h, float* c, Body3PTResult& out, std::string& error);

    // Direct wrapper input [features][time] raw (already recentered, not normalized).
    bool forward_features(const float* features_ft, float* h, float* c, Body3PTResult& out,
                          bool normalize, std::string& error);

    struct Impl;
    Impl* impl_;
};

// Stateful per-frame wrapper: shift buffer + decimation + recenter + hidden state.
class Body3PTTracker {
public:
    Body3PTTracker();
    ~Body3PTTracker();
    Body3PTTracker(const Body3PTTracker&) = delete;
    Body3PTTracker& operator=(const Body3PTTracker&) = delete;

    void init(Body3PTModel* model, int stride = 1);
    void reset();
    // Push one raw feature frame (model n_features floats). Returns true when the model ran this call
    // (every `stride` calls starting with the first); `out` then holds the result.
    // On skipped calls returns false and `last()` remains the cached output.
    bool push(const float* feat, Body3PTResult& out, std::string& error);
    const Body3PTResult& last() const { return last_; }
    bool has_output() const { return has_output_; }
    int stride() const { return stride_; }

private:
    Body3PTModel* model_ = nullptr;
    int stride_ = 1;
    int threshold_ = 0;
    int counter_ = 0;
    int time_window_ = 27;
    int n_features_ = 27;
    int n_joints_ = 3;
    int head_offset_ = 0;
    int cols_ = 27;
    std::vector<float> buf_;  // [features][cols]
    float h_[64] = {};
    float c_[64] = {};
    Body3PTResult last_;
    bool has_output_ = false;
};

// Turns 30 Hz model outputs into 60 Hz/120 Hz pose steps by extrapolating each
// output parameter along the velocity from the previous two model results.
// Contacts and hidden state are copied from the latest model result.
class Body3PTExtrapolator {
public:
    void reset();
    void push(double t, const Body3PTResult& result);
    bool has_output() const { return has_last_; }
    Body3PTResult predict(double t) const;

private:
    Body3PTResult prev_;
    Body3PTResult last_;
    double t_prev_ = 0.0;
    double t_last_ = 0.0;
    bool has_prev_ = false;
    bool has_last_ = false;
};

}  // namespace fht
