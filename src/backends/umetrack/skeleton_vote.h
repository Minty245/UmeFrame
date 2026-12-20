// "Is MediaPipe looking at the same hand as the tracker?" (umetrack_skeleton_max).
//
// The presence check asks MediaPipe's landmark model whether the crop around a followed hand shows a hand. On some
// objects it says yes (things on a table in window light, the edge of a bright patch on the floor, a lamp), and the
// tracker then follows that object for as long as you look at it. But the same model run also says where it sees
// the hand's joints, and on such an object those don't line up with the tracker's own joints, while on a real hand
// they do, in any pose (Frame recordings 2026-12-17/18, 318 s of real hands, 61 s of objects: median distance 0.07-0.17
// of the hand's size on hands, 0.42-0.66 on the objects that passed the presence check).
//
// So: per check, the median distance between the two skeletons in the picture, in units of the hand's size; and a
// vote over the last checks. A hand that MediaPipe sees but somewhere else/in another shape in most recent checks is
// not a hand.
#pragma once

#include <algorithm>
#include <cmath>

namespace fht {

// Median distance between two sets of n image points (x, y pairs), divided by `hand_px` (the hand's extent in the
// picture). n <= 32. Returns a large number when hand_px isn't positive.
inline float skeleton_distance(const float* a, const float* b, int n, float hand_px) {
    if (hand_px <= 0 || n <= 0 || n > 32) return 1e9f;
    float d[32];
    for (int j = 0; j < n; ++j) d[j] = std::hypot(a[2 * j] - b[2 * j], a[2 * j + 1] - b[2 * j + 1]);
    std::nth_element(d, d + n / 2, d + n);
    return d[n / 2] / hand_px;
}

// The last `window` checks (up to 32): each one says whether the skeletons disagreed.
struct SkeletonVote {
    unsigned bits = 0;
    int count = 0;
    // Start over; `prefill` checks are counted as disagreeing (a find where an object was just dropped).
    void reset(int prefill = 0) {
        count = std::clamp(prefill, 0, 32);
        bits = count >= 32 ? ~0u : (1u << count) - 1u;
    }
    // Adds a check; true when at least `need` of the last `window` disagreed.
    bool push(bool disagree, int window, int need) {
        window = std::clamp(window, 1, 32);
        bits = (bits << 1) | (disagree ? 1u : 0u);
        if (window < 32) bits &= (1u << window) - 1u;
        count = std::min(count + 1, window);
        return disagreeing() >= need;
    }
    int disagreeing() const {
        int n = 0;
        for (unsigned b = bits; b; b &= b - 1) ++n;
        return n;
    }
};

}  // namespace fht
