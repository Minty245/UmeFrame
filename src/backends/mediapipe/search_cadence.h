#pragma once

#include <cstdint>

namespace fht::mediapipe {

// A 60 Hz lower pair can supply twice as many scene images as the upper pair.
// Alternate when both have a usable frame and retain the turn when one is absent.
class CameraPairSearch {
public:
    bool choose_upper(bool lower, bool upper) {
        if (!upper || !lower) return upper;
        bool use_upper = next_upper_;
        next_upper_ = !next_upper_;
        return use_upper;
    }

private:
    bool next_upper_ = false;
};

// Once a camera with one hand is due, keep it eligible until the shared search budget reaches it.
class SearchCadence {
public:
    void advance() { ++frame_; }
    void searched() { last_search_ = frame_; }

    bool due(int active_hands, int interval) const {
        return active_hands == 0 || (active_hands == 1 &&
            (last_search_ == 0 || frame_ - last_search_ >= static_cast<uint64_t>(interval)));
    }

private:
    uint64_t frame_ = 0;
    uint64_t last_search_ = 0;
};

}  // namespace fht::mediapipe
