// The tracker's side of hand_model = passthrough: cuts each tracked hand out of the camera pictures it was tracked in
// and hands it to fht_handview (common/hand_photo.h). Costs nothing while fht_handview doesn't ask for them.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "backends/backend.h"
#include "common/hand_photo.h"

namespace fht {

class HandPhotoWriter {
public:
    explicit HandPhotoWriter(std::string file) : file_(std::move(file)) {}
    ~HandPhotoWriter() { stop(); }
    HandPhotoWriter(const HandPhotoWriter&) = delete;
    HandPhotoWriter& operator=(const HandPhotoWriter&) = delete;

    // After each tracked frame set. `now_ns`: CLOCK_MONOTONIC. Returns whether pictures are wanted.
    bool write(const CameraRig& rig, const BackendInput& in, const BackendOutput& out, int64_t now_ns);

    // One hand's photo from these frames (joints in the head frame); false if no camera sees enough of it.
    // `primary`: the camera shown first last time (-1: none), kept while it's nearly as good; updated. `around_m`:
    // how much around the hand to take along.
    static bool cut(const CameraRig& rig, const BackendInput& in, const HandState& hand, int& primary, handphoto::Photo& out,
                    float around_m = 0);

private:
    void stop();
    std::string file_;
    handphoto::Shared* shared_ = nullptr;
    int64_t tried_ns_ = 0;
    std::array<int, 2> primary_{-1, -1};
    std::unique_ptr<handphoto::Photo> photo_;
};

}  // namespace fht
