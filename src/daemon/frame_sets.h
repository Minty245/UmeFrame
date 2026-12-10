// Turns the camera stream into "frame sets": one scene frame from each tracking camera, all taken at the same
// moment. Pure logic (no I/O), so it is unit tested.
//
// The Frame's tracking cameras alternate two exposures (docs/FRAME_HARDWARE.md): a scene frame (normal exposure,
// mean brightness ~60-140) and a dark frame (controller LEDs, ~2-4). Each frame is sorted the moment it arrives, by
// brightness against the same camera's previous frame: much brighter = scene, much darker = dark. A frame about as
// bright as the previous one (a frame was dropped, so two of a kind came in a row) goes to whichever kind's recent
// level it is nearer. There is no rhythm to learn, so a camera that restarts or swaps which beat holds the normal
// exposure costs no frames. Only when the two kinds haven't been told apart for a second (lights off) does timing
// decide: a frame >= 12 ms after the previous one is a scene frame (scene -> next ~8.3 ms, dark -> next ~21.7 ms).
// Fast camera mode (XRService's SLAM-only streaming, no controller frames): frames come evenly spaced (45 or 90 a
// second) at one brightness. Once a camera's gaps have been even for a while with no brightness contrast, every
// frame is a scene frame ("steady"); the first clear contrast call ends that at once.
// All cameras expose together, so a set is every camera's scene frame within a few ms of each other.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace fht {

enum class FrameKind { Scene, Dark, Unknown };

class ExposureClassifier {
public:
    // Call for every frame of one camera, in order. `timestamp_ns`: V4L2 buffer timestamp; `mean`: the frame's mean
    // brightness (0-255, a coarse sample is enough). Unknown only for a camera's first frame.
    FrameKind classify(int camera, int64_t timestamp_ns, float mean);
    // Times a camera's scene frame moved to the other place in its pair (after the short gap instead of the long
    // one, or back): the camera swapped its beats. For the log; the sorting follows on its own.
    int swaps() const { return swaps_; }
    // Forget every camera (sorted afresh from the next frames).
    void reset() { cams_.clear(); }
    // The camera sends evenly spaced frames with no dark ones (fast camera mode): every frame is a scene frame.
    bool steady(int camera) const {
        auto it = cams_.find(camera);
        return it != cams_.end() && it->second.steady;
    }
    static constexpr int64_t kSceneGapNs = 12'000'000;
    static constexpr float kContrast = 3.0f;     // this many times brighter / darker than the previous frame...
    static constexpr float kMinStep = 8.0f;      // ...and at least this much (on 0-255), for a clear call
    static constexpr int64_t kLevelsNs = 1'000'000'000;  // the kinds' levels are trusted this long after a clear call
    static constexpr int64_t kEvenNs = 2'500'000;     // two gaps this close count as an even rhythm (pairs differ ~13 ms)
    static constexpr int64_t kEvenMaxGapNs = 40'000'000;
    static constexpr int kSteadyRun = 12;             // even gaps in a row, with no contrast call meanwhile, for steady
    static constexpr int kUnsteadyRun = 4;            // uneven gaps in a row that end it

private:
    struct State {
        bool seen = false;
        int64_t last_ts = 0;
        float last_mean = 0;
        float scene_level = -1, dark_level = -1;  // recent brightness of each kind
        int64_t clear_ts = 0;                     // last clear (contrast) call
        int slot = -1;                            // where scene frames sit: 0 after the long gap, 1 after the short
        int64_t prev_gap = 0;                     // the gap before the previous frame
        int even_run = 0;                         // even gaps in a row since the last contrast call
        int uneven_run = 0;                       // uneven gaps in a row
        bool steady = false;                      // fast camera mode: every frame is a scene frame
    };
    std::map<int, State> cams_;
    int swaps_ = 0;
};

struct SetMember {
    int camera = 0;      // caller's camera id (index into the rig)
    int64_t timestamp_ns = 0;
    uint64_t token = 0;  // caller's handle for the frame data (e.g. a slot index)
};

struct FrameSet {
    int64_t timestamp_ns = 0;  // earliest member's timestamp
    std::vector<SetMember> members;
    std::vector<int> absent;   // cameras that took a dark (or unsorted) frame at this moment: nothing to wait for
};

class FrameSetBuilder {
public:
    // `expected`: number of cameras a full set has.
    explicit FrameSetBuilder(int expected) : expected_(expected) {}
    void set_expected(int n) { expected_ = n; }

    // Add a scene frame. Emits (via `out`) every set that is now finished: full, or older than `max_wait_ns` behind
    // the newest frame seen (a camera dropped a frame). Partial sets are emitted too; `members.size()` tells.
    void add(const SetMember& m, const std::function<void(const FrameSet&)>& out);
    // A camera's frame at this moment wasn't a scene frame (a controller frame): the set taken at the same moment
    // needn't wait for it. With XRService's controller mode at a higher SLAM rate, some cameras give a scene frame
    // while another gives a controller frame (Minty, 2026-12-09: mode 4 at 60 Hz, 60 sets/s, half of them partial),
    // and every such set waited kMaxWaitNs (20 ms) for a frame that was never coming.
    void absent(int camera, int64_t timestamp_ns, const std::function<void(const FrameSet&)>& out);

    static constexpr int64_t kSameMomentNs = 4'000'000;  // cameras expose within ~1 ms; generous
    static constexpr int64_t kMaxWaitNs = 20'000'000;

    uint64_t full_sets() const { return full_; }
    uint64_t partial_sets() const { return partial_; }
    uint64_t expired_sets() const { return expired_; }
    void reset_pending() { open_.clear(); rhythm_.clear(); }

private:
    void flush(int64_t newest, const std::function<void(const FrameSet&)>& out);
    // Each camera's rhythm: the gaps between its frames (scene or not). In XRService's controller mode at 60 the
    // lower cameras repeat 8.4 / 8.4 / 16.7 ms (scene frames evenly every 16.7) while the upper camera repeats
    // 25.1 / 8.4 (a scene frame every 33.4): every other set has no upper frame at all, and waited 20 ms for it
    // (Minty, 2026-12-09: laggy, choppy without the motion model). A repeating pattern (period 1-3 gaps) predicts
    // the camera's next frame; a camera whose next frame is due after a set's moment isn't waited for.
    struct Rhythm {
        int64_t last_ts = 0;
        std::array<int64_t, 7> gaps{};
        std::size_t n = 0;  // two periods of three gaps plus one confirming gap, newest last
    };
    void note(int camera, int64_t ts);
    int64_t next_due(const Rhythm& r) const;  // 0 = no steady pattern
    std::map<int, Rhythm> rhythm_;
    int expected_;
    std::vector<FrameSet> open_;
    uint64_t full_ = 0, partial_ = 0, expired_ = 0;
};

}  // namespace fht
