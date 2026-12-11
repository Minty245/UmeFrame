#include "daemon/frame_sets.h"

#include <algorithm>
#include <cstdlib>

namespace fht {

FrameKind ExposureClassifier::classify(int camera, int64_t ts, float mean) {
    State& c = cams_[camera];
    FrameKind k = FrameKind::Unknown;
    if (c.seen) {
        // Rhythm: even gaps (fast camera mode) vs the pairs' short / long gaps.
        int64_t gap = ts - c.last_ts;
        bool even = gap > 0 && gap < kEvenMaxGapNs && c.prev_gap > 0 && std::llabs(gap - c.prev_gap) <= kEvenNs;
        c.even_run = even ? c.even_run + 1 : 0;
        c.uneven_run = even ? 0 : c.uneven_run + 1;
        c.prev_gap = gap > 0 && gap < kEvenMaxGapNs ? gap : 0;
        float hi = std::max(mean, c.last_mean), lo = std::min(mean, c.last_mean);
        bool contrast = hi >= kContrast * lo && hi - lo >= kMinStep;
        // Steady ends at the first contrast call (dark frames are back) or when the rhythm stays uneven (pairs in a
        // dark room); a dropped frame here and there (one or two uneven gaps) doesn't end it.
        if (contrast) c.even_run = 0, c.steady = false;
        else if (c.even_run >= kSteadyRun) c.steady = true;
        else if (c.uneven_run >= kUnsteadyRun) c.steady = false;
        if (c.steady) {
            k = FrameKind::Scene;
        } else if (contrast) {
            // Clear call against the previous frame, which was then the other kind: note its level too.
            k = mean > c.last_mean ? FrameKind::Scene : FrameKind::Dark;
            float& other = k == FrameKind::Scene ? c.dark_level : c.scene_level;
            other = other < 0 ? c.last_mean : other + 0.2f * (c.last_mean - other);
            c.clear_ts = ts;
        } else if (c.scene_level >= 0 && c.dark_level >= 0 && std::llabs(ts - c.clear_ts) < kLevelsNs) {
            k = mean > 0.5f * (c.scene_level + c.dark_level) ? FrameKind::Scene : FrameKind::Dark;
        } else if (ts > c.last_ts) {
            k = ts - c.last_ts >= kSceneGapNs ? FrameKind::Scene : FrameKind::Dark;
        }
        if (k != FrameKind::Unknown) {
            float& level = k == FrameKind::Scene ? c.scene_level : c.dark_level;
            level = level < 0 ? mean : level + 0.2f * (mean - level);
        }
        // Diagnostics: which place in the pair the scene frames hold (one interval only; a longer gap spans a
        // dropped frame and says nothing).
        if (k == FrameKind::Scene && !c.steady && ts > c.last_ts) {
            int64_t gap = ts - c.last_ts;
            int slot = gap < kSceneGapNs ? 1 : gap < 28'000'000 ? 0 : -1;
            if (slot >= 0) {
                if (c.slot >= 0 && slot != c.slot) ++swaps_;
                c.slot = slot;
            }
        }
    }
    c.seen = true;
    c.last_ts = ts;
    c.last_mean = mean;
    return k;
}

namespace {
// The open set taken at the same moment that has nothing from this camera yet (or a new one).
FrameSet& set_for(std::vector<FrameSet>& open, int camera, int64_t ts) {
    for (auto& s : open) {
        if (std::llabs(s.timestamp_ns - ts) > FrameSetBuilder::kSameMomentNs) continue;
        bool has = std::any_of(s.members.begin(), s.members.end(), [&](const SetMember& x) { return x.camera == camera; }) ||
                   std::find(s.absent.begin(), s.absent.end(), camera) != s.absent.end();
        if (!has) return s;
    }
    open.push_back(FrameSet{ts, {}, {}});
    return open.back();
}
}  // namespace

void FrameSetBuilder::note(int camera, int64_t ts) {
    Rhythm& r = rhythm_[camera];
    if (r.last_ts && ts > r.last_ts) {
        if (r.n == r.gaps.size()) {
            std::move(r.gaps.begin() + 1, r.gaps.end(), r.gaps.begin());
            --r.n;
        }
        r.gaps[r.n++] = ts - r.last_ts;
    } else if (r.last_ts && ts < r.last_ts) {
        r.n = 0;  // time went back (a reconnect): start over
    }
    r.last_ts = ts;
}

int64_t FrameSetBuilder::next_due(const Rhythm& r) const {
    // The shortest period (in gaps) that the last gaps repeat with, within 1.5 ms, seen at least twice over.
    for (std::size_t p = 1; p <= 3; ++p) {
        if (r.n < 2 * p + 1) continue;
        bool steady = true;
        for (std::size_t i = p; i < r.n && steady; ++i) steady = std::llabs(r.gaps[i] - r.gaps[i - p]) < 1'500'000;
        if (steady) return r.last_ts + r.gaps[r.n - p];
    }
    return 0;
}

void FrameSetBuilder::add(const SetMember& m, const std::function<void(const FrameSet&)>& out) {
    note(m.camera, m.timestamp_ns);
    FrameSet& target = set_for(open_, m.camera, m.timestamp_ns);
    if (target.members.empty()) target.timestamp_ns = m.timestamp_ns;  // a set of absences only so far
    target.members.push_back(m);
    target.timestamp_ns = std::min(target.timestamp_ns, m.timestamp_ns);
    flush(m.timestamp_ns, out);
}

void FrameSetBuilder::absent(int camera, int64_t ts, const std::function<void(const FrameSet&)>& out) {
    note(camera, ts);
    set_for(open_, camera, ts).absent.push_back(camera);
    flush(ts, out);
}

void FrameSetBuilder::flush(int64_t newest, const std::function<void(const FrameSet&)>& out) {
    // Emit finished sets, oldest first: every camera in (a frame, or a non-scene frame at that moment), or stale.
    // A set of absences only (every camera took a controller frame) is just dropped.
    std::sort(open_.begin(), open_.end(), [](const FrameSet& a, const FrameSet& b) { return a.timestamp_ns < b.timestamp_ns; });
    for (auto it = open_.begin(); it != open_.end();) {
        int accounted = static_cast<int>(it->members.size() + it->absent.size());
        const int64_t limit = it->timestamp_ns + kSameMomentNs;
        // Cameras with nothing due at this moment: already past it, or next frame due after it (steady rhythm).
        for (auto& [cam, r] : rhythm_) {
            if (accounted >= expected_) break;
            bool in = std::any_of(it->members.begin(), it->members.end(), [&](const SetMember& x) { return x.camera == cam; }) ||
                      std::find(it->absent.begin(), it->absent.end(), cam) != it->absent.end();
            if (in || newest - r.last_ts > 1'000'000'000) continue;  // in the set, or not running
            if (r.last_ts > limit) {
                ++accounted;
                continue;
            }
            const int64_t due = next_due(r);
            if (due && due > limit) ++accounted;
        }
        bool done = accounted >= expected_;
        bool stale = newest - it->timestamp_ns > kMaxWaitNs;
        if (done || stale) {
            if (!it->members.empty()) {
                (static_cast<int>(it->members.size()) >= expected_ ? full_ : partial_)++;
                if (!done) ++expired_;
                out(*it);
            }
            it = open_.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace fht
