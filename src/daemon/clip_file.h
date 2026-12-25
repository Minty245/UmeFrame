// Clips: a few seconds of what the tracker gets (every camera image at full quality, head poses, calibration), to run
// the same moment through different settings afterwards. tools/record_clip.sh records one, tools/fht_clip_replay.cpp
// replays it. They show your room and hold your headset's calibration, so they stay on the headset. About 130 MB a second.
//
// Recording starts when the file clip::request_path() appears, holding "<seconds> <output file>".
#pragma once
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "backends/backend.h"

namespace fht {

namespace clip {

constexpr char kMagic[8] = {'F', 'H', 'T', 'C', 'L', 'I', 'P', '1'};

struct Camera {
    char name[24]{};
    int32_t width = 0, height = 0, calibrated = 0, pad = 0;
    KB4 kb4;
    Pose head_from_camera;
};
struct Set {
    int32_t frames = 0;
    uint8_t head_valid = 0, motion_valid = 0, paused = 0, held = 0;
    Pose head;
};
struct Frame {
    int32_t camera = 0, width = 0, height = 0, pad = 0;
    int64_t timestamp_ns = 0;
};
static_assert(std::is_trivially_copyable_v<Camera> && std::is_trivially_copyable_v<Set> &&
              std::is_trivially_copyable_v<Frame>);

inline std::string request_path() {
    const char* run = std::getenv("XDG_RUNTIME_DIR");
    return run && *run ? std::string(run) + "/fht-record-clip" : "";  // only you can write there
}

}  // namespace clip

// Written on a thread of its own, so the disk doesn't hold up tracking. When it can't keep up, sets are left out and
// counted.
class ClipRecorder {
public:
    ~ClipRecorder() { finish(); }

    // Looks for a request now and then, and takes this set if one is running. Returns a line for the log, or "".
    std::string add(const CameraRig& rig, const BackendInput& in) {
        std::string note;
        if (!active_ && ++polls_ % 10 == 0) note = poll(rig);
        if (!active_ || in.frames.empty()) return note;
        const int64_t t = in.frames[0].timestamp_ns;
        if (!first_ns_) first_ns_ = t;
        if (t - first_ns_ >= length_ns_) {
            finish();
            return "clip: " + std::to_string(written_) + " camera moments saved to " + path_ +
                   (failed_ ? " (the disk ran out or failed: it's cut short)" : "") +
                   (dropped_ ? ", " + std::to_string(dropped_) + " left out (disk too slow)" : "");
        }
        Item item;
        item.set.frames = static_cast<int32_t>(in.frames.size());
        item.set.head_valid = in.head_valid, item.set.motion_valid = in.motion_valid;
        item.set.paused = in.paused, item.set.held = in.held;
        item.set.head = in.head;
        for (const auto& f : in.frames) item.frames.push_back(f.retain());
        {
            std::lock_guard<std::mutex> l(m_);
            if (queue_.size() >= kMaxQueue) ++dropped_;
            else queue_.push_back(std::move(item));
        }
        cv_.notify_one();
        return note;
    }

private:
    static constexpr size_t kMaxQueue = 45;  // sets waiting for the disk, about 200 MB
    struct Item {
        clip::Set set;
        std::vector<CameraFrame> frames;
    };

    std::string poll(const CameraRig& rig) {
        const std::string req = clip::request_path();
        if (req.empty()) return "";
        FILE* r = std::fopen(req.c_str(), "r");
        if (!r) return "";
        double seconds = 0;
        char path[512] = "";
        const int n = std::fscanf(r, "%lf %511[^\n]", &seconds, path);
        std::fclose(r);
        std::remove(req.c_str());
        if (n != 2 || seconds <= 0 || seconds > 120) return "clip: request not understood (\"<seconds, up to 120> <file>\")";
        file_ = std::fopen(path, "wb");
        if (!file_) return std::string("clip: can't write ") + path;
        path_ = path;
        bool ok = std::fwrite(clip::kMagic, sizeof(clip::kMagic), 1, file_) == 1;
        const int32_t cameras = static_cast<int32_t>(rig.cameras.size());
        ok &= std::fwrite(&cameras, sizeof(cameras), 1, file_) == 1;
        for (const auto& c : rig.cameras) {
            clip::Camera o;
            std::snprintf(o.name, sizeof(o.name), "%s", c.name.c_str());
            o.width = c.width, o.height = c.height, o.calibrated = c.calibrated;
            o.kb4 = c.kb4, o.head_from_camera = c.head_from_camera;
            ok &= std::fwrite(&o, sizeof(o), 1, file_) == 1;
        }
        length_ns_ = static_cast<int64_t>(seconds * 1e9);
        first_ns_ = 0;
        written_ = dropped_ = 0;
        failed_ = !ok;
        stop_ = false;
        active_ = true;
        writer_ = std::thread([this] { write_loop(); });
        return "clip: recording " + std::to_string(static_cast<int>(seconds)) + " s to " + path_;
    }

    void write_loop() {
        std::vector<uint8_t> packed;
        for (;;) {
            Item item;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) return;
                item = std::move(queue_.front());
                queue_.pop_front();
            }
            if (failed_) continue;
            bool ok = std::fwrite(&item.set, sizeof(item.set), 1, file_) == 1;
            for (const auto& f : item.frames) {
                clip::Frame h;
                h.camera = f.camera_index, h.width = f.width, h.height = f.height, h.timestamp_ns = f.timestamp_ns;
                ok = ok && std::fwrite(&h, sizeof(h), 1, file_) == 1;
                for (int y = 0; ok && y < f.height; ++y)
                    ok = std::fwrite(f.data + static_cast<size_t>(y) * f.stride, 1, f.width, file_) == static_cast<size_t>(f.width);
            }
            if (ok) ++written_;
            else failed_ = true;
        }
    }

    void finish() {
        if (!active_) return;
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_one();
        writer_.join();
        if (std::fclose(file_) != 0) failed_ = true;
        file_ = nullptr;
        active_ = false;
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::thread writer_;
    FILE* file_ = nullptr;
    std::string path_;
    bool active_ = false, stop_ = false;
    // Written by the writer thread, read after it's joined.
    bool failed_ = false;
    int written_ = 0, dropped_ = 0;
    unsigned polls_ = 0;
    int64_t first_ns_ = 0, length_ns_ = 0;
};

// Reads a clip back, one moment at a time.
class ClipReader {
public:
    ~ClipReader() {
        if (file_) std::fclose(file_);
    }
    bool open(const std::string& path, CameraRig& rig, std::string& error) {
        file_ = std::fopen(path.c_str(), "rb");
        char magic[sizeof(clip::kMagic)];
        int32_t cameras = 0;
        if (!file_ || std::fread(magic, sizeof(magic), 1, file_) != 1 || std::memcmp(magic, clip::kMagic, sizeof(magic)) != 0 ||
            std::fread(&cameras, sizeof(cameras), 1, file_) != 1 || cameras < 1 || cameras > 16) {
            error = path + (file_ ? " isn't a clip" : " can't be opened");
            return false;
        }
        rig.cameras.clear();
        for (int i = 0; i < cameras; ++i) {
            clip::Camera c;
            if (std::fread(&c, sizeof(c), 1, file_) != 1) {
                error = path + " is cut short";
                return false;
            }
            c.name[sizeof(c.name) - 1] = 0;
            CameraCalibration o;
            o.name = c.name, o.width = c.width, o.height = c.height, o.calibrated = c.calibrated != 0;
            o.kb4 = c.kb4, o.head_from_camera = c.head_from_camera;
            rig.cameras.push_back(o);
        }
        return true;
    }
    // False at the end (or where the clip is cut short).
    bool next(BackendInput& in) {
        in = BackendInput();
        clip::Set s;
        if (std::fread(&s, sizeof(s), 1, file_) != 1 || s.frames < 1 || s.frames > 16) return false;
        in.head_valid = s.head_valid, in.motion_valid = s.motion_valid, in.paused = s.paused, in.held = s.held;
        in.head = s.head;
        for (int i = 0; i < s.frames; ++i) {
            clip::Frame h;
            if (std::fread(&h, sizeof(h), 1, file_) != 1 || h.width < 1 || h.height < 1 || h.width > 8192 || h.height > 8192) return false;
            auto px = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(h.width) * h.height);
            if (std::fread(px->data(), 1, px->size(), file_) != px->size()) return false;
            CameraFrame f;
            f.camera_index = h.camera, f.timestamp_ns = h.timestamp_ns;
            f.width = f.stride = h.width, f.height = h.height;
            f.data = px->data();
            f.storage = std::move(px);
            in.frames.push_back(std::move(f));
        }
        return true;
    }

private:
    FILE* file_ = nullptr;
};

}  // namespace fht
