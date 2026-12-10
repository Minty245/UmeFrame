#pragma once

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace fht {

// Frame SteamVR emits this renderer state in XRClientDelegate SessionSettingsChanged. A mode of
// zero is off. The camera preference and whether the dashboard is open don't indicate Room View.
inline std::optional<bool> room_view_state(std::string_view line) {
    constexpr std::string_view key = "\"currentRoomViewRenderingMode\"";
    auto pos = line.find(key);
    if (pos == line.npos) return {};
    line.remove_prefix(pos + key.size());
    pos = line.find_first_not_of(" \t");
    if (pos == line.npos || line[pos] != ':') return {};
    line.remove_prefix(pos + 1);
    pos = line.find_first_not_of(" \t");
    if (pos == line.npos) return {};
    line.remove_prefix(pos);
    int mode = -1;
    auto end = line.data() + line.size();
    auto parsed = std::from_chars(line.data(), end, mode);
    if (parsed.ec != std::errc{} || mode < 0) return {};
    auto tail = std::string_view(parsed.ptr, static_cast<size_t>(end - parsed.ptr));
    if (tail.find_first_not_of(" \t,}\r") != tail.npos) return {};
    return mode != 0;
}

class RoomViewLog {
public:
    explicit RoomViewLog(std::string path) : path_(std::move(path)) {}
    bool poll();

private:
    std::string path_, line_;
    uint64_t device_ = 0, inode_ = 0;
    int64_t offset_ = 0;
    bool active_ = false;
};

}  // namespace fht
