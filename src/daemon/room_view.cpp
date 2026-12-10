#include "daemon/room_view.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>

namespace fht {

bool RoomViewLog::poll() {
    const int fd = open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return active_;
    struct stat info{};
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
        close(fd);
        return active_;
    }
    if (inode_ != info.st_ino || device_ != info.st_dev || offset_ > info.st_size) {
        inode_ = info.st_ino;
        device_ = info.st_dev;
        // The last mode change may be much older than the tail of the log.
        offset_ = 0;
        line_.clear();
    }
    char buffer[4096];
    while (offset_ < info.st_size) {
        const auto count = pread(fd, buffer, std::min<int64_t>(sizeof(buffer), info.st_size - offset_), offset_);
        if (count <= 0) break;
        offset_ += count;
        std::string_view chunk(buffer, static_cast<size_t>(count));
        while (!chunk.empty()) {
            const auto newline = chunk.find('\n');
            const auto part = chunk.substr(0, newline);
            line_.append(part.substr(0, sizeof(buffer) - line_.size()));
            if (newline == chunk.npos) break;
            if (auto state = room_view_state(line_)) active_ = *state;
            line_.clear();
            chunk.remove_prefix(newline + 1);
        }
    }
    close(fd);
    return active_;
}

}  // namespace fht
