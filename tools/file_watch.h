// Tells when a file has been written or replaced, without looking at it over and over: Linux reports the change (inotify).
#pragma once
#include <sys/inotify.h>
#include <unistd.h>

#include <filesystem>
#include <string>

namespace fht {

class FileWatch {
public:
    // The folder is watched, not the file: settings are saved by replacing the file.
    explicit FileWatch(const std::filesystem::path& file) : name_(file.filename().string()) {
        fd_ = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
        if (fd_ >= 0 && inotify_add_watch(fd_, file.parent_path().c_str(), IN_CLOSE_WRITE | IN_MOVED_TO) < 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }
    ~FileWatch() {
        if (fd_ >= 0) ::close(fd_);
    }
    FileWatch(const FileWatch&) = delete;
    FileWatch& operator=(const FileWatch&) = delete;

    bool ok() const { return fd_ >= 0; }
    // Whether it changed since the last call. Doesn't wait.
    bool changed() {
        alignas(inotify_event) char buf[4096];
        bool hit = false;
        for (ssize_t n; fd_ >= 0 && (n = ::read(fd_, buf, sizeof(buf))) > 0;) {
            for (char* p = buf; p < buf + n;) {
                const auto* e = reinterpret_cast<const inotify_event*>(p);
                hit = hit || (e->mask & IN_Q_OVERFLOW) || (e->len && name_ == e->name);
                p += sizeof(inotify_event) + e->len;
            }
        }
        return hit;
    }

private:
    int fd_ = -1;
    std::string name_;
};

}  // namespace fht
