#pragma once

#include <condition_variable>
#include <filesystem>
#include <mutex>

namespace fht {

class DashboardSettingsWorker {
public:
    void run(const std::filesystem::path& driver_config);
    void update(bool visible, bool settings_changed);
    void stop();

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool visible_ = false;
    bool visibility_changed_ = false;
    bool settings_changed_ = false;
    bool stopping_ = false;
};

}  // namespace fht
