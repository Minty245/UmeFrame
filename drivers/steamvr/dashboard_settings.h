#pragma once

#include <atomic>
#include <filesystem>

namespace fht {

void run_steamvr_settings(const std::filesystem::path& driver_config, const std::atomic<bool>& stop);

}  // namespace fht
