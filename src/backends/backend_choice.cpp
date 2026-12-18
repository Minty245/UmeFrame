// Select the tracking model settings for the requested backend.
#include <filesystem>
#include <fstream>

#include "backends/backend.h"
#include "common/config.h"

namespace fht {

bool select_tracking_model(const std::string& choice, Config& cfg) {
    std::string root = cfg.get_path("models_dir", "~/.local/share/frame-hand-tracking/models");
    std::string ume = cfg.get_path("umetrack_models", root + "/umetrack");
    auto have = [](const std::string& p) {
        std::error_code ec;
        return std::filesystem::is_regular_file(p, ec) && std::ifstream(p, std::ios::binary).good();
    };
    bool skel = have(ume + "/hand_model.json");  // Meta's hand (or, in older installs, UmeTrack's)
    bool meta_int8 = skel && have(ume + "/fwdpe_1view_int8.onnx") && have(ume + "/fwdpe_2view_int8.onnx");
    bool meta_float = skel && have(ume + "/fwdpe_1view.onnx") && have(ume + "/fwdpe_2view.onnx");
    std::string model = cfg.get_string("umetrack_model", "");
    bool model_meta = model == "meta" || model == "meta_int8";
    if (choice == "meta" || model_meta || (choice != "umetrack" && model.empty() && (meta_int8 || meta_float))) {
        if (!model_meta) cfg.set("umetrack_model", meta_int8 || !meta_float ? "meta_int8" : "meta");
        return true;
    }
    if (model != "int8_fine" && model != "float") cfg.set("umetrack_model", "int8");
    if (!cfg.has("mediapipe_hand_finder")) cfg.set("mediapipe_hand_finder", "palm");
    return false;
}

}  // namespace fht
