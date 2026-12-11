// resolve_backend: the user's choice of tracking (backend = auto | meta | umetrack | ...) -> the backend to build and
// the model settings that go with it. See backend.h.
#include <filesystem>
#include <fstream>

#include "backends/backend.h"
#include "common/config.h"

namespace fht {

std::string resolve_backend(const std::string& choice, Config& cfg, std::string& note) {
    std::string root = cfg.get_path("models_dir", "~/.local/share/frame-hand-tracking/models");
    std::string ume = cfg.get_path("umetrack_models", root + "/umetrack");
    auto have = [](const std::string& p) {
        std::error_code ec;
        return std::filesystem::is_regular_file(p, ec) && std::ifstream(p, std::ios::binary).good();
    };
    bool skel = have(ume + "/hand_model.json");  // Meta's hand (or, in older installs, UmeTrack's)
    bool ume_skel = skel || have(ume + "/umetrack_hand_model.json");  // UmeTrack's own, next to Meta's
    bool meta_int8 = skel && have(ume + "/fwdpe_1view_int8.onnx") && have(ume + "/fwdpe_2view_int8.onnx");
    bool meta_float = skel && have(ume + "/fwdpe_1view.onnx") && have(ume + "/fwdpe_2view.onnx");
    bool ume_files = ume_skel && have(ume + "/umetrack_1view_int8.onnx") && have(ume + "/umetrack_2view_int8.onnx");
    std::string model = cfg.get_string("umetrack_model", "");
    bool model_meta = model == "meta" || model == "meta_int8";
    std::string c = choice;
    if (c == "umetrack" && model_meta) c = "meta";  // older configs
    if (c == "auto") {
        if (model_meta || (model.empty() && (meta_int8 || meta_float))) c = "meta";
        else if (ume_files || !model.empty()) c = "umetrack";
        else c = "mediapipe";
        note = c == "meta" ? "auto: Meta's models are installed, using them"
             : c == "umetrack" ? "auto: using UmeTrack (Meta's models aren't installed)"
             : "auto: neither Meta's nor UmeTrack's models are installed, using MediaPipe alone";
    }
    if (c == "meta") {
        if (!model_meta) cfg.set("umetrack_model", meta_int8 || !meta_float ? "meta_int8" : "meta");
        if (note.empty()) note = "Meta's models";
        return "umetrack";
    }
    if (c == "umetrack") {
        if (model != "int8_fine" && model != "float") cfg.set("umetrack_model", "int8");
        if (!cfg.has("mediapipe_hand_finder")) cfg.set("mediapipe_hand_finder", "palm");
        if (note.empty()) note = "UmeTrack, hands found by MediaPipe";
        return "umetrack";
    }
    return c;
}

std::string fallback_backend(const std::string& backend, const Config& cfg) {
    if (backend != "umetrack") return "";
    std::string model = cfg.get_string("umetrack_model", "");
    return model == "meta" || model == "meta_int8" ? "umetrack" : "mediapipe";
}

}  // namespace fht
