// The surface touchpad's ONNX model (stp_v32_int8.onnx or stp_v32.onnx, from docs/meta_runtime/tools/stp/export_stp_onnx.py).
#include <memory>

#include "backends/ort_session.h"
#include "backends/umetrack/surface_touchpad.h"

namespace fht {

bool SurfaceTouchpad::load(const std::string& path, std::string& error) {
    auto net = std::make_shared<OrtSession>();
    if (!net->load(path, 1, error)) return false;
    if (!net->has_output("new_conv_state")) {
        error = path + ": not the touchpad model (no new_conv_state output)";
        return false;
    }
    set_runner([net](const float* in, float* out, State& st) {
        Tensor f{"feature", {1, kInput}, std::vector<float>(in, in + kInput)};
        Tensor lt{"last_tip", {1, kDigits, 3}, st.last_tip}, lw{"last_wrist", {1, 3}, st.last_wrist};
        Tensor k{"k_cache", {6, 1, 31, 128}, st.k}, v{"v_cache", {6, 1, 31, 128}, st.v}, c{"conv_state", {6, 1, 128, 15}, st.conv};
        Tensor o{"fingers", {}, {}}, nt{"new_last_tip", {}, {}}, nw{"new_last_wrist", {}, {}}, nk{"new_k_cache", {}, {}},
            nv{"new_v_cache", {}, {}}, nc{"new_conv_state", {}, {}};
        std::vector<Tensor*> ins{&f, &lt, &lw, &k, &v, &c}, outs{&o, &nt, &nw, &nk, &nv, &nc};
        std::string e;
        if (!net->run(ins, outs, e) || o.data.size() != kDigits * 5) return false;
        std::copy(o.data.begin(), o.data.end(), out);
        st.last_tip = std::move(nt.data);
        st.last_wrist = std::move(nw.data);
        st.k = std::move(nk.data);
        st.v = std::move(nv.data);
        st.conv = std::move(nc.data);
        return true;
    });
    return true;
}

}  // namespace fht
