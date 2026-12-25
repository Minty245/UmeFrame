// The surface keyboard's ONNX model (skb_v32_int8.onnx or skb_v32.onnx, from docs/meta_runtime/tools/skb/export_skb_onnx.py).
#include <algorithm>
#include <memory>

#include "backends/ort_session.h"
#include "backends/umetrack/surface_keyboard.h"

namespace fht {

namespace {
constexpr int kHeads = 8, kHeadDim = 48;
}

bool SurfaceKeyboard::load(const std::string& path, std::string& error) {
    auto net = std::make_shared<OrtSession>();
    if (!net->load(path, 1, error)) return false;
    if (!net->has_output("vocab_logits") || !net->has_output("new_conv_state")) {
        error = path + ": not the keyboard model (no vocab_logits / new_conv_state output)";
        return false;
    }
    std::vector<int64_t> ks = net->input_shape("k_cache");
    if (ks != std::vector<int64_t>{5, 2, kHeads, kCtx, kHeadDim} || !net->has_output("new_k")) {
        error = path + ": an older keyboard model: build Meta's models again (install_frame.ps1 -Models meta -Rebuild)";
        return false;
    }
    set_runner([net](const float* feat, const float* lat, float* out, State& st) {
        Tensor f{"hand_features", {1, 2, kPerHand}, std::vector<float>(feat, feat + 2 * kPerHand)};
        Tensor l{"latent", {1, 2, kLatent}, std::vector<float>(lat, lat + 2 * kLatent)};
        // The state is lent to the inputs, not copied (2.5 MB a frame).
        Tensor k{"k_cache", {5, 2, kHeads, kCtx, kHeadDim}, std::move(st.k)},
            v{"v_cache", {5, 2, kHeads, kCtx, kHeadDim}, std::move(st.v)},
            c{"conv_state", {5, 1, 2, 384, 6}, std::move(st.conv)};
        Tensor vo{"vocab_logits", {}, {}}, mo{"modifier_logits", {}, {}}, nk{"new_k", {}, {}}, nv{"new_v", {}, {}},
            nc{"new_conv_state", {}, {}};
        std::vector<Tensor*> ins{&f, &l, &k, &v, &c}, outs{&vo, &mo, &nk, &nv, &nc};
        std::string e;
        constexpr size_t kRow = 5 * 2 * kHeads * kHeadDim;
        const bool ok = net->run(ins, outs, e) && vo.data.size() == kKeys && mo.data.size() == kMods * 2 &&
                        nk.data.size() == kRow && nv.data.size() == kRow && nc.data.size() == c.data.size();
        st.k = std::move(k.data);
        st.v = std::move(v.data);
        st.conv = ok ? std::move(nc.data) : std::move(c.data);
        if (!ok) return false;
        std::copy(vo.data.begin(), vo.data.end(), out);
        std::copy(mo.data.begin(), mo.data.end(), out + kKeys);
        for (size_t i = 0; i < kRow / kHeadDim; ++i) {
            const size_t to = (i * kCtx + static_cast<size_t>(st.next)) * kHeadDim;
            std::copy_n(&nk.data[i * kHeadDim], kHeadDim, &st.k[to]);
            std::copy_n(&nv.data[i * kHeadDim], kHeadDim, &st.v[to]);
        }
        st.next = (st.next + 1) % kCtx;
        return true;
    });
    return true;
}

}  // namespace fht
