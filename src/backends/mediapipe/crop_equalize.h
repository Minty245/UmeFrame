// Local contrast equalisation of a hand crop before MediaPipe's presence check (umetrack_check_equalize).
//
// A hand lying on something dark in front of a busy, bright background (window light on the floor, lamps) is a low
// contrast blob in the crop, and the presence model scores it as "no hand" although it's plainly there; with the
// contrast spread out locally it scores as a hand again (Frame recording 2026-12-18: checks under 0.3 on a hand
// resting on an armrest went from 22% to 8%). This is contrast-limited adaptive histogram equalisation (CLAHE) with
// a 4x4 grid and clip limit 2: 0.15 ms for the 224x224 crop on a desktop core, in the background check thread, and
// only when the plain crop failed (or to settle a skeleton disagreement).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace fht::mediapipe {

// `gray`: size x size pixels, changed in place. `size` must be a multiple of kEqualizeTiles (else: left as it is).
constexpr int kEqualizeTiles = 4;
inline void equalize_gray(uint8_t* gray, int size) {
    const int T = kEqualizeTiles;
    if (size <= 0 || size % T) return;
    const int ts = size / T, area = ts * ts, lim = std::max(1, 2 * area / 256);
    std::vector<int> lut(static_cast<size_t>(T) * T * 256);
    for (int ty = 0; ty < T; ++ty)
        for (int tx = 0; tx < T; ++tx) {
            int h[256] = {0};
            for (int y = 0; y < ts; ++y) {
                const uint8_t* row = gray + static_cast<size_t>(ty * ts + y) * size + tx * ts;
                for (int x = 0; x < ts; ++x) ++h[row[x]];
            }
            int excess = 0;  // clip the histogram, hand the cut-off part back evenly (limits how much noise is amplified)
            for (int& v : h)
                if (v > lim) { excess += v - lim; v = lim; }
            int each = excess / 256, rest = excess % 256;
            for (int& v : h) v += each;
            if (rest) {
                int step = std::max(1, 256 / rest);
                for (int i = 0, k = 0; i < 256 && k < rest; i += step, ++k) ++h[i];
            }
            int* l = &lut[(static_cast<size_t>(ty) * T + tx) * 256];
            long long sum = 0;
            for (int i = 0; i < 256; ++i) {
                sum += h[i];
                l[i] = static_cast<int>(std::min<long long>(255, (sum * 255 + area / 2) / area));
            }
        }
    // Each pixel: its tile's mapping blended with the neighbouring tiles' (no visible tile borders).
    std::vector<int> i0(size), i1(size);
    std::vector<float> f(size);
    for (int i = 0; i < size; ++i) {
        float p = (i + 0.5f) / ts - 0.5f;
        int a = p < 0 ? -1 : static_cast<int>(p);
        f[i] = p - a;
        i0[i] = std::clamp(a, 0, T - 1);
        i1[i] = std::clamp(a + 1, 0, T - 1);
    }
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            uint8_t& px = gray[static_cast<size_t>(y) * size + x];
            auto at = [&](int ty, int tx) { return static_cast<float>(lut[(static_cast<size_t>(ty) * T + tx) * 256 + px]); };
            float a = at(i0[y], i0[x]) * (1 - f[x]) + at(i0[y], i1[x]) * f[x];
            float b = at(i1[y], i0[x]) * (1 - f[x]) + at(i1[y], i1[x]) * f[x];
            px = static_cast<uint8_t>(std::clamp(a * (1 - f[y]) + b * f[y] + 0.5f, 0.0f, 255.0f));
        }
}

// The landmark model's input (size x size x 3 floats 0-1, the three channels equal), equalised in place.
inline void equalize_tensor(float* rgb, int size) {
    std::vector<uint8_t> g(static_cast<size_t>(size) * size);
    for (size_t i = 0; i < g.size(); ++i) g[i] = static_cast<uint8_t>(std::clamp(rgb[3 * i] * 255.0f + 0.5f, 0.0f, 255.0f));
    equalize_gray(g.data(), size);
    for (size_t i = 0; i < g.size(); ++i) rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = g[i] * (1.0f / 255.0f);
}

}  // namespace fht::mediapipe
