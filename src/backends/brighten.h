// Evens out dark pictures before Meta's networks (brighten_dark, off by default: being tried for dim rooms, UmeFrame
// #31). They're fed the raw brightness, and in a room that's dim but too bright for the Frame's IR light a hand comes
// out at a small part of it.
#pragma once
#include <algorithm>
#include <cstddef>

namespace fht {

// Scales n pixels (0-1) up to an average of `target` (0-1), at most 4x: more would mostly be noise. Never darker.
inline void brighten(float* px, size_t n, float target) {
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += px[i];
    const float mean = n ? static_cast<float>(sum / static_cast<double>(n)) : 0;
    if (mean <= 0 || mean >= target) return;
    const float gain = std::min(target / mean, 4.0f);
    for (size_t i = 0; i < n; ++i) px[i] = std::min(px[i] * gain, 1.0f);
}

}  // namespace fht
