#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fht::mediapipe {

constexpr int kDetectorWidth = 160, kDetectorHeight = 128;

struct DetectorOrientation {
    bool transpose = false, flip_x = false, flip_y = false;

    static DetectorOrientation from_name(std::string_view name) {
        if (name == "rot180") return {false, true, true};
        if (name == "flip_h") return {false, true, false};
        if (name == "flip_v") return {false, false, true};
        if (name == "rot90cw") return {true, false, true};
        if (name == "rot90ccw") return {true, true, false};
        return {};
    }

    void to_source(float u, float v, float& x, float& y) const {
        x = transpose ? v : u;
        y = transpose ? u : v;
        if (flip_x) x = 1 - x;
        if (flip_y) y = 1 - y;
    }

    bool mirrored() const { return transpose != (flip_x != flip_y); }
};

inline void sample_detector(const uint8_t* image, int width, int height, int stride,
                            DetectorOrientation orientation, float* out) {
    constexpr int samples = 4;
    std::array<std::size_t, kDetectorWidth * samples> cols;
    std::array<std::size_t, kDetectorHeight * samples> rows;
    // The 4x4 sampling grid is separable even for the 90-degree rotations. Resolve source offsets once per axis.
    auto offsets = [&](auto& axis, int extent, int step, bool flip) {
        const int count = static_cast<int>(axis.size()) / samples;
        for (int p = 0; p < count; ++p)
            for (int s = 0; s < samples; ++s) {
                float q = (p + (s + 0.5f) / samples) / count;
                if (flip) q = 1 - q;
                const int pos = std::clamp(static_cast<int>(q * extent), 0, extent - 1);
                axis[p * samples + s] = static_cast<std::size_t>(pos) * step;
            }
    };
    if (orientation.transpose) {
        offsets(cols, height, stride, orientation.flip_y);
        offsets(rows, width, 1, orientation.flip_x);
    } else {
        offsets(cols, width, 1, orientation.flip_x);
        offsets(rows, height, stride, orientation.flip_y);
    }
    for (int y = 0; y < kDetectorHeight; ++y)
        for (int x = 0; x < kDetectorWidth; ++x) {
            int sum = 0;
            const auto* col = cols.data() + x * samples;
            for (int j = 0; j < samples; ++j) {
                const uint8_t* row = image + rows[y * samples + j];
                for (int i = 0; i < samples; ++i) sum += row[col[i]];
            }
            *out++ = sum / (samples * samples * 255.0f);
        }
}

}  // namespace fht::mediapipe
