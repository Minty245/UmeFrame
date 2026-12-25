// The network's runner and the search follow Swipe Keyboard's engine/src/swipe_net.cpp and swipe_beam.cpp
// (SPDX-FileCopyrightText: 2026 Destin Moss <https://youcoded.ai>, SPDX-License-Identifier: MIT; the full text is in
// third_party/swipe_typing/LICENSE).
#include "backends/umetrack/swipe_words.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>

#include "fht/keyboard_view.h"

namespace fht {
namespace {

constexpr float kNever = -1e30f;
constexpr float kPitch = keyboardview::kRowMm;                    // the network measures in keys...
constexpr float kLeft = -90.25f - kPitch / 2, kTop = -19 - kPitch / 2;  // ...from Q's top left corner
constexpr float kAcross = 10, kRows = 3;

float log_add(float a, float b) {
    if (a < b) std::swap(a, b);
    return b <= kNever ? a : a + std::log1p(std::exp(b - a));
}

// Our own exp, tanh and sigmoid, which compilers can vectorize (the network takes about 60000 of them per word).
inline float fast_exp(float x) {
    x = x < -87.f ? -87.f : (x > 87.f ? 87.f : x);
    const float t = x * 1.44269504089f;
    const float n = (t + 12582912.f) - 12582912.f;  // rounded
    const float r = (t - n) * 0.69314718056f;
    float p = 1.f / 720.f;
    p = p * r + 1.f / 120.f;
    p = p * r + 1.f / 24.f;
    p = p * r + 1.f / 6.f;
    p = p * r + 0.5f;
    p = p * r + 1.f;
    p = p * r + 1.f;
    const int32_t bits = (static_cast<int32_t>(n) + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, 4);
    return p * scale;
}
inline float sigmoid(float x) { return 1.f / (1.f + fast_exp(-x)); }
inline float fast_tanh(float x) { return 1.f - 2.f / (fast_exp(2.f * x) + 1.f); }

// out[o] += sum over i of x[i] * w[i][o], four rows at a time.
void add_product(float* __restrict out, int n_out, const float* __restrict x, int n_in, const float* __restrict w) {
    int i = 0;
    for (; i + 4 <= n_in; i += 4) {
        const float x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        const float *w0 = w + static_cast<size_t>(i) * n_out, *w1 = w0 + n_out, *w2 = w1 + n_out, *w3 = w2 + n_out;
        for (int o = 0; o < n_out; ++o) out[o] += x0 * w0[o] + x1 * w1[o] + x2 * w2[o] + x3 * w3[o];
    }
    for (; i < n_in; ++i)
        for (int o = 0; o < n_out; ++o) out[o] += x[i] * w[static_cast<size_t>(i) * n_out + o];
}

std::vector<float> transpose(const std::vector<float>& m, size_t rows, size_t cols) {
    std::vector<float> t(m.size());
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c) t[c * rows + r] = m[r * cols + c];
    return t;
}

const keyboardview::Key& letter_key(int letter) {
    for (const keyboardview::Key& k : keyboardview::kKeys)
        if (k.vk == 'A' + letter) return k;
    return keyboardview::kKeys[0];
}

}  // namespace

bool SwipeWords::load_model(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    size_t at = 4;
    bool ok = bytes.size() > 48 && std::memcmp(bytes.data(), "SKNN", 4) == 0;
    auto number = [&]() -> uint32_t {
        uint32_t v = 0;
        if (!ok || at + 4 > bytes.size()) return ok = false, 0;
        std::memcpy(&v, bytes.data() + at, 4);
        at += 4;
        return v;
    };
    auto floats = [&](size_t n) {
        std::vector<float> v;
        if (!ok || n > bytes.size() / 4 || at + n * 4 > bytes.size()) return ok = false, v;
        v.resize(n);
        std::memcpy(v.data(), bytes.data() + at, n * 4);
        at += n * 4;
        return v;
    };
    const uint32_t version = number(), type = number(), steps = number(), features = number(), key_values = number();
    const uint32_t n_convs = number(), kernel = number(), hidden = number(), layers = number(), pointer = number();
    if (!ok || version != 1 || type != 0 || features != kIn || key_values != kKeyValues || steps < 2 || steps > 512 ||
        n_convs > 8 || kernel % 2 == 0 || kernel > 15 || !hidden || hidden > 512 || !layers || layers > 4 || !pointer ||
        pointer > 256)
        return false;
    std::vector<uint32_t> widths;
    for (uint32_t i = 0; i < n_convs; ++i) {
        widths.push_back(number());
        if (!widths.back() || widths.back() > 1024) return false;
    }
    size_t width = kIn;
    for (uint32_t out : widths) {
        Conv c;
        c.in = static_cast<int>(width), c.out = static_cast<int>(out);
        const std::vector<float> raw = floats(out * width * kernel);  // [out][in][kernel]
        c.b = floats(out);
        if (!ok) return false;
        c.w.resize(raw.size());
        for (size_t o = 0; o < out; ++o)
            for (size_t i = 0; i < width; ++i)
                for (size_t k = 0; k < kernel; ++k) c.w[(k * width + i) * out + o] = raw[(o * width + i) * kernel + k];
        convs_.push_back(std::move(c));
        width = out;
    }
    const size_t h = hidden;
    for (uint32_t l = 0; l < layers; ++l) {
        for (int d = 0; d < 2; ++d) {
            const std::vector<float> wih = floats(3 * h * width), whh = floats(3 * h * h);
            Direction dir;
            dir.bih = floats(3 * h), dir.bhh = floats(3 * h);
            if (!ok) return false;
            dir.wih = transpose(wih, 3 * h, width), dir.whh = transpose(whh, 3 * h, h);
            dirs_.push_back(std::move(dir));
        }
        width = 2 * h;
    }
    const std::vector<float> a = floats(pointer * 2 * h);
    ab_ = floats(pointer);
    const std::vector<float> b = floats(pointer * kKeyValues);
    bb_ = floats(pointer);
    w_ = floats(pointer), wb_ = floats(1), blank_w_ = floats(2 * h), blank_b_ = floats(1);
    if (!ok || at != bytes.size()) return false;
    a_ = transpose(a, pointer, 2 * h), b_ = transpose(b, pointer, kKeyValues);
    steps_ = static_cast<int>(steps), kernel_ = static_cast<int>(kernel), hidden_ = static_cast<int>(hidden);
    layers_ = static_cast<int>(layers), pointer_ = static_cast<int>(pointer);
    return true;
}

void SwipeWords::add(const std::string& word, float common) {
    int32_t at = 0;
    int last = -1;
    std::vector<int32_t> way{0};
    for (char c : word) {
        if (c == '\'') continue;
        const int key = c - 'a';
        if (key < 0 || key >= kLetters) return;
        if (key == last) continue;  // a double letter is one place on the path
        last = key;
        int32_t n = nodes_[static_cast<size_t>(at)].child;
        while (n >= 0 && nodes_[static_cast<size_t>(n)].key != key) n = nodes_[static_cast<size_t>(n)].next;
        if (n < 0) {
            n = static_cast<int32_t>(nodes_.size());
            Node node;
            node.key = static_cast<uint8_t>(key);
            node.next = nodes_[static_cast<size_t>(at)].child;
            nodes_[static_cast<size_t>(at)].child = n;
            nodes_.push_back(node);
        }
        at = n;
        way.push_back(at);
    }
    if (way.size() < 3) return;  // one key: nothing to trace
    for (int32_t n : way) nodes_[static_cast<size_t>(n)].common = std::max(nodes_[static_cast<size_t>(n)].common, common);
    words_.push_back({word, common, nodes_[static_cast<size_t>(at)].word});
    nodes_[static_cast<size_t>(at)].word = static_cast<int32_t>(words_.size() - 1);
}

bool SwipeWords::load(const std::string& model, const std::string& words, const std::string& own, std::string& error) {
    *this = {};
    if (!load_model(model)) {
        error = "can't read " + model;
        return false;
    }
    std::ifstream in(words);
    if (!in) {
        error = "can't read " + words;
        return false;
    }
    nodes_.emplace_back();
    std::string line, word;
    while (std::getline(in, line)) {
        const size_t space = line.find(' ');
        if (space == std::string::npos) continue;
        const double count = std::atof(line.c_str() + space + 1);
        if (count > 0) add(line.substr(0, space), static_cast<float>(std::log(count)));
    }
    for (char c : own + " ") {
        if (c != ' ' && c != ',') {
            word += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        } else if (!word.empty()) {
            add(word, 18);  // as common as "keyboard" and the like
            word.clear();
        }
    }
    slot_.assign(nodes_.size(), -1);
    return true;
}

void SwipeWords::network(const std::vector<Point>& path, std::vector<float>& log_probs) const {
    const int steps = steps_, h = hidden_, p = pointer_;
    // The path in keys, at even distances; the time taken goes along, so a pause is one slow step.
    const size_t n = path.size();
    std::vector<double> x(n), y(n), along(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        x[i] = (path[i].x - kLeft) / kPitch, y[i] = (path[i].y - kTop) / kPitch;
        if (i) along[i] = along[i - 1] + std::hypot(x[i] - x[i - 1], y[i] - y[i - 1]);
    }
    const double length = along.back();
    std::vector<float> now(static_cast<size_t>(steps) * kIn), at(static_cast<size_t>(steps) * 2), then;
    double was_x = 0, was_y = 0, was_t = 0;
    for (int j = 0; j < steps; ++j) {
        const double part = static_cast<double>(j) / (steps - 1), target = length * part;
        const size_t i = std::clamp<size_t>(static_cast<size_t>(std::lower_bound(along.begin(), along.end(), target) - along.begin()), 1, n - 1);
        const double d = along[i] - along[i - 1], f = d > 0 ? std::clamp((target - along[i - 1]) / d, 0.0, 1.0) : 1.0;
        const double px = x[i - 1] + f * (x[i] - x[i - 1]), py = y[i - 1] + f * (y[i] - y[i - 1]);
        const double t = path[i - 1].ms - path[0].ms + f * (path[i].ms - path[i - 1].ms);
        const double dx = j ? px - was_x : 0, dy = j ? py - was_y : 0, dt = j ? t - was_t : 0;
        was_x = px, was_y = py, was_t = t;
        const double row[kIn] = {px / kAcross, py / kRows, dx, dy, std::log1p(std::max(dt, 0.0)) / 4, part, std::hypot(dx, dy) / 2,
                                 std::log1p(length) / 3};
        for (int k = 0; k < kIn; ++k) now[static_cast<size_t>(j) * kIn + k] = static_cast<float>(row[k]);
        at[static_cast<size_t>(j) * 2] = static_cast<float>(px), at[static_cast<size_t>(j) * 2 + 1] = static_cast<float>(py);
    }
    float keys[kLetters][kKeyValues];
    for (int k = 0; k < kLetters; ++k) {
        const keyboardview::Key& key = letter_key(k);
        keys[k][0] = (key.x - kLeft) / kPitch, keys[k][1] = (key.y - kTop) / kPitch;
        keys[k][2] = key.w / kPitch, keys[k][3] = key.h / kPitch;
    }
    // Convolutions
    int width = kIn;
    for (const Conv& c : convs_) {
        then.assign(static_cast<size_t>(steps) * c.out, 0.f);
        for (int t = 0; t < steps; ++t) {
            float* o = &then[static_cast<size_t>(t) * c.out];
            std::copy(c.b.begin(), c.b.end(), o);
            for (int k = 0; k < kernel_; ++k) {
                const int s = t + k - kernel_ / 2;
                if (s >= 0 && s < steps)
                    add_product(o, c.out, &now[static_cast<size_t>(s) * c.in], c.in, &c.w[static_cast<size_t>(k) * c.in * c.out]);
            }
            for (int i = 0; i < c.out; ++i) o[i] = std::max(0.f, o[i]);
        }
        now.swap(then);
        width = c.out;
    }
    // Gated recurrent layers, both ways
    std::vector<float> g(3 * static_cast<size_t>(h)), gh(g.size()), state(static_cast<size_t>(h));
    for (int l = 0; l < layers_; ++l) {
        then.assign(static_cast<size_t>(steps) * 2 * h, 0.f);
        for (int d = 0; d < 2; ++d) {
            const Direction& dir = dirs_[static_cast<size_t>(l) * 2 + d];
            std::fill(state.begin(), state.end(), 0.f);
            for (int s = 0; s < steps; ++s) {
                const int t = d ? steps - 1 - s : s;
                g = dir.bih, gh = dir.bhh;
                add_product(g.data(), 3 * h, &now[static_cast<size_t>(t) * width], width, dir.wih.data());
                add_product(gh.data(), 3 * h, state.data(), h, dir.whh.data());
                float* o = &then[static_cast<size_t>(t) * 2 * h + static_cast<size_t>(d) * h];
                for (int i = 0; i < h; ++i) {
                    const float r = sigmoid(g[i] + gh[i]), z = sigmoid(g[h + i] + gh[h + i]);
                    o[i] = state[i] = (1.f - z) * fast_tanh(g[2 * h + i] + r * gh[2 * h + i]) + z * state[i];
                }
            }
        }
        now.swap(then);
        width = 2 * h;
    }
    // Each step scores each key from where the finger is relative to it; the first column is "no key"
    log_probs.assign(static_cast<size_t>(steps) * (kLetters + 1), 0.f);
    std::vector<float> a(static_cast<size_t>(p));
    for (int t = 0; t < steps; ++t) {
        const float* z = &now[static_cast<size_t>(t) * width];
        for (int i = 0; i < p; ++i) a[i] = ab_[i] + bb_[i];
        add_product(a.data(), p, z, width, a_.data());
        float* row = &log_probs[static_cast<size_t>(t) * (kLetters + 1)];
        row[0] = blank_b_[0];
        for (int i = 0; i < width; ++i) row[0] += z[i] * blank_w_[i];
        for (int k = 0; k < kLetters; ++k) {
            const float f[kKeyValues] = {at[static_cast<size_t>(t) * 2] - keys[k][0], at[static_cast<size_t>(t) * 2 + 1] - keys[k][1], keys[k][2], keys[k][3]};
            float sum = wb_[0];
            for (int i = 0; i < p; ++i)
                sum += w_[i] * fast_tanh(a[i] + f[0] * b_[i] + f[1] * b_[p + i] + f[2] * b_[2 * p + i] + f[3] * b_[3 * p + i]);
            row[1 + k] = sum;
        }
        const float most = *std::max_element(row, row + kLetters + 1);
        float total = 0;
        for (int k = 0; k <= kLetters; ++k) total += std::exp(row[k] - most);
        for (int k = 0; k <= kLetters; ++k) row[k] -= most + std::log(total);
    }
}

std::vector<std::string> SwipeWords::read(const std::vector<Point>& path, size_t most) {
    std::vector<std::string> best;
    if (!loaded() || path.size() < 2) return best;
    std::vector<float> lp;
    network(path, lp);
    // CTC prefix search over the words' letters: per prefix, how likely with "no key" last and with its letter last.
    constexpr size_t kBeam = 48;
    constexpr int kTry = 8;  // letters a step may begin
    struct Prefix {
        int32_t node;
        float blank, letter;
    };
    std::vector<Prefix> beam{{0, 0.f, kNever}}, next;
    for (int t = 0; t < steps_; ++t) {
        const float* row = &lp[static_cast<size_t>(t) * (kLetters + 1)];
        float sorted[kLetters];
        std::copy(row + 1, row + 1 + kLetters, sorted);
        std::nth_element(sorted, sorted + kTry - 1, sorted + kLetters, std::greater<float>());
        const float least = sorted[kTry - 1];
        next.clear();
        auto place = [&](int32_t node) -> Prefix& {
            int32_t& s = slot_[static_cast<size_t>(node)];
            if (s < 0) {
                s = static_cast<int32_t>(next.size());
                next.push_back({node, kNever, kNever});
            }
            return next[static_cast<size_t>(s)];
        };
        for (const Prefix& b : beam) {
            const float both = log_add(b.blank, b.letter);
            const Node& node = nodes_[static_cast<size_t>(b.node)];
            Prefix& stay = place(b.node);
            stay.blank = log_add(stay.blank, both + row[0]);
            if (b.node) stay.letter = log_add(stay.letter, b.letter + row[1 + node.key]);
            for (int32_t c = node.child; c >= 0; c = nodes_[static_cast<size_t>(c)].next) {
                const float key = row[1 + nodes_[static_cast<size_t>(c)].key];
                if (key < least) continue;
                Prefix& on = place(c);
                on.letter = log_add(on.letter, both + key);
            }
        }
        for (const Prefix& q : next) slot_[static_cast<size_t>(q.node)] = -1;
        if (next.size() > kBeam) {
            auto score = [&](const Prefix& q) {
                return log_add(q.blank, q.letter) + common_weight / 2 * nodes_[static_cast<size_t>(q.node)].common;
            };
            std::nth_element(next.begin(), next.begin() + kBeam, next.end(), [&](const Prefix& a, const Prefix& b) { return score(a) > score(b); });
            next.resize(kBeam);
        }
        beam.swap(next);
    }
    std::vector<std::pair<float, int32_t>> found;
    for (const Prefix& b : beam)
        for (int32_t w = nodes_[static_cast<size_t>(b.node)].word; w >= 0; w = words_[static_cast<size_t>(w)].same)
            found.push_back({log_add(b.blank, b.letter) + common_weight * words_[static_cast<size_t>(w)].common, w});
    std::sort(found.begin(), found.end(), std::greater<>());
    // Not a word: a hand wandering off. (Of rough test swipes, 1-2% of the right words fit worse than this.)
    constexpr float kWorstFit = -20;
    if (found.empty() || found[0].first - common_weight * words_[static_cast<size_t>(found[0].second)].common < kWorstFit) return best;
    // Nor a path far longer than the word's own, key to key (measured in 10 mm steps: tracking noise adds up otherwise).
    // Under 0.3% of the right words, however rough.
    float traced = 0, straight = 0;
    Point from = path[0];
    for (const Point& p : path) {
        const float d = std::hypot(p.x - from.x, p.y - from.y);
        if (d >= 10) traced += d, from = p;
    }
    const keyboardview::Key* key = nullptr;
    for (char c : words_[static_cast<size_t>(found[0].second)].text) {
        if (c == '\'') continue;
        const keyboardview::Key* to = &letter_key(c - 'a');
        if (key) straight += std::hypot(to->x - key->x, to->y - key->y);
        key = to;
    }
    if (traced > 1.5f * straight + 60) return best;
    for (size_t i = 0; i < std::min(most, found.size()); ++i) best.push_back(words_[static_cast<size_t>(found[i].second)].text);
    return best;
}

}  // namespace fht
