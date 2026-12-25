// The word a finger traced over the desk keyboard's letters. The network and the word search are from Swipe Keyboard's
// engine (MIT, Copyright 2026 Destin Moss, third_party/swipe_typing), cut down to what's needed here and working in the
// keyboard's millimeters. The network says, for each of 64 steps along the path, how likely each key was meant (or none);
// the search then finds the listed word that fits best, common words first.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace fht {

class SwipeWords {
public:
    struct Point {
        float x, y;  // mm in the keyboard's frame
        float ms;
    };
    // model: swipe-model.bin; words: third_party/symspell/words_en.txt ("word count" per line; without a count it's
    // never suggested); own: more words (spaces or commas between).
    bool load(const std::string& model, const std::string& words, const std::string& own, std::string& error);
    bool loaded() const { return !nodes_.empty(); }
    // The likeliest words, best first, lower case. Empty: none fits.
    std::vector<std::string> read(const std::vector<Point>& path, size_t most = 1);

    float common_weight = 0.6f;  // how much a common word is preferred, per e-fold of its count

private:
    static constexpr int kIn = 8, kLetters = 26, kKeyValues = 4;
    struct Conv {
        int in = 0, out = 0;
        std::vector<float> w, b;  // w: [kernel][in][out]
    };
    struct Direction {
        std::vector<float> wih, whh, bih, bhh;  // transposed: [in][3H], [H][3H]
    };
    struct Node {
        int32_t child = -1, next = -1;
        int32_t word = -1;    // the first word that ends here; same_ leads to the others
        float common = -1e9f;  // the commonest word from here on
        uint8_t key = 0;
    };
    struct Word {
        std::string text;
        float common;       // ln(count)
        int32_t same = -1;  // another word traced the same way (to, too)
    };
    bool load_model(const std::string& path);
    void add(const std::string& word, float common);
    void network(const std::vector<Point>& path, std::vector<float>& log_probs) const;

    int steps_ = 0, kernel_ = 0, hidden_ = 0, layers_ = 0, pointer_ = 0;
    std::vector<Conv> convs_;
    std::vector<Direction> dirs_;
    std::vector<float> a_, ab_, b_, bb_, w_, wb_, blank_w_, blank_b_;
    std::vector<Node> nodes_;
    std::vector<Word> words_;
    std::vector<int32_t> slot_;  // scratch for the search: a node's place in the next beam
};

}  // namespace fht
