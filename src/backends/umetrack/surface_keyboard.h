// Meta's surface keyboard (SKBV32_Day0, built by the installer as skb_v32.onnx; private: Meta's weights): type on a desk.
// Rest both hands flat on the desk for half a second to place the keyboard, then type as on a real one.
//
// Everything below the network follows Meta's tracker (Quest 3 libtrackingengines, decoded 2026-11-30):
// - Placement ("two hands flat"): the thumb, index and little fingertips of both resting hands, averaged. The
//   keyboard's x axis runs along the little fingertips (left to right, level), y lies level towards you, z points down
//   into the desk. Its origin is between the G and H keys: level with the index fingertips, left-right between them,
//   and towards you where the thumbs rest on the space bar, moved by the G/H-from-space-bar offset of Meta's key
//   layout.
// - Featurizer v4, per hand (62 values): the hand's confidence and the change of head pitch since the keyboard was
//   placed, then for each digit (thumb..little) four points in the keyboard's frame (mm). The two come first: that's
//   how Meta's runtime packs the model's single hand_features tensor (its other branch, separate tensors, is for
//   other models). A hand counts only with confidence over 0.5 and its tip, pad and edge points inside the keyboard's
//   box; the right hand is mirrored (x negated). Each digit's four slots all hold its fingertip: Meta's runtime computes
//   the pad, edge and head direction too, then overwrites them (and the model types best that way).
// - Output per frame: CTC over 57 symbols (blank + Windows key codes, with Esc and the arrow keys) and two
//   modifiers, Shift and Alt.
// - Decoder: Meta's GreedyDecoder (decoded 2026-12-03; its factory also builds a TwoStepProbabilisticDecoder, which
//   holds Enter back for 3 frames while Shift might come, but leaves it switched off). Per frame: the best key wins if
//   it's at least as likely as the blank; a key is typed when the winner changes to it (a blank in between lets the
//   same key type again). Shift latches on above 0.4 and off below 0.1 (Meta's config defaults) and is held down on the
//   virtual keyboard while latched, as Meta's service does.
// - Layout: Meta's "Day0", the one for SKBV32_Day0. Every key goes out but Alt, which it blocks.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "backends/umetrack/hand_views.h"
#include "fht/keyboard_view.h"
#include "fht/math.h"

namespace fht {

struct KeyboardSettings {
    float place_s = 0.5f;       // both hands flat and still this long places the keyboard
    float move_s = 3.0f;        // once placed, a rest this long moves it (shorter rests while typing don't)
    float move_mm = 40;         // ...and only if it moved more than this, or turned more than move_deg
    float move_deg = 8;
    float flat_mm = 25;         // flat: the four fingertips within this of one height
    float palm_deg = 35;        // ...and the back of the hand within this of facing up
    // ...and the thumbs together, as on a space bar: hands resting on your thighs aren't on a keyboard. Meta allows the
    // wrists 400 mm, which does take two thighs; at a desk the thumbs were 21-91 mm apart (17 placements).
    float thumbs_mm = 150;
    float still_mm = 15;        // still: both wrists stay within this of where they started...
    float settle_mm = 6;        // ...and the fingertips within this height (hands still coming down aren't resting)
    // The keyboard stays at the desk's height once it's placed (Meta's shell does that too, from a scan of the desk, which
    // the Frame doesn't offer): both hands resting flat for place_s set the height again, and fingertips that keep going
    // more than this below it pull it down, since they can't go through a desk. After 8 presses those show it (pressed_at).
    float sink_mm = 10;
    // Holding a key down is ours: the model only says when a key is typed, never when it's let go (Meta's own
    // press-and-hold is switched off). The fingertip that typed it is followed, and the key stays down until it lifts.
    std::vector<int> hold = {8, 13, 37, 38, 39, 40};  // the keys that can be held (key codes): Backspace, Enter, arrows
    // Every key, several at once (games); typing with resting fingers then repeats keys. Not Space unless it's listed
    // too: thumbs rest on it and lift too little to tell (it stayed down on the Frame, 2026-12-22).
    bool hold_all = false;
    float lift_mm = 8;          // the fingertip this far above where it pressed lets the key go
    // Swipes (ours): press the space bar and slide along it to move the text cursor, or press Backspace and slide left to
    // highlight words. A swipe starts after this far: in normal typing a thumb hardly ever slides 15 mm along the bar,
    // still down and level. Backspace takes 60% of it: highlighting by accident does no harm. Off while every key can be
    // held (games).
    bool swipe_space = true, swipe_backspace = true;
    // ...or press a letter and slide over the word's others: lifting types it (set_word_reader(), swipe_words.h).
    bool swipe_words = true;
    bool suggestions = true;    // other words it may have been, above the keys: a tap swaps the word
    float swipe_start_mm = 15;
    float swipe_mm = 3;         // a letter per this much, up to twice as many when it's fast
    int idle_ms = 1000;         // no hand on the keyboard this long: stop running the model, start fresh next time
};

// surface_keyboard_hold: "all", "off", or a list of backspace, enter, space, arrows. False if a word is unknown (skipped).
bool parse_hold(const std::string& text, KeyboardSettings& s);

class SurfaceKeyboard {
public:
    static constexpr int kDigits = 5, kPoints = 15, kPerHand = 62, kLatent = 128, kKeys = 57, kMods = 2, kCtx = 80;
    using Landmarks = std::array<Vec3, 21>;      // UmeTrack order, room space, meters, +Y up
    using Points = std::array<Vec3, kPoints>;    // per digit: tip, pad, edge vertex; room space, meters

    // The 57 symbols: 0 = blank, then Windows virtual-key codes (SKBV32_Day0's model_config_json alphabet).
    static const std::array<int, kKeys>& alphabet();

    ~SurfaceKeyboard();
    // The model (surface_keyboard_model.cpp, needs ONNX Runtime). Tests can set_runner() a stand-in instead.
    bool load(const std::string& path, std::string& error);
    struct State {
        std::vector<float> k = std::vector<float>(5 * kCtx * 2 * 384), v = std::vector<float>(5 * kCtx * 2 * 384),
                           conv = std::vector<float>(5 * 2 * 384 * 6);
        int next = 0;  // k and v are ring buffers [layer 5][hand 2][head 8][frame kCtx][48]: the oldest frame, written next
    };
    // in: features [2][62] and latents [2][128]; out: vocab logits [57] then modifier logits [2][2] (Shift, Alt: off,
    // on); updates `st`.
    using Runner = std::function<bool(const float* features, const float* latents, float* out, State& st)>;
    void set_runner(Runner r) { runner_ = std::move(r); loaded_ = static_cast<bool>(runner_); }
    bool loaded() const { return loaded_; }
    void configure(const KeyboardSettings& s) { s_ = s; }
    // The words a finger may have traced (mm in the keyboard's frame, and when), none if none fits. Without it words aren't swiped.
    struct Tip {
        int64_t ts = 0;
        Vec3 mm;  // in the keyboard's frame
    };
    using WordReader = std::function<std::vector<std::string>(const std::vector<Tip>& path)>;  // the likeliest first
    void set_word_reader(WordReader r) { read_word_ = std::move(r); }
    void cursor_moved();  // a click, hands away for long: what was typed isn't before the cursor any more
    // Words to choose from, in the row above the keys: what the word just swiped may have been instead, else what autocorrect
    // offers. A tap swaps a swiped word here; for one of autocorrect's picked() says which, once (-1: none).
    const std::vector<std::string>& suggestions() const { return word_len_ > 0 ? others_ : offered_; }
    void offer(const std::vector<std::string>& words) { offered_ = words; }
    int picked() { return std::exchange(picked_, -1); }
    // The dash's button pressed last (keyboardview::Dash), once; -1: none. Lock and Close are already done here.
    int button() { return std::exchange(button_, -1); }
    // Where the hands are, on the touchpad too (nullptr: not seen): pinching the handle carries the keyboard along, turning
    // with the hand. Near the desk it stays level and at the desk's height; lifted off it, it tilts with the hand too.
    void watch_handle(int64_t ts, const std::array<const Landmarks*, 2>& hands);
    int grabbed_by() const { return grab_.hand; }  // the hand that carries it; -1: none
    bool in_air() const { return in_air_; }        // carried up off the desk it was put on: nothing stops the fingers there
    bool locked() const { return locked_; }        // nothing moves it
    const KeyboardSettings& settings() const { return s_; }
    bool record_to(const std::string& path);  // append every model run (inputs, outputs, raw hands) for offline tuning

    struct Hand {
        bool present = false;
        bool on_pad = false;             // on the touchpad instead: it types there on the small keyboard, and can pat the desk
        int touch = 0;                   // ...and the finger that touches it: 1 index, 2 middle, 0 none
        Landmarks lm{};
        Points pts{};
        float confidence = 0;            // Meta's hand confidence (existence score); 0 when unsure
        const float* latent = nullptr;   // DPE V32's 128 image features for this frame (nullptr: zeros)
        HandViews seen;                  // what the cameras saw (recorded only)
    };
    // One tracked frame. hands[0] left, hands[1] right. head: room-space head pose (OpenVR axes, +Z backwards).
    // run: whether to run Meta's model (off: only the hand on the touchpad has news).
    void push(int64_t ts, const Hand hands[2], const Pose& head, bool run = true);
    void lost();  // both hands gone: model state and decoder start fresh

    // Whether a hand is at the keyboard or the touchpad beside it (typing, pointing, resting or hovering just above):
    // then it isn't pointing the laser. was: it was so on the last frame (a little slack before it counts as gone).
    bool hand_at(const Landmarks& lm, bool was) const;
    // Whether this hand is about to press a key though its fingers reach over the touchpad beside it, as on Enter: the index
    // finger, or the middle one if that's the lower, is over a key or a button.
    bool over_keys(const Landmarks& lm) const;

    // The keyboard's frame in room space (meters): origin between G and H, x right, y towards you, z down.
    struct Board {
        bool valid = false;
        Vec3 origin, x, y, z;
    };
    const Board& board() const { return board_; }
    // The small keyboard on the touchpad (keyboard_view.h): whether there's one, and whether it's there now.
    void set_pad(keyboardview::Place p) { pad_place_ = pad_home_ = p; }
    keyboardview::Place pad() const { return pad_place_; }  // Full: the dash has turned the keys into a touchpad
    keyboardview::Place pad_home() const { return pad_home_; }
    bool has_small() const { return read_word_ && s_.swipe_words && !s_.hold_all && pad_place_ != keyboardview::Place::Full; }
    bool small() const { return small_; }
    Vec3 on_desk(const Vec3& mm) const;  // where a point of swiping() is in the keyboard's frame
    void set_board(const Board& b);
    // One hand's landmarks this frame, on the keys or the touchpad: keeps the keyboard at the desk's height .
    void watch_desk(int64_t ts, int hand, const Landmarks& lm);
    bool patting(int64_t ts) const { return ts < patting_until_; }
    void shift_height(float down_mm);  // the keyboard this much lower; the model and held keys go on
    // Meta's placement from the averaged fingertips (room space, meters, +Y up): [0] left hand, [1] right hand.
    static Board place(const Vec3 index[2], const Vec3 thumb[2], const Vec3 little[2]);
    // The G/H-from-space-bar offset in the keyboard frame (mm), from Meta's key layout 2.
    static Vec3 spacebar_offset_mm() { return {-2.375f, -45.125f, 0.0f}; }

    // One hand's 62 values (Meta's featurizer v4: confidence, tilt, then 5 digits x 4 points x xyz) and whether the hand
    // counted (else it's zeros, and so should its latent be). right: mirror it. tilt: the head pitch change (radians).
    static bool features(const Board& b, const Points& pts, bool right, float confidence, float tilt, float out[kPerHand]);
    // Head pitch as Meta's featurizer reads it: acos(-R22) of the head's rotation in a level frame facing the keyboard
    // (its z axis towards you).
    static float head_pitch(const Board& b, const Pose& head);

    // Decoder on its own (tests, offline replay): one frame of model output.
    void decode(const float vocab_logits[kKeys], const float modifier_logits[kMods * 2]);

    struct Key {
        enum Kind : uint8_t { kTap, kDown, kUp };
        // A key typed; or Shift (16) latching, or a held key, going down (kDown) or up (kUp).
        Kind kind = kTap;
        int vk = 0;        // Windows virtual-key code
        bool shift = false;  // kTap: whether Shift is held (it's been sent as kDown already)
        std::array<float, 27> odds{};  // how likely the model held A-Z and ' at that press (for autocorrect)
        bool untype = false;  // Backspace: takes back the Space a swipe began on
    };
    std::vector<Key> take();  // keys typed and modifier changes since the last take(), in order
    void sent(const std::vector<Key>& keys);  // what was typed in the end: tells whether the next swiped word needs a space

    // For the log
    std::array<float, 2> hand_valid{};
    float last_key_prob = 0, shift_prob = 0;
    bool shift = false;
    int runs = 0, placements = 0, keys_typed = 0;
    double last_ms = 0, total_ms = 0;
    std::string last_event;  // "placed the keyboard ..." etc., cleared by the caller
    std::string rest_check;  // why the hands don't count as resting flat (for the log), empty when they do
    std::string typed;       // the last characters typed (for the log)
    // The key held down last, or being swiped from; 0: none.
    int held_vk() const { return swipe_.on || swipe_.waiting ? swipe_.vk : held_.empty() ? 0 : held_.back().vk; }
    // The finger's path while it swipes a word, to draw it; nullptr: none. Fast typing slides up to about 60 mm too.
    const std::vector<Tip>* swiping() const { return swipe_.on && swipe_.word() && swipe_.length >= 60 ? &swipe_.path : nullptr; }
    std::string last_release;  // why a held key was let go, and after how long; cleared by the caller

private:
    void reset_state();
    void reset_model();
    void record(int64_t ts, const Hand hands[2], const Pose& head, const float* feat, const float* out);
    void watch_flat(int64_t ts, const Hand hands[2]);
    void watch_pats(int64_t ts, const Hand hands[2]);

    KeyboardSettings s_;
    bool loaded_ = false;
    Runner runner_;
    State st_;
    FILE* rec_ = nullptr;
    Board board_;
    bool have_pitch0_ = false;
    float pitch0_ = 0;
    int64_t last_active_ = 0;
    bool fresh_ = true;  // model state is zeros
    // decoder
    int prev_sym_ = 0;
    void watch_caps(int64_t ts, size_t first);  // Shift tapped twice types Caps Lock, which the model lacks
    bool on_shift(int64_t ts, int vk) const;    // the finger that typed this is on Shift
    bool beside_shift() const;                  // the ring finger came down with the little one on the left Shift
    void release_shift();  // latched, it goes up (the stream ended)
    std::vector<Key> out_;
    // held keys
    static constexpr int kTipHistory = 12, kTipsAll = 2 * kDigits;
    struct Held {
        int vk = 0, tip = 0;
        Vec3 at;           // where the fingertip was when it pressed (deepest)
        int64_t since = 0;
        int off = 0;       // frames in a row it has looked lifted or gone elsewhere
        int64_t next = 0;  // Backspace: repeated by us, the next one then (0: the desktop repeats it)
    };
    void follow_tips(int64_t ts, const Hand hands[2]);         // notes the fingertips; lets go of keys whose finger lifted
    void hold_typed(int64_t ts, size_t first);                 // keys typed since out_[first]: held ones go down instead
    int find_tip(int64_t ts, int vk, Vec3& at) const;          // the fingertip that typed vk, still down; -1: none
    void release_held();
    void let_go(size_t i, int64_t ts, const std::string& why);
    float raised(int tip, float pressed_z) const;  // how far a finger that pressed has lifted (mm)
    struct Swipe {
        int vk = 0, tip = 0;  // Space, Backspace or the key a word begins on, and the finger that pressed it; 0: none
        bool word() const { return vk && vk != 32 && vk != 8; }
        bool on = false;      // it has slid far enough
        bool moving = false;  // the text cursor has moved (Space)
        Vec3 at;              // where it pressed
        Vec3 from;            // where the slide began: follows a slow drift until it's on
        float deep = -1e9f;   // the lowest it has been
        float x = 0;          // where it was last
        float part = 0;       // of the next letter
        int words = 0;        // highlighted
        int waiting = 0;      // Backspaces not sent yet: a swipe erases nothing
        int64_t pressed = 0;
        int far = 0;          // frames in a row it has been far enough to start
        int off = 0;          // ...it has looked lifted
        int64_t last = 0, moved = 0;
        // A word: from where the finger landed, and how it's written
        std::vector<Tip> path;
        std::vector<Key> named;  // keys the model named under the finger meanwhile: typed if it turns out not to be a word
        float length = 0;
        void add(const Tip& t) {
            if (!path.empty()) length += std::hypot(t.mm.x - path.back().mm.x, t.mm.y - path.back().mm.y);
            path.push_back(t);
        }
        // Two keys side by side are quicker to type, and typing slides that far by accident.
        bool long_enough() const { return word() && length >= 40; }
        bool capital = false;
    };
    float swipe_start() const { return s_.swipe_start_mm * (swipe_.vk == 8 ? 0.6f : 1.0f); }
    void watch_swipe(int64_t ts);
    void swipe_keys(int64_t ts, size_t first);  // keys typed since out_[first] while swiping: the finger's own don't count
    void begin_swipe(int64_t ts, const Key& k);
    void type_word();
    void press_back();  // the ones that waited
    void end_swipe() { press_back(), swipe_ = {}; }
    void type_text(const std::string& text);
    void watch_bar(int64_t ts);  // taps on the suggestions
    void pick(size_t i, int64_t ts);
    void watch_pad(int64_t ts, const Hand hands[2]);  // the small keyboard and its button
    Vec3 on_keys(const Vec3& room, bool small) const;  // a point in the keyboard's frame (mm), or on the small keyboard's letters
    bool on_small(int tip) const { return small_hand_ >= 0 && tip / kDigits == small_hand_; }
    int on_bar(int64_t ts) const;  // the fingertip that's down there; -1: none
    int on_dash(int64_t ts) const;
    int tip_in(int64_t ts, const keyboardview::Area& first, int n) const;  // ...in a row of n such places
    bool tapped(int tip, int64_t ts, float from_mm) const;  // it just came down there, from no higher than this
    bool near_handle(const Landmarks& lm) const;
    void close();
    void note(const Key& k);
    bool under_finger(const Key& k, int64_t ts) const;  // whether the word being swiped, or just swiped, passed over it
    void highlight(int words);
    // The last few positions, oldest first. Those on the small keyboard are where they'd be on the big one.
    std::array<std::vector<Tip>, kTipsAll> tips_;
    keyboardview::Place pad_place_ = keyboardview::Place::None, pad_home_ = keyboardview::Place::None;
    bool small_ = false;
    int small_hand_ = -1, touch_ = 0;  // the hand on it, and its finger that touches
    int landed_ = -1;                  // the fingertip that just typed there
    Swipe swipe_;
    std::vector<Tip> swiped_;  // the last swiped word's path
    WordReader read_word_;
    std::string word_;                  // the word just swiped, as typed, without a space before it
    std::vector<std::string> others_, offered_;
    int picked_ = -1, button_ = -1;
    int64_t bar_at_ = 0;                // when a suggestion or a button was tapped last
    bool locked_ = false;
    bool closed_ = false;               // with its button: only two pats or a long rest bring it back
    float closed_desk_ = 0;             // the desk's height then (mm)
    struct Grab {
        int hand = -1;
        Board from;                     // the keyboard when it began
        Vec3 at, by;                    // the pinch then, and how far it has come since
        float heading = 0, turn = 0;    // the hand's then, and how far it has turned (radians)
        int64_t seen = 0;
        int open = 0;                   // frames in a row the fingers have been apart
        std::array<Vec3, 3> back;       // the back of the hand's axes then
        bool tilts = false;             // it follows the hand's angle now...
        float tilt = 0;                 // ...this much of it (0-1, so it doesn't jump)
        Vec3 x, y;                      // the keyboard's axes if it did
        bool air = false;               // it was in the air already
    } grab_;
    bool in_air_ = false;
    float ground_ = 0;                  // the keyboard's height where it was put, before it was carried up (m)
    int64_t apart_[2]{};                // when thumb and index finger were last apart: a pinch has to be made at the handle
    // Before and after the cursor: ' ' a space, 'a' something a new word needs a space after, '-' anything else.
    std::string before_, after_;
    int marked_ = 0;                    // highlighted words
    bool ctrl_ = false;
    int64_t now_ = 0, back_since_ = 0;  // Backspace is held down
    int word_len_ = 0;  // the characters of the word just swiped (Backspace takes them all); 0: something else since
    std::vector<Held> held_;
    // flat-hands watch
    int64_t flat_since_ = 0;
    Vec3 flat_wrist_[2]{};
    int flat_n_ = 0;
    // How far below the keys (mm) fingertips pressed lately, on the keys and the touchpad: they show where the desk is, so
    // the keyboard follows their middle, up and down.
    void pressed_at(float down_mm);
    bool height_fixed() const { return locked_ || in_air_; }
    bool knows_desk() const { return presses_.size() >= 8; }
    std::vector<float> presses_;
    int press_wait_ = 0;
    float touch_z_ = 0;
    int touch_frames_ = 0;
    bool on_desk_ = false;                             // typing fingertips have shown how low the desk is
    bool flat_level_ = false;                          // this rest already set the height
    float flat_tip_[2]{};                              // the fingertips' height when the rest began
    std::vector<std::pair<int64_t, float>> deep_[2];   // each hand's deepest fingertip lately: time, mm below the keyboard
    Vec3 acc_index_[2]{}, acc_thumb_[2]{}, acc_little_[2]{};
    bool flat_used_ = false;
    // A pat: both hands' fingertips coming down on the desk together. Two in a row, then resting, place the keyboard
    // anew however near it is.
    struct Pat {
        bool down = false;
        float top = -1e9f, low = 1e9f;  // the fingertips' height (mm): the highest before coming down, the lowest since
        int64_t at = 0;                 // when it came down last
        std::vector<std::pair<int64_t, float>> z;  // the last fifth of a second: time, height
    };
    Pat pat_hand_[2];
    int64_t shift_at_ = 0;     // when Shift last went down or up
    int shift_taps_ = 0;       // quick ones in a row, with no key in between
    int64_t pat_ = 0, two_pats_ = 0;  // the last pat; the last one that followed another
    int64_t patting_until_ = 0;       // both hands are coming down or just did: what that types isn't meant
};

}  // namespace fht
