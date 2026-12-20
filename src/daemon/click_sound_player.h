// Plays click sounds on its own thread through PulseAudio (PipeWire's pulse server on the Frame), loaded with
// dlopen: no build or run dependency. play() never blocks; without a sound server it stays silent.
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

#include "output/click_sound.h"

namespace fht {

class ClickSoundPlayer {
public:
    using Log = std::function<void(const char*)>;
    explicit ClickSoundPlayer(Log log);
    ~ClickSoundPlayer();
    ClickSoundPlayer(const ClickSoundPlayer&) = delete;
    ClickSoundPlayer& operator=(const ClickSoundPlayer&) = delete;

    // enabled = false closes the stream (no idle audio client); volume is applied to the next sound.
    void configure(bool enabled, float volume);
    void play(ClickSound s);

private:
    void run();
    Log log_;
    std::mutex m_;
    std::condition_variable cv_;
    bool quit_ = false, enabled_ = false;
    float volume_ = 0.5f;
    ClickSound pending_ = ClickSound::None;
    std::thread thread_;
};

}  // namespace fht
