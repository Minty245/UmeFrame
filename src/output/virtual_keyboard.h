// A keyboard made with Linux's uinput ("UmeFrame Surface Keyboard"), as Meta's service does on the Quest ("Virtual
// Surface Keyboard"). Needs write access to /dev/uinput (SteamOS gives it to the logged-in user for Steam Input).
// Elsewhere open() fails and nothing happens.
// Keys go out in order from a thread of their own, a little apart: a program gets only the last 64 events it hasn't read
// yet, and an autocorrected word is more than that at once.
#pragma once
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace fht {

class VirtualKeyboard {
public:
    ~VirtualKeyboard();
    bool open(std::string& error);
    bool is_open() const { return fd_ >= 0; }
    // One key press and release for a Windows virtual-key code (what Meta's keyboard model outputs). Unknown codes are
    // ignored.
    void tap(int vk);
    // A key going down or up on its own (the keyboard holds Shift down while it's latched, as Meta's does).
    void key(int vk, bool down);
    // Whether Caps Lock is on, also when another keyboard set it (the desktop lights every keyboard's lamp).
    bool caps();
    // The Linux key code for a Windows virtual-key code, or 0.
    static int linux_key(int vk);
    void close();

private:
    void send(int code, int value);
    void run();
    int fd_ = -1;
    bool caps_ = false;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::pair<int, int>> queue_;  // Linux key code, down (1) or up (0)
    bool stop_ = false;
};

}  // namespace fht
