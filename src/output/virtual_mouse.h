// A mouse made with Linux's uinput ("UmeFrame Surface Mouse"), as Meta's service does on the Quest ("Virtual
// Surface Mouse"). Needs write access to /dev/uinput (SteamOS gives it to the logged-in user for Steam Input).
// Elsewhere open() fails and nothing happens.
// Motion arrives once per camera frame (~33 a second), which looks like steps on the Frame's display, so a thread of its
// own plays each one out over the next 32 ms. It sleeps while nothing moves.
#pragma once
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace fht {

class VirtualMouse {
public:
    ~VirtualMouse();
    bool open(std::string& error);
    bool is_open() const { return fd_ >= 0; }
    // Relative motion (pixels) and the wheel in 120ths of a step (+ = up), then the left button's downs and ups in order
    // ("d", "u", "du"...) and right and middle clicks, which come once all the motion so far is out.
    void send(int dx, int dy, int wheel, const std::string& left, int right_clicks, int middle_clicks);
    void close();

private:
    static constexpr int kParts = 4, kPartMs = 8;
    void run();
    void move(int parts);  // sends one `parts`-th of what's left (lock held)
    int fd_ = -1;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    int dx_ = 0, dy_ = 0, wheel_ = 0;  // still to send
    int parts_ = 0;                    // ...in this many parts
    int notch_ = 0;                    // sent wheel motion that isn't a whole step yet, for programs that only know steps
    bool stop_ = false;
};

}  // namespace fht
