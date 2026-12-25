#include "output/virtual_mouse.h"

#if defined(__linux__)
#include <fcntl.h>
#include <linux/uinput.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#endif

namespace fht {

VirtualMouse::~VirtualMouse() { close(); }

#if defined(__linux__)
namespace {
void emit(int fd, int type, int code, int value) {
    input_event ev{};
    ev.type = static_cast<unsigned short>(type);
    ev.code = static_cast<unsigned short>(code);
    ev.value = value;
    ssize_t n = ::write(fd, &ev, sizeof(ev));
    (void)n;  // a full queue drops the event; nothing better to do here
}
}  // namespace

bool VirtualMouse::open(std::string& error) {
    if (fd_ >= 0) return true;
    int fd = ::open("/dev/uinput", O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        error = std::string("can't open /dev/uinput: ") + std::strerror(errno);
        return false;
    }
    bool ok = ioctl(fd, UI_SET_EVBIT, EV_KEY) == 0 && ioctl(fd, UI_SET_KEYBIT, BTN_LEFT) == 0 &&
              ioctl(fd, UI_SET_KEYBIT, BTN_RIGHT) == 0 && ioctl(fd, UI_SET_KEYBIT, BTN_MIDDLE) == 0 &&
              ioctl(fd, UI_SET_EVBIT, EV_REL) == 0 &&
              ioctl(fd, UI_SET_RELBIT, REL_X) == 0 && ioctl(fd, UI_SET_RELBIT, REL_Y) == 0 &&
              ioctl(fd, UI_SET_RELBIT, REL_WHEEL) == 0 && ioctl(fd, UI_SET_RELBIT, REL_WHEEL_HI_RES) == 0;
    uinput_setup us{};
    us.id.bustype = BUS_VIRTUAL;
    us.id.vendor = 0x1209;  // pid.codes test vendor
    us.id.product = 0x5446;
    std::strncpy(us.name, "UmeFrame Surface Mouse", UINPUT_MAX_NAME_SIZE - 1);
    ok = ok && ioctl(fd, UI_DEV_SETUP, &us) == 0 && ioctl(fd, UI_DEV_CREATE) == 0;
    if (!ok) {
        error = std::string("uinput setup failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    fd_ = fd;
    stop_ = false;
    thread_ = std::thread([this] { run(); });
    return true;
}

void VirtualMouse::move(int parts) {
    const int x = dx_ / parts, y = dy_ / parts, w = wheel_ / parts;
    dx_ -= x, dy_ -= y, wheel_ -= w;
    if (x) emit(fd_, EV_REL, REL_X, x);
    if (y) emit(fd_, EV_REL, REL_Y, y);
    if (w) {
        emit(fd_, EV_REL, REL_WHEEL_HI_RES, w);
        notch_ += w;
        if (const int steps = notch_ / 120) emit(fd_, EV_REL, REL_WHEEL, steps);
        notch_ %= 120;
    }
    if (x || y || w) emit(fd_, EV_SYN, SYN_REPORT, 0);
}

void VirtualMouse::run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        wake_.wait(lock, [this] { return stop_ || parts_ > 0; });
        if (stop_) return;
        move(parts_--);
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(kPartMs));
        lock.lock();
    }
}

void VirtualMouse::send(int dx, int dy, int wheel, const std::string& left, int right_clicks, int middle_clicks) {
    if (fd_ < 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    dx_ += dx, dy_ += dy, wheel_ += wheel;
    if (left.empty() && !right_clicks && !middle_clicks) {
        if (dx_ || dy_ || wheel_) parts_ = kParts;
        wake_.notify_one();
        return;
    }
    move(1);
    parts_ = 0;
    auto button = [&](int b, int value) {
        emit(fd_, EV_KEY, b, value);
        emit(fd_, EV_SYN, SYN_REPORT, 0);
    };
    for (char c : left) button(BTN_LEFT, c == 'd' ? 1 : 0);
    for (int i = 0; i < right_clicks; ++i) {
        button(BTN_RIGHT, 1);
        button(BTN_RIGHT, 0);
    }
    for (int i = 0; i < middle_clicks; ++i) {
        button(BTN_MIDDLE, 1);
        button(BTN_MIDDLE, 0);
    }
}

void VirtualMouse::close() {
    if (fd_ < 0) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_one();
    if (thread_.joinable()) thread_.join();
    ioctl(fd_, UI_DEV_DESTROY);
    ::close(fd_);
    fd_ = -1;
}
#else
bool VirtualMouse::open(std::string& error) {
    error = "virtual mouse: Linux only";
    return false;
}
void VirtualMouse::send(int, int, int, const std::string&, int, int) {}
void VirtualMouse::close() {}
#endif

}  // namespace fht
