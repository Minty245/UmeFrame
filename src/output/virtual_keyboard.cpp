#include "output/virtual_keyboard.h"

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

VirtualKeyboard::~VirtualKeyboard() { close(); }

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

int VirtualKeyboard::linux_key(int vk) {
    static const int letters[26] = {KEY_A, KEY_B, KEY_C, KEY_D, KEY_E, KEY_F, KEY_G, KEY_H, KEY_I,
                                    KEY_J, KEY_K, KEY_L, KEY_M, KEY_N, KEY_O, KEY_P, KEY_Q, KEY_R,
                                    KEY_S, KEY_T, KEY_U, KEY_V, KEY_W, KEY_X, KEY_Y, KEY_Z};
    static const int digits[10] = {KEY_0, KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6, KEY_7, KEY_8, KEY_9};
    if (vk >= 'A' && vk <= 'Z') return letters[vk - 'A'];
    if (vk >= '0' && vk <= '9') return digits[vk - '0'];
    switch (vk) {
        case 8: return KEY_BACKSPACE;
        case 9: return KEY_TAB;
        case 13: return KEY_ENTER;
        case 16: return KEY_LEFTSHIFT;
        case 17: return KEY_LEFTCTRL;
        case 20: return KEY_CAPSLOCK;
        case 27: return KEY_ESC;
        case 32: return KEY_SPACE;
        case 37: return KEY_LEFT;
        case 38: return KEY_UP;
        case 39: return KEY_RIGHT;
        case 40: return KEY_DOWN;
        case 45: return KEY_INSERT;
        case 91: return KEY_LEFTMETA;
        case 186: return KEY_SEMICOLON;
        case 187: return KEY_EQUAL;
        case 188: return KEY_COMMA;
        case 189: return KEY_MINUS;
        case 190: return KEY_DOT;
        case 191: return KEY_SLASH;
        case 192: return KEY_GRAVE;
        case 219: return KEY_LEFTBRACE;
        case 220: return KEY_BACKSLASH;
        case 221: return KEY_RIGHTBRACE;
        case 222: return KEY_APOSTROPHE;
        default: return 0;
    }
}

bool VirtualKeyboard::open(std::string& error) {
    if (fd_ >= 0) return true;
    int fd = ::open("/dev/uinput", O_RDWR | O_NONBLOCK | O_CLOEXEC);  // reading: the Caps Lock lamp
    if (fd < 0) fd = ::open("/dev/uinput", O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        error = std::string("can't open /dev/uinput: ") + std::strerror(errno);
        return false;
    }
    bool ok = ioctl(fd, UI_SET_EVBIT, EV_KEY) == 0;
    for (int vk = 0; vk < 256 && ok; ++vk)
        if (int k = linux_key(vk)) ok = ioctl(fd, UI_SET_KEYBIT, k) == 0;
    ok = ok && ioctl(fd, UI_SET_EVBIT, EV_LED) == 0 && ioctl(fd, UI_SET_LEDBIT, LED_CAPSL) == 0;
    uinput_setup us{};
    us.id.bustype = BUS_VIRTUAL;
    us.id.vendor = 0x1209;  // pid.codes test vendor
    us.id.product = 0x5447;
    std::strncpy(us.name, "UmeFrame Surface Keyboard", UINPUT_MAX_NAME_SIZE - 1);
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

void VirtualKeyboard::run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        wake_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) return;
        const auto [code, value] = queue_.front();
        queue_.pop_front();
        lock.unlock();
        emit(fd_, EV_KEY, code, value);
        emit(fd_, EV_SYN, SYN_REPORT, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        lock.lock();
    }
}

void VirtualKeyboard::send(int code, int value) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.emplace_back(code, value);
    }
    wake_.notify_one();
}

void VirtualKeyboard::tap(int vk) {
    int k = linux_key(vk);
    if (fd_ < 0 || !k) return;
    send(k, 1);
    send(k, 0);
    if (k == KEY_CAPSLOCK) caps_ = !caps_;  // until the lamp says so
}

bool VirtualKeyboard::caps() {
    input_event ev{};
    while (fd_ >= 0 && ::read(fd_, &ev, sizeof(ev)) == static_cast<ssize_t>(sizeof(ev)))
        if (ev.type == EV_LED && ev.code == LED_CAPSL) caps_ = ev.value != 0;
    return caps_;
}

void VirtualKeyboard::key(int vk, bool down) {
    int k = linux_key(vk);
    if (fd_ < 0 || !k) return;
    send(k, down ? 1 : 0);
}

void VirtualKeyboard::close() {
    if (fd_ < 0) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_one();
    if (thread_.joinable()) thread_.join();  // sends what's left first
    ioctl(fd_, UI_DEV_DESTROY);
    ::close(fd_);
    fd_ = -1;
}
#else
int VirtualKeyboard::linux_key(int) { return 0; }
bool VirtualKeyboard::open(std::string& error) {
    error = "virtual keyboard: Linux only";
    return false;
}
void VirtualKeyboard::tap(int) {}
bool VirtualKeyboard::caps() { return false; }
void VirtualKeyboard::key(int, bool) {}
void VirtualKeyboard::close() {}
#endif

}  // namespace fht
