// Tracking frequency, switched live inside XRService. Part of libfht_camtap.so.
//
// XRService can switch its tracking cameras between normal (scene + controller frames) and SLAM-only, and change the
// SLAM frame rate, while it runs: its own (hidden) tracking dashboard does it. Nothing outside XRService can reach
// that, so this calls the same functions from inside, on command (the settings page sends them through
// tools/fast_hands.sh):
//   echo "fast 60"             > /run/user/<uid>/fht-camtap.ctl   controller mode at a 60 Hz SLAM rate: controllers track
//   echo "fast 90"             > /run/user/<uid>/fht-camtap.ctl   SLAM only at 90: no controllers
//   echo "fast off" (normal)   > /run/user/<uid>/fht-camtap.ctl   back to the Frame's normal 30 + 30
//   echo "mode N" / "rate N" / "config N" / status                  raw, for testing
// Each switch also sets XRService's configured streaming mode, in its memory only (XRService's controller logic puts
// mode 4 straight back while that is 1, Auto). Nothing is written to XRService's settings file: XRService starts from
// what its file says, so the saved choice (~/.config/frame-hand-tracking/fast_hands) is applied again a few seconds
// after it starts. Results go to /run/user/<uid>/fht-camtap.ctl.log (XRService's own log shows the switch too).
//
// Safety:
//  - The listener applies a saved Tracking frequency choice from the fast_hands file. Without that file,
//    only explicit commands to the listener change XRService.
//  - Only for one exact XRService build (its GNU build ID, read from /proc/self/exe, and the first bytes of both
//    functions must match); anything else and every command is refused, so a SteamVR update can't make it call into
//    the wrong code.
//  - XRService's app object is found by its vtable in writable memory, read with process_vm_readv (a bad address
//    fails the read instead of crashing XRService). Exactly one match is required.
//  - Commands are handled one at a time on their own thread (the dashboard calls these from its own thread too).
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <mutex>
#include <string>
#include <thread>

namespace fht::camtap {

namespace {

// XRService 2026-11-23 61f11d7b48 (SteamOS on the Frame, aarch64, not position-independent: fixed addresses).
struct Build {
    uint8_t build_id[20];
    uintptr_t set_mode;      // XRServiceApp: set camera streaming mode (app, mode, persist)
    uint8_t set_mode_head[16];
    uintptr_t set_rate;      // CaptureSession: set SLAM camera rate (session, rate, extra)
    uint8_t set_rate_head[16];
    uintptr_t app_vtable;    // XRServiceApp's vtable (what its objects start with)
    uintptr_t session_off;   // the CaptureSession inside the app object
    uintptr_t settings_off;  // pointer to the capture settings in use (its int at +4 goes with every rate change)
    uintptr_t config_off;    // pointer to XRService's settings in use; its int at +0x18 = the configured streaming mode
};
const Build kBuilds[] = {
    {{0x72, 0x2a, 0x4e, 0x0e, 0xe1, 0x2a, 0x94, 0x8e, 0xa5, 0x46, 0x2a, 0x40, 0x07, 0x34, 0x02, 0x5f, 0xd6, 0x8f, 0x2e, 0xd2},
     0xc4ffb0, {0xff, 0xc3, 0x01, 0xd1, 0xfd, 0x7b, 0x04, 0xa9, 0xf6, 0x57, 0x05, 0xa9, 0xf4, 0x4f, 0x06, 0xa9},
     0xdb3c90, {0x08, 0x00, 0x40, 0xf9, 0x00, 0x0d, 0x40, 0xf9, 0x80, 0x00, 0x00, 0xb4, 0x08, 0x00, 0x40, 0xf9},
     0x2f545f0, 0xb08, 0x288, 0x388},
};

using SetModeFn = void (*)(void* app, int mode, bool persist);
using SetRateFn = void (*)(void* session, int rate, int extra);

const Build* g_build = nullptr;
uintptr_t g_app = 0;
char g_log_path[128];

void logf(const char* fmt, ...) {
    FILE* f = fopen(g_log_path, "a");
    if (!f) return;
    time_t t = time(nullptr);
    struct tm tm;
    localtime_r(&t, &tm);
    char ts[32];
    strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
    fprintf(f, "%s ", ts);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fputc('\n', f);
    fclose(f);
}

bool read_mem(uintptr_t addr, void* out, size_t n) {
    iovec local{out, n}, remote{reinterpret_cast<void*>(addr), n};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(n);
}

// The GNU build ID of /proc/self/exe (20 bytes), from its PT_NOTE segments.
bool exe_build_id(uint8_t out[20]) {
    int fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    bool ok = false;
    uint8_t eh[64];
    if (pread(fd, eh, 64, 0) == 64 && memcmp(eh, "\x7f" "ELF", 4) == 0 && eh[4] == 2) {
        uint64_t phoff;
        uint16_t phentsize, phnum;
        memcpy(&phoff, eh + 0x20, 8);
        memcpy(&phentsize, eh + 0x36, 2);
        memcpy(&phnum, eh + 0x38, 2);
        for (int i = 0; i < phnum && !ok; ++i) {
            uint8_t ph[56];
            if (pread(fd, ph, 56, phoff + uint64_t(i) * phentsize) != 56) break;
            uint32_t type;
            uint64_t off, size;
            memcpy(&type, ph, 4);
            memcpy(&off, ph + 8, 8);
            memcpy(&size, ph + 32, 8);
            if (type != 4 || size > 4096) continue;  // PT_NOTE
            uint8_t buf[4096];
            if (pread(fd, buf, size, off) != static_cast<ssize_t>(size)) continue;
            for (uint64_t p = 0; p + 12 <= size;) {
                uint32_t namesz, descsz, ntype;
                memcpy(&namesz, buf + p, 4);
                memcpy(&descsz, buf + p + 4, 4);
                memcpy(&ntype, buf + p + 8, 4);
                uint64_t name = p + 12, desc = name + ((namesz + 3) & ~3u);
                if (desc + descsz > size) break;
                if (ntype == 3 && namesz == 4 && memcmp(buf + name, "GNU", 4) == 0 && descsz == 20) {
                    memcpy(out, buf + desc, 20);
                    ok = true;
                    break;
                }
                p = desc + ((descsz + 3) & ~3u);
            }
        }
    }
    close(fd);
    return ok;
}

const Build* match_build() {
    uint8_t id[20];
    if (!exe_build_id(id)) {
        logf("refused: couldn't read XRService's build ID");
        return nullptr;
    }
    for (const Build& b : kBuilds) {
        if (memcmp(b.build_id, id, 20) != 0) continue;
        uint8_t h1[16], h2[16];
        if (read_mem(b.set_mode, h1, 16) && read_mem(b.set_rate, h2, 16) && memcmp(h1, b.set_mode_head, 16) == 0 &&
            memcmp(h2, b.set_rate_head, 16) == 0)
            return &b;
        logf("refused: known build ID but the code differs");
        return nullptr;
    }
    char hex[41];
    for (int i = 0; i < 20; ++i) snprintf(hex + 2 * i, 3, "%02x", id[i]);
    logf("refused: unknown XRService build %s (a SteamVR update?): live switching needs updating for it", hex);
    return nullptr;
}

bool app_ok(uintptr_t a) {
    uintptr_t v = 0, s = 0, set = 0;
    return read_mem(a, &v, 8) && v == g_build->app_vtable && read_mem(a + g_build->session_off, &s, 8) && s != 0 &&
           read_mem(a + g_build->settings_off, &set, 8) && set != 0;
}

// Scans writable private memory for objects starting with XRServiceApp's vtable. Exactly one must check out.
uintptr_t find_app() {
    if (g_app && app_ok(g_app)) return g_app;
    g_app = 0;
    FILE* maps = fopen("/proc/self/maps", "r");
    if (!maps) return 0;
    char line[512];
    uintptr_t found = 0;
    int count = 0;
    static uint64_t chunk[1 << 16];  // 512 KiB
    while (fgets(line, sizeof(line), maps)) {
        unsigned long lo, hi;
        char perms[8] = {};
        if (sscanf(line, "%lx-%lx %7s", &lo, &hi, perms) != 3) continue;
        if (perms[0] != 'r' || perms[1] != 'w' || perms[3] != 'p') continue;
        if (strstr(line, "/dev/") || strstr(line, "[stack")) continue;
        for (uintptr_t a = lo; a < hi; a += sizeof(chunk)) {
            size_t n = hi - a < sizeof(chunk) ? hi - a : sizeof(chunk);
            if (!read_mem(a, chunk, n)) continue;
            for (size_t i = 0; i < n / 8; ++i)
                if (chunk[i] == g_build->app_vtable && app_ok(a + i * 8)) {
                    found = a + i * 8;
                    ++count;
                }
        }
    }
    fclose(maps);
    if (count != 1) {
        logf("refused: found %d XRService app objects (need exactly 1)", count);
        return 0;
    }
    g_app = found;
    logf("found XRService's app object at %#lx", (unsigned long)found);
    return found;
}

int rate_extra(uintptr_t app) {
    uintptr_t set = 0;
    int v = 0;
    if (read_mem(app + g_build->settings_off, &set, 8) && set) read_mem(set + 4, &v, 4);
    return v;
}

// XRService's controller logic (0xe4cea0) runs whenever controllers change and, while the configured streaming mode
// is 1 (Auto, the Frame's default), sets the mode the controllers want: 4. So a live switch to 0 alone was undone at
// once (Minty, 2026-12-09: "fast 60" ran but the controllers kept tracking). The configured mode (in memory only, the
// settings file isn't touched) is set too: 0 for fast, so that logic leaves the cameras alone; back to 1 for normal.
uintptr_t config_ptr(uintptr_t app) {
    uintptr_t c = 0;
    return read_mem(app + g_build->config_off, &c, 8) ? c : 0;
}

int configured_mode(uintptr_t app) {
    uintptr_t c = config_ptr(app);
    int v = -1;
    if (!c || !read_mem(c + 0x18, &v, 4)) return -1;
    return v;
}

bool set_configured(int mode) {
    uintptr_t app = find_app();
    if (!app) return false;
    uintptr_t c = config_ptr(app);
    int was = configured_mode(app);
    if (!c || was < 0 || was > 6) {
        logf("refused: XRService's configured streaming mode reads %d (expected 0-6)", was);
        return false;
    }
    __atomic_store_n(reinterpret_cast<int*>(c + 0x18), mode, __ATOMIC_SEQ_CST);
    logf("configured streaming mode %d -> %d (in memory; its settings file unchanged)", was, mode);
    return true;
}

void set_mode(int mode) {
    uintptr_t app = find_app();
    if (!app) return;
    logf("camera streaming mode -> %d", mode);
    reinterpret_cast<SetModeFn>(g_build->set_mode)(reinterpret_cast<void*>(app), mode, false);
}

void set_rate(int rate) {
    uintptr_t app = find_app();
    if (!app) return;
    int extra = rate_extra(app);
    logf("SLAM camera rate -> %d (extra %d)", rate, extra);
    reinterpret_cast<SetRateFn>(g_build->set_rate)(reinterpret_cast<void*>(app + g_build->session_off), rate, extra);
}

void handle(char* cmd) {
    static std::mutex one_at_a_time;  // the listener and the start-up apply
    std::lock_guard<std::mutex> lock(one_at_a_time);
    size_t n = strlen(cmd);
    while (n && (cmd[n - 1] == '\n' || cmd[n - 1] == '\r' || cmd[n - 1] == ' ')) cmd[--n] = 0;
    if (!n) return;
    logf("command: %s", cmd);
    if (!g_build) {
        logf("refused: not a known XRService build");
        return;
    }
    int v = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (sscanf(cmd, "fast %d", &v) == 1) {
        // Tracking frequency (Minty, 2026-12-09): 60 keeps the controllers (XRService's controller mode at a 60 Hz SLAM rate:
        // scene frames every 16.7 ms on the lower cameras, controller frames at 30); 90 is SLAM only, no controllers,
        // for the most hand frames. Controller mode ignores the other rates (45 and 90 there stay at 30 + 30), so 45
        // was dropped. The configured mode is set first so XRService's controller logic doesn't switch it straight
        // back (it only does while the configured mode is 1, Auto).
        int rate = v == 60 ? 3 : v == 90 ? 4 : -1;
        if (rate < 0) {
            logf("fast: 60 or 90");
            return;
        }
        int mode = v == 90 ? 0 : 4;
        if (!set_configured(mode)) return;
        set_mode(mode);
        set_rate(rate);
    } else if (strcmp(cmd, "normal") == 0 || strcmp(cmd, "fast off") == 0) {
        set_configured(1);  // Auto again: the controllers pick their mode (4)
        set_mode(4);   // scene + controller frames (the Frame's normal mode)
        set_rate(0);   // the normal rate (30 scene + 30 controller frames)
    } else if (sscanf(cmd, "config %d", &v) == 1 && v >= 0 && v <= 6) {
        set_configured(v);
    } else if (sscanf(cmd, "mode %d", &v) == 1 && v >= 0 && v <= 6) {
        set_mode(v);
    } else if (sscanf(cmd, "rate %d", &v) == 1 && v >= 0 && v <= 6) {
        set_rate(v);
    } else if (strcmp(cmd, "status") == 0) {
        uintptr_t app = find_app();
        logf("build matched; app %#lx; extra %d; configured streaming mode %d", (unsigned long)app,
             app ? rate_extra(app) : -1, app ? configured_mode(app) : -1);
        return;
    } else {
        logf("unknown command (fast 45|60|90, normal, mode N, rate N, config N, status)");
        return;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    logf("done in %.1f ms", (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
}

void control_loop(std::string fifo) {
    for (;;) {
        int fd = open(fifo.c_str(), O_RDONLY | O_CLOEXEC);  // waits for a writer
        if (fd < 0) {
            logf("can't open %s (%s); live switching off", fifo.c_str(), strerror(errno));
            return;
        }
        char buf[256];
        size_t have = 0;
        ssize_t r;
        while ((r = read(fd, buf + have, sizeof(buf) - 1 - have)) > 0) {
            have += r;
            buf[have] = 0;
            char* nl;
            while ((nl = strchr(buf, '\n'))) {
                *nl = 0;
                handle(buf);
                size_t rest = have - (nl + 1 - buf);
                memmove(buf, nl + 1, rest);
                have = rest;
                buf[have] = 0;
            }
            if (have == sizeof(buf) - 1) have = 0;  // an overlong line: drop it
        }
        if (have) handle(buf);
        close(fd);
    }
}

// UmeFrame and fast_hands.sh save the Tracking frequency choice as "off", "60" or "90". XRService starts from
// its own settings file each time, so the choice is applied again a few seconds after the cameras start.
std::string g_state_path;

std::string read_state() {
    FILE* f = fopen(g_state_path.c_str(), "r");
    if (!f) return "";
    char buf[16] = {};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    std::string v(buf, n);
    while (!v.empty() && (v.back() == '\n' || v.back() == ' ' || v.back() == '\r')) v.pop_back();
    return v == "off" || v == "60" || v == "90" ? v : "";
}

void apply_saved() {
    // Twice: once the cameras run, and again later in case XRService's own start-up set the mode after us.
    for (int delay : {3, 7}) {
        sleep(delay);
        std::string v = read_state();
        if (v.empty()) return;
        char cmd[32];
        snprintf(cmd, sizeof(cmd), "fast %s", v.c_str());
        logf("applying the saved Tracking frequency choice (%s)", v.c_str());
        handle(cmd);
    }
}

}  // namespace

// Called on XRService's first camera ioctl (from the ioctl hook; XRService is up by then). Listens for the settings
// page's live switches, and applies the saved Tracking frequency choice; does nothing in XRService unless one is made.
void start_modeswitch() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* home = getenv("HOME");
        if (!home) return;
        g_state_path = std::string(home) + "/.config/frame-hand-tracking/fast_hands";
        snprintf(g_log_path, sizeof(g_log_path), "/run/user/%u/fht-camtap.ctl.log", (unsigned)getuid());
        char fifo[128];
        snprintf(fifo, sizeof(fifo), "/run/user/%u/fht-camtap.ctl", (unsigned)getuid());
        unlink(fifo);
        if (mkfifo(fifo, 0600) != 0) {
            logf("can't make %s (%s)", fifo, strerror(errno));
            return;
        }
        g_build = match_build();
        logf("live camera switching ready (pid %d)%s", (int)getpid(), g_build ? "" : ", but this build is refused");
        std::thread(control_loop, std::string(fifo)).detach();
        if (g_build) std::thread(apply_saved).detach();
    });
}

}  // namespace fht::camtap
