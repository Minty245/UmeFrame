// fht_settings: the hand tracking settings page, an app opened when it's wanted (its .desktop entry, or a Steam
// shortcut to it). It opens as a window in the Frame's SteamVR dashboard and quits with its Close button, with
// SteamVR, or after its window has been out of sight for a few minutes; while out of sight it draws nothing.
// Opening it again while it's open shows the open one. The page is RmlUi drawn with OpenGL (EGL, no window), styled
// like Pyrowave Link's overlay.
//
//   fht_settings                     open the page (needs SteamVR)
//   fht_settings --preview out.png   draw the page into a PNG and quit (no SteamVR), e.g. --show tab:hands
//   Options: --show WHAT (tab:tracking | tab:hands | tab:gestures | confirm_off | pending | closable), --config-dir DIR,
//            --models-dir DIR, --assets DIR, --raw (hand SteamVR the pixels instead of the GL texture)
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <RmlUi/Core.h>
#include <openvr.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "RmlUi_Include_GL3.h"  // glad: declarations only (gl_loader.h, in the renderer, holds the code)
#include "RmlUi_Renderer_GL3.h"
#include "settings_ui.h"
#define STB_TRUETYPE_IMPLEMENTATION
#include "../keyboard_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace {

using namespace fht::settings;
namespace fs = std::filesystem;

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void logf(const char* fmt, ...) {
    va_list a;
    va_start(a, fmt);
    std::fprintf(stderr, "fht_settings: ");
    std::vfprintf(stderr, fmt, a);
    std::fprintf(stderr, "\n");
    va_end(a);
}

class System : public Rml::SystemInterface {
public:
    double GetElapsedTime() override { return now_s() - t0_; }
    bool LogMessage(Rml::Log::Type t, const Rml::String& m) override {
        if (t <= Rml::Log::LT_WARNING) logf("RmlUi: %s", m.c_str());
        return true;
    }

private:
    double t0_ = now_s();
};

// OpenGL 3.3 core without a window: EGL surfaceless (Mesa), else the default display.
struct Gl {
    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;

    bool init(std::string& err) {
        auto get_platform = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
        if (get_platform) dpy = get_platform(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        EGLint maj = 0, min = 0;
        if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, &maj, &min)) {
            dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
            if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, &maj, &min)) { err = "no EGL display"; return false; }
        }
        if (!eglBindAPI(EGL_OPENGL_API)) { err = "EGL has no desktop OpenGL"; return false; }
        const EGLint cfg_attr[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE};
        EGLConfig cfg = nullptr;
        EGLint n = 0;
        eglChooseConfig(dpy, cfg_attr, &cfg, 1, &n);
        const EGLint ctx_attr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                   EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
        ctx = eglCreateContext(dpy, n > 0 ? cfg : EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctx_attr);
        if (ctx == EGL_NO_CONTEXT) { err = "no OpenGL 3.3 context"; return false; }
        if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) { err = "eglMakeCurrent failed"; return false; }
        if (!gladLoadGL(reinterpret_cast<GLADloadfunc>(eglGetProcAddress))) { err = "couldn't load OpenGL"; return false; }
        return true;
    }
    ~Gl() {
        if (dpy != EGL_NO_DISPLAY) {
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, ctx);
            eglTerminate(dpy);
        }
    }
};

struct Target {
    GLuint tex = 0, fbo = 0;
    int w = 0, h = 0;
    void make(int W, int H) {
        w = W, h = H;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    // Rows top to bottom.
    std::vector<unsigned char> pixels() const {
        std::vector<unsigned char> px(static_cast<size_t>(w) * h * 4), out(px.size());
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        for (int y = 0; y < h; ++y)
            std::memcpy(&out[static_cast<size_t>(y) * w * 4], &px[static_cast<size_t>(h - 1 - y) * w * 4], static_cast<size_t>(w) * 4);
        return out;
    }
};

std::string exe_dir() {
    std::error_code ec;
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? std::string(".") : p.parent_path().string();
}

// systemctl --user ...: exit status (-1 if it couldn't run).
int systemctl(const std::vector<std::string>& args) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        std::vector<char*> argv = {const_cast<char*>("systemctl"), const_cast<char*>("--user")};
        for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        int null_fd = open("/dev/null", O_WRONLY);  // systemctl's own output isn't wanted
        if (null_fd >= 0) dup2(null_fd, STDOUT_FILENO);
        execvp("systemctl", argv.data());
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

constexpr float kScale = 2.0f;  // texture pixels per dp (as Pyrowave's overlay)
constexpr int kWidthDp = 960;

// The page's small pictures of the desk keyboard: "?keyboard/THEME/ACCENT/RADIUS" (settings_ui.cpp), drawn by the code that draws
// the real one, without letters and at half its size. Premultiplied; empty if it isn't one.
std::vector<Rml::byte> keyboard_picture(const std::string& source, Rml::Vector2i& size) {
    using namespace fht::keyboardview;
    char id[32] = {}, accent[32] = {};
    float radius = 0.2f;
    if (std::sscanf(source.c_str(), "?keyboard/%31[^/]/%31[^/]/%f", id, accent, &radius) != 3) return {};
    static KeyboardPainter painter;
    Look look;
    look.theme = find_theme(id);
    char* end = nullptr;
    if (const unsigned long c = std::strtoul(accent, &end, 16); *end == 0 && std::strlen(accent) == 6)
        look.theme = with_accent(look.theme, {static_cast<uint8_t>(c >> 16), static_cast<uint8_t>(c >> 8), static_cast<uint8_t>(c)});
    look.radius = radius;
    look.opacity = 0.95f;
    look.labels = false;
    painter.set_look(look);
    const std::vector<uint8_t>& px = painter.draw('G', false, 0, false, {}, {}, {}, KeyboardPainter::kKeysOnly);
    // The keys: without the rows above them and the handle.
    const Extent e = painter.extent();
    const int w = e.w(), top = static_cast<int>((-50 - e.y0) * kPxPerMm);
    size = {w / 2, (e.h() - top - static_cast<int>(kHandleMm * kPxPerMm)) / 2};
    std::vector<Rml::byte> out(static_cast<size_t>(size.x) * size.y * 4);
    for (int y = 0; y < size.y; ++y)
        for (int x = 0; x < size.x; ++x) {
            int sum[4] = {};
            for (int k = 0; k < 4; ++k) {
                const uint8_t* p = &px[(static_cast<size_t>(top + y * 2 + k / 2) * w + x * 2 + k % 2) * 4];
                for (int c = 0; c < 3; ++c) sum[c] += p[c] * p[3];
                sum[3] += p[3];
            }
            Rml::byte* o = &out[(static_cast<size_t>(y) * size.x + x) * 4];
            for (int c = 0; c < 3; ++c) o[c] = static_cast<Rml::byte>(sum[c] / (4 * 255));
            o[3] = static_cast<Rml::byte>(sum[3] / 4);
        }
    return out;
}

// RmlUi's own renderer reads only TGA pictures: the guide's are PNG, the keyboard's are drawn here.
class Renderer : public RenderInterface_GL3 {
    Rml::TextureHandle LoadTexture(Rml::Vector2i& size, const Rml::String& source) override {
        if (const std::vector<Rml::byte> keys = keyboard_picture(source, size); !keys.empty()) return GenerateTexture({keys.data(), keys.size()}, size);
        int n = 0;
        stbi_uc* px = stbi_load(source.c_str(), &size.x, &size.y, &n, 4);
        if (!px) {
            logf("no picture %s", source.c_str());
            return 0;
        }
        const size_t bytes = static_cast<size_t>(size.x) * size.y * 4;
        for (size_t i = 0; i < bytes; i += 4)  // premultiplied
            for (int c = 0; c < 3; ++c) px[i + c] = static_cast<stbi_uc>(px[i + c] * px[i + 3] / 255);
        const Rml::TextureHandle t = GenerateTexture({px, bytes}, size);
        stbi_image_free(px);
        return t;
    }
};

// RmlUi + the page in a context of the page's width and its tallest tab's height.
struct Ui {
    System sys;
    Renderer ren;
    Rml::Context* ctx = nullptr;
    std::unique_ptr<Page> page;
    Target target;

    bool init(const std::string& assets, Paths paths, Hooks hooks, std::string& err) {
        Rml::SetSystemInterface(&sys);
        Rml::SetRenderInterface(&ren);
        Rml::Initialise();
        if (!Page::load_fonts(assets)) { err = "fonts missing in " + assets + "/fonts"; return false; }
        const int W = static_cast<int>(kWidthDp * kScale), Hmax = static_cast<int>(900 * kScale);
        ctx = Rml::CreateContext("settings", {W, Hmax});
        ctx->SetDensityIndependentPixelRatio(kScale);
        page = std::make_unique<Page>(ctx, assets, std::move(paths), std::move(hooks));
        if (!page->ok()) { err = "settings.rml missing or broken in " + assets; return false; }
        float tall = page->tallest("root");
        int H = std::max(200, std::min(Hmax, tall > 0 ? static_cast<int>(std::ceil(tall)) + 1 : Hmax));
        ctx->SetDimensions({W, H});
        ren.SetViewport(W, H);
        target.make(W, H);
        ren.SetOutputFramebuffer(target.fbo);
        return true;
    }
    void draw() {
        page->update_context();
        glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
        glViewport(0, 0, target.w, target.h);
        ren.BeginFrame();
        ren.Clear();
        ctx->Render();
        ren.EndFrame();
        glFlush();
    }
    ~Ui() {
        page.reset();
        if (ctx) Rml::Shutdown();
    }
};

// Hands have no scroll wheel, so the page scrolls by pressing on it and pulling, like a phone. A press is handed to
// the page only once it's clear it isn't a drag: on letting go (as a click where it was pressed, so the laser's wobble
// while pinching doesn't matter), or straight away on a slider or the scrollbar, or when there's nothing to scroll. A flick keeps
// the page moving for a moment.
class DragScroll {
public:
    void move(Rml::Context* c, int x, int y, double t) {
        if (state_ == State::Pending && std::abs(y - y0_) >= kStartPx) state_ = State::Dragging;
        if (state_ == State::Dragging) {
            set_top(c, top0_ - float(y - y0_));
            samples_.push_back({t, float(y)});
            while (samples_.size() > 2 && t - samples_.front().t > 0.2) samples_.erase(samples_.begin());
            return;
        }
        c->ProcessMouseMove(x, y, 0);
    }
    void down(Rml::Context* c, int x, int y, double t) {
        coast_ = 0;
        c->ProcessMouseMove(x, y, 0);
        Rml::ElementDocument* d = c->GetDocument(0);
        if (!d || max_top(d) <= 0 || is_pulled(c->GetHoverElement())) {
            c->ProcessMouseButtonDown(0, 0);
            state_ = State::Passed;
            return;
        }
        state_ = State::Pending;
        x0_ = x, y0_ = y, top0_ = d->GetScrollTop();
        samples_.assign(1, {t, float(y)});
    }
    void up(Rml::Context* c, int x, int y, double t) {
        if (state_ == State::Pending) {  // a click, where it was pressed
            c->ProcessMouseMove(x0_, y0_, 0);
            c->ProcessMouseButtonDown(0, 0);
            c->ProcessMouseButtonUp(0, 0);
        } else if (state_ == State::Passed) {
            c->ProcessMouseMove(x, y, 0);
            c->ProcessMouseButtonUp(0, 0);
        } else if (state_ == State::Dragging) {
            // Flick speed from the pull before the last frames (letting go of a pinch jerks the laser).
            float v = 0;
            const Sample* a = nullptr;
            const Sample* b = nullptr;
            for (const Sample& s : samples_) {
                if (t - s.t > 0.15) continue;
                if (t - s.t < 0.03) break;
                if (!a) a = &s;
                b = &s;
            }
            if (a && b && b->t - a->t > 0.02) v = (b->y - a->y) / float(b->t - a->t);
            coast_ = std::abs(v) > kFlickPxS ? std::clamp(-v, -kMaxPxS, kMaxPxS) : 0;
            last_t_ = t;
        }
        state_ = State::Idle;
    }
    void leave(Rml::Context* c) {
        state_ = State::Idle;
        coast_ = 0;
        c->ProcessMouseLeave();
    }
    // Keeps a flick going; true while the page moved.
    bool tick(Rml::Context* c, double t) {
        if (coast_ == 0) return false;
        const float dt = float(std::min(0.05, t - last_t_));
        last_t_ = t;
        Rml::ElementDocument* d = c->GetDocument(0);
        if (!d || !set_top(c, d->GetScrollTop() + coast_ * dt)) coast_ = 0;  // stopped at an end
        coast_ *= std::exp(-dt / 0.35f);
        if (std::abs(coast_) < 40) coast_ = 0;
        return true;
    }

private:
    enum class State { Idle, Pending, Dragging, Passed };
    struct Sample {
        double t;
        float y;
    };
    static constexpr int kStartPx = 28;        // ~14 dp: a pinch's wobble stays a click
    static constexpr float kFlickPxS = 300;    // slower than this when let go: no coasting
    static constexpr float kMaxPxS = 6000;
    static float max_top(Rml::ElementDocument* d) { return std::max(0.0f, d->GetScrollHeight() - d->GetClientHeight()); }
    static bool is_pulled(Rml::Element* e) {  // a slider or the scrollbar
        for (; e; e = e->GetParentNode())
            if (e->GetTagName().rfind("scrollbar", 0) == 0 || (e->GetTagName() == "input" && e->IsClassSet("range"))) return true;
        return false;
    }
    static bool set_top(Rml::Context* c, float top) {  // false: already at that end
        Rml::ElementDocument* d = c->GetDocument(0);
        if (!d) return false;
        const float clamped = std::clamp(top, 0.0f, max_top(d));
        const bool moved = std::abs(clamped - d->GetScrollTop()) > 0.5f;
        d->SetScrollTop(clamped);
        return moved;
    }
    State state_ = State::Idle;
    int x0_ = 0, y0_ = 0;
    float top0_ = 0, coast_ = 0;
    double last_t_ = 0;
    std::vector<Sample> samples_;
};

int run_preview(const std::string& out, const std::string& show, const std::string& assets, Paths paths) {
    paths.xrservice_settings.clear();  // previews don't read the headset's camera settings
    Gl gl;
    std::string err;
    if (!gl.init(err) || !RmlGL3::Initialize(&err)) { logf("%s", err.c_str()); return 1; }
    Ui ui;
    if (!ui.init(assets, std::move(paths), {}, err)) { logf("%s", err.c_str()); return 1; }
    for (size_t at = 0; at <= show.size();) {  // --show takes several, comma separated
        size_t c = show.find(',', at);
        std::string s = show.substr(at, c == std::string::npos ? std::string::npos : c - at);
        if (!s.empty()) ui.page->show(s);
        if (c == std::string::npos) break;
        at = c + 1;
    }
    ui.page->tick(now_s());
    ui.page->update_context();  // twice: data bindings settle, then layout
    ui.draw();
    std::vector<unsigned char> px = ui.target.pixels();
    if (!stbi_write_png(out.c_str(), ui.target.w, ui.target.h, 4, px.data(), ui.target.w * 4)) {
        logf("couldn't write %s", out.c_str());
        return 1;
    }
    std::printf("wrote %s (%dx%d)\n", out.c_str(), ui.target.w, ui.target.h);
    return 0;
}

constexpr const char* kOverlayKey = "fht.settings";
constexpr double kIdleQuitS = 5 * 60;  // quits after its window has been out of sight this long

int run_app(const std::string& assets, Paths paths, bool raw) {
    vr::EVRInitError ie = vr::VRInitError_None;
    vr::VR_Init(&ie, vr::VRApplication_Overlay);
    if (ie != vr::VRInitError_None) { logf("SteamVR: %s", vr::VR_GetVRInitErrorAsEnglishDescription(ie)); return 2; }
    vr::IVROverlay* ov = vr::VROverlay();
    // Opened again while it's open: show that one's window and leave.
    vr::VROverlayHandle_t existing = vr::k_ulOverlayHandleInvalid;
    if (ov->FindOverlay(kOverlayKey, &existing) == vr::VROverlayError_None && existing != vr::k_ulOverlayHandleInvalid) {
        ov->ShowDashboard(kOverlayKey);
        logf("already open: showing its window");
        vr::VR_Shutdown();
        return 0;
    }
    vr::VROverlayHandle_t main = 0, thumb = 0;
    vr::EVROverlayError oe = ov->CreateDashboardOverlay(kOverlayKey, "UmeFrame", &main, &thumb);
    if (oe != vr::VROverlayError_None) {
        logf("CreateDashboardOverlay: %s", ov->GetOverlayErrorNameFromEnum(oe));
        vr::VR_Shutdown();
        return 1;
    }
    ov->SetOverlayFromFile(thumb, (assets + "/icon.png").c_str());
    ov->SetOverlayWidthInMeters(main, 2.25f);  // Pyrowave's size (Minty: a little small at 1.5 m)
    ov->SetOverlayInputMethod(main, vr::VROverlayInputMethod_Mouse);
    ov->SetOverlayFlag(main, vr::VROverlayFlags_SendVRSmoothScrollEvents, true);  // a tab too tall for the window scrolls

    bool quit = false;
    Hooks hooks;
    hooks.close = [&quit] { quit = true; };  // the page's Close button: the app quits and leaves the dashboard's bar
    hooks.restart_tracker = [] { return systemctl({"--no-block", "restart", "fht-trackerd"}) == 0; };
    hooks.fast_hands = [](const std::string& rate) {
        // fast_hands.sh next to this app, as its own transient systemd unit (not one of SteamVR's processes, so nothing
        // SteamVR does to its own stops it halfway). It switches live through camtap, or restarts XRService if it can't.
        std::string script = exe_dir() + "/fast_hands.sh";
        if (access(script.c_str(), X_OK) != 0) return false;
        std::vector<std::string> args = {"--no-block", "--collect", "--quiet", "--unit=fht-fast-hands-" + std::to_string(getpid()),
                                         script};
        args.push_back("set");
        args.push_back(rate);
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            std::vector<char*> argv = {const_cast<char*>("systemd-run"), const_cast<char*>("--user")};
            for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            int null_fd = open("/dev/null", O_RDWR);
            if (null_fd >= 0) { dup2(null_fd, STDOUT_FILENO); dup2(null_fd, STDERR_FILENO); }
            execvp("systemd-run", argv.data());
            _exit(127);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        return WIFEXITED(st) && WEXITSTATUS(st) == 0;
    };
    hooks.tracker_running = [] {
        int r = systemctl({"is-active", "--quiet", "fht-trackerd"});
        return r < 0 ? -1 : r == 0 ? 1 : 0;
    };
    // The GL context and loader first: Ui's RenderInterface_GL3 compiles its shaders as it's constructed, and before
    // gladLoadGL every GL function is null.
    Gl gl;
    std::string err;
    if (!gl.init(err) || !RmlGL3::Initialize(&err)) {
        logf("can't draw the page: %s", err.c_str());
        vr::VR_Shutdown();
        return 1;
    }
    Ui ui;
    if (!ui.init(assets, std::move(paths), hooks, err)) {
        logf("can't draw the page: %s", err.c_str());
        vr::VR_Shutdown();
        return 1;
    }
    vr::HmdVector2_t scale = {static_cast<float>(ui.target.w), static_cast<float>(ui.target.h)};
    ov->SetOverlayMouseScale(main, &scale);
    logf("open (%dx%d, %s)", ui.target.w, ui.target.h, raw ? "pixels" : "GL texture");

    auto submit = [&] {
        ui.draw();
        if (!raw) {
            vr::Texture_t t = {reinterpret_cast<void*>(static_cast<uintptr_t>(ui.target.tex)), vr::TextureType_OpenGL,
                               vr::ColorSpace_Auto};
            vr::EVROverlayError te = ov->SetOverlayTexture(main, &t);
            if (te == vr::VROverlayError_None) return;
            logf("SetOverlayTexture: %s; handing over pixels instead", ov->GetOverlayErrorNameFromEnum(te));
            raw = true;
        }
        std::vector<unsigned char> px = ui.target.pixels();
        ov->SetOverlayRaw(main, px.data(), ui.target.w, ui.target.h, 4);
    };
    ui.page->tick(now_s());
    ui.page->update_context();  // bindings settle, then layout
    submit();
    ov->ShowDashboard(kOverlayKey);  // open on its own window

    bool dirty = false;
    double seen = now_s();
    DragScroll drag;
    while (!quit) {
        vr::VREvent_t e;
        while (vr::VRSystem()->PollNextEvent(&e, sizeof(e)))
            if (e.eventType == vr::VREvent_Quit) {
                vr::VRSystem()->AcknowledgeQuit_Exiting();
                quit = true;
            }
        while (ov->PollNextOverlayEvent(main, &e, sizeof(e))) {
            dirty = true;
            // SteamVR's overlay mouse has y going up from the bottom edge; RmlUi's goes down from the top.
            const int x = static_cast<int>(e.data.mouse.x), y = static_cast<int>(ui.target.h - e.data.mouse.y);
            switch (e.eventType) {
                case vr::VREvent_MouseMove: drag.move(ui.ctx, x, y, now_s()); break;
                case vr::VREvent_MouseButtonDown: drag.down(ui.ctx, x, y, now_s()); break;
                case vr::VREvent_MouseButtonUp: drag.up(ui.ctx, x, y, now_s()); break;
                case vr::VREvent_OverlayHidden: drag.leave(ui.ctx); break;
                // The laser's scroll (thumbstick, trackpad or fist scroll): SteamVR's +y is up, RmlUi's wheel +y down.
                case vr::VREvent_ScrollSmooth:
                case vr::VREvent_ScrollDiscrete:
                    ui.ctx->ProcessMouseWheel(Rml::Vector2f(0, -e.data.scroll.ydelta * 3.0f), 0);
                    break;
                default: break;
            }
        }
        bool visible = ov->IsOverlayVisible(main);
        double t = now_s();
        if (visible) seen = t;
        else if (t - seen > kIdleQuitS) {
            logf("closed: its window was out of sight for %d minutes", static_cast<int>(kIdleQuitS / 60));
            break;
        }
        if (visible) {
            if (ui.page->tick(t)) dirty = true;
            if (drag.tick(ui.ctx, t)) dirty = true;
            if (dirty) {
                dirty = false;
                submit();
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(visible ? 11 : 100));
    }
    ov->DestroyOverlay(main);
    vr::VR_Shutdown();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Paths paths = Paths::defaults();
    std::string preview, show, assets = exe_dir() + "/../share/fht_settings";
    bool raw = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--preview") preview = next();
        else if (a == "--show") show = next();
        else if (a == "--config-dir") paths.config_dir = next();
        else if (a == "--models-dir") paths.models_dir = next();
        else if (a == "--assets") assets = next();
        else if (a == "--raw") raw = true;
        else {
            std::fprintf(stderr, "usage: %s [--preview out.png [--show WHAT]] [--config-dir DIR] [--models-dir DIR] "
                                 "[--assets DIR] [--raw]\n", argv[0]);
            return 2;
        }
    }
    if (!fs::exists(assets + "/settings.rml") && fs::exists(exe_dir() + "/fht_settings_assets/settings.rml"))
        assets = exe_dir() + "/fht_settings_assets";
    return preview.empty() ? run_app(assets, paths, raw) : run_preview(preview, show, assets, paths);
}
