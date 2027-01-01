// fht_keyboard_preview: draws the surface keyboard into a PNG, to look at themes without a headset.
//   fht_keyboard_preview out.png [--theme steam] [--font Inter-Medium.ttf] [--press VK] [--shift] [--caps] [--pad BITS] [--state BITS]
//                        [--opacity 0-100] [--radius 0-0.5] [--label-size PERCENT] [--no-labels] [--time]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

#define STB_TRUETYPE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "keyboard_image.h"
#include "stb/stb_image_write.h"

using namespace fht::keyboardview;

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: %s out.png [options] (see the top of keyboard_preview.cpp)\n", argv[0]), 2;
    Look look;
    int press = 0, pad = 0, state = 0;
    float radius = -1;
    bool shift = false, caps = false, time = false;
    std::string font;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--theme") look.theme = find_theme(next());
        else if (a == "--font") font = next();
        else if (a == "--press") press = std::atoi(next());
        else if (a == "--shift") shift = true;
        else if (a == "--caps") caps = true;
        else if (a == "--pad") pad = std::atoi(next());
        else if (a == "--state") state = std::atoi(next());
        else if (a == "--opacity") look.opacity = static_cast<float>(std::atof(next())) / 100;
        else if (a == "--radius") look.radius = radius = static_cast<float>(std::atof(next()));
        else if (a == "--label-size") look.label_size = static_cast<float>(std::atof(next())) / 100;
        else if (a == "--no-labels") look.labels = false;
        else if (a == "--time") time = true;
        else return std::fprintf(stderr, "unknown option %s\n", a.c_str()), 2;
    }
    KeyboardPainter p;
    if (!font.empty()) {
        std::ifstream f(font, std::ios::binary);
        if (!p.load_font({std::istreambuf_iterator<char>(f), {}})) std::fprintf(stderr, "no font in %s\n", font.c_str());
    }
    if (radius < 0) look.radius = look.theme.radius;
    p.set_look(look);
    if (time) {
        auto ms = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        auto t0 = std::chrono::steady_clock::now();
        p.draw(0, shift, static_cast<uint16_t>(pad));
        std::printf("all of it %.1f ms", ms(t0));
        t0 = std::chrono::steady_clock::now();
        p.draw(65, shift, static_cast<uint16_t>(pad));
        std::printf(", a key press %.1f ms", ms(t0));
        t0 = std::chrono::steady_clock::now();
        p.draw(0, !shift, static_cast<uint16_t>(pad ? pad | 6 : 0));
        std::printf(", Shift and a touch %.1f ms\n", ms(t0));
    }
    const std::vector<uint8_t>& img = p.draw(press, shift, static_cast<uint16_t>(pad), caps, {}, {}, {}, static_cast<uint8_t>(state));
    return stbi_write_png(argv[1], p.extent().w(), p.extent().h(), 4, img.data(), p.extent().w() * 4) ? 0 : 1;
}
