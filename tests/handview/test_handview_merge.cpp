// Offline checks of fht_handview's two-hand merge (patch 0005): when the hands' pictures merge, that the pair fits a
// picture, and that a hand dropping out for a moment keeps them merged. Uses the generic hand's real joints and reach.
#define main handview_main
#include "tools/fht_handview.cpp"
#undef main
using namespace fht;
using SClock = std::chrono::steady_clock;

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; };
    auto lm = hand_models::from_builtin(hand_models::kModels[hand_models::find("generic")]);
    hand_skin::Mesh m[2] = {hand_skin::load(lm, false), hand_skin::load(lm, true)};
    float margin, cuff;
    model_reach(m[0], margin, cuff);
    // A hand as modeled, turned and moved rigidly: wrist at w, fingers along F, across the knuckles (index to little)
    // along A.
    auto place = [&](int s, Vec3 w, Vec3 F, Vec3 A, float scale = 1) {
        const Vec3* J = m[s].J;
        Vec3 f = normalize(J[12] - J[1], {0, 1, 0}), a0 = J[21] - J[6];
        a0 = normalize(a0 - f * dot(a0, f), {1, 0, 0});
        Vec3 n = cross(f, a0), N = cross(F, A);
        debugview::HandPacket hp;
        hp.valid = 1;
        hp.side = static_cast<uint8_t>(s);
        for (int j = 0; j < 26; ++j) {
            Vec3 d = (J[j] - J[1]) * scale, p = w + F * dot(d, f) + A * dot(d, a0) + N * dot(d, n);
            hp.joints[j][0] = p.x, hp.joints[j][1] = p.y, hp.joints[j][2] = p.z;
        }
        return hp;
    };
    Vec3 eyes[2] = {{-0.032f, 1.6f, 0}, {0.032f, 1.6f, 0}}, mid{0, 1.6f, 0};
    auto quad = [&](std::vector<const debugview::HandPacket*> hs) {
        Vec3 c{};
        for (auto h : hs)
            for (int j = 0; j < 26; ++j) c = c + v3(h->joints[j]);
        c = c * (1.0f / (26 * hs.size()));
        Quad q;
        q.c = c;
        q.z = normalize(mid - c, {0, 0, 1});
        Vec3 up{0, 1, 0};
        q.y = normalize(up - q.z * dot(up, q.z), {0, 1, 0});
        q.x = cross(q.y, q.z);
        fit_quad(hs.data(), static_cast<int>(hs.size()), eyes, q, margin, cuff);
        return q;
    };
    const float kWidth = 0.30f, kMax = kWidth * kEyeSizes[kSizes - 1] / kEyeAtWidth;
    std::printf("generic hand: %.1f cm of flesh around the joints, cuff %.1f cm; largest picture %.2f m\n",
                margin * 100, cuff * 100, kMax);
    Vec3 up{0, 1, 0}, rt{1, 0, 0}, fw{0, 0, -1};
    struct Pose2 { const char* name; Vec3 wl, Fl, Al, wr, Fr, Ar; bool together; };
    for (float scale : {1.0f, 1.15f})
        for (float dist : {0.30f, 0.45f}) {
            const float y = 1.35f, z = -dist;
            Vec3 roofL = normalize(Vec3{0.6f, 1, 0}, up), roofR = normalize(Vec3{-0.6f, 1, 0}, up);
            Pose2 ps[] = {
                {"palm to palm", {-0.012f, y, z}, up, fw, {0.012f, y, z}, up, fw, true},
                {"folded, right in front", {0, y, z}, up, rt * -1.0f, {0.01f, y, z + 0.03f}, up, rt, true},
                {"fingers interlocked across", {-0.07f, y, z}, rt, up, {0.07f, y, z}, rt * -1.0f, up, true},
                {"roof (fingers interlocked, tips up)", {-0.08f, y, z}, roofL, fw, {0.08f, y, z}, roofR, fw, true},
                {"40 cm apart", {-0.2f, y, z}, up, rt, {0.2f, y, z}, up, rt, false},
            };
            for (auto& p : ps) {
                auto L = place(0, p.wl, p.Fl, p.Al, scale), R = place(1, p.wr, p.Fr, p.Ar, scale);
                Quad qb = quad({&L, &R}), ql = quad({&L});
                const float gap = hand_gap(L, R, eyes, qb, margin, cuff);
                SClock::time_point seen{};
                const bool live[2] = {true, true};
                const bool merges = merge_step(false, seen, true, live, gap, qb.width, kMax, SClock::now());
                char what[200];
                std::snprintf(what, sizeof(what), "%-36s hand x%.2f at %2.0f cm: %s (gap %+.3f m, pair %.3f m, one hand %.3f m)",
                              p.name, scale, dist * 100, p.together ? "one picture" : "two pictures", gap, qb.width,
                              ql.width);
                check(merges == p.together, what);
            }
        }
    // A hand dropping out keeps the pair merged for a moment, then they split.
    {
        SClock::time_point seen{}, t0 = SClock::now();
        const bool both[2] = {true, true}, left_only[2] = {true, false}, none[2] = {false, false};
        bool mg = merge_step(false, seen, true, both, -0.05f, 0.3f, kMax, t0);
        check(mg, "hands touching: merged");
        check(merge_step(mg, seen, true, left_only, 1, 0, kMax, t0 + std::chrono::milliseconds(300)),
              "right hand lost for 0.3 s: still merged");
        check(!merge_step(mg, seen, true, left_only, 1, 0, kMax, t0 + std::chrono::milliseconds(900)),
              "right hand lost for 0.9 s: split");
        check(!merge_step(mg, seen, true, none, 1, 0, kMax, t0 + std::chrono::milliseconds(100)), "no hands: nothing");
        check(merge_step(true, seen, true, both, 0.015f, 0.3f, kMax, t0), "merged, 1.5 cm apart: stays (hysteresis)");
        check(!merge_step(false, seen, true, both, 0.015f, 0.3f, kMax, t0), "apart, 1.5 cm: stays apart");
        check(!merge_step(true, seen, true, both, -0.05f, kMax + 0.01f, kMax, t0), "pair too big for a picture: split");
        check(!merge_step(false, seen, false, both, -0.05f, 0.3f, kMax, t0), "hand_model_merge = 0: never");
    }
    return fails;
}
