// Offline render of fht_handview's hand pictures on a software GPU (lavapipe): two hands drawn as SteamVR shows them
// before patch 0005 (one overlay each, the nearer covering the other) and after (one picture, shared depth).
#include "tools/hv_offline.cpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb/stb_image_write.h"
using namespace fht;
int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "/tmp/t";
    Vk vk; Renderer rd; std::string err;
    if (!vk_init(vk, err) || !make_renderer(vk, rd, err)) { std::fprintf(stderr, "vk: %s\n", err.c_str()); return 1; }
    auto copy_fn = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(vk.GetDeviceProcAddr(vk.device, "vkCmdCopyImageToBuffer"));
    auto lm = hand_models::from_builtin(hand_models::kModels[hand_models::find("generic")]);
    GpuModel gm;
    if (!upload_model(vk, rd, lm, gm, err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 1; }
    const uint32_t eye = 512;
    Slot sl;
    if (!make_slot(vk, rd, sl, eye, true, err)) { std::fprintf(stderr, "slot: %s\n", err.c_str()); return 1; }
    VkBuffer rb; void* rp = nullptr;
    if (!make_buffer(vk, rb, rp, eye * 2 * eye * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, err)) return 1;

    auto place = [&](int s, Vec3 wrist, Vec3 F, Vec3 A) {
        const Vec3* J = gm.mesh[s].J;
        Vec3 f = normalize(J[12] - J[1], {0, 1, 0}); Vec3 a0 = J[21] - J[6]; a0 = normalize(a0 - f * dot(a0, f), {1, 0, 0});
        Vec3 n = cross(f, a0), N = cross(F, A);
        debugview::HandPacket hp; hp.valid = 1; hp.side = s;
        for (int j = 0; j < 26; ++j) {
            Vec3 d = J[j] - J[1], p = wrist + F * dot(d, f) + A * dot(d, a0) + N * dot(d, n);
            hp.joints[j][0] = p.x; hp.joints[j][1] = p.y; hp.joints[j][2] = p.z;
        }
        return hp;
    };
    Vec3 eyes[2] = {{-0.032f, 1.6f, 0}, {0.032f, 1.6f, 0}}, mid{0, 1.6f, 0};
    const float width = 0.45f;  // one picture big enough for both (the patch's largest size)
    auto quad_at = [&](Vec3 c) { Quad q; q.c = c; q.z = normalize(mid - c, {0, 0, 1}); Vec3 up{0, 1, 0};
        q.y = normalize(up - q.z * dot(up, q.z), {0, 1, 0}); q.x = cross(q.y, q.z); q.width = width; return q; };
    const float red[3] = {0.85f, 0.25f, 0.2f}, green[3] = {0.25f, 0.8f, 0.3f};
    // Draw `hands` into one picture on quad q; returns the left eye's RGBA.
    auto draw = [&](std::vector<debugview::HandPacket*> hands, const Quad& q) {
        Draw ds[2]; int nd = 0;
        for (auto* h : hands) {
            int s = h->side; Vec3 J[26];
            for (int j = 0; j < 26; ++j) J[j] = v3(h->joints[j]);
            hand_skin::bone_matrices(hand_skin::bones(gm.mesh[s], J, 0.008f, 1.0f), nd == 0 ? sl.bones_p : sl.bones2_p);
            Draw& d = ds[nd]; d.bones = nd == 0 ? sl.bones_set : sl.bones2_set; ++nd;
            d.model = &gm; d.side = s;
            std::memcpy(d.color, s ? green : red, 12); d.color[3] = 1;
            d.look[2] = 1;  // solid
        }
        std::array<float, 16> vp[2] = {eye_matrix(q, eyes[0]), eye_matrix(q, eyes[1])};
        vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        render(vk, rd, sl, vp, eyes, ds, nd);
        vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        VkCommandBuffer cb = sl.cmd;
        vk.ResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vk.BeginCommandBuffer(cb, &bi);
        VkBufferImageCopy c{}; c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c.imageExtent = {eye * 2, eye, 1};
        copy_fn(cb, sl.image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &c);
        vk.EndCommandBuffer(cb);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vk.ResetFences(vk.device, 1, &sl.fence);
        vk.QueueSubmit(vk.queue, 1, &si, sl.fence);
        vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        std::vector<uint8_t> img(eye * eye * 4);
        const uint8_t* src = static_cast<const uint8_t*>(rp);
        for (uint32_t y = 0; y < eye; ++y) std::memcpy(&img[y * eye * 4], src + y * eye * 2 * 4, eye * 4);
        return img;
    };
    // Premultiplied "over"
    auto over = [&](const std::vector<uint8_t>& top, const std::vector<uint8_t>& bottom) {
        std::vector<uint8_t> o(top.size());
        for (size_t i = 0; i < top.size(); i += 4)
            for (int k = 0; k < 4; ++k) o[i + k] = uint8_t(std::min(255, top[i + k] + bottom[i + k] * (255 - top[i + 3]) / 255));
        return o;
    };
    auto save = [&](const char* name, const std::vector<uint8_t>& im) {
        std::vector<uint8_t> o(im.size());
        for (size_t i = 0; i < im.size(); i += 4) for (int k = 0; k < 3; ++k) o[i + k] = uint8_t(im[i + k] + 40 * (255 - im[i + 3]) / 255), o[i + 3] = 255;
        std::string p = std::string(out) + "/" + name;
        stbi_write_png(p.c_str(), eye, eye, 4, o.data(), eye * 4);
    };
    auto count = [&](const std::vector<uint8_t>& im, int& r, int& g) { r = g = 0;
        for (size_t i = 0; i < im.size(); i += 4) { if (im[i + 3] < 200) continue; if (im[i] > im[i + 1] + 30) ++r; else if (im[i + 1] > im[i] + 30) ++g; } };
    int fails = 0;
    // Scene: left hand upright, palm to you; right hand crossing it, wrist 4 cm in front, fingertips 4 cm behind
    // (tilted back), so the right hand passes through the left: its wrist half covers the left, its fingers go behind.
    Vec3 up{0, 1, 0}, rt{1, 0, 0};
    float D = 0.40f, y = 1.30f;
    auto L = place(0, {-0.02f, y, -D}, up, rt * -1.0f);
    Vec3 Fr = normalize(Vec3{-0.35f, 1, -0.45f}, up);
    auto R = place(1, {0.03f, y - 0.01f, -D + 0.04f}, Fr, normalize(cross(Fr, Vec3{0, 0, 1}) * -1.0f, rt));
    Vec3 c{}; for (auto* h : {&L, &R}) for (int j = 0; j < 26; ++j) c = c + v3(h->joints[j]); c = c * (1.0f / 52);
    Quad qb = quad_at(c);
    auto merged = draw({&L, &R}, qb);
    // Before: each hand alone on its own overlay (same plane here, so only the stacking differs), the overlay whose
    // center is nearer the headset on top; that's the right hand (its center is in front).
    auto onlyL = draw({&L}, qb), onlyR = draw({&R}, qb);
    auto before = over(onlyR, onlyL);
    save("hands_before_two_overlays.png", before);
    save("hands_after_one_picture.png", merged);
    int rb_, gb_, ra, ga; count(before, rb_, gb_); count(merged, ra, ga);
    int lr, lg, rr, rg; count(onlyL, lr, lg); count(onlyR, rr, rg);
    std::printf("pixels: left alone %d, right alone %d | before: left visible %d right %d | after: left visible %d right %d\n",
                lr, rg, rb_, gb_, ra, ga);
    // In the merged picture the left hand must show more than in the stacked one (the right hand's fingers go behind it),
    // and the right hand less (they're hidden), and both must still show.
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; };
    check(ra > rb_ + 500, "after: the left hand covers the right hand's fingers that pass behind it");
    check(ga < gb_ - 500, "after: the right hand loses those hidden fingers");
    check(ga > rg / 3 && ra > lr / 3, "after: both hands still clearly visible");
    // Same scene, hands swapped in draw order: the picture must not depend on which hand is drawn first.
    auto swapped = draw({&R, &L}, qb);
    // (solid parts only; the pixels right on the line where the two hands cut through each other can go either way,
    // so up to 2% of the hands' pixels may differ)
    long diff = 0;
    for (size_t i = 0; i < swapped.size(); i += 4)
        if (swapped[i + 3] == 255 && merged[i + 3] == 255)
            for (int k = 0; k < 3; ++k) diff += std::abs(int(swapped[i + k]) - int(merged[i + k])) > 8;
    std::printf("draw-order differences on solid pixels: %ld\n", diff);
    check(diff / 3 < (ra + ga) / 50, "draw order doesn't matter on the solid hand (depth decides)");
    return fails;
}
