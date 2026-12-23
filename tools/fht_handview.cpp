// fht_handview: draws your hands in SteamVR, as floating overlays at the hands. Each hand is one overlay placed at the
// hand and turned to face you, showing a left/right picture drawn for each eye, so the hand sits at its real depth.
// SteamVR stacks overlays with no depth between them (the nearer one covers the other whole), so while the two hands'
// pictures would overlap (hands folded, palm to palm, fingers interlocked) both hands are drawn into the left overlay
// with one depth buffer and the right one is hidden: then the hands hide each other as real hands do.
//
//   --show hand      a hand model (default)
//   --show skeleton  the debug skeleton: tracked joints (green), the skeleton SteamVR is given (pink), the device pose
//                    (cyan), and ticks for which way the wrist and palm bones face (yellow: SteamVR's, white: tracked)
//   --show both      the hand with the skeleton on top
//   --look ghost     the hand model: Ultraleap's GenericHand as a glassy shell, brighter at its outline (default)
//   --look solid     the same hand, matte, in the Frame controllers' gray
//   --edge-color     the ghost's outline color (default: white, mixed with the hand's color)
//   --look capsules  rounded segments on the tracked joints
//   --look glove     Valve's VR glove from SteamVR's samples, textured (glove_slim: its slimmer version)
//
//   fht_handview [--show hand|skeleton|both] [--look ghost|solid|capsules] [--color RRGGBB] [--edge-color RRGGBB]
//                [--when always|dashboard]
//                [--width 0.30] [--border]
//
// Runs on the machine whose SteamVR draws what you see (the Frame), next to its fht driver, which sends the hands with
// `debug_skeleton = 1` in driver.txt. Everything is drawn on the GPU (Vulkan), 4x MSAA, depth: the hand mesh fitted to
// the joints on the CPU (tools/hand_skin.h), or instanced capsules (a sphere split at its equator, stretched between
// two ends). To save power each overlay is only as big as its hand (--width at 512 pixels per eye; up to 1.5x), and a hand is only drawn
// again when it or your head has moved.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include <openvr.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/config.h"
#include "common/udp.h"
#include "fht/debug_view.h"
#include "fht/math.h"
#include "hand_skin.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "../third_party/stb/stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include "handview_shaders.h"
#include "output/steamvr_skeleton.h"

using namespace fht;

namespace {

// ------------------------------------------------------------------------------------------------ Vulkan, loaded at run time
struct Vk {
    void* lib = nullptr;
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr = nullptr;
#define VKFN(n) PFN_vk##n n = nullptr;
    VKFN(CreateInstance) VKFN(GetPhysicalDeviceQueueFamilyProperties) VKFN(GetPhysicalDeviceMemoryProperties)
    VKFN(GetPhysicalDeviceFormatProperties) VKFN(GetPhysicalDeviceProperties)
    VKFN(CreateDevice) VKFN(GetDeviceProcAddr) VKFN(GetDeviceQueue) VKFN(CreateImage) VKFN(GetImageMemoryRequirements)
    VKFN(AllocateMemory) VKFN(BindImageMemory) VKFN(CreateBuffer) VKFN(GetBufferMemoryRequirements)
    VKFN(BindBufferMemory) VKFN(MapMemory) VKFN(CreateCommandPool) VKFN(AllocateCommandBuffers)
    VKFN(BeginCommandBuffer) VKFN(EndCommandBuffer) VKFN(QueueSubmit) VKFN(CreateFence) VKFN(WaitForFences)
    VKFN(ResetFences) VKFN(ResetCommandBuffer) VKFN(DeviceWaitIdle) VKFN(CreateImageView) VKFN(CreateRenderPass)
    VKFN(CreateFramebuffer) VKFN(CreateShaderModule) VKFN(CreatePipelineLayout) VKFN(CreateGraphicsPipelines)
    VKFN(CmdBeginRenderPass) VKFN(CmdEndRenderPass) VKFN(CmdBindPipeline) VKFN(CmdBindVertexBuffers) VKFN(CmdDraw)
    VKFN(CmdPushConstants) VKFN(CmdSetViewport) VKFN(CmdSetScissor) VKFN(CmdBindIndexBuffer) VKFN(CmdDrawIndexed)
    VKFN(CreateSampler) VKFN(CreateDescriptorSetLayout) VKFN(CreateDescriptorPool) VKFN(AllocateDescriptorSets)
    VKFN(UpdateDescriptorSets) VKFN(CmdBindDescriptorSets) VKFN(CmdCopyBufferToImage) VKFN(CmdPipelineBarrier)
    VKFN(QueueWaitIdle) VKFN(CreateQueryPool) VKFN(CmdResetQueryPool) VKFN(CmdWriteTimestamp)
    VKFN(GetQueryPoolResults)
#undef VKFN
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    uint32_t timestamp_bits = 0;  // the queue's GPU clock (0: none)
    VkCommandPool pool = VK_NULL_HANDLE;
};

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream is(s);
    for (std::string w; is >> w;) out.push_back(w);
    return out;
}

bool vk_init(Vk& v, std::string& err) {
    v.lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!v.lib) v.lib = dlopen("libvulkan.so", RTLD_NOW);
    if (!v.lib) { err = "no libvulkan.so.1"; return false; }
    v.GetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(v.lib, "vkGetInstanceProcAddr"));
    v.CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(v.GetInstanceProcAddr(nullptr, "vkCreateInstance"));

    char buf[4096] = {};
    vr::VRCompositor()->GetVulkanInstanceExtensionsRequired(buf, sizeof(buf));
    std::vector<std::string> iext = split(buf);
    std::vector<const char*> iext_c;
    for (auto& e : iext) iext_c.push_back(e.c_str());
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "fht_handview";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = static_cast<uint32_t>(iext_c.size());
    ici.ppEnabledExtensionNames = iext_c.data();
    if (v.CreateInstance(&ici, nullptr, &v.instance) != VK_SUCCESS) { err = "vkCreateInstance failed"; return false; }
#define LOADI(n) v.n = reinterpret_cast<PFN_vk##n>(v.GetInstanceProcAddr(v.instance, "vk" #n));
    LOADI(GetPhysicalDeviceQueueFamilyProperties) LOADI(GetPhysicalDeviceMemoryProperties) LOADI(CreateDevice)
    LOADI(GetDeviceProcAddr) LOADI(GetPhysicalDeviceFormatProperties) LOADI(GetPhysicalDeviceProperties)
#undef LOADI

    uint64_t pd = 0;
    vr::VRSystem()->GetOutputDevice(&pd, vr::TextureType_Vulkan, reinterpret_cast<VkInstance_T*>(v.instance));
    if (!pd) { err = "SteamVR gave no Vulkan device"; return false; }
    v.phys = reinterpret_cast<VkPhysicalDevice>(pd);

    uint32_t nq = 0;
    v.GetPhysicalDeviceQueueFamilyProperties(v.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    v.GetPhysicalDeviceQueueFamilyProperties(v.phys, &nq, qf.data());
    bool found = false;
    for (uint32_t i = 0; i < nq; ++i)
        if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            v.family = i;
            v.timestamp_bits = qf[i].timestampValidBits;
            found = true;
            break;
        }
    if (!found) { err = "no graphics queue"; return false; }

    std::memset(buf, 0, sizeof(buf));
    vr::VRCompositor()->GetVulkanDeviceExtensionsRequired(reinterpret_cast<VkPhysicalDevice_T*>(v.phys), buf, sizeof(buf));
    std::vector<std::string> dext = split(buf);
    std::vector<const char*> dext_c;
    for (auto& e : dext) dext_c.push_back(e.c_str());
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = v.family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dext_c.size());
    dci.ppEnabledExtensionNames = dext_c.data();
    if (v.CreateDevice(v.phys, &dci, nullptr, &v.device) != VK_SUCCESS) { err = "vkCreateDevice failed"; return false; }
#define LOADD(n) v.n = reinterpret_cast<PFN_vk##n>(v.GetDeviceProcAddr(v.device, "vk" #n));
    LOADD(GetDeviceQueue) LOADD(CreateImage) LOADD(GetImageMemoryRequirements) LOADD(AllocateMemory)
    LOADD(BindImageMemory) LOADD(CreateBuffer) LOADD(GetBufferMemoryRequirements) LOADD(BindBufferMemory)
    LOADD(MapMemory) LOADD(CreateCommandPool) LOADD(AllocateCommandBuffers) LOADD(BeginCommandBuffer)
    LOADD(EndCommandBuffer) LOADD(QueueSubmit) LOADD(CreateFence) LOADD(WaitForFences) LOADD(ResetFences)
    LOADD(ResetCommandBuffer) LOADD(DeviceWaitIdle) LOADD(CreateImageView) LOADD(CreateRenderPass)
    LOADD(CreateFramebuffer) LOADD(CreateShaderModule) LOADD(CreatePipelineLayout) LOADD(CreateGraphicsPipelines)
    LOADD(CmdBeginRenderPass) LOADD(CmdEndRenderPass) LOADD(CmdBindPipeline) LOADD(CmdBindVertexBuffers)
    LOADD(CmdDraw) LOADD(CmdPushConstants) LOADD(CmdSetViewport) LOADD(CmdSetScissor) LOADD(CmdBindIndexBuffer)
    LOADD(CmdDrawIndexed) LOADD(CreateSampler) LOADD(CreateDescriptorSetLayout) LOADD(CreateDescriptorPool)
    LOADD(AllocateDescriptorSets) LOADD(UpdateDescriptorSets) LOADD(CmdBindDescriptorSets) LOADD(CmdCopyBufferToImage)
    LOADD(CmdPipelineBarrier) LOADD(QueueWaitIdle) LOADD(CreateQueryPool) LOADD(CmdResetQueryPool)
    LOADD(CmdWriteTimestamp) LOADD(GetQueryPoolResults)
#undef LOADD
    v.GetDeviceQueue(v.device, v.family, 0, &v.queue);
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = v.family;
    if (v.CreateCommandPool(v.device, &pci, nullptr, &v.pool) != VK_SUCCESS) { err = "command pool failed"; return false; }
    return true;
}

uint32_t memory_type(Vk& v, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    v.GetPhysicalDeviceMemoryProperties(v.phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

// An image and its view. Transient attachments (MSAA color, depth) live in lazily allocated memory where the GPU has
// it (tile-based GPUs like the Frame's keep them on-chip and never write them out).
bool make_image(Vk& v, Image& im, VkFormat fmt, VkImageUsageFlags usage, VkSampleCountFlagBits samples,
                VkImageAspectFlags aspect, uint32_t w, uint32_t h, std::string& err, uint32_t mips = 1) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = mips;
    ii.arrayLayers = 1;
    ii.samples = samples;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (v.CreateImage(v.device, &ii, nullptr, &im.image) != VK_SUCCESS) { err = "vkCreateImage failed"; return false; }
    VkMemoryRequirements mr;
    v.GetImageMemoryRequirements(v.device, im.image, &mr);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = UINT32_MAX;
    if (usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)
        ai.memoryTypeIndex = memory_type(v, mr.memoryTypeBits, VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = memory_type(v, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = memory_type(v, mr.memoryTypeBits, 0);
    VkDeviceMemory mem;
    if (v.AllocateMemory(v.device, &ai, nullptr, &mem) != VK_SUCCESS) { err = "image memory failed"; return false; }
    v.BindImageMemory(v.device, im.image, mem, 0);
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = im.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {aspect, 0, mips, 0, 1};
    if (v.CreateImageView(v.device, &vi, nullptr, &im.view) != VK_SUCCESS) { err = "vkCreateImageView failed"; return false; }
    return true;
}

// A buffer in host-visible memory, mapped.
bool make_buffer(Vk& v, VkBuffer& buf, void*& mapped, VkDeviceSize size, VkBufferUsageFlags usage, std::string& err) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    if (v.CreateBuffer(v.device, &bi, nullptr, &buf) != VK_SUCCESS) { err = "vkCreateBuffer failed"; return false; }
    VkMemoryRequirements mr;
    v.GetBufferMemoryRequirements(v.device, buf, &mr);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = memory_type(v, mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) { err = "no host-visible memory"; return false; }
    VkDeviceMemory mem;
    if (v.AllocateMemory(v.device, &ai, nullptr, &mem) != VK_SUCCESS) { err = "buffer memory failed"; return false; }
    v.BindBufferMemory(v.device, buf, mem, 0);
    return v.MapMemory(v.device, mem, 0, size, 0, &mapped) == VK_SUCCESS;
}

// A texture with mipmaps (made on the CPU, box filter) from JPEG or PNG bytes, or 1x1 white without them. Uploaded
// once at start; left ready for the fragment shader.
bool make_texture(Vk& v, Image& im, const unsigned char* file, unsigned bytes, std::string& err) {
    int w = 1, h = 1, n = 0;
    std::vector<unsigned char> px(4, 255);
    if (file && bytes) {
        unsigned char* d = stbi_load_from_memory(file, static_cast<int>(bytes), &w, &h, &n, 4);
        if (!d) { err = "texture didn't decode"; return false; }
        px.assign(d, d + size_t(w) * h * 4);
        stbi_image_free(d);
    }
    // Every level, one after another.
    std::vector<VkBufferImageCopy> regions;
    std::vector<unsigned char> all;
    int lw = w, lh = h;
    for (uint32_t level = 0;; ++level) {
        VkBufferImageCopy c{};
        c.bufferOffset = all.size();
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        c.imageExtent = {uint32_t(lw), uint32_t(lh), 1};
        regions.push_back(c);
        all.insert(all.end(), px.begin(), px.end());
        if (lw == 1 && lh == 1) break;
        int nw = std::max(1, lw / 2), nh = std::max(1, lh / 2);
        std::vector<unsigned char> next(size_t(nw) * nh * 4);
        for (int y = 0; y < nh; ++y)
            for (int x = 0; x < nw; ++x)
                for (int k = 0; k < 4; ++k) {
                    int sum = 0;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            sum += px[(size_t(std::min(y * 2 + dy, lh - 1)) * lw + std::min(x * 2 + dx, lw - 1)) * 4 + k];
                    next[(size_t(y) * nw + x) * 4 + k] = static_cast<unsigned char>((sum + 2) / 4);
                }
        px.swap(next);
        lw = nw;
        lh = nh;
    }
    const uint32_t mips = static_cast<uint32_t>(regions.size());
    if (!make_image(v, im, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT, w, h, err, mips))
        return false;
    VkBuffer staging = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!make_buffer(v, staging, mapped, all.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, err)) return false;
    std::memcpy(mapped, all.data(), all.size());
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = v.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    v.AllocateCommandBuffers(v.device, &cai, &cmd);
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    v.BeginCommandBuffer(cmd, &cbi);
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    v.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    v.CmdCopyBufferToImage(cmd, staging, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mips, regions.data());
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    v.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    v.EndCommandBuffer(cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    v.QueueSubmit(v.queue, 1, &si, VK_NULL_HANDLE);
    v.QueueWaitIdle(v.queue);  // once, at start (the staging buffer's few hundred KB stay allocated; not worth freeing)
    return true;
}

// ------------------------------------------------------------------------------------------------ What gets drawn
// One tapered capsule: end centers a / b with radii, color, and how much lighting (1 = shaded, 0 = flat).
struct Inst {
    float a[4], b[4], col[4];
};
static_assert(sizeof(Inst) == 48, "instance layout");

struct Vert {
    float n[3], side;
};

// The capsule mesh: a unit sphere (12 slices, 5 stacks per half) split at the equator, the halves on ends a and b,
// joined by the side. Plain triangle list.
std::vector<Vert> capsule_mesh() {
    const int slices = 12, stacks = 5;
    std::vector<Vert> v;
    auto at = [&](float lat, float lon, float side) {
        return Vert{{std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon), std::sin(lat)}, side};
    };
    const float pi = 3.14159265f;
    auto quad = [&](Vert p, Vert q, Vert r, Vert s) { v.insert(v.end(), {p, q, r, p, r, s}); };
    for (int i = 0; i < slices; ++i) {
        float l0 = 2 * pi * i / slices, l1 = 2 * pi * (i + 1) / slices;
        for (int k = 0; k < stacks; ++k) {  // end a: the half pointing away from b (z < 0)
            float t0 = -pi / 2 + (pi / 2) * k / stacks, t1 = -pi / 2 + (pi / 2) * (k + 1) / stacks;
            quad(at(t0, l0, 0), at(t0, l1, 0), at(t1, l1, 0), at(t1, l0, 0));
        }
        quad(at(0, l0, 0), at(0, l1, 0), at(0, l1, 1), at(0, l0, 1));  // the side
        for (int k = 0; k < stacks; ++k) {  // end b (z > 0)
            float t0 = (pi / 2) * k / stacks, t1 = (pi / 2) * (k + 1) / stacks;
            quad(at(t0, l0, 1), at(t0, l1, 1), at(t1, l1, 1), at(t1, l0, 1));
        }
    }
    return v;
}

Vec3 v3(const float* f) { return {f[0], f[1], f[2]}; }

void capsule(std::vector<Inst>& out, Vec3 a, float ra, Vec3 b, float rb, const float rgb[3], float lit) {
    out.push_back({{a.x, a.y, a.z, ra}, {b.x, b.y, b.z, rb}, {rgb[0], rgb[1], rgb[2], lit}});
}

// The hand model: rounded segments on the tracked joints (OpenXR order), sized from the hand's own palm length.
// Fingers taper from the knuckle to the tip; the palm is filled with thick capsules along and across it.
void hand_model(std::vector<Inst>& out, const debugview::HandPacket& hp, const float rgb[3]) {
    auto J = [&](int j) { return v3(hp.joints[j]); };
    const float k = std::clamp(length(J(12) - J(1)) / 0.090f, 0.7f, 1.3f);  // wrist to middle knuckle, typical 9 cm
    auto seg = [&](Vec3 a, float ra, Vec3 b, float rb) { capsule(out, a, ra * k, b, rb * k, rgb, 1.0f); };
    // The tip capsule ends one radius short of the tip joint, so its round end sits on the fingertip.
    auto tip = [&](int d, int t, float r) { return J(t) - normalize(J(t) - J(d), {0, 0, 0}) * (r * k); };
    const int base[4] = {6, 11, 16, 21};
    const float w[4] = {0.95f, 1.0f, 0.94f, 0.82f};  // index, middle, ring, little
    for (int f = 0; f < 4; ++f) {
        int b = base[f];
        float r0 = 0.0095f * w[f], r1 = 0.0085f * w[f], r2 = 0.0075f * w[f], r3 = 0.0066f * w[f];
        seg(J(b + 1), r0, J(b + 2), r1);
        seg(J(b + 2), r1, J(b + 3), r2);
        seg(J(b + 3), r2, tip(b + 3, b + 4, r3), r3);
        seg(J(b), 0.0115f * w[f], J(b + 1), r0 * 1.05f);  // the palm along this finger's palm bone
    }
    // Thumb, and its fleshy base filling towards the index palm bone and the wrist.
    seg(J(2), 0.0125f, J(3), 0.0105f);
    seg(J(3), 0.0105f, J(4), 0.0092f);
    seg(J(4), 0.0092f, tip(4, 5, 0.0078f), 0.0078f);
    seg(J(2), 0.0125f, J(6), 0.0115f);
    seg(J(2), 0.0125f, J(1), 0.0135f);
    // The palm across: the knuckle row, the base row and the diagonals between them.
    seg(J(7), 0.0098f, J(12), 0.0098f);
    seg(J(12), 0.0098f, J(17), 0.0095f);
    seg(J(17), 0.0095f, J(22), 0.0085f);
    seg(J(6), 0.0120f, J(21), 0.0110f);
    seg(J(6), 0.0115f, J(22), 0.0090f);
    seg(J(21), 0.0110f, J(7), 0.0095f);
    seg(J(11), 0.0118f, J(17), 0.0098f);
    // The wrist, across.
    Vec3 across = normalize(J(7) - J(22), {1, 0, 0});
    seg(J(1) + across * 0.012f, 0.0145f, J(1) - across * 0.012f, 0.0135f);
}

const float kGreen[3] = {0.24f, 0.88f, 0.48f};  // tracked joints
const float kPink[3] = {1.0f, 0.36f, 0.63f};    // SteamVR skeleton
const float kCyan[3] = {0.2f, 0.85f, 1.0f};     // device pose
const float kGray[3] = {0.7f, 0.7f, 0.7f};      // overlay border (--border)
const float kYellow[3] = {1.0f, 0.85f, 0.2f};   // which way the SteamVR palm bones face
const float kWhite[3] = {0.95f, 0.95f, 0.95f};  // which way the tracked palm bones face

// The debug skeleton as small spheres and rods.
void skeleton_markers(std::vector<Inst>& out, const debugview::HandPacket& hp) {
    const float lit = 0.35f;
    auto dot = [&](Vec3 p, float r, const float* c) { capsule(out, p, r, p, r, c, lit); };
    auto rod = [&](Vec3 a, Vec3 b, float r, const float* c) { capsule(out, a, r, b, r, c, lit); };
    for (int b = 2; b < 26; ++b) {
        int par = steamvr_bone_parent(b);
        if (par >= 1) rod(v3(hp.bones[par]), v3(hp.bones[b]), 0.0015f, kPink);
    }
    for (int b = 1; b < 26; ++b) dot(v3(hp.bones[b]), 0.004f, kPink);
    static const int chains[5][5] = {{2, 3, 4, 5, -1}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}, {16, 17, 18, 19, 20},
                                     {21, 22, 23, 24, 25}};
    for (auto& ch : chains) {
        rod(v3(hp.joints[1]), v3(hp.joints[ch[0]]), 0.001f, kGreen);
        for (int i = 0; i + 1 < 5 && ch[i + 1] >= 0; ++i) rod(v3(hp.joints[ch[i]]), v3(hp.joints[ch[i + 1]]), 0.001f, kGreen);
    }
    for (int j = 0; j < 26; ++j) dot(v3(hp.joints[j]), j == 0 ? 0.0025f : 0.003f, kGreen);
    for (int b : {1, 2, 6, 11, 16, 21}) {
        int nb = b == 1 ? 11 : b + 1;
        Vec3 m = (v3(hp.bones[b]) + v3(hp.bones[nb])) * 0.5f;
        rod(m, m + v3(hp.bone_up[b]) * 0.025f, 0.0008f, kYellow);
        Vec3 t = (v3(hp.joints[b]) + v3(hp.joints[nb])) * 0.5f;
        rod(t, t + v3(hp.joint_up[b]) * 0.025f, 0.0008f, kWhite);
    }
    dot(v3(hp.device), 0.0045f, kCyan);
    Quat dq{hp.device[3], hp.device[4], hp.device[5], hp.device[6]};
    rod(v3(hp.device), v3(hp.device) + rotate(dq, Vec3{0, 0, -0.04f}), 0.001f, kCyan);
}

// ------------------------------------------------------------------------------------------------ The overlay's view
// The overlay's frame: center and axes (x right, y up, z towards the viewer), width in meters.
struct Quad {
    Vec3 c, x, y, z;
    float width;
};

// Tracking space -> clip space for an eye at `e`, drawing onto the quad: a point shows where the ray from the eye
// through it meets the quad (an off-axis perspective onto the quad's plane). Depth: distance from the eye along the
// quad's normal, 2 cm .. 3 m. Column-major, for GLSL.
std::array<float, 16> eye_matrix(const Quad& q, Vec3 e) {
    const float W = q.width, n = 0.02f, f = 3.0f;
    Vec3 el{dot(e - q.c, q.x), dot(e - q.c, q.y), dot(e - q.c, q.z)};
    // Quad-local from tracking space: rows x, y, z, translation -R^T c.
    float B[4][4] = {{q.x.x, q.x.y, q.x.z, -dot(q.x, q.c)},
                     {q.y.x, q.y.y, q.y.z, -dot(q.y, q.c)},
                     {q.z.x, q.z.y, q.z.z, -dot(q.z, q.c)},
                     {0, 0, 0, 1}};
    // clip.x = 2/W (el.z px - el.x pz); clip.y = -2/W (el.z py - el.y pz); clip.w = el.z - pz (Vulkan's y points down);
    // clip.z = f/(f-n) (clip.w - n).
    float A[4][4] = {{2 * el.z / W, 0, -2 * el.x / W, 0},
                     {0, -2 * el.z / W, 2 * el.y / W, 0},
                     {0, 0, -f / (f - n), f * (el.z - n) / (f - n)},
                     {0, 0, -1, el.z}};
    std::array<float, 16> m{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += A[r][k] * B[k][c];
            m[c * 4 + r] = s;
        }
    return m;
}

vr::HmdMatrix34_t to_hmd(const Quad& q) {
    vr::HmdMatrix34_t m{};
    const Vec3 ax[3] = {q.x, q.y, q.z};
    for (int c = 0; c < 3; ++c) {
        m.m[0][c] = ax[c].x;
        m.m[1][c] = ax[c].y;
        m.m[2][c] = ax[c].z;
    }
    m.m[0][3] = q.c.x;
    m.m[1][3] = q.c.y;
    m.m[2][3] = q.c.z;
    return m;
}

Pose from_hmd(const vr::HmdMatrix34_t& m) {
    Vec3 x{m.m[0][0], m.m[1][0], m.m[2][0]}, y{m.m[0][1], m.m[1][1], m.m[2][1]}, z{m.m[0][2], m.m[1][2], m.m[2][2]};
    return Pose{{m.m[0][3], m.m[1][3], m.m[2][3]}, quat_from_basis(x, y, z)};
}

// The device pose the driver gave SteamVR for this packet (false if there is none).
bool packet_device(const debugview::HandPacket& hp, Pose& out) {
    Quat q{hp.device[3], hp.device[4], hp.device[5], hp.device[6]};
    const float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 0.5f) return false;
    out = {{hp.device[0], hp.device[1], hp.device[2]}, Quat{q.w / n, q.x / n, q.y / n, q.z / n}};
    return true;
}

// The whole packet moved rigidly by `m` (joints, bones, their axes and the device pose).
debugview::HandPacket moved(const debugview::HandPacket& hp, const Pose& m) {
    debugview::HandPacket o = hp;
    auto point = [&](float* v) {
        Vec3 r = transform(m, Vec3{v[0], v[1], v[2]});
        v[0] = r.x, v[1] = r.y, v[2] = r.z;
    };
    auto axis = [&](float* v) {
        Vec3 r = rotate(m.orientation, Vec3{v[0], v[1], v[2]});
        v[0] = r.x, v[1] = r.y, v[2] = r.z;
    };
    for (auto& j : o.joints) point(j);
    for (auto& b : o.bones) point(b);
    for (auto& u : o.joint_up) axis(u);
    for (auto& u : o.bone_up) axis(u);
    for (auto& r : o.bone_rot) {
        Quat q = m.orientation * Quat{r[0], r[1], r[2], r[3]};
        r[0] = q.w, r[1] = q.x, r[2] = q.y, r[3] = q.z;
    }
    Pose dev;
    if (packet_device(hp, dev)) {
        dev = m * dev;
        o.device[0] = dev.position.x, o.device[1] = dev.position.y, o.device[2] = dev.position.z;
        o.device[3] = dev.orientation.w, o.device[4] = dev.orientation.x;
        o.device[5] = dev.orientation.y, o.device[6] = dev.orientation.z;
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ The GPU side
// Each eye's picture is square. The overlay is sized to its hand: picture sizes from half of --width up to 1.5 times
// it, at the same pixels per meter (512 per eye at --width). The two largest are for both hands in one picture (and a
// hand held close up), which with the generic hand's 5 cm of flesh around the joints needs 27-30 cm folded and more
// once tracking spreads them a little.
constexpr uint32_t kEyeAtWidth = 512;
constexpr uint32_t kEyeMax = 768;
constexpr int kSizes = 6;
constexpr uint32_t kEyeSizes[kSizes] = {256, 336, 408, 512, 640, 768};
constexpr int kSlots = 3;
constexpr uint32_t kMaxInst = 512;
constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM;

// One picture slot: the image SteamVR shows, its framebuffer, capsules, the hand mesh's bones, commands.
struct Slot {
    uint32_t eye = kEyeMax;  // pixels per eye (the image is 2 eyes wide)
    Image image;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkBuffer inst = VK_NULL_HANDLE;
    Inst* inst_p = nullptr;
    VkBuffer bones = VK_NULL_HANDLE;  // 26 position matrices, then 26 normal matrices (mesh.vert)
    float (*bones_p)[16] = nullptr;
    VkDescriptorSet bones_set = VK_NULL_HANDLE;
    // The right hand's bones while both hands share this picture (the left overlay's slots only)
    VkBuffer bones2 = VK_NULL_HANDLE;
    float (*bones2_p)[16] = nullptr;
    VkDescriptorSet bones2_set = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool timer = VK_NULL_HANDLE;  // GPU time of the last picture drawn here (start, end)
    bool timed = false;                  // a picture is waiting to be read
};

// A hand model on the GPU: its vertices as modeled for each hand (the GPU bends them, mesh.vert), triangles, textures
// and parts; and the CPU side that works out the bones each frame.
struct GpuModel {
    std::string name;
    hand_skin::Mesh mesh[2];
    VkBuffer verts[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkBuffer index = VK_NULL_HANDLE;
    std::vector<Image> textures;
    std::vector<VkDescriptorSet> sets;  // per texture
    std::vector<hand_models::Part> parts;
    float margin = 0.02f, cuff = 0.03f;  // how far the mesh reaches past its bones, and below the wrist (meters)
};

struct Renderer {
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_4_BIT;
    double ns_per_tick = 0;  // GPU clock (0: no GPU timing)
    VkFormat depth_fmt = VK_FORMAT_D16_UNORM;
    Image msaa, depth;  // shared by every slot (sized for the largest): one queue runs the passes one after another
    VkRenderPass pass = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline depth_on = VK_NULL_HANDLE, depth_off = VK_NULL_HANDLE;  // capsules
    VkPipeline mesh_depth = VK_NULL_HANDLE, mesh_color = VK_NULL_HANDLE;  // the hand mesh: depth first, then color
    VkBuffer verts = VK_NULL_HANDLE;
    uint32_t vert_count = 0;
    VkDescriptorSetLayout tex_layout = VK_NULL_HANDLE, bones_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    Image white;  // for parts without a texture
    VkDescriptorSet white_set = VK_NULL_HANDLE;
};

// Push constants: view-projection, eye position, color, look, outline color (see tools/shaders/mesh.frag). 128 bytes
// is the most every GPU allows.
constexpr uint32_t kPushBytes = 128;

// A descriptor set showing one texture to the mesh's fragment shader.
VkDescriptorSet texture_set(Vk& v, Renderer& r, const Image& tex) {
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = r.pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &r.tex_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (v.AllocateDescriptorSets(v.device, &dai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo ii{r.sampler, tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    v.UpdateDescriptorSets(v.device, 1, &w, 0, nullptr);
    return set;
}

bool make_renderer(Vk& v, Renderer& r, std::string& err) {
    VkPhysicalDeviceProperties props;
    v.GetPhysicalDeviceProperties(v.phys, &props);
    VkSampleCountFlags ok = props.limits.framebufferColorSampleCounts & props.limits.framebufferDepthSampleCounts;
    if (v.timestamp_bits && props.limits.timestampComputeAndGraphics) r.ns_per_tick = props.limits.timestampPeriod;
    r.samples = (ok & VK_SAMPLE_COUNT_4_BIT) ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
    for (VkFormat f : {VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32}) {
        VkFormatProperties fp;
        v.GetPhysicalDeviceFormatProperties(v.phys, f, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) { r.depth_fmt = f; break; }
    }
    const VkImageUsageFlags transient = VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
    if (!make_image(v, r.msaa, kColor, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | transient, r.samples,
                    VK_IMAGE_ASPECT_COLOR_BIT, kEyeMax * 2, kEyeMax, err) ||
        !make_image(v, r.depth, r.depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | transient, r.samples,
                    VK_IMAGE_ASPECT_DEPTH_BIT, kEyeMax * 2, kEyeMax, err))
        return false;

    // Render pass: MSAA color + depth, resolved into the slot's image, left ready for SteamVR to read.
    VkAttachmentDescription at[3]{};
    at[0].format = kColor;
    at[0].samples = r.samples;
    at[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    at[0].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    at[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    at[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    at[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    at[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    at[1] = at[0];
    at[1].format = r.depth_fmt;
    at[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    at[2] = at[0];
    at[2].samples = VK_SAMPLE_COUNT_1_BIT;
    at[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    at[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    at[2].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const bool ms = r.samples != VK_SAMPLE_COUNT_1_BIT;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference rref{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1;
    sp.pColorAttachments = ms ? &cref : &rref;  // without MSAA, draw straight into the slot's image
    sp.pResolveAttachments = ms ? &rref : nullptr;
    sp.pDepthStencilAttachment = &dref;
    VkSubpassDependency dep[2]{};
    // Before: the previous pass on the shared attachments, and SteamVR's read of this slot's image, are done.
    dep[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dep[0].dstSubpass = 0;
    dep[0].srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    dep[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dep[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    // After: SteamVR may read the image.
    dep[1].srcSubpass = 0;
    dep[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dep[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    dep[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    VkAttachmentDescription at1[2] = {at[2], at[1]};  // no MSAA: the slot's image (0) and depth (1)
    if (!ms) {
        at1[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        rref.attachment = 0;
        dref.attachment = 1;
    }
    rpi.attachmentCount = ms ? 3 : 2;
    rpi.pAttachments = ms ? at : at1;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sp;
    rpi.dependencyCount = 2;
    rpi.pDependencies = dep;
    if (v.CreateRenderPass(v.device, &rpi, nullptr, &r.pass) != VK_SUCCESS) { err = "vkCreateRenderPass failed"; return false; }

    auto module = [&](const uint32_t* code, size_t bytes) {
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = bytes;
        si.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        v.CreateShaderModule(v.device, &si, nullptr, &m);
        return m;
    };
    VkShaderModule cvs = module(kCapsuleVert, sizeof(kCapsuleVert)), cfs = module(kCapsuleFrag, sizeof(kCapsuleFrag));
    VkShaderModule mvs = module(kMeshVert, sizeof(kMeshVert)), mfs = module(kMeshFrag, sizeof(kMeshFrag));
    if (!cvs || !cfs || !mvs || !mfs) { err = "shader modules failed"; return false; }
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, kPushBytes};
    // Set 0: a texture for the mesh's fragment shader. Set 1: the bones for its vertex shader.
    VkDescriptorSetLayoutBinding tb{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutBinding bb{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 1;
    dli.pBindings = &tb;
    if (v.CreateDescriptorSetLayout(v.device, &dli, nullptr, &r.tex_layout) != VK_SUCCESS) { err = "descriptor layout failed"; return false; }
    dli.pBindings = &bb;
    if (v.CreateDescriptorSetLayout(v.device, &dli, nullptr, &r.bones_layout) != VK_SUCCESS) { err = "descriptor layout failed"; return false; }
    VkDescriptorSetLayout sets[2] = {r.tex_layout, r.bones_layout};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 2;
    pli.pSetLayouts = sets;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    if (v.CreatePipelineLayout(v.device, &pli, nullptr, &r.layout) != VK_SUCCESS) { err = "pipeline layout failed"; return false; }

    // Capsules: per-vertex normal + side, per-instance ends and color. The mesh, as modeled: position, normal, wrist
    // fade, texture position, 4 joints and their weights (hand_models::Loaded's 17 floats).
    VkVertexInputBindingDescription cbind[2] = {{0, sizeof(Vert), VK_VERTEX_INPUT_RATE_VERTEX},
                                                {1, sizeof(Inst), VK_VERTEX_INPUT_RATE_INSTANCE}};
    VkVertexInputAttributeDescription cattr[5] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
                                                  {1, 0, VK_FORMAT_R32_SFLOAT, 12},
                                                  {2, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                                                  {3, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
                                                  {4, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 32}};
    VkVertexInputBindingDescription mbind{0, 17 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription mattr[6] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
                                                  {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
                                                  {2, 0, VK_FORMAT_R32_SFLOAT, 32},
                                                  {3, 0, VK_FORMAT_R32G32_SFLOAT, 24},
                                                  {4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 36},
                                                  {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 52}};
    struct PipeSpec {
        VkShaderModule vs, fs;  // fs may be null (depth only)
        bool mesh, depth_test, depth_write, color, blend;
    };
    auto make_pipe = [&](const PipeSpec& ps, VkPipeline& out) {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = ps.vs;
        st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = ps.fs;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vin{};
        vin.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vin.vertexBindingDescriptionCount = ps.mesh ? 1 : 2;
        vin.pVertexBindingDescriptions = ps.mesh ? &mbind : cbind;
        vin.vertexAttributeDescriptionCount = ps.mesh ? 6 : 5;
        vin.pVertexAttributeDescriptions = ps.mesh ? mattr : cattr;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo mss{};
        mss.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        mss.rasterizationSamples = r.samples;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = ps.depth_test;
        ds.depthWriteEnable = ps.depth_write;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{};
        if (ps.color)
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                                 VK_COLOR_COMPONENT_A_BIT;
        if (ps.blend) {  // premultiplied alpha
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstColorBlendFactor = cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.colorBlendOp = cba.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{};
        dy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.stageCount = ps.fs ? 2 : 1;
        gp.pStages = st;
        gp.pVertexInputState = &vin;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &mss;
        gp.pDepthStencilState = &ds;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dy;
        gp.layout = r.layout;
        gp.renderPass = r.pass;
        return v.CreateGraphicsPipelines(v.device, VK_NULL_HANDLE, 1, &gp, nullptr, &out) == VK_SUCCESS;
    };
    // The capsules, with depth testing or drawn on top; the mesh's depth (no color, no fragment shader), then its
    // color on the front surface only, blended.
    if (!make_pipe({cvs, cfs, false, true, true, true, false}, r.depth_on) ||
        !make_pipe({cvs, cfs, false, false, false, true, false}, r.depth_off) ||
        !make_pipe({mvs, VK_NULL_HANDLE, true, true, true, false, false}, r.mesh_depth) ||
        !make_pipe({mvs, mfs, true, true, false, true, true}, r.mesh_color)) {
        err = "pipeline failed";
        return false;
    }

    std::vector<Vert> mesh = capsule_mesh();
    void* p = nullptr;
    if (!make_buffer(v, r.verts, p, mesh.size() * sizeof(Vert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, err)) return false;
    std::memcpy(p, mesh.data(), mesh.size() * sizeof(Vert));
    r.vert_count = static_cast<uint32_t>(mesh.size());

    // Textures: one sampler; descriptor sets for up to 64 textures and every slot's bones.
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxLod = 16;
    if (v.CreateSampler(v.device, &sci, nullptr, &r.sampler) != VK_SUCCESS) { err = "sampler failed"; return false; }
    VkDescriptorPoolSize psz[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64}};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 128;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = psz;
    if (v.CreateDescriptorPool(v.device, &dpi, nullptr, &r.pool) != VK_SUCCESS) { err = "descriptor pool failed"; return false; }
    if (!make_texture(v, r.white, nullptr, 0, err)) return false;
    r.white_set = texture_set(v, r, r.white);
    return r.white_set != VK_NULL_HANDLE || (err = "descriptor set failed", false);
}

// A hand's bones on the GPU (26 position matrices, then 26 normal matrices: mesh.vert) and their descriptor set.
bool make_bones(Vk& v, Renderer& r, VkBuffer& buf, float (*&ptr)[16], VkDescriptorSet& set, std::string& err) {
    void* p = nullptr;
    if (!make_buffer(v, buf, p, 52 * 64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, err)) return false;
    ptr = static_cast<float(*)[16]>(p);
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = r.pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &r.bones_layout;
    if (v.AllocateDescriptorSets(v.device, &dai, &set) != VK_SUCCESS) { err = "descriptor set failed"; return false; }
    VkDescriptorBufferInfo bi{buf, 0, 52 * 64};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &bi;
    v.UpdateDescriptorSets(v.device, 1, &w, 0, nullptr);
    return true;
}

// A picture slot; `two_hands`: room for both hands' bones (the left overlay, which shows both hands when they meet).
bool make_slot(Vk& v, Renderer& r, Slot& s, uint32_t eye, bool two_hands, std::string& err) {
    s.eye = eye;
    if (!make_image(v, s.image, kColor,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT, eye * 2, eye, err))
        return false;
    const bool ms = r.samples != VK_SAMPLE_COUNT_1_BIT;
    VkImageView views3[3] = {r.msaa.view, r.depth.view, s.image.view}, views2[2] = {s.image.view, r.depth.view};
    VkFramebufferCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fi.renderPass = r.pass;
    fi.attachmentCount = ms ? 3 : 2;
    fi.pAttachments = ms ? views3 : views2;
    fi.width = eye * 2;  // the shared attachments may be larger than the framebuffer
    fi.height = eye;
    fi.layers = 1;
    if (v.CreateFramebuffer(v.device, &fi, nullptr, &s.fb) != VK_SUCCESS) { err = "vkCreateFramebuffer failed"; return false; }
    void* p = nullptr;
    if (!make_buffer(v, s.inst, p, kMaxInst * sizeof(Inst), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, err)) return false;
    s.inst_p = static_cast<Inst*>(p);
    if (!make_bones(v, r, s.bones, s.bones_p, s.bones_set, err)) return false;
    if (two_hands && !make_bones(v, r, s.bones2, s.bones2_p, s.bones2_set, err)) return false;
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = v.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    v.AllocateCommandBuffers(v.device, &cai, &s.cmd);
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    v.CreateFence(v.device, &fci, nullptr, &s.fence);
    if (r.ns_per_tick > 0) {
        VkQueryPoolCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2;
        if (v.CreateQueryPool(v.device, &qi, nullptr, &s.timer) != VK_SUCCESS) s.timer = VK_NULL_HANDLE;
    }
    return true;
}

// Put a hand model on the GPU (both hands), and work out how far it reaches past its bones (for sizing the overlay).
// How far a hand mesh reaches past its bones (the largest 1 in 1000 vertices ignored) and below the wrist (faded
// parts not counted), meters: the room its picture needs around the joints.
void model_reach(const hand_skin::Mesh& h, float& margin, float& cuff_out) {
    std::vector<float> d;
    float cuff = 0;
    const Vec3 fwd = normalize(h.J[12] - h.J[1], {0, 1, 0});
    for (size_t i = 0; i < h.bind.size(); ++i) {
        int top = 0;
        for (int k = 1; k < 4; ++k)
            if (h.weight[i][k] > h.weight[i][top]) top = k;
        int j = h.joint[i][top], c = hand_skin::child(j);
        Vec3 a = h.J[j], b = c >= 0 ? h.J[c] : a, x{h.bind[i].p[0], h.bind[i].p[1], h.bind[i].p[2]};
        Vec3 ab = b - a;
        float t = dot(ab, ab) > 1e-10f ? std::clamp(dot(x - a, ab) / dot(ab, ab), 0.0f, 1.0f) : 0.0f;
        d.push_back(length(x - (a + ab * t)));
        if (h.bind[i].fade > 0.05f) cuff = std::max(cuff, -dot(x - h.J[1], fwd));
    }
    std::sort(d.begin(), d.end());
    margin = std::clamp(d.empty() ? 0.02f : d[d.size() * 999 / 1000], 0.01f, 0.05f) + 0.003f;
    cuff_out = std::clamp(cuff, 0.0f, 0.1f);
}

bool upload_model(Vk& v, Renderer& r, const hand_models::Loaded& m, GpuModel& g, std::string& err) {
    g.name = m.name;
    void* p = nullptr;
    for (int s = 0; s < 2; ++s) {
        g.mesh[s] = hand_skin::load(m, s == 1);
        const auto& gv = g.mesh[s].gpu;
        if (!make_buffer(v, g.verts[s], p, gv.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, err)) return false;
        std::memcpy(p, gv.data(), gv.size() * sizeof(float));
    }
    if (!make_buffer(v, g.index, p, m.index.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, err)) return false;
    std::memcpy(p, m.index.data(), m.index.size() * 4);
    for (const auto& t : m.textures) {
        Image im;
        if (!make_texture(v, im, t.data(), static_cast<unsigned>(t.size()), err)) return false;
        g.textures.push_back(im);
        g.sets.push_back(texture_set(v, r, im));
        if (!g.sets.back()) { err = "too many textures"; return false; }
    }
    g.parts = m.parts;
    model_reach(g.mesh[0], g.margin, g.cuff);
    return true;
}

// What one hand's picture holds.
struct Draw {
    const GpuModel* model = nullptr;  // the hand mesh (its bones in the slot), or none
    float color[4] = {};  // mesh color
    float look[4] = {};    // mesh look (mesh.frag params)
    float edge[4] = {};    // ghost outline color, and how far the outline turns to it
    int side = 0;          // 0 left, 1 right
    VkDescriptorSet bones = VK_NULL_HANDLE;  // the mesh's bones (a slot's bones_set or bones2_set)
    // The picture's capsules (the first Draw's say; they hold both hands' when two hands share a picture)
    uint32_t under = 0;    // capsules drawn with depth testing (the capsule hand)
    uint32_t count = 0;    // all capsules; the rest are markers
    bool on_top = false;   // markers drawn over the hand
};

// Draw a picture of one or two hands (`nd` Draws, one depth buffer), both eyes.
void render(Vk& v, Renderer& r, Slot& s, const std::array<float, 16> vp[2], const Vec3 eyes[2], const Draw* ds,
            int nd) {
    const Draw& d = ds[0];
    v.ResetCommandBuffer(s.cmd, 0);
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    v.BeginCommandBuffer(s.cmd, &cbi);
    if (s.timer) {
        v.CmdResetQueryPool(s.cmd, s.timer, 0, 2);
        v.CmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.timer, 0);
    }
    VkClearValue clear[3]{};
    clear[0].color = {{0, 0, 0, 0}};
    clear[1].depthStencil = {1.0f, 0};
    clear[2].color = {{0, 0, 0, 0}};
    const bool ms = r.samples != VK_SAMPLE_COUNT_1_BIT;
    VkClearValue clear2[2] = {clear[0], clear[1]};
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = r.pass;
    bi.framebuffer = s.fb;
    bi.renderArea = {{0, 0}, {s.eye * 2, s.eye}};
    bi.clearValueCount = ms ? 3 : 2;
    bi.pClearValues = ms ? clear : clear2;
    v.CmdBeginRenderPass(s.cmd, &bi, VK_SUBPASS_CONTENTS_INLINE);
    const VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    for (int e = 0; e < 2; ++e) {
        VkViewport vpt{float(e * s.eye), 0, float(s.eye), float(s.eye), 0, 1};
        VkRect2D sc{{int32_t(e * s.eye), 0}, {s.eye, s.eye}};
        v.CmdSetViewport(s.cmd, 0, 1, &vpt);
        v.CmdSetScissor(s.cmd, 0, 1, &sc);
        float pc[kPushBytes / 4] = {};
        std::memcpy(pc, vp[e].data(), 64);
        pc[16] = eyes[e].x;
        pc[17] = eyes[e].y;
        pc[18] = eyes[e].z;
        pc[19] = 1;
        std::memcpy(pc + 20, d.color, 16);
        std::memcpy(pc + 24, d.look, 16);
        std::memcpy(pc + 28, d.edge, 16);
        v.CmdPushConstants(s.cmd, r.layout, stages, 0, kPushBytes, pc);
        // The meshes: every hand's depth first, then their colors, so with two hands only the surface nearest the eye
        // shows (one hand's fingers in front of the other's palm, and behind it where they pass behind).
        auto bind_hand = [&](const Draw& h) {
            const GpuModel& gm = *h.model;
            VkDeviceSize off = 0;
            v.CmdBindVertexBuffers(s.cmd, 0, 1, &gm.verts[h.side], &off);
            v.CmdBindIndexBuffer(s.cmd, gm.index, 0, VK_INDEX_TYPE_UINT32);
            v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 1, 1, &h.bones, 0, nullptr);
        };
        v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &r.white_set, 0, nullptr);
        v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.mesh_depth);
        for (int h = 0; h < nd; ++h) {
            if (!ds[h].model) continue;
            bind_hand(ds[h]);
            for (const auto& part : ds[h].model->parts) v.CmdDrawIndexed(s.cmd, part.count, 1, part.first, 0, 0);
        }
        for (int h = 0; h < nd; ++h) {
            const Draw& dh = ds[h];
            if (!dh.model) continue;
            const GpuModel& gm = *dh.model;
            bind_hand(dh);
            v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.mesh_color);
            // Each part with its texture, color (times the chosen tint) and glow (the solid look; the ghost keeps its
            // outline color there).
            for (const auto& part : gm.parts) {
                VkDescriptorSet ts = part.texture >= 0 && size_t(part.texture) < gm.sets.size() ? gm.sets[part.texture] : r.white_set;
                v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &ts, 0, nullptr);
                float pp[12];
                for (int k = 0; k < 3; ++k) pp[k] = dh.color[k] * (dh.look[2] > 0.5f ? part.color[k] : 1.0f);
                pp[3] = dh.color[3];
                std::memcpy(pp + 4, dh.look, 16);
                std::memcpy(pp + 8, dh.edge, 16);
                if (dh.look[2] > 0.5f)
                    for (int k = 0; k < 3; ++k) pp[8 + k] = part.emissive[k];
                v.CmdPushConstants(s.cmd, r.layout, stages, 80, 48, pp);
                v.CmdDrawIndexed(s.cmd, part.count, 1, part.first, 0, 0);
            }
        }
        if (d.count > 0) {
            VkBuffer bufs[2] = {r.verts, s.inst};
            VkDeviceSize offs[2] = {0, 0};
            v.CmdBindVertexBuffers(s.cmd, 0, 2, bufs, offs);
        }
        if (d.under > 0) {
            v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.depth_on);
            v.CmdDraw(s.cmd, r.vert_count, d.under, 0, 0);
        }
        if (d.count > d.under) {
            v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.on_top ? r.depth_off : r.depth_on);
            v.CmdDraw(s.cmd, r.vert_count, d.count - d.under, 0, d.under);
        }
    }
    v.CmdEndRenderPass(s.cmd);
    if (s.timer) {
        v.CmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.timer, 1);
        s.timed = true;
    }
    v.EndCommandBuffer(s.cmd);
    v.ResetFences(v.device, 1, &s.fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &s.cmd;
    v.QueueSubmit(v.queue, 1, &si, s.fence);  // SteamVR's own copy is queued after this on the same queue
}

// Where a hand shows on a quad's plane (through c, facing z), as seen from both eyes: its box in the quad's x/y
// (meters from c, without the margin) and the margin it needs (room for the flesh around the joints, scaled by hand
// size). The joints plus a point down the wrist (the mesh fades out there).
void hand_box(const debugview::HandPacket& hp, const Vec3 eyes[2], const Quad& q, float margin_m, float cuff_m,
              float lo[2], float hi[2], float& margin) {
    Vec3 J[26];
    for (int j = 0; j < 26; ++j) J[j] = v3(hp.joints[j]);
    const Vec3 fwd = normalize(J[12] - J[1], {0, 1, 0});
    const float k = std::clamp(length(J[12] - J[1]) / 0.090f, 0.7f, 1.4f);
    Vec3 pts[27];
    std::copy(J, J + 26, pts);
    pts[26] = J[1] - fwd * (cuff_m * k);
    lo[0] = lo[1] = 1e9f;
    hi[0] = hi[1] = -1e9f;
    for (int e = 0; e < 2; ++e)
        for (const Vec3& p : pts) {
            Vec3 d = p - eyes[e];
            float dz = dot(d, q.z);
            if (dz > -1e-3f) continue;  // behind the eye (can't happen with a hand in view)
            Vec3 on = eyes[e] + d * (dot(q.c - eyes[e], q.z) / dz) - q.c;
            float a[2] = {dot(on, q.x), dot(on, q.y)};
            for (int i = 0; i < 2; ++i) lo[i] = std::min(lo[i], a[i]), hi[i] = std::max(hi[i], a[i]);
        }
    margin = margin_m * k;
}

// The square one or two hands need on their overlay's plane: its center (moved within the plane) and width.
void fit_quad(const debugview::HandPacket* const* hs, int n, const Vec3 eyes[2], Quad& q, float margin_m = 0.022f,
              float cuff_m = 0.03f) {
    float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
    for (int h = 0; h < n; ++h) {
        float l[2], u[2], m;
        hand_box(*hs[h], eyes, q, margin_m, cuff_m, l, u, m);
        for (int i = 0; i < 2; ++i) lo[i] = std::min(lo[i], l[i] - m), hi[i] = std::max(hi[i], u[i] + m);
    }
    q.c = q.c + q.x * ((lo[0] + hi[0]) / 2) + q.y * ((lo[1] + hi[1]) / 2);
    q.width = std::max(hi[0] - lo[0], hi[1] - lo[1]);
}

// How far apart two hands' pictures are on a quad's plane, margins included (meters; below 0 = they overlap).
float hand_gap(const debugview::HandPacket& a, const debugview::HandPacket& b, const Vec3 eyes[2], const Quad& q,
               float margin_m, float cuff_m) {
    float la[2], ha[2], ma, lb[2], hb[2], mb;
    hand_box(a, eyes, q, margin_m, cuff_m, la, ha, ma);
    hand_box(b, eyes, q, margin_m, cuff_m, lb, hb, mb);
    float gap = -1e9f;
    for (int i = 0; i < 2; ++i) gap = std::max({gap, (lb[i] - mb) - (ha[i] + ma), (la[i] - ma) - (hb[i] + mb)});
    return gap;
}

// Largest joint movement between two packets, meters.
float joint_move(const debugview::HandPacket& a, const debugview::HandPacket& b) {
    float m = 0;
    for (int j = 0; j < 26; ++j) m = std::max(m, distance(v3(a.joints[j]), v3(b.joints[j])));
    return m;
}

bool parse_color(const std::string& hex, float rgb[3]) {
    if (hex.size() != 6) return false;
    unsigned v = 0;
    if (std::sscanf(hex.c_str(), "%6x", &v) != 1) return false;
    rgb[0] = ((v >> 16) & 255) / 255.0f;
    rgb[1] = ((v >> 8) & 255) / 255.0f;
    rgb[2] = (v & 255) / 255.0f;
    return true;
}

// What to draw and how: driver.txt's hand settings (re-read when the file changes), overridden by the command line.
struct Settings {
    bool hand = true, skeleton = false;
    std::string look = "ghost", when = "auto";  // look: ghost | solid | capsules | textured
    std::string model = "generic";               // a built-in model's name, or a .glb's (custom)
    std::string model_name = "ghost";            // as hand_model says
    std::string fit = "auto";                    // auto | skeleton | joints (hand_model_fit)
    float palm_mm = 8;                           // hand_model_palm_mm: joint-fitted hands' palm lift
    float finger_width = 1;                      // hand_model_finger_width / 100: their fingers' thickness
    float ghost_body = 0.10f, ghost_edge = 0.85f;  // hand_ghost_body, hand_ghost_edge: how see-through
    float color[3] = {}, edge[3] = {1, 1, 1};
    bool edge_set = false;
    int fade_ms = 150;           // hand_model_fade_ms: a hand fades in and out over this (0 = it pops, as before)
    float hold_opacity = 0.35f;  // hand_model_hold_opacity: a held lost hand dims to this by the hold's end (1 = no dimming)
    int hold_ms = 0;             // lost_hand_hold_ms: how long the driver holds a lost hand (what the dimming spans)
};

struct Overrides {  // what the command line gave
    std::string show, look, when;
    bool color_set = false, edge_set = false;
    float color[3] = {}, edge[3] = {};
};

Settings resolve(Config& cfg, const Overrides& o) {
    Settings st;
    std::string model = o.look.empty() ? cfg.get_string("hand_model", "ghost") : o.look;
    st.hand = model != "off";
    st.skeleton = cfg.get_bool("debug_skeleton", false);
    // ghost, solid: Ultraleap's hand; capsules; glove, glove_slim: Valve's; anything else: your own .glb in
    // ~/.config/frame-hand-tracking/hands/<name>.glb (or a path to one), e.g. lab_hands (tools/extract_lab_hands.py).
    if (model == "ghost" || model == "solid" || model == "capsules") st.look = model;
    else if (st.hand) st.look = "textured", st.model = model;
    st.model_name = st.hand ? model : "off";
    if (!o.show.empty()) {
        st.hand = o.show == "hand" || o.show == "both";
        st.skeleton = o.show == "skeleton" || o.show == "both";
    }
    st.when = o.when.empty() ? cfg.get_string("hand_model_when", "auto") : o.when;
    st.fit = cfg.get_string("hand_model_fit", "auto");
    st.fade_ms = std::clamp(cfg.get_int("hand_model_fade_ms", 150), 0, 1000);
    st.hold_opacity = std::clamp(static_cast<float>(cfg.get_double("hand_model_hold_opacity", 0.35)), 0.0f, 1.0f);
    st.hold_ms = std::clamp(cfg.get_int("lost_hand_hold_ms", 0), 0, 3000);
    st.palm_mm = std::clamp(static_cast<float>(cfg.get_double("hand_model_palm_mm", 8)), 0.0f, 25.0f);
    st.finger_width = std::clamp(static_cast<float>(cfg.get_double("hand_model_finger_width", 100)), 70.0f, 150.0f) / 100;
    st.ghost_body = std::clamp(static_cast<float>(cfg.get_double("hand_ghost_body", 0.10)), 0.0f, 1.0f);
    st.ghost_edge = std::clamp(static_cast<float>(cfg.get_double("hand_ghost_edge", 0.85)), 0.0f, 1.0f);
    // Ghost: a pale blue glass. Solid and capsules: the Frame controllers' dark gray, a touch lighter so it reads.
    // Textured: the texture as it is (white tint).
    const float ghost[3] = {0.55f, 0.78f, 1.0f}, gray[3] = {0.19f, 0.195f, 0.20f}, white[3] = {1, 1, 1};
    std::memcpy(st.color, st.look == "ghost" ? ghost : st.look == "textured" ? white : gray, sizeof(st.color));
    float c[3];
    if (o.color_set) std::memcpy(st.color, o.color, sizeof(c));
    else if (parse_color(cfg.get_string("hand_color", "auto"), c)) std::memcpy(st.color, c, sizeof(c));
    if (o.edge_set) std::memcpy(st.edge, o.edge, sizeof(c)), st.edge_set = true;
    else if (parse_color(cfg.get_string("hand_edge_color", "auto"), c)) std::memcpy(st.edge, c, sizeof(c)), st.edge_set = true;
    return st;
}

// Whether both hands go in one picture this frame. `gap`: how far apart their pictures are (hand_gap; only meaningful
// with both live), `both_width`: the pair's picture, `max_width`: the largest picture there is. Merges once the pictures
// touch, splits once 2 cm clear (no flicker at the edge). The tracker often loses one hand for a moment while the hands
// touch: the merged state is kept through such gaps (up to 0.8 s since both were last seen together), the hand still
// tracked staying in the left overlay, so the pair is one picture again as soon as the other hand is back instead of
// flashing two separate pictures. `seen` is updated while merged with both hands.
bool merge_step(bool merged, std::chrono::steady_clock::time_point& seen, const bool live[2], float gap,
                float both_width, float max_width, std::chrono::steady_clock::time_point now) {
    constexpr auto kHold = std::chrono::milliseconds(800);
    if (live[0] && live[1]) {
        const bool m = gap < (merged ? 0.02f : 0.0f) && both_width <= max_width;
        if (m) seen = now;
        return m;
    }
    return merged && (live[0] || live[1]) && now - seen < kHold;
}

std::filesystem::path driver_settings_path() {
    const char* home = std::getenv("HOME");
    return std::filesystem::path(home ? home : ".") / ".config" / "frame-hand-tracking" / "driver.txt";
}

}  // namespace

int main(int argc, char** argv) {
    float width = 0.30f;
    bool border = false, from_driver = false;
    Overrides ov_cli;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--width" && i + 1 < argc) width = std::max(0.1f, static_cast<float>(std::atof(argv[++i])));
        else if (a == "--border") border = true;
        else if (a == "--from-driver") from_driver = true;
        else if (a == "--show" && i + 1 < argc) ov_cli.show = argv[++i];
        else if (a == "--look" && i + 1 < argc) ov_cli.look = argv[++i];
        else if (a == "--when" && i + 1 < argc) ov_cli.when = argv[++i];
        else if (a == "--color" && i + 1 < argc && parse_color(argv[i + 1], ov_cli.color)) ov_cli.color_set = true, ++i;
        else if (a == "--edge-color" && i + 1 < argc && parse_color(argv[i + 1], ov_cli.edge)) ov_cli.edge_set = true, ++i;
        else {
            std::printf("usage: fht_handview [--show hand|skeleton|both] [--look ghost|solid|capsules] [--color RRGGBB] "
                        "[--edge-color RRGGBB] [--when auto|dashboard|always] [--width meters] [--border]\n"
                        "Without options it follows driver.txt (hand_model, hand_color, hand_edge_color, "
                        "hand_model_when, debug_skeleton).\n");
            return 2;
        }
    }
    if (!ov_cli.look.empty() && ov_cli.look != "ghost" && ov_cli.look != "solid" && ov_cli.look != "capsules" &&
        hand_models::find(ov_cli.look.c_str()) <= 0) {
        std::fprintf(stderr, "fht_handview: --look is ghost, solid, capsules, glove or glove_slim\n");
        return 2;
    }
    Config cfg;
    cfg.load(driver_settings_path());  // missing file = defaults
    Settings st = resolve(cfg, ov_cli);

    // Started by the driver, SteamVR may still be starting: keep trying for a minute.
    vr::EVRInitError ie = vr::VRInitError_None;
    for (int tries = 0;; ++tries) {
        vr::VR_Init(&ie, vr::VRApplication_Overlay);
        if (ie == vr::VRInitError_None) break;
        if (!from_driver || tries >= 30) {
            std::fprintf(stderr, "SteamVR: %s (is SteamVR running?)\n", vr::VR_GetVRInitErrorAsEnglishDescription(ie));
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    Vk vk;
    Renderer rd;
    std::string err;
    if (!vk_init(vk, err) || !make_renderer(vk, rd, err)) {
        std::fprintf(stderr, "Vulkan: %s\n", err.c_str());
        vr::VR_Shutdown();
        return 1;
    }

    // Per hand: picture slots at each size (a few each, so SteamVR can still be showing one while the next is drawn).
    Slot slots[2][kSizes][kSlots];
    vr::VROverlayHandle_t ov[2] = {};
    for (int s = 0; s < 2; ++s) {
        for (int z = 0; z < kSizes; ++z)
            for (auto& sl : slots[s][z])
                if (!make_slot(vk, rd, sl, kEyeSizes[z], s == 0, err)) {
                    std::fprintf(stderr, "Vulkan: %s\n", err.c_str());
                    vr::VR_Shutdown();
                    return 1;
                }
        const char* key = s ? "fht.handview.right" : "fht.handview.left";
        const char* name = s ? "FHT hand (right)" : "FHT hand (left)";
        if (vr::VROverlay()->CreateOverlay(key, name, &ov[s]) != vr::VROverlayError_None) {
            std::fprintf(stderr, "couldn't create overlay %s: fht_handview is already running (the driver starts one "
                                 "while hand_model or debug_skeleton is on in driver.txt; set hand_model = off and "
                                 "debug_skeleton = 0 to run your own)\n", key);
            vr::VR_Shutdown();
            return 1;
        }
        vr::VROverlay()->SetOverlayFlag(ov[s], vr::VROverlayFlags_SideBySide_Parallel, true);
        vr::VROverlay()->SetOverlayFlag(ov[s], vr::VROverlayFlags_IsPremultiplied, true);
        // As big as the picture size it starts at (the largest; size_i below)
        vr::VROverlay()->SetOverlayWidthInMeters(ov[s], width * kEyeSizes[kSizes - 1] / kEyeAtWidth);
        vr::VROverlay()->SetOverlaySortOrder(ov[s], 100);
    }
    // Hand models, put on the GPU the first time they're wanted. A .glb that won't load is said once, and the ghost
    // drawn instead.
    std::map<std::string, std::unique_ptr<GpuModel>> models;
    std::map<std::string, bool> model_failed;
    auto get_model = [&](const std::string& name) -> const GpuModel* {
        auto it = models.find(name);
        if (it != models.end()) return it->second.get();
        if (model_failed[name]) return nullptr;
        hand_models::Loaded lm;
        std::string e;
        int bi = hand_models::find(name.c_str());
        if (bi >= 0) {
            lm = hand_models::from_builtin(hand_models::kModels[bi]);
        } else {
            std::string path = name;
            if (name.find('/') == std::string::npos)
                path = (driver_settings_path().parent_path() / "hands" / (name + ".glb")).string();
            if (!hand_models::load_glb(path, lm, e)) {
                std::fprintf(stderr, "fht_handview: hand model %s: %s (drawing the ghost hand instead)\n", name.c_str(), e.c_str());
                model_failed[name] = true;
                return nullptr;
            }
            lm.name = name;
        }
        auto g = std::make_unique<GpuModel>();
        vk.DeviceWaitIdle(vk.device);
        if (!upload_model(vk, rd, lm, *g, e)) {
            std::fprintf(stderr, "fht_handview: hand model %s: %s\n", name.c_str(), e.c_str());
            model_failed[name] = true;
            return nullptr;
        }
        std::printf("fht_handview: hand model %s: %d vertices, %zu triangles, %zu parts, %zu textures\n", name.c_str(),
                    lm.verts(), lm.index.size() / 3, lm.parts.size(), lm.textures.size());
        std::fflush(stdout);
        return (models[name] = std::move(g)).get();
    };

    UdpSocket rx;
    if (!rx.bind(debugview::kPort, err)) {
        std::fprintf(stderr, "UDP %u: %s\n", debugview::kPort, err.c_str());
        vr::VR_Shutdown();
        return 1;
    }
    auto describe = [&](const Settings& x) {
        std::printf("fht_handview: %s%s%s%s, shown %s (%dx MSAA); hands from the driver on UDP %u\n",
                    x.hand ? "hand " : "", x.hand ? x.model_name.c_str() : "", x.hand && x.skeleton ? " + " : "",
                    x.skeleton ? "debug skeleton" : (x.hand ? "" : "nothing (hand_model = off)"), x.when.c_str(),
                    static_cast<int>(rd.samples), debugview::kPort);
        std::fflush(stdout);
    };
    using Clock = std::chrono::steady_clock;
    describe(st);
    UdpSocket state_tx;
    const bool state_tx_ok = state_tx.connect("127.0.0.1", debugview::kStatePort, err);
    bool sent_dash = false, sent_game = false;
    Clock::time_point state_sent{};
    auto last_cfg_check = Clock::now();

    debugview::HandPacket last[2], cur[2];
    // Each hand is drawn where SteamVR predicts its device for this frame's display time (as games get it), carried
    // from the driver's last packet. Without this the hand moved at the driver's update rate, not the display's: a
    // doubled step every few frames when the two differ (18 a second at a 72 Hz display), and no smaller moves than
    // the redraw threshold.
    vr::TrackedDeviceIndex_t dev_index[2] = {vr::k_unTrackedDeviceIndexInvalid, vr::k_unTrackedDeviceIndexInvalid};
    Clock::time_point dev_lookup{};
    Pose drawn_dev[2][2];    // per overlay: each hand's device pose (this frame's prediction) when its picture was drawn
    Quad drawn_quad[2]{};    // where each overlay's picture's quad was
    debugview::HandPacket drawn[2][2];  // per overlay, the hands in its last picture
    // Per overlay: the device its picture is attached to (a single hand's picture only), else invalid (placed absolute).
    vr::TrackedDeviceIndex_t attached[2] = {vr::k_unTrackedDeviceIndexInvalid, vr::k_unTrackedDeviceIndexInvalid};
    bool carried_dev[2] = {false, false};  // this frame: the hand's packet was carried by its device's pose
    std::vector<vr::TrackedDevicePose_t> poses(vr::k_unMaxTrackedDeviceCount);
    Vec3 drawn_eyes[2][2] = {};
    int drawn_mask[2] = {0, 0};  // which hands (bit 0 left, bit 1 right) each overlay's last picture holds
    bool merged = false;         // both hands in the left overlay
    std::chrono::steady_clock::time_point merged_seen{};  // last time both hands were tracked and merged
    Clock::time_point got[2] = {};
    bool shown[2] = {false, false}, have_drawn[2] = {false, false};
    // Fading (hand_model_fade_ms): each overlay's opacity, what SteamVR was last given, and when a held hand's hold began.
    float alpha[2] = {0, 0}, alpha_set[2] = {-1, -1};
    bool was_held[2] = {false, false};
    Clock::time_point held_since[2] = {};
    auto prev_frame = Clock::now();
    auto set_alpha = [&](int s, float a) {
        if (std::fabs(a - alpha_set[s]) < 0.004f) return;
        vr::VROverlay()->SetOverlayAlpha(ov[s], a);
        alpha_set[s] = a;
    };
    int slot_i[2][kSizes] = {}, size_i[2] = {kSizes - 1, kSizes - 1};
    long packets = 0, frames = 0, draws = 0, live_frames = 0;
    double draw_ms = 0, size_sum = 0, gpu_ms = 0;
    long gpu_n = 0;
    auto last_report = Clock::now();
    float hz = vr::VRSystem()->GetFloatTrackedDeviceProperty(vr::k_unTrackedDeviceIndex_Hmd,
                                                            vr::Prop_DisplayFrequency_Float);
    float to_photons = vr::VRSystem()->GetFloatTrackedDeviceProperty(vr::k_unTrackedDeviceIndex_Hmd,
                                                                    vr::Prop_SecondsFromVsyncToPhotons_Float);
    if (hz <= 0) hz = 90;
    std::vector<Inst> inst;
    auto size_width = [&](int z) { return width * kEyeSizes[z] / kEyeAtWidth; };

    for (;;) {
        // Quit when SteamVR does.
        vr::VREvent_t ev;
        while (vr::VRSystem()->PollNextEvent(&ev, sizeof(ev)))
            if (ev.eventType == vr::VREvent_Quit) {
                vr::VRSystem()->AcknowledgeQuit_Exiting();
                vk.DeviceWaitIdle(vk.device);
                vr::VR_Shutdown();
                return 0;
            }
        // Latest packet per hand.
        debugview::HandPacket hp;
        for (int n; (n = rx.recv(&hp, sizeof(hp), 0)) > 0;) {
            if (n != static_cast<int>(sizeof(hp)) || hp.version != debugview::kVersion) {
                static bool told = false;
                if (!told) std::fprintf(stderr, "fht_handview: the driver sends another packet version; update both (reinstall)\n");
                told = true;
                continue;
            }
            if (hp.magic == debugview::kMagic && hp.side < 2) {
                last[hp.side] = hp;
                got[hp.side] = Clock::now();
                ++packets;
            }
        }

        // driver.txt changed: new settings, everything drawn again. Started by the driver, quit once there's nothing
        // to show (the driver starts it again when there is).
        if (Clock::now() - last_cfg_check > std::chrono::seconds(1)) {
            last_cfg_check = Clock::now();
            if (cfg.reload_if_changed()) {
                st = resolve(cfg, ov_cli);
                have_drawn[0] = have_drawn[1] = false;
                describe(st);
                if (from_driver && !st.hand && !st.skeleton) {
                    vk.DeviceWaitIdle(vk.device);
                    vr::VR_Shutdown();
                    return 0;
                }
            }
        }
        const bool want_hand = st.hand, want_skel = st.skeleton;
        // What SteamVR shows, for the driver too (it can't ask): its device_pose = auto turns the laser with it.
        const bool dash_open = vr::VROverlay()->IsDashboardVisible();
        const bool game = vr::VRApplications()->GetCurrentSceneProcessId() != 0;
        if (dash_open != sent_dash || game != sent_game || Clock::now() - state_sent > std::chrono::milliseconds(250)) {
            debugview::StatePacket sp;
            sp.dashboard = dash_open;
            sp.game = game;
            if (state_tx_ok) state_tx.send(&sp, sizeof(sp));
            sent_dash = dash_open, sent_game = game, state_sent = Clock::now();
        }
        // When: auto = while no game draws its own hands (the dashboard is open, or no game is running).
        bool allowed = true;
        if (st.when == "dashboard") allowed = dash_open;
        else if (st.when != "always") allowed = dash_open || !game;
        allowed = allowed && (want_hand || want_skel);

        const auto draw_at = Clock::now();
        const float dt_ms = std::min(100.0f, std::chrono::duration<float, std::milli>(draw_at - prev_frame).count());
        prev_frame = draw_at;
        const bool recent[2] = {allowed && last[0].valid && draw_at - got[0] < std::chrono::milliseconds(300),
                                allowed && last[1].valid && draw_at - got[1] < std::chrono::milliseconds(300)};
        vr::TrackedDevicePose_t hmd{};
        Vec3 eyes[2]{};
        Vec3 mid{};
        const GpuModel* model = nullptr;
        std::string_view look = st.look;
        if (recent[0] || recent[1]) {
            // Eyes where they'll be when this picture is shown. Skip pose queries when there's nothing to draw.
            float since_vsync = 0;
            uint64_t frame_no = 0;
            vr::VRSystem()->GetTimeSinceLastVsync(&since_vsync, &frame_no);
            float predict = 1.0f / hz - since_vsync + to_photons;
            vr::VRSystem()->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseRawAndUncalibrated, predict, poses.data(),
                                                            vr::k_unMaxTrackedDeviceCount);
            hmd = poses[vr::k_unTrackedDeviceIndex_Hmd];
            // Our hand devices, by serial (looked up again every 2 s, in case SteamVR re-added them).
            if (draw_at - dev_lookup > std::chrono::seconds(2)) {
                dev_lookup = draw_at;
                for (int h = 0; h < 2; ++h) dev_index[h] = vr::k_unTrackedDeviceIndexInvalid;
                for (vr::TrackedDeviceIndex_t i = 1; i < vr::k_unMaxTrackedDeviceCount; ++i) {
                    char serial[64] = {};
                    vr::VRSystem()->GetStringTrackedDeviceProperty(i, vr::Prop_SerialNumber_String, serial, sizeof(serial));
                    if (std::strcmp(serial, "FHT-HAND-L") == 0) dev_index[0] = i;
                    if (std::strcmp(serial, "FHT-HAND-R") == 0) dev_index[1] = i;
                }
            }
            if (hmd.bPoseIsValid) {
                Pose head = from_hmd(hmd.mDeviceToAbsoluteTracking);
                for (int e = 0; e < 2; ++e) {
                    const auto eye = vr::VRSystem()->GetEyeToHeadTransform(e ? vr::Eye_Right : vr::Eye_Left);
                    eyes[e] = transform(head, {eye.m[0][3], eye.m[1][3], eye.m[2][3]});
                }
                mid = (eyes[0] + eyes[1]) * 0.5f;
                if (want_hand && look != "capsules") {
                    model = get_model(st.model);
                    if (!model) {
                        model = get_model("generic");
                        look = "ghost";
                    }
                }
            }
        }

        // Per hand: is it live, how opaque (a held hand dims), and where it is for this frame's display time (the
        // driver's last packet, moved with SteamVR's prediction of its device; a packet without a device pose, or a
        // device SteamVR has no pose for, is drawn as sent).
        bool live[2];
        float target[2] = {1, 1};
        Pose now_dev[2];
        for (int s = 0; s < 2; ++s) {
            live[s] = recent[s] && hmd.bPoseIsValid;
            if (!live[s]) {
                was_held[s] = false;
                continue;
            }
            // A hand the driver is holding (lost_hand_hold_ms) dims towards hand_model_hold_opacity over the hold, so
            // it reads as not tracked.
            const bool held = last[s].held != 0;
            if (held && !was_held[s]) held_since[s] = draw_at;
            was_held[s] = held;
            if (held && st.hold_opacity < 1) {
                const float span = st.hold_ms > 0 ? float(st.hold_ms) : 1000.0f;
                const float k = std::clamp(std::chrono::duration<float, std::milli>(draw_at - held_since[s]).count() / span,
                                           0.0f, 1.0f);
                target[s] = 1 - (1 - st.hold_opacity) * k;
            }
            Pose pkt_dev;
            bool carried = false;
            carried_dev[s] = false;
            const vr::TrackedDeviceIndex_t di = dev_index[s];
            if (di != vr::k_unTrackedDeviceIndexInvalid && poses[di].bPoseIsValid && packet_device(last[s], pkt_dev)) {
                now_dev[s] = from_hmd(poses[di].mDeviceToAbsoluteTracking);
                const Pose m = now_dev[s] * inverse(pkt_dev);
                carried = length(m.position) < 0.25f;  // further apart: not the same pose; draw the packet
                carried_dev[s] = carried;
                if (carried) cur[s] = moved(last[s], m);
            }
            if (!carried) {
                cur[s] = last[s];
                packet_device(cur[s], now_dev[s]);
            }
        }
        const float margin_m = model ? model->margin : 0.022f, cuff_m = model ? model->cuff : 0.03f;
        // The quad for the hands in `mask` (bit 0 left, bit 1 right): at their middle, turned to face the eyes, kept
        // upright, and as big as they need.
        auto quad_for = [&](int mask) {
            const debugview::HandPacket* hs[2];
            int n = 0;
            for (int s = 0; s < 2; ++s)
                if (mask & (1 << s)) hs[n++] = &cur[s];
            Vec3 c{};
            for (int h = 0; h < n; ++h)
                for (int j = 0; j < 26; ++j) c = c + v3(hs[h]->joints[j]);
            c = c * (1.0f / (26 * n));
            Quad q;
            q.c = c;
            q.z = normalize(mid - c, {0, 0, 1});
            Vec3 up{0, 1, 0};
            q.y = normalize(up - q.z * dot(up, q.z), {0, 1, 0});
            q.x = cross(q.y, q.z);
            fit_quad(hs, n, eyes, q, margin_m, cuff_m);
            return q;
        };
        // Both hands in one picture while their pictures would overlap (SteamVR has no depth between overlays), as
        // long as the pair fits the largest picture. Apart again once 2 cm clear, so it doesn't flip at the edge.
        Quad both{};
        float gap = 1, both_width = 0;
        if (live[0] && live[1]) {
            both = quad_for(3);
            gap = hand_gap(cur[0], cur[1], eyes, both, margin_m, cuff_m);
            both_width = both.width;
        }
        const bool merge = merge_step(merged, merged_seen, live, gap, both_width, size_width(kSizes - 1),
                                      draw_at);
        if (merge != merged) {
            std::printf("fht_handview: hands %s\n", merge ? "together: both in one picture" : "apart: one picture each");
            std::fflush(stdout);
        }
        merged = merge;
        const int live_mask = (live[0] ? 1 : 0) | (live[1] ? 2 : 0);
        const int masks[2] = {merge ? live_mask : (live[0] ? 1 : 0), merge ? 0 : (live[1] ? 2 : 0)};

        for (int o = 0; o < 2; ++o) {  // the overlays: left (the left hand, or both), right
            const int mask = masks[o];
            if (!mask) {
                have_drawn[o] = false;
                // Gone: the last picture fades out where it was (hand_model_fade_ms), then the overlay is hidden.
                if (shown[o] && st.fade_ms > 0) {
                    alpha[o] -= dt_ms / st.fade_ms;
                    if (alpha[o] > 0) {
                        set_alpha(o, alpha[o]);
                        continue;
                    }
                }
                if (shown[o]) vr::VROverlay()->HideOverlay(ov[o]);
                shown[o] = false;
                alpha[o] = 0;
                continue;
            }
            // Opacity: fades in when the hand appears (or comes back from a hold). Two hands in one picture share
            // the brighter one's opacity.
            {
                const float tgt = mask == 3 ? std::max(target[0], target[1]) : target[mask == 2 ? 1 : 0];
                if (!shown[o]) alpha[o] = 0;
                if (st.fade_ms <= 0 || alpha[o] >= tgt) alpha[o] = tgt;  // dimming keeps the hold's own pace
                else alpha[o] = std::min(tgt, alpha[o] + dt_ms / st.fade_ms);
                if (shown[o]) set_alpha(o, alpha[o]);
            }
            ++live_frames;
            // Nothing changed enough to see (the hands' shape under 0.7 mm, the eyes under 3 mm relative to the hand,
            // which shifts what's drawn by well under a pixel): keep the last picture. One hand's picture is moved
            // with the hand so it still moves every frame; a picture of two hands is only kept while both stay put.
            if (have_drawn[o] && drawn_mask[o] == mask) {
                bool still = true;
                Pose since{};
                if (mask != 3) {
                    const int s = mask == 2 ? 1 : 0;
                    since = now_dev[s] * inverse(drawn_dev[o][s]);
                    const Pose back = inverse(since);
                    still = joint_move(cur[s], moved(drawn[o][s], since)) < 0.0007f &&
                            distance(transform(back, eyes[0]), drawn_eyes[o][0]) < 0.003f &&
                            distance(transform(back, eyes[1]), drawn_eyes[o][1]) < 0.003f &&
                            // still carried by the same device (re-placed when that changes)
                            (attached[o] == vr::k_unTrackedDeviceIndexInvalid ||
                             (carried_dev[s] && attached[o] == dev_index[s]));
                } else {
                    still = distance(eyes[0], drawn_eyes[o][0]) < 0.003f && distance(eyes[1], drawn_eyes[o][1]) < 0.003f;
                    for (int s = 0; s < 2 && still; ++s)
                        if (joint_move(cur[s], drawn[o][s]) >= 0.0007f) still = false;
                }
                if (still) {
                    // Attached to the hand's device, SteamVR already moves the picture with it every frame.
                    if (mask != 3 && attached[o] == vr::k_unTrackedDeviceIndexInvalid) {
                        const Quad& d = drawn_quad[o];
                        Quad q{transform(since, d.c), rotate(since.orientation, d.x), rotate(since.orientation, d.y),
                               rotate(since.orientation, d.z), d.width};
                        vr::HmdMatrix34_t m = to_hmd(q);
                        vr::VROverlay()->SetOverlayTransformAbsolute(ov[o], vr::TrackingUniverseRawAndUncalibrated, &m);
                    }
                    continue;
                }
            }

            Quad q = mask == 3 ? both : quad_for(mask);
            // The smallest size that fits; only step down once it fits with room, so it doesn't flicker between two.
            int z = size_i[o];
            if (q.width > size_width(z)) {
                while (z + 1 < kSizes && q.width > size_width(z)) ++z;
            } else {
                while (z > 0 && q.width < 0.9f * size_width(z - 1)) --z;
            }
            q.width = size_width(z);

            Slot& sl = slots[o][z][slot_i[o][z]];
            // Keep the previous picture if the GPU still owns this slot. Never overwrite pending commands or buffers.
            if (vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, 0) != VK_SUCCESS) continue;
            slot_i[o][z] = (slot_i[o][z] + 1) % kSlots;
            if (z != size_i[o]) {
                size_i[o] = z;
                vr::VROverlay()->SetOverlayWidthInMeters(ov[o], q.width);
            }
            size_sum += q.width;
            if (sl.timed) {  // how long the GPU took over this slot's last picture
                uint64_t t[2] = {};
                if (vk.GetQueryPoolResults(vk.device, sl.timer, 0, 2, sizeof(t), t, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && t[1] > t[0]) {
                    gpu_ms += double(t[1] - t[0]) * rd.ns_per_tick * 1e-6;
                    ++gpu_n;
                }
                sl.timed = false;
            }
            auto t0 = Clock::now();
            Draw ds[2];
            int nd = 0;
            inst.clear();
            for (int s = 0; s < 2; ++s) {
                if (!(mask & (1 << s))) continue;
                Draw& d = ds[nd];
                // The first hand's bones go in the slot's own buffer, a second hand's in its second one.
                float (*bones_p)[16] = nd == 0 ? sl.bones_p : sl.bones2_p;
                d.bones = nd == 0 ? sl.bones_set : sl.bones2_set;
                ++nd;
                if (model) {
                    Vec3 J[26];
                    for (int j = 0; j < 26; ++j) J[j] = v3(cur[s].joints[j]);
                    // Valve's rig follows SteamVR's skeleton as games draw it (no stretching); other models are fitted
                    // to the tracked joints.
                    if (model->mesh[s].rig && st.fit != "joints") {
                        Pose bp[26];
                        for (int b = 1; b < 26; ++b)
                            bp[b] = {v3(cur[s].bones[b]), Quat{cur[s].bone_rot[b][0], cur[s].bone_rot[b][1],
                                                                cur[s].bone_rot[b][2], cur[s].bone_rot[b][3]}};
                        hand_skin::rig_matrices(model->mesh[s], bp, bones_p);
                    } else {
                        hand_skin::bone_matrices(hand_skin::bones(model->mesh[s], J, st.palm_mm * 0.001f, st.finger_width), bones_p);
                    }
                    d.model = model;
                    d.side = s;
                    std::memcpy(d.color, st.color, sizeof(st.color));
                    d.color[3] = 1;
                    // Ghost: faint body, bright outline (hand_ghost_body, hand_ghost_edge). Solid: shaded.
                    d.look[0] = st.ghost_body;
                    d.look[1] = st.ghost_edge;
                    d.look[2] = look == "ghost" ? 0.0f : 1.0f;  // solid and textured: lit, texture x color
                    // The outline: white part of the way by default, a chosen color nearly all the way.
                    std::memcpy(d.edge, st.edge, sizeof(st.edge));
                    d.edge[3] = st.edge_set ? 0.9f : 0.6f;
                }
                if (want_hand && !model) hand_model(inst, cur[s], st.color);
            }
            Draw& d = ds[0];  // the capsules: both hands' first (depth tested), then the markers
            d.under = static_cast<uint32_t>(inst.size());
            if (want_skel)
                for (int s = 0; s < 2; ++s)
                    if (mask & (1 << s)) skeleton_markers(inst, cur[s]);
            if (border) {
                Vec3 hx = q.x * (q.width / 2), hy = q.y * (q.width / 2);
                Vec3 k4[4] = {q.c - hx - hy, q.c + hx - hy, q.c + hx + hy, q.c - hx + hy};
                for (int i = 0; i < 4; ++i) capsule(inst, k4[i], 0.0006f, k4[(i + 1) % 4], 0.0006f, kGray, 0);
            }
            d.count = std::min<uint32_t>(static_cast<uint32_t>(inst.size()), kMaxInst);
            d.under = std::min(d.under, d.count);
            d.on_top = want_hand && want_skel;
            if (d.count) std::memcpy(sl.inst_p, inst.data(), d.count * sizeof(Inst));
            std::array<float, 16> vp[2] = {eye_matrix(q, eyes[0]), eye_matrix(q, eyes[1])};
            render(vk, rd, sl, vp, eyes, ds, nd);
            draw_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            ++draws;
            for (int s = 0; s < 2; ++s)
                if (mask & (1 << s)) drawn[o][s] = cur[s], drawn_dev[o][s] = now_dev[s];
            drawn_mask[o] = mask;
            drawn_eyes[o][0] = eyes[0];
            drawn_eyes[o][1] = eyes[1];
            drawn_quad[o] = q;
            have_drawn[o] = true;

            vr::VRVulkanTextureData_t vt{};
            vt.m_nImage = reinterpret_cast<uint64_t>(sl.image.image);
            vt.m_pDevice = reinterpret_cast<VkDevice_T*>(vk.device);
            vt.m_pPhysicalDevice = reinterpret_cast<VkPhysicalDevice_T*>(vk.phys);
            vt.m_pInstance = reinterpret_cast<VkInstance_T*>(vk.instance);
            vt.m_pQueue = reinterpret_cast<VkQueue_T*>(vk.queue);
            vt.m_nQueueFamilyIndex = vk.family;
            vt.m_nWidth = sl.eye * 2;
            vt.m_nHeight = sl.eye;
            vt.m_nFormat = kColor;
            vt.m_nSampleCount = 1;
            vr::Texture_t tex{&vt, vr::TextureType_Vulkan, vr::ColorSpace_Gamma};
            // A single hand's picture is placed relative to the hand's device where SteamVR tracks it: the compositor
            // then carries the picture with the device's pose for each frame it shows, with no call from here until the
            // next redraw (placing it ourselves on every display frame cost about a watt at 144 Hz, upstream d60e63a).
            // Two hands in one picture, or a hand without a device pose: placed absolute.
            {
                const int s1 = mask == 2 ? 1 : 0;
                if (mask != 3 && carried_dev[s1]) {
                    const Pose to_dev = inverse(now_dev[s1]);
                    Quad rel{transform(to_dev, q.c), rotate(to_dev.orientation, q.x), rotate(to_dev.orientation, q.y),
                             rotate(to_dev.orientation, q.z), q.width};
                    vr::HmdMatrix34_t m = to_hmd(rel);
                    vr::VROverlay()->SetOverlayTransformTrackedDeviceRelative(ov[o], dev_index[s1], &m);
                    attached[o] = dev_index[s1];
                } else {
                    vr::HmdMatrix34_t m = to_hmd(q);
                    vr::VROverlay()->SetOverlayTransformAbsolute(ov[o], vr::TrackingUniverseRawAndUncalibrated, &m);
                    attached[o] = vr::k_unTrackedDeviceIndexInvalid;
                }
            }
            vr::VROverlay()->SetOverlayTexture(ov[o], &tex);
            if (!shown[o]) {
                set_alpha(o, alpha[o]);
                vr::VROverlay()->ShowOverlay(ov[o]);
            }
            shown[o] = true;
        }
        ++frames;
        if (Clock::now() - last_report > std::chrono::seconds(10)) {
            std::printf("fht_handview: %.0f frames/s, %.0f hand packets/s; drew %.0f%% of hand frames (%.0f/s), "
                        "%.2f ms CPU and %s ms GPU each, overlays %.0f cm wide on average; showing %s%s%s\n",
                        frames / 10.0, packets / 10.0, live_frames ? 100.0 * draws / live_frames : 0.0, draws / 10.0,
                        draws ? draw_ms / draws : 0.0,
                        gpu_n ? (std::to_string(gpu_ms / gpu_n).substr(0, 4)).c_str() : "?",
                        draws ? 100.0 * size_sum / draws : 0.0,
                        shown[0] ? (merged ? "both hands in one picture" : "left ") : "",
                        shown[1] ? "right" : "", shown[0] || shown[1] ? "" : "nothing");
            std::fflush(stdout);
            packets = frames = draws = live_frames = 0;
            draw_ms = size_sum = gpu_ms = 0;
            gpu_n = 0;
            last_report = Clock::now();
        }
        // Once per compositor frame.
        if (vr::VROverlay()->WaitFrameSync(100) != vr::VROverlayError_None)
            std::this_thread::sleep_for(std::chrono::milliseconds(11));
    }
}
