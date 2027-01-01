// fht_handview: draws your hands in SteamVR, as floating overlays at the hands. Each hand is one overlay placed at the
// hand and turned to face you, showing a left/right picture drawn for each eye, so the hand sits at its real depth.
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
//   --look passthrough  your own hands: the tracking cameras' picture of them, no model (tools/hand_photo_view.h)
//
// Also draws the surface keyboard (surface_keyboard = 1 in the tracker's handtracking.conf) where the tracker placed it
// on the desk, as a flat overlay with the keys (tools/keyboard_image.h); the key just typed lights up. With the surface
// touchpad on too, the touchpad section beside or below the keys.
//
//   fht_handview [--show hand|skeleton|both] [--look ghost|solid|capsules|passthrough] [--color RRGGBB] [--edge-color RRGGBB]
//                [--when always|dashboard]
//                [--width 0.30] [--border]
//
// Runs on the machine whose SteamVR draws what you see (the Frame), next to its fht driver, which sends the hands with
// `debug_skeleton = 1` in driver.txt. Everything is drawn on the GPU (Vulkan), 4x MSAA, depth: the hand mesh fitted to
// the joints on the CPU (tools/hand_skin.h), or instanced capsules (a sphere split at its equator, stretched between
// two ends). To save power each overlay is only as big as its hand (--width is the most), and a hand is only drawn
// again when it or your head has moved.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include <openvr.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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
#include "fht/keyboard_view.h"
#include "fht/math.h"
#include "file_watch.h"
#include "hand_photo_view.h"
#include "hand_skin.h"
#define STB_TRUETYPE_IMPLEMENTATION
#include "key_sound.h"
#include "keyboard_effects.h"
#include "keyboard_image.h"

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

// A picture drawn on the CPU, shown as an overlay texture and replaced in place when it changes. (SetOverlayRaw did
// this before, but on the Frame it stopped updating after a while of key presses: the keys no longer lit up.)
struct CpuTexture {
    Image im;
    VkBuffer staging = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
    bool filled = false;
};

bool make_cpu_texture(Vk& v, CpuTexture& t, uint32_t w, uint32_t h, std::string& err) {
    t.w = w;
    t.h = h;
    if (!make_image(v, t.im, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT, w, h, err))
        return false;
    if (!make_buffer(v, t.staging, t.mapped, VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, err)) return false;
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = v.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (v.AllocateCommandBuffers(v.device, &cai, &t.cmd) != VK_SUCCESS) { err = "command buffer failed"; return false; }
    return true;
}

// Copies `rgba` (w x h, row 0 first) into the texture and leaves it ready for the compositor to read. `changed`: what of it
// differs from the last one copied into this texture; only that is.
void fill_cpu_texture(Vk& v, CpuTexture& t, const std::vector<uint8_t>& rgba, keyboardview::KeyboardPainter::Rect changed) {
    if (!t.filled) changed = {0, 0, static_cast<int>(t.w), static_cast<int>(t.h)};
    if (changed.empty()) return;
    for (int y = changed.y0; y < changed.y1; ++y) {
        const size_t at = (size_t(y) * t.w + changed.x0) * 4;
        std::memcpy(static_cast<uint8_t*>(t.mapped) + at, rgba.data() + at, size_t(changed.x1 - changed.x0) * 4);
    }
    v.ResetCommandBuffer(t.cmd, 0);
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    v.BeginCommandBuffer(t.cmd, &cbi);
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.im.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = t.filled ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = t.filled ? VK_ACCESS_TRANSFER_READ_BIT : 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    v.CmdPipelineBarrier(t.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &b);
    VkBufferImageCopy r{};
    r.bufferOffset = (VkDeviceSize(changed.y0) * t.w + changed.x0) * 4;
    r.bufferRowLength = t.w;
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageOffset = {changed.x0, changed.y0, 0};
    r.imageExtent = {static_cast<uint32_t>(changed.x1 - changed.x0), static_cast<uint32_t>(changed.y1 - changed.y0), 1};
    v.CmdCopyBufferToImage(t.cmd, t.staging, t.im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;  // as the hand pictures hand theirs over
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    v.CmdPipelineBarrier(t.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &b);
    v.EndCommandBuffer(t.cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &t.cmd;
    v.QueueSubmit(v.queue, 1, &si, VK_NULL_HANDLE);
    v.QueueWaitIdle(v.queue);  // at most 30 times a second (a trail or a key effect), mostly only a few keys of it
    t.filled = true;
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
// Each eye's picture is square. The overlay is sized to its hand: picture sizes from half of --width up to all of it,
// at the same pixels per meter (512 per eye at the full width).
constexpr uint32_t kEyeMax = 512;
constexpr int kSizes = 4;
constexpr uint32_t kEyeSizes[kSizes] = {256, 336, 408, 512};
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
    hand_photo_view::Gpu* photo_p = nullptr;  // passthrough: the hand now and in the pictures, after the bones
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
    std::vector<uint32_t> triangles;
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
    VkPipeline photo = VK_NULL_HANDLE;  // passthrough: the camera's picture
    VkBuffer photo_index = VK_NULL_HANDLE;
    VkBuffer verts = VK_NULL_HANDLE;
    uint32_t vert_count = 0;
    VkDescriptorSetLayout tex_layout = VK_NULL_HANDLE, bones_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    Image white;  // for parts without a texture
    VkDescriptorSet white_set = VK_NULL_HANDLE;
};

// What a slot's uniform buffer holds: the bones, then (passthrough) the hand's joints and the pictures' cameras.
constexpr VkDeviceSize kBoneBytes = 52 * 64, kUniformBytes = kBoneBytes + sizeof(hand_photo_view::Gpu);

// Passthrough: the newest pictures of one hand as a texture. A few in turn, so the GPU can still be drawing with one while
// the next is filled.
struct PhotoTexture {
    Image im;
    VkBuffer staging = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkFence user = VK_NULL_HANDLE;  // the slot last drawn with it
    bool fresh = false;             // filled, not on the GPU yet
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
    VkShaderModule pvs = module(kPhotoVert, sizeof(kPhotoVert)), pfs = module(kPhotoFrag, sizeof(kPhotoFrag));
    if (!cvs || !cfs || !mvs || !mfs || !pvs || !pfs) { err = "shader modules failed"; return false; }
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, kPushBytes};
    // Set 0: a texture for the mesh's fragment shader. Set 1: the bones for its vertex shader (and the pictures' cameras).
    VkDescriptorSetLayoutBinding tb{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutBinding bb{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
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
        bool no_verts = false;  // the vertex shader makes them up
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
        vin.vertexBindingDescriptionCount = ps.no_verts ? 0 : ps.mesh ? 1 : 2;
        vin.pVertexBindingDescriptions = ps.mesh ? &mbind : cbind;
        vin.vertexAttributeDescriptionCount = ps.no_verts ? 0 : ps.mesh ? 6 : 5;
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
        !make_pipe({mvs, mfs, true, true, false, true, true}, r.mesh_color) ||
        !make_pipe({pvs, pfs, true, false, false, true, true, true}, r.photo)) {
        err = "pipeline failed";
        return false;
    }

    std::vector<Vert> mesh = capsule_mesh();
    void* p = nullptr;
    if (!make_buffer(v, r.verts, p, mesh.size() * sizeof(Vert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, err)) return false;
    std::memcpy(p, mesh.data(), mesh.size() * sizeof(Vert));
    r.vert_count = static_cast<uint32_t>(mesh.size());
    std::vector<uint16_t> grid;
    for (int y = 0; y < hand_photo_view::kCells; ++y)
        for (int x = 0; x < hand_photo_view::kCells; ++x) {
            const int row = hand_photo_view::kCells + 1, i = y * row + x;
            for (int k : {i, i + 1, i + row, i + row, i + 1, i + row + 1}) grid.push_back(static_cast<uint16_t>(k));
        }
    if (!make_buffer(v, r.photo_index, p, grid.size() * 2, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, err)) return false;
    std::memcpy(p, grid.data(), grid.size() * 2);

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

bool make_slot(Vk& v, Renderer& r, Slot& s, uint32_t eye, std::string& err) {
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
    if (!make_buffer(v, s.bones, p, kUniformBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, err)) return false;
    s.bones_p = static_cast<float(*)[16]>(p);
    s.photo_p = reinterpret_cast<hand_photo_view::Gpu*>(static_cast<char*>(p) + kBoneBytes);
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = r.pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &r.bones_layout;
    if (v.AllocateDescriptorSets(v.device, &dai, &s.bones_set) != VK_SUCCESS) { err = "descriptor set failed"; return false; }
    VkDescriptorBufferInfo bi{s.bones, 0, kUniformBytes};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = s.bones_set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &bi;
    v.UpdateDescriptorSets(v.device, 1, &w, 0, nullptr);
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

bool make_photo_texture(Vk& v, Renderer& r, PhotoTexture& t, std::string& err) {
    using namespace hand_photo_view;
    if (!make_image(v, t.im, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT, kAtlasW, kAtlasH, err) ||
        !make_buffer(v, t.staging, t.mapped, VkDeviceSize(kAtlasW) * kAtlasH, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, err))
        return false;
    t.set = texture_set(v, r, t.im);
    return t.set != VK_NULL_HANDLE || (err = "descriptor set failed", false);
}

// Put a hand model on the GPU (both hands), and work out how far it reaches past its bones (for sizing the overlay).
bool upload_model(Vk& v, Renderer& r, const hand_models::Loaded& m, GpuModel& g, std::string& err) {
    g.name = m.name;
    g.triangles = m.index;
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
    // Reach: each vertex's distance from its main bone (joint to the next), the largest 1 in 1000 ignored; the cuff:
    // how far below the wrist the mesh goes (faded parts not counted).
    const hand_skin::Mesh& h = g.mesh[0];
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
    g.margin = std::clamp(d.empty() ? 0.02f : d[d.size() * 999 / 1000], 0.01f, 0.05f) + 0.003f;
    g.cuff = std::clamp(cuff, 0.0f, 0.1f);
    return true;
}

// What one hand's picture holds.
struct Draw {
    const GpuModel* model = nullptr;  // the hand mesh (its bones in the slot), or none
    float color[4] = {};  // mesh color
    float look[4] = {};    // mesh look (mesh.frag params)
    float edge[4] = {};    // ghost outline color, and how far the outline turns to it
    int side = 0;          // 0 left, 1 right
    uint32_t under = 0;    // capsules drawn with depth testing (the capsule hand)
    uint32_t count = 0;    // all capsules; the rest are markers
    bool on_top = false;   // markers drawn over the hand
    PhotoTexture* photo = nullptr;  // passthrough: this picture instead of a mesh (look: x = how far past the hand,
                                    // y = how much of that fades out, in m)
};

// Draw one hand's picture, both eyes.
void render(Vk& v, Renderer& r, Slot& s, const std::array<float, 16> vp[2], const Vec3 eyes[2], const Draw& d) {
    v.ResetCommandBuffer(s.cmd, 0);
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    v.BeginCommandBuffer(s.cmd, &cbi);
    if (s.timer) {
        v.CmdResetQueryPool(s.cmd, s.timer, 0, 2);
        v.CmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.timer, 0);
    }
    if (d.photo && d.photo->fresh) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = d.photo->im.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        v.CmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {hand_photo_view::kAtlasW, hand_photo_view::kAtlasH, 1};
        v.CmdCopyBufferToImage(s.cmd, d.photo->staging, d.photo->im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        v.CmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
        d.photo->fresh = false;
    }
    if (d.photo) d.photo->user = s.fence;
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
        if (d.photo) {
            VkDescriptorSet ds[2] = {d.photo->set, s.bones_set};
            v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 2, ds, 0, nullptr);
            v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.photo);
            v.CmdBindIndexBuffer(s.cmd, r.photo_index, 0, VK_INDEX_TYPE_UINT16);
            v.CmdDrawIndexed(s.cmd, hand_photo_view::kCells * hand_photo_view::kCells * 6, 1, 0, 0, 0);
        } else if (d.model) {
            const GpuModel& gm = *d.model;
            VkDeviceSize off = 0;
            v.CmdBindVertexBuffers(s.cmd, 0, 1, &gm.verts[d.side], &off);
            v.CmdBindIndexBuffer(s.cmd, gm.index, 0, VK_INDEX_TYPE_UINT32);
            v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 1, 1, &s.bones_set, 0, nullptr);
            v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &r.white_set, 0, nullptr);
            v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.mesh_depth);
            for (const auto& part : gm.parts) v.CmdDrawIndexed(s.cmd, part.count, 1, part.first, 0, 0);
            v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.mesh_color);
            // Each part with its texture, color (times the chosen tint) and glow (the solid look; the ghost keeps its
            // outline color there).
            for (const auto& part : gm.parts) {
                VkDescriptorSet ts = part.texture >= 0 && size_t(part.texture) < gm.sets.size() ? gm.sets[part.texture] : r.white_set;
                v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &ts, 0, nullptr);
                float pp[12];
                for (int k = 0; k < 3; ++k) pp[k] = d.color[k] * (d.look[2] > 0.5f ? part.color[k] : 1.0f);
                pp[3] = d.color[3];
                std::memcpy(pp + 4, d.look, 16);
                std::memcpy(pp + 8, d.edge, 16);
                if (d.look[2] > 0.5f)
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

// The square the hand needs on its overlay's plane (through c, facing z), as seen from both eyes: its center (moved
// within the plane) and width. The joints plus a point down the wrist (the mesh fades out there), with room for the
// flesh around the joints.
void fit_quad(const debugview::HandPacket& hp, const Vec3 eyes[2], Quad& q, float margin_m = 0.022f, float cuff_m = 0.03f) {
    Vec3 J[26];
    for (int j = 0; j < 26; ++j) J[j] = v3(hp.joints[j]);
    const Vec3 fwd = normalize(J[12] - J[1], {0, 1, 0});
    const float k = std::clamp(length(J[12] - J[1]) / 0.090f, 0.7f, 1.4f);
    Vec3 pts[27];
    std::copy(J, J + 26, pts);
    pts[26] = J[1] - fwd * (cuff_m * k);
    float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
    for (int e = 0; e < 2; ++e)
        for (const Vec3& p : pts) {
            Vec3 d = p - eyes[e];
            float dz = dot(d, q.z);
            if (dz > -1e-3f) continue;  // behind the eye (can't happen with a hand in view)
            Vec3 on = eyes[e] + d * (dot(q.c - eyes[e], q.z) / dz) - q.c;
            float a[2] = {dot(on, q.x), dot(on, q.y)};
            for (int i = 0; i < 2; ++i) lo[i] = std::min(lo[i], a[i]), hi[i] = std::max(hi[i], a[i]);
        }
    const float margin = margin_m * k;
    q.c = q.c + q.x * ((lo[0] + hi[0]) / 2) + q.y * ((lo[1] + hi[1]) / 2);
    q.width = std::max(hi[0] - lo[0], hi[1] - lo[1]) + 2 * margin;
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
    std::string look = "ghost", when = "auto";  // look: ghost | solid | capsules | textured | passthrough
    std::string model = "generic";               // a built-in model's name, or a .glb's (custom)
    std::string model_name = "ghost";            // as hand_model says
    std::string fit = "auto";                    // auto | skeleton | joints (hand_model_fit)
    float palm_mm = 8;                           // hand_model_palm_mm: joint-fitted hands' palm lift
    float finger_width = 1;                      // hand_model_finger_width / 100: their fingers' thickness
    float ghost_body = 0.10f, ghost_edge = 0.85f;  // hand_ghost_body, hand_ghost_edge: how see-through
    float photo_brightness = 1, photo_area_m = 0.010f;  // hand_passthrough_brightness, hand_passthrough_area_mm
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
    if (model == "ghost" || model == "solid" || model == "capsules" || model == "passthrough") st.look = model;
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
    st.photo_brightness = std::clamp(static_cast<float>(cfg.get_double("hand_passthrough_brightness", 100)), 30.0f, 300.0f) / 100;
    st.photo_area_m = std::clamp(static_cast<float>(cfg.get_double("hand_passthrough_area_mm", 10)), 0.0f, 250.0f) / 1000;
    // Ghost: a pale blue glass. Solid and capsules: the Frame controllers' dark gray, a touch lighter so it reads.
    // Textured: the texture as it is (white tint).
    const float ghost[3] = {0.55f, 0.78f, 1.0f}, gray[3] = {0.19f, 0.195f, 0.20f}, white[3] = {1, 1, 1};
    std::memcpy(st.color, st.look == "ghost" ? ghost : st.look == "textured" || st.look == "passthrough" ? white : gray, sizeof(st.color));
    float c[3];
    if (o.color_set) std::memcpy(st.color, o.color, sizeof(c));
    else if (parse_color(cfg.get_string("hand_color", "auto"), c)) std::memcpy(st.color, c, sizeof(c));
    if (o.edge_set) std::memcpy(st.edge, o.edge, sizeof(c)), st.edge_set = true;
    else if (parse_color(cfg.get_string("hand_edge_color", "auto"), c)) std::memcpy(st.edge, c, sizeof(c)), st.edge_set = true;
    return st;
}

// keyboard_effect = ripple: the keyboard's picture with rings on it, drawn on the GPU into one of two pictures in turn (so
// SteamVR can still be reading the other). Made when first needed, again when the keyboard's size changes.
struct RippleView {
    VkRenderPass pass = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    struct Out {
        Image im;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };
    struct Size {  // as many as the keyboard has sizes
        uint32_t w = 0, h = 0;
        VkImage of = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        Out out[2];
        int next = 0;
    };
    std::vector<Size> sizes;
    bool failed = false;
};

bool make_ripple(Vk& v, Renderer& r, RippleView& rv, std::string& err) {
    VkAttachmentDescription at{};
    at.format = kColor;
    at.samples = VK_SAMPLE_COUNT_1_BIT;
    at.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;  // every pixel is drawn
    at.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    at.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    at.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    at.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    at.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1;
    sp.pColorAttachments = &ref;
    VkSubpassDependency dep[2]{};
    dep[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dep[0].srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    dep[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dep[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    dep[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &at;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sp;
    rpi.dependencyCount = 2;
    rpi.pDependencies = dep;
    if (v.CreateRenderPass(v.device, &rpi, nullptr, &rv.pass) != VK_SUCCESS) { err = "render pass failed"; return false; }
    VkPipelineShaderStageCreateInfo st[2]{};
    const std::pair<const uint32_t*, size_t> code[2] = {{kRippleVert, sizeof(kRippleVert)}, {kRippleFrag, sizeof(kRippleFrag)}};
    for (int i = 0; i < 2; ++i) {
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = code[i].second;
        si.pCode = code[i].first;
        st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
        st[i].pName = "main";
        if (v.CreateShaderModule(v.device, &si, nullptr, &st[i].module) != VK_SUCCESS) { err = "shader modules failed"; return false; }
    }
    VkPipelineVertexInputStateCreateInfo vin{};
    vin.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = vps.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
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
    gp.stageCount = 2;
    gp.pStages = st;
    gp.pVertexInputState = &vin;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = r.layout;
    gp.renderPass = rv.pass;
    if (v.CreateGraphicsPipelines(v.device, VK_NULL_HANDLE, 1, &gp, nullptr, &rv.pipe) != VK_SUCCESS) { err = "pipeline failed"; return false; }
    return true;
}

bool make_ripple_size(Vk& v, Renderer& r, RippleView& rv, const CpuTexture& of, RippleView::Size& s, std::string& err) {
    s.w = of.w, s.h = of.h, s.of = of.im.image;
    s.set = texture_set(v, r, of.im);
    if (!s.set) { err = "descriptor set failed"; return false; }
    for (RippleView::Out& o : s.out) {
        if (!make_image(v, o.im, kColor, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT, s.w, s.h, err))
            return false;
        VkFramebufferCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fi.renderPass = rv.pass;
        fi.attachmentCount = 1;
        fi.pAttachments = &o.im.view;
        fi.width = s.w;
        fi.height = s.h;
        fi.layers = 1;
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = v.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (v.CreateFramebuffer(v.device, &fi, nullptr, &o.fb) != VK_SUCCESS || v.AllocateCommandBuffers(v.device, &cai, &o.cmd) != VK_SUCCESS ||
            v.CreateFence(v.device, &fci, nullptr, &o.fence) != VK_SUCCESS) {
            err = "framebuffer failed";
            return false;
        }
    }
    return true;
}

// The keyboard's picture `t` with the rings on it, ready for SteamVR to read; nullptr if the GPU still has the last ones, or it
// can't be done here (rv.failed).
const Image* draw_ripple(Vk& v, Renderer& r, RippleView& rv, CpuTexture& t, const std::vector<keyboardview::KeyEffects::Ring>& rings,
                         const keyboardview::Extent& e, const keyboardview::Theme& theme, std::string& err) {
    using namespace keyboardview;
    if (rv.failed || !t.filled) return nullptr;
    if (!rv.pipe && !make_ripple(v, r, rv, err)) { rv.failed = true; return nullptr; }
    RippleView::Size* s = nullptr;
    for (RippleView::Size& q : rv.sizes)
        if (q.of == t.im.image) s = &q;
    if (!s) {
        RippleView::Size q;
        if (!make_ripple_size(v, r, rv, t, q, err)) { rv.failed = true; return nullptr; }
        rv.sizes.push_back(q);
        s = &rv.sizes.back();
    }
    RippleView::Out& o = s->out[s->next];
    if (v.WaitForFences(v.device, 1, &o.fence, VK_TRUE, 0) != VK_SUCCESS) return nullptr;
    s->next ^= 1;

    struct Push {
        uint32_t ring[KeyEffects::kRings][2];
        float color[4], map[4];
    } pc{};
    static_assert(sizeof(Push) == kPushBytes, "ripple.frag's push constants");
    const float w = e.x1 - e.x0, h = e.y1 - e.y0;
    auto unorm = [](float a, float b) {
        auto u = [](float x) { return static_cast<uint32_t>(std::lround(std::clamp(x, 0.0f, 1.0f) * 65535)); };
        return u(a) | u(b) << 16;
    };
    const size_t n = std::min(rings.size(), KeyEffects::kRings);
    for (size_t i = 0; i < n; ++i) {
        pc.ring[i][0] = unorm((rings[i].x - e.x0) / w, (rings[i].y - e.y0) / h);
        pc.ring[i][1] = unorm(rings[i].radius / 100, rings[i].strength);
    }
    const bool light = brightness(theme.key) > 170 && !theme.glass;
    const Rgb c = light ? theme.accent : mix(theme.accent, {255, 255, 255}, 0.45f);
    pc.color[0] = c.r / 255.0f, pc.color[1] = c.g / 255.0f, pc.color[2] = c.b / 255.0f, pc.color[3] = light ? 1.0f : 0.0f;
    pc.map[0] = 1 / kPxPerMm, pc.map[1] = w, pc.map[2] = h, pc.map[3] = static_cast<float>(n);

    v.ResetFences(v.device, 1, &o.fence);
    v.ResetCommandBuffer(o.cmd, 0);
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    v.BeginCommandBuffer(o.cmd, &cbi);
    // The keyboard's own picture: to be read by the shader, then back to how fill_cpu_texture leaves it.
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.im.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    v.CmdPipelineBarrier(o.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rv.pass;
    rbi.framebuffer = o.fb;
    rbi.renderArea.extent = {s->w, s->h};
    v.CmdBeginRenderPass(o.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0, 0, static_cast<float>(s->w), static_cast<float>(s->h), 0, 1};
    VkRect2D sc{{0, 0}, {s->w, s->h}};
    v.CmdSetViewport(o.cmd, 0, 1, &vp);
    v.CmdSetScissor(o.cmd, 0, 1, &sc);
    v.CmdBindPipeline(o.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rv.pipe);
    v.CmdBindDescriptorSets(o.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &s->set, 0, nullptr);
    v.CmdPushConstants(o.cmd, r.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, kPushBytes, &pc);
    v.CmdDraw(o.cmd, 3, 1, 0, 0);
    v.CmdEndRenderPass(o.cmd);
    std::swap(b.oldLayout, b.newLayout);
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    v.CmdPipelineBarrier(o.cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    v.EndCommandBuffer(o.cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &o.cmd;
    v.QueueSubmit(v.queue, 1, &si, o.fence);
    return &o.im;
}

// The surface keyboard's look: driver.txt's keyboard_* settings.
struct KeyboardLook {
    keyboardview::Look look;
    float idle_opacity = 0.35f;  // keyboard_idle_opacity: with no hand near it, of its usual opacity (1 = no fading)
    keyboardview::Effect effect = keyboardview::Effect::Off;  // keyboard_effect
    float trail_ms = 800;        // keyboard_trail_ms: how long a swiping finger's trail lasts (0 = none)
    std::string sound = "light";
    float volume = 0.4f;
};

KeyboardLook resolve_keyboard(Config& cfg) {
    KeyboardLook k;
    keyboardview::Theme& t = k.look.theme;
    t = keyboardview::find_theme(cfg.get_string("keyboard_theme", "steam"));
    auto color = [&](const char* key, keyboardview::Rgb& into) {
        float c[3];
        if (!parse_color(cfg.get_string(key, "auto"), c)) return false;
        auto b = [](float v) { return static_cast<uint8_t>(std::lround(v * 255)); };
        into = {b(c[0]), b(c[1]), b(c[2])};
        return true;
    };
    if (color("keyboard_key_color", t.key)) t.pattern = keyboardview::Pattern::None, t.glass = false, t.mod = {uint8_t(t.key.r * 0.7f), uint8_t(t.key.g * 0.7f), uint8_t(t.key.b * 0.7f)};
    if (keyboardview::Rgb accent; color("keyboard_accent_color", accent)) t = keyboardview::with_accent(t, accent);
    color("keyboard_text_color", t.text);
    if (color("keyboard_panel_color", t.panel)) t.pad = t.mod;
    auto percent = [&](const char* key, int def, int lo, int hi) { return std::clamp(cfg.get_int(key, def), lo, hi) / 100.0f; };
    k.look.opacity = percent("keyboard_opacity", 80, 10, 100);
    k.idle_opacity = percent("keyboard_idle_opacity", 35, 0, 100);
    k.look.radius = keyboardview::shape_radius(cfg.get_string("keyboard_key_shape", "auto"), t);
    std::string outline = cfg.get_string("keyboard_outline", "auto");
    if (outline == "1" && !t.outline) t.outline = true, t.line = t.sub;
    if (outline == "0") t.outline = false;
    k.look.label_size = percent("keyboard_label_size", 100, 60, 150);
    k.effect = keyboardview::find_effect(cfg.get_string("keyboard_effect", "off"));
    k.trail_ms = static_cast<float>(std::clamp(cfg.get_int("keyboard_trail_ms", 800), 0, 1000));
    k.sound = cfg.get_string("keyboard_sound", "light");
    k.volume = percent("keyboard_volume", 40, 0, 100);
    return k;
}

// The label font: Inter, from the settings page's files (installed next to bin/, or in the build folder).
std::vector<uint8_t> keyboard_font() {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::read_symlink("/proc/self/exe", ec).parent_path();
    for (const char* f : {"../share/fht_settings/fonts/Inter-Medium.ttf", "fht_settings_assets/fonts/Inter-Medium.ttf"}) {
        std::ifstream in(dir / f, std::ios::binary);
        if (in) return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }
    return {};
}

volatile std::sig_atomic_t g_stop = 0;  // SIGTERM (the driver), SIGINT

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
            std::printf("usage: fht_handview [--show hand|skeleton|both] [--look ghost|solid|capsules|passthrough] [--color RRGGBB] "
                        "[--edge-color RRGGBB] [--when auto|dashboard|always] [--width meters] [--border]\n"
                        "Without options it follows driver.txt (hand_model, hand_color, hand_edge_color, "
                        "hand_model_when, debug_skeleton).\n");
            return 2;
        }
    }
    if (!ov_cli.look.empty() && ov_cli.look != "ghost" && ov_cli.look != "solid" && ov_cli.look != "capsules" &&
        ov_cli.look != "passthrough" &&
        hand_models::find(ov_cli.look.c_str()) <= 0) {
        std::fprintf(stderr, "fht_handview: --look is ghost, solid, capsules, passthrough, glove or glove_slim\n");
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
                if (!make_slot(vk, rd, sl, kEyeSizes[z], err)) {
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
        vr::VROverlay()->SetOverlayWidthInMeters(ov[s], width);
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

    // Passthrough: the tracker's pictures of the hands (common/hand_photo.h). Asked for only while they're drawn.
    handphoto::Shared* photo_shared = nullptr;
    bool photo_failed = false, photo_told[2] = {false, false};
    hand_photo_view::PhotoHand photo[2];
    constexpr int kPhotoTextures = 4;
    PhotoTexture photo_tex[2][kPhotoTextures];
    int photo_i[2] = {0, 0};
    bool photo_new[2] = {false, false}, photo_drawn[2] = {false, false};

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
    const auto began = Clock::now();
    auto seconds = [&](Clock::time_point t) { return std::chrono::duration<double>(t - began).count(); };
    describe(st);
    UdpSocket state_tx;
    const bool state_tx_ok = state_tx.connect("127.0.0.1", debugview::kStatePort, err);
    // The surface keyboard, when the tracker has one placed: a flat overlay on the desk, its picture drawn on the CPU
    // and uploaded only when the lit key or Shift changes.
    UdpSocket kb_rx;
    if (!kb_rx.bind(keyboardview::kPort, err))
        std::fprintf(stderr, "fht_handview: no surface keyboard view (UDP %u: %s)\n", keyboardview::kPort, err.c_str());
    keyboardview::Packet kb{};
    vr::VROverlayHandle_t kb_ov = vr::k_ulOverlayHandleInvalid;
    keyboardview::KeyboardPainter kb_painter;
    keyboardview::KeySound kb_sound;
    KeyboardLook kb_look = resolve_keyboard(cfg);
    kb_painter.set_look(kb_look.look);
    keyboardview::KeyEffects kb_fx;
    kb_fx.set(kb_look.effect);
    RippleView kb_ripple;
    std::vector<keyboardview::Tint> kb_drawn_tints;
    bool kb_ripple_on = false;  // the overlay shows the picture with rings
    Clock::time_point kb_ripple_at{};
    kb_sound.set(kb_look.sound, kb_look.volume);
    float kb_alpha = 1;  // fades in when placed, and back while no hand is near
    bool kb_appearing = false;
    Clock::time_point kb_near{}, kb_alpha_at{};
    int kb_drawn_lit = -1, kb_last = 0;  // the key typed last, as keyboardview::Drawn::id
    auto small_key = [](const keyboardview::Packet& p) {  // the touchpad's hand types on the small keyboard
        return (p.touchpad & 130) == 130 ? keyboardview::kOnSmall : 0;
    };
    keyboardview::Packet kb_trail{};  // the last one with a swiped word's trail
    Clock::time_point kb_trail_at{}, kb_drawn_at{};
    bool kb_trail_new = false, kb_drawn_trail = false;
    bool kb_drawn_shift = false, kb_drawn_caps = false, kb_shown = false, kb_warned = false;
    uint16_t kb_drawn_pad = 0;
    uint8_t kb_drawn_state = 0;
    char kb_drawn_words[keyboardview::kSuggestions][keyboardview::kWordBytes] = {};
    CpuTexture kb_texs[5];  // one per size of picture (no touchpad, or where it is), made when first needed
    keyboardview::Extent kb_ext{-1, -1, -1, -1};
    Vec3 kb_at, kb_at_x, kb_at_y;  // where it's shown
    std::chrono::steady_clock::time_point kb_got{}, kb_lit_until{};
    bool sent_dash = false, sent_game = false;
    Clock::time_point state_sent{};
    auto last_cfg_check = Clock::now();
    FileWatch cfg_watch(driver_settings_path());
    cfg.reload_if_changed();  // changed between reading it and watching it

    debugview::HandPacket last[2], drawn[2], cur[2];
    // Each hand is drawn where SteamVR predicts its device for this frame's display time (as games get it), carried
    // from the driver's last packet. Without this the hand moved at the driver's update rate, not the display's: a
    // doubled step every few frames when the two differ (18 a second at a 72 Hz display), and no smaller moves than
    // the redraw threshold.
    vr::TrackedDeviceIndex_t dev_index[2] = {vr::k_unTrackedDeviceIndexInvalid, vr::k_unTrackedDeviceIndexInvalid};
    Clock::time_point dev_lookup{};
    Pose drawn_dev[2];       // the hand's device pose (this frame's prediction) when its picture was drawn
    Quad drawn_quad[2]{};    // where that picture's quad was
    vr::TrackedDeviceIndex_t attached[2] = {vr::k_unTrackedDeviceIndexInvalid, vr::k_unTrackedDeviceIndexInvalid};
    std::vector<vr::TrackedDevicePose_t> poses(vr::k_unMaxTrackedDeviceCount);
    Vec3 drawn_eyes[2][2] = {};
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
    float overlay_width[2] = {width, width};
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
    auto leave = [&] {
        vk.DeviceWaitIdle(vk.device);
        handphoto::remove(photo_shared, handphoto::path());
        vr::VR_Shutdown();
        return 0;
    };
    std::signal(SIGTERM, [](int) { g_stop = 1; });
    std::signal(SIGINT, [](int) { g_stop = 1; });
    auto size_width = [&](int z) { return width * kEyeSizes[z] / kEyeMax; };

    for (;;) {
        if (g_stop) return leave();
        // Quit when SteamVR does.
        vr::VREvent_t ev;
        while (vr::VRSystem()->PollNextEvent(&ev, sizeof(ev)))
            if (ev.eventType == vr::VREvent_Quit) {
                vr::VRSystem()->AcknowledgeQuit_Exiting();
                return leave();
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

        // Surface keyboard: latest packet; a new key press lights its key for a quarter second.
        {
            keyboardview::Packet kp;
            bool moved = false;
            for (int n; (n = kb_rx.recv(&kp, sizeof(kp), 0)) > 0;) {
                if (n != static_cast<int>(sizeof(kp)) || kp.magic != keyboardview::kMagic || kp.version != keyboardview::kVersion)
                    continue;
                if (kp.typed != kb.typed && kp.last_vk && kb_shown) {
                    kb_lit_until = Clock::now() + std::chrono::milliseconds(250);
                    kb_last = kp.last_vk + (kp.last_vk < keyboardview::kDash ? small_key(kp) : 0);
                    if (!kp.trail_n) kb_fx.press(kb_last, seconds(Clock::now()), kp.touchpad);
                    kb_sound.play(kp.last_vk == 32 || kp.last_vk == 13 || kp.last_vk == 8);
                }
                if (kp.hands || (kp.touchpad & 2) || (kp.state & 2)) kb_near = Clock::now();
                if (kp.trail_n && kp.trail_n <= keyboardview::kTrail && kb_look.trail_ms > 0)
                    kb_trail = kp, kb_trail_at = Clock::now(), kb_trail_new = true;
                moved = moved || std::memcmp(kp.origin, kb.origin, sizeof(float) * 12) != 0 || !kb_shown;
                kb = kp;
                kb_got = Clock::now();
            }
            bool want = kb.placed && Clock::now() - kb_got < std::chrono::seconds(3);
            if (want && kb_ov == vr::k_ulOverlayHandleInvalid) {
                if (vr::VROverlay()->CreateOverlay("fht.handview.keyboard", "FHT surface keyboard", &kb_ov) ==
                    vr::VROverlayError_None) {
                    vr::VROverlay()->SetOverlaySortOrder(kb_ov, 90);  // under the hands
                    if (!kb_painter.load_font(keyboard_font()))
                        std::fprintf(stderr, "fht_handview: keyboard font not found (Inter, with the settings page): no letters\n");
                } else {
                    kb_ov = vr::k_ulOverlayHandleInvalid;
                    want = false;
                }
            }
            // Its picture's size follows the touchpad's place.
            CpuTexture& kb_tex = kb_texs[kb.touchpad & 1 ? 1 + static_cast<int>(keyboardview::home_of(kb.touchpad)) : 0];
            if (want) {
                const keyboardview::Extent e = keyboardview::extent_of(kb.touchpad);
                if (!kb_tex.cmd && !make_cpu_texture(vk, kb_tex, static_cast<uint32_t>(e.w()), static_cast<uint32_t>(e.h()), err)) {
                    if (!kb_warned) std::fprintf(stderr, "fht_handview: no keyboard picture (%s)\n", err.c_str());
                    kb_warned = true;
                    want = false;
                } else if (e != kb_ext) {
                    kb_ext = e;
                    vr::VROverlay()->SetOverlayWidthInMeters(kb_ov, e.width_m());
                    moved = true;
                }
            }
            if (want) {
                const int lit = Clock::now() < kb_lit_until ? kb_last : kb.held_vk ? kb.held_vk + small_key(kb) : 0;
                // Fades in over 0.4 s when it's placed, back a few seconds after the hands leave, and is there again at
                // once when they return.
                const float dt = std::min(0.1f, std::chrono::duration<float>(Clock::now() - kb_alpha_at).count());
                kb_alpha_at = Clock::now();
                {
                    const auto t = kb_alpha_at;
                    const float to = !kb_shown || t - kb_near < std::chrono::seconds(4) ? 1.0f : kb_look.idle_opacity;
                    if (!kb_shown) kb_near = t, kb_alpha = -1, kb_appearing = true;  // set it below
                    const float a = kb_alpha < 0 ? 0.0f
                                    : to > kb_alpha ? std::min(to, kb_alpha + dt * (kb_appearing ? 2.5f : 6.0f))
                                                    : std::max(to, kb_alpha - dt * 0.8f);
                    if (a >= to) kb_appearing = false;
                    if (a != kb_alpha) vr::VROverlay()->SetOverlayAlpha(kb_ov, kb_alpha = a);
                }
                // A swiped word's trail: drawn as it grows, then 30 times a second while it fades out behind the finger.
                std::vector<keyboardview::KeyboardPainter::TrailPoint> trail;
                if (kb_trail.trail_n) {
                    const float since = std::chrono::duration<float, std::milli>(Clock::now() - kb_trail_at).count();
                    for (int i = 0; i < kb_trail.trail_n; ++i) {
                        const auto& q = kb_trail.trail[i];
                        const float left = 1 - (q.age_ms + since) / kb_look.trail_ms;
                        trail.push_back({q.x * 0.1f, q.y * 0.1f, std::max(0.0f, left)});
                        if (left <= 0) break;
                    }
                    if (trail[0].left <= 0) trail.clear(), kb_trail.trail_n = 0;
                }
                const bool trail_due = trail.empty() ? kb_drawn_trail : kb_trail_new || Clock::now() - kb_drawn_at > std::chrono::milliseconds(33);
                // What key presses left on it (keyboard_effect), and nothing of that while a finger swipes: that has its trail.
                const double fx_now = seconds(Clock::now());
                kb_fx.update(lit, kb.trail_n > 0, fx_now, kb.touchpad);
                const std::vector<keyboardview::Tint> tints = kb_fx.tints(fx_now);
                const std::vector<keyboardview::KeyEffects::Ring> rings = kb_ripple.failed ? std::vector<keyboardview::KeyEffects::Ring>{} : kb_fx.rings(fx_now);
                const bool tints_due = tints != kb_drawn_tints && (tints.empty() || Clock::now() - kb_drawn_at > std::chrono::milliseconds(33));
                auto show_picture = [&](const Image& im) {
                    vr::VRVulkanTextureData_t vt{};
                    vt.m_nImage = reinterpret_cast<uint64_t>(im.image);
                    vt.m_pDevice = reinterpret_cast<VkDevice_T*>(vk.device);
                    vt.m_pPhysicalDevice = reinterpret_cast<VkPhysicalDevice_T*>(vk.phys);
                    vt.m_pInstance = reinterpret_cast<VkInstance_T*>(vk.instance);
                    vt.m_pQueue = reinterpret_cast<VkQueue_T*>(vk.queue);
                    vt.m_nQueueFamilyIndex = vk.family;
                    vt.m_nWidth = kb_tex.w;
                    vt.m_nHeight = kb_tex.h;
                    vt.m_nFormat = VK_FORMAT_R8G8B8A8_UNORM;
                    vt.m_nSampleCount = 1;
                    vr::Texture_t tex{&vt, vr::TextureType_Vulkan, vr::ColorSpace_Gamma};
                    vr::EVROverlayError oe = vr::VROverlay()->SetOverlayTexture(kb_ov, &tex);
                    if (oe != vr::VROverlayError_None && !kb_warned) {
                        std::fprintf(stderr, "fht_handview: keyboard picture not updated (overlay error %d)\n", int(oe));
                        kb_warned = true;
                    }
                };
                bool redrawn = false;
                if (trail_due || tints_due || lit != kb_drawn_lit || (kb.shift != 0) != kb_drawn_shift || (kb.caps != 0) != kb_drawn_caps || kb.touchpad != kb_drawn_pad || kb.state != kb_drawn_state ||
                    std::memcmp(kb.words, kb_drawn_words, sizeof(kb.words)) != 0) {
                    std::vector<std::string> words;
                    for (const auto& w : kb.words)
                        if (w[0]) words.emplace_back(w, strnlen(w, sizeof(w)));
                    const std::vector<uint8_t>& picture = kb_painter.draw(lit, kb.shift != 0, kb.touchpad, kb.caps != 0, trail, words, tints, kb.state);
                    fill_cpu_texture(vk, kb_tex, picture, kb_painter.changed());
                    redrawn = true;
                    kb_drawn_tints = tints;
                    kb_trail_new = false;
                    kb_drawn_trail = !trail.empty();
                    kb_drawn_at = Clock::now();
                    kb_drawn_lit = lit;
                    kb_drawn_shift = kb.shift != 0;
                    kb_drawn_caps = kb.caps != 0;
                    kb_drawn_pad = kb.touchpad;
                    kb_drawn_state = kb.state;
                    std::memcpy(kb_drawn_words, kb.words, sizeof(kb.words));
                }
                // Rings go on a copy of it, on the GPU: the keys aren't drawn again for them.
                if (!rings.empty() && (redrawn || !kb_ripple_on || Clock::now() - kb_ripple_at > std::chrono::milliseconds(21))) {
                    const Image* im = draw_ripple(vk, rd, kb_ripple, kb_tex, rings, kb_ext, kb_look.look.theme, err);
                    if (im) {
                        show_picture(*im);
                        kb_ripple_on = true;
                        kb_ripple_at = Clock::now();
                    } else if (kb_ripple.failed) {
                        std::fprintf(stderr, "fht_handview: keyboard_effect = ripple: %s (no rings)\n", err.c_str());
                    }
                } else if (redrawn || (rings.empty() && kb_ripple_on)) {
                    show_picture(kb_tex.im);
                    kb_ripple_on = false;
                }
                // A corrected height: it glides there. Placed anew or carried by its handle, it's there at once.
                const Vec3 to{kb.origin[0], kb.origin[1], kb.origin[2]}, X{kb.x[0], kb.x[1], kb.x[2]}, Yk{kb.y[0], kb.y[1], kb.y[2]};
                if (!kb_shown || (kb.state & 2) || distance(to, kb_at) > 0.05f || distance(X, kb_at_x) + distance(Yk, kb_at_y) > 1e-5f) kb_at = to;
                kb_at_x = X, kb_at_y = Yk;
                const bool gliding = distance(to, kb_at) > 1e-4f;
                if (moved || gliding) {
                    // Lying on the desk: the picture's x along the keyboard's x, its top away from you, facing up.
                    const Vec3 o = kb_at = kb_at + (to - kb_at) * (1 - std::exp(-dt / 0.12f));
                    Vec3 Y = Yk * -1.0f, Z = cross(X, Y);
                    Vec3 c = o + X * (kb_ext.cx() * 0.001f) + Yk * (kb_ext.cy() * 0.001f);
                    vr::HmdMatrix34_t m{};
                    const Vec3 ax[3] = {X, Y, Z};
                    for (int col = 0; col < 3; ++col) {
                        m.m[0][col] = ax[col].x;
                        m.m[1][col] = ax[col].y;
                        m.m[2][col] = ax[col].z;
                    }
                    m.m[0][3] = c.x;
                    m.m[1][3] = c.y;
                    m.m[2][3] = c.z;
                    vr::VROverlay()->SetOverlayTransformAbsolute(kb_ov, vr::TrackingUniverseRawAndUncalibrated, &m);
                }
                if (!kb_shown) vr::VROverlay()->ShowOverlay(kb_ov);
                kb_shown = true;
            } else if (kb_shown) {
                vr::VROverlay()->HideOverlay(kb_ov);
                kb_shown = false;
            }
            // Open sound keeps the Frame's audio awake: only from when hands come near the keys until a while after.
            kb_sound.run(kb_shown && Clock::now() - kb_near < std::chrono::seconds(10));
        }
        // driver.txt changed (Linux says so at once): new settings, everything drawn again. Started by the driver, quit once there's nothing
        // to show (the driver starts it again when there is).
        if (cfg_watch.changed() || (!cfg_watch.ok() && Clock::now() - last_cfg_check > std::chrono::seconds(1))) {
            last_cfg_check = Clock::now();
            if (cfg.reload_if_changed()) {
                st = resolve(cfg, ov_cli);
                kb_look = resolve_keyboard(cfg);
                kb_painter.set_look(kb_look.look);
                kb_fx.set(kb_look.effect);
                kb_sound.set(kb_look.sound, kb_look.volume);
                kb_drawn_lit = -1;  // draw it again
                have_drawn[0] = have_drawn[1] = false;
                describe(st);
                if (from_driver && !st.hand && !st.skeleton) return leave();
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

        const bool passthrough = allowed && want_hand && st.look == "passthrough" && !photo_failed;
        if (passthrough && !photo_shared) {
            photo_shared = handphoto::map(handphoto::path(), true);
            bool ok = photo_shared != nullptr;
            if (!ok) err = "couldn't make " + handphoto::path();
            for (auto& hand : photo_tex)
                for (auto& t : hand) ok = ok && make_photo_texture(vk, rd, t, err);
            if (!ok) {
                std::fprintf(stderr, "fht_handview: passthrough hands: %s (drawing the ghost hand instead)\n", err.c_str());
                photo_failed = true;
            }
        }
        if (passthrough && photo_shared) {
            photo_shared->around_mm.store(static_cast<uint32_t>(std::lround(st.photo_area_m * 1000)),
                                          std::memory_order_relaxed);
            photo_shared->wanted_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
        }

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

        for (int s = 0; s < 2; ++s) {
            if (!recent[s] || !hmd.bPoseIsValid) {
                have_drawn[s] = was_held[s] = false;
                // Gone: the last picture fades out where it was (hand_model_fade_ms), then the overlay is hidden.
                if (shown[s] && st.fade_ms > 0) {
                    alpha[s] -= dt_ms / st.fade_ms;
                    if (alpha[s] > 0) {
                        set_alpha(s, alpha[s]);
                        continue;
                    }
                }
                if (shown[s]) vr::VROverlay()->HideOverlay(ov[s]);
                shown[s] = false;
                alpha[s] = 0;
                continue;
            }
            // Opacity: fades in when the hand appears (or comes back from a hold); a hand the driver is holding
            // (lost_hand_hold_ms) dims towards hand_model_hold_opacity over the hold, so it reads as not tracked.
            {
                const bool held = last[s].held != 0;
                if (held && !was_held[s]) held_since[s] = draw_at;
                was_held[s] = held;
                float target = 1;
                if (held && st.hold_opacity < 1) {
                    const float span = st.hold_ms > 0 ? float(st.hold_ms) : 1000.0f;
                    const float k = std::clamp(std::chrono::duration<float, std::milli>(draw_at - held_since[s]).count() / span,
                                               0.0f, 1.0f);
                    target = 1 - (1 - st.hold_opacity) * k;
                }
                if (!shown[s]) alpha[s] = 0;
                if (st.fade_ms <= 0 || alpha[s] >= target) alpha[s] = target;  // dimming keeps the hold's own pace
                else alpha[s] = std::min(target, alpha[s] + dt_ms / st.fade_ms);
                if (shown[s]) set_alpha(s, alpha[s]);
            }
            ++live_frames;
            // The hand at this frame's display time: the driver's last packet, moved with SteamVR's prediction of
            // its device. A packet without a device pose, or a device SteamVR has no pose for, is drawn as sent.
            Pose now_dev, pkt_dev;
            bool carried = false;
            const vr::TrackedDeviceIndex_t di = dev_index[s];
            if (di != vr::k_unTrackedDeviceIndexInvalid && poses[di].bPoseIsValid && packet_device(last[s], pkt_dev)) {
                now_dev = from_hmd(poses[di].mDeviceToAbsoluteTracking);
                const Pose m = now_dev * inverse(pkt_dev);
                carried = length(m.position) < 0.25f;  // further apart: not the same pose; draw the packet
                if (carried) cur[s] = moved(last[s], m);
            }
            if (!carried) {
                cur[s] = last[s];
                packet_device(cur[s], now_dev);
            }
            // Passthrough: the newest picture. Without one (the tracker is older, or no camera sees the hand) nothing.
            bool as_photo = false;
            if (passthrough && photo_shared && !photo_failed) {
                const int next = (photo_i[s] + 1) % kPhotoTextures;
                PhotoTexture& t = photo_tex[s][next];
                if ((t.user == VK_NULL_HANDLE || vk.WaitForFences(vk.device, 1, &t.user, VK_TRUE, 0) == VK_SUCCESS) &&
                    photo[s].update(*photo_shared, s, st.photo_brightness)) {
                    photo[s].copy(static_cast<uint8_t*>(t.mapped));
                    t.fresh = true;
                    photo_i[s] = next;
                    photo_new[s] = true;
                }
                const int64_t age = std::chrono::steady_clock::now().time_since_epoch().count() - photo[s].capture_ns();
                as_photo = photo[s].capture_ns() != 0 && (age < 300'000'000 || last[s].held != 0);
                if (as_photo != photo_told[s]) {
                    std::printf("fht_handview: %s hand: %s\n", s ? "right" : "left",
                                as_photo ? "passthrough" : "no camera picture of it");
                    std::fflush(stdout);
                    photo_told[s] = as_photo;
                }
            }
            if (as_photo != photo_drawn[s] || (as_photo && photo_new[s])) have_drawn[s] = false;
            // Nothing changed enough to see (the hand's shape under 0.7 mm, the eyes under 3 mm relative to the hand,
            // which shifts what's drawn by well under a pixel): keep the last picture, moved with the hand, so it
            // still moves every frame.
            if (have_drawn[s]) {
                const Pose since = now_dev * inverse(drawn_dev[s]);
                const Pose back = inverse(since);
                if (joint_move(cur[s], moved(drawn[s], since)) < 0.0007f &&
                    distance(transform(back, eyes[0]), drawn_eyes[s][0]) < 0.003f &&
                    distance(transform(back, eyes[1]), drawn_eyes[s][1]) < 0.003f) {
                    // Attached to the hand's device, SteamVR already moves the picture with it every frame.
                    if (attached[s] == vr::k_unTrackedDeviceIndexInvalid) {
                        const Quad& d = drawn_quad[s];
                        Quad q{transform(since, d.c), rotate(since.orientation, d.x), rotate(since.orientation, d.y),
                               rotate(since.orientation, d.z), d.width};
                        vr::HmdMatrix34_t m = to_hmd(q);
                        vr::VROverlay()->SetOverlayTransformAbsolute(ov[s], vr::TrackingUniverseRawAndUncalibrated, &m);
                    }
                    continue;
                }
            }

            // The quad sits at the hand, turned to face the eyes, kept upright, and as big as the hand needs.
            Vec3 c{};
            for (int j = 0; j < 26; ++j) c = c + v3(cur[s].joints[j]);
            c = c * (1.0f / 26);
            Quad q;
            q.c = c;
            q.z = normalize(mid - c, {0, 0, 1});
            Vec3 up{0, 1, 0};
            q.y = normalize(up - q.z * dot(up, q.z), {0, 1, 0});
            q.x = cross(q.y, q.z);
            Vec3 J[26];
            for (int j = 0; j < 26; ++j) J[j] = v3(cur[s].joints[j]);
            if (as_photo) {
                // The hand and the area around it; as a circle, around the hand's middle.
                const float round = hand_photo_view::roundness(st.photo_area_m), r = hand_photo_view::circle_radius(J) + st.photo_area_m;
                Quad all = q;
                all.c = hand_photo_view::middle(J);
                fit_quad(cur[s], eyes, q, 0.018f + st.photo_area_m, 0.045f);
                q.c = q.c + (all.c - q.c) * round;
                q.width += (2 * r / 0.95f - q.width) * round;
            } else if (model) fit_quad(cur[s], eyes, q, model->margin, model->cuff);
            else fit_quad(cur[s], eyes, q);
            // The smallest size that fits; only step down once it fits with room, so it doesn't flicker between two.
            int z = size_i[s];
            if (q.width > size_width(z)) {
                while (z + 1 < kSizes && q.width > size_width(z)) ++z;
            } else {
                while (z > 0 && q.width < 0.9f * size_width(z - 1)) --z;
            }
            // A hand with a lot around it may need more than the largest: that picture's pixels then get a bit bigger.
            q.width = as_photo && q.width > size_width(z) ? std::ceil(q.width / 0.02f) * 0.02f : size_width(z);

            Slot& sl = slots[s][z][slot_i[s][z]];
            // Keep the previous picture if the GPU still owns this slot. Never overwrite pending commands or buffers.
            if (vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, 0) != VK_SUCCESS) continue;
            slot_i[s][z] = (slot_i[s][z] + 1) % kSlots;
            size_i[s] = z;
            if (q.width != overlay_width[s]) {
                overlay_width[s] = q.width;
                vr::VROverlay()->SetOverlayWidthInMeters(ov[s], q.width);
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
            Draw d;
            if (passthrough) {  // the picture, or nothing without one
                photo_drawn[s] = as_photo;
                if (as_photo) {
                    d.photo = &photo_tex[s][photo_i[s]];
                    std::memcpy(d.color, st.color, sizeof(st.color));
                    d.look[0] = st.photo_area_m;
                    d.look[1] = std::clamp(st.photo_area_m * 0.5f, 0.006f, 0.04f);
                    Vec3 theirs[26];
                    for (int j = 0; j < 26; ++j) theirs[j] = v3(cur[1 - s].joints[j]);
                    const Vec3 other = hand_photo_view::middle(theirs);
                    photo[s].place(J, mid, q.c, q.x, q.y, q.width, st.photo_area_m, photo_drawn[1 - s] && shown[1 - s] ? &other : nullptr);
                    std::memcpy(sl.photo_p, &photo[s].gpu(), sizeof(hand_photo_view::Gpu));
                    photo_new[s] = false;
                }
            } else if (model) {
                // Valve's rig follows SteamVR's skeleton as games draw it (no stretching); other models are fitted to
                // the tracked joints.
                if (model->mesh[s].rig && st.fit != "joints") {
                    Pose bp[26];
                    for (int b = 1; b < 26; ++b)
                        bp[b] = {v3(cur[s].bones[b]), Quat{cur[s].bone_rot[b][0], cur[s].bone_rot[b][1],
                                                            cur[s].bone_rot[b][2], cur[s].bone_rot[b][3]}};
                    hand_skin::rig_matrices(model->mesh[s], bp, sl.bones_p);
                } else {
                    hand_skin::bone_matrices(hand_skin::bones(model->mesh[s], J, st.palm_mm * 0.001f, st.finger_width), sl.bones_p);
                }
                d.model = model;
                d.side = s;
                std::memcpy(d.color, st.color, sizeof(st.color));
                d.color[3] = 1;
                // Ghost: faint body, bright outline (hand_ghost_body, hand_ghost_edge). Solid: shaded.
                d.look[0] = st.ghost_body;
                d.look[1] = st.ghost_edge;
                const bool instead = look == "passthrough";  // it can't be set up here: the ghost
                d.look[2] = look == "ghost" || instead ? 0.0f : 1.0f;  // solid and textured: lit, texture x color
                if (instead) {
                    const float ghost[3] = {0.55f, 0.78f, 1.0f};
                    std::memcpy(d.color, ghost, sizeof(ghost));
                }
                // The outline: white part of the way by default, a chosen color nearly all the way.
                std::memcpy(d.edge, st.edge, sizeof(st.edge));
                d.edge[3] = st.edge_set ? 0.9f : 0.6f;
            }
            inst.clear();
            if (want_hand && !model && !passthrough) hand_model(inst, cur[s], st.color);
            d.under = static_cast<uint32_t>(inst.size());
            if (want_skel) skeleton_markers(inst, cur[s]);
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
            render(vk, rd, sl, vp, eyes, d);
            draw_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            ++draws;
            drawn[s] = cur[s];
            drawn_eyes[s][0] = eyes[0];
            drawn_eyes[s][1] = eyes[1];
            drawn_dev[s] = now_dev;
            drawn_quad[s] = q;
            have_drawn[s] = true;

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
            // Placed relative to the hand's device where SteamVR tracks it: the compositor then carries the picture
            // with the device's pose for each frame it shows, with no call from here until the next redraw. Placing it
            // ourselves on every display frame instead cost about a watt at 144 Hz. Without a device: placed absolute.
            if (carried) {
                const Pose to_dev = inverse(now_dev);
                Quad rel{transform(to_dev, q.c), rotate(to_dev.orientation, q.x), rotate(to_dev.orientation, q.y),
                         rotate(to_dev.orientation, q.z), q.width};
                vr::HmdMatrix34_t m = to_hmd(rel);
                vr::VROverlay()->SetOverlayTransformTrackedDeviceRelative(ov[s], di, &m);
                attached[s] = di;
            } else {
                vr::HmdMatrix34_t m = to_hmd(q);
                vr::VROverlay()->SetOverlayTransformAbsolute(ov[s], vr::TrackingUniverseRawAndUncalibrated, &m);
                attached[s] = vr::k_unTrackedDeviceIndexInvalid;
            }
            vr::VROverlay()->SetOverlayTexture(ov[s], &tex);
            if (!shown[s]) {
                set_alpha(s, alpha[s]);
                vr::VROverlay()->ShowOverlay(ov[s]);
            }
            shown[s] = true;
        }
        ++frames;
        if (Clock::now() - last_report > std::chrono::seconds(10)) {
            std::printf("fht_handview: %.0f frames/s, %.0f hand packets/s; drew %.0f%% of hand frames (%.0f/s), "
                        "%.2f ms CPU and %s ms GPU each, overlays %.0f cm wide on average; showing %s%s%s\n",
                        frames / 10.0, packets / 10.0, live_frames ? 100.0 * draws / live_frames : 0.0, draws / 10.0,
                        draws ? draw_ms / draws : 0.0,
                        gpu_n ? (std::to_string(gpu_ms / gpu_n).substr(0, 4)).c_str() : "?",
                        draws ? 100.0 * size_sum / draws : 0.0, shown[0] ? "left " : "",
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
