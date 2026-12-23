# Makes an offline copy of fht_handview.cpp for test_handview_render.cpp: the Vulkan setup without SteamVR (first GPU,
# no extensions) and main() renamed. Usage: make_offline_handview.py <fht_handview.cpp> <out.cpp>
import sys
s=open(sys.argv[1]).read()
def rep(o,n):
    global s
    assert s.count(o)==1,(o[:60],s.count(o)); s=s.replace(o,n)
rep("    vr::VRCompositor()->GetVulkanInstanceExtensionsRequired(buf, sizeof(buf));\n","")
rep("""    vr::VRSystem()->GetOutputDevice(&pd, vr::TextureType_Vulkan, reinterpret_cast<VkInstance_T*>(v.instance));""",
"""    { auto en = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(v.GetInstanceProcAddr(v.instance, "vkEnumeratePhysicalDevices"));
      uint32_t n = 1; VkPhysicalDevice d = VK_NULL_HANDLE; en(v.instance, &n, &d); pd = reinterpret_cast<uint64_t>(d); }""")
rep("    vr::VRCompositor()->GetVulkanDeviceExtensionsRequired(reinterpret_cast<VkPhysicalDevice_T*>(v.phys), buf, sizeof(buf));\n","")
s=s.replace("int main(int argc, char** argv) {","int handview_main(int argc, char** argv) {")
open(sys.argv[2],'w').write(s)
