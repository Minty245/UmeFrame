#include <cstdint>
extern "C" {
uint32_t VR_GetInitToken() { return 0; }
void* VR_GetGenericInterface(const char*, int* e) { if (e) *e = 1; return nullptr; }
bool VR_IsInterfaceVersionValid(const char*) { return false; }
uint32_t VR_InitInternal2(int* e, int, const char*) { if (e) *e = 1; return 0; }
void VR_ShutdownInternal() {}
bool VR_IsHmdPresent() { return false; }
bool VR_IsRuntimeInstalled() { return false; }
const char* VR_GetVRInitErrorAsSymbol(int) { return ""; }
const char* VR_GetVRInitErrorAsEnglishDescription(int) { return ""; }
}
