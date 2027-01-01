cmake_minimum_required(VERSION 3.16)
project(frame_hand_tracking CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
if(MSVC)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  # Static CRT so the driver DLL has no runtime dependency.
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# ---- Shared core: types, config, gestures, packets, skeleton. Used by every program here.
add_library(fht_core STATIC
  src/common/config.cpp
  src/common/frame_calibration.cpp
  src/common/json.cpp
  src/common/psvr2_camera.cpp
  src/common/synthetic_hand.cpp
  src/common/udp.cpp
  src/gestures/gestures.cpp
  src/output/hand_processor.cpp
  src/output/hand_reconstructor.cpp
  src/output/packet.cpp
  src/output/steamvr_skeleton.cpp
)
target_include_directories(fht_core PUBLIC include src)

# Daemon logic that is pure (no Linux APIs), so it builds and is tested everywhere.
add_library(fht_daemon_core STATIC src/daemon/frame_sets.cpp src/daemon/media_graph.cpp src/daemon/head_feed.cpp
  src/backends/backend_choice.cpp src/backends/umetrack/surface_touchpad.cpp
  src/backends/umetrack/surface_keyboard.cpp src/backends/umetrack/auto_correct.cpp
  src/backends/umetrack/swipe_words.cpp
  src/backends/mediapipe/hand_fusion.cpp
  src/backends/umetrack/hand_motion_filter.cpp
  src/output/hand_photo_writer.cpp
  src/backends/umetrack/ume_geometry.cpp src/daemon/emulation_gate.cpp)
target_link_libraries(fht_daemon_core PUBLIC fht_core)

# ---- FBS_3PT / FBS_IOBT body model runtime (decoded Meta Quest 3 body pose models; no extra dependencies)
add_library(fht_body3pt_core STATIC src/backends/body3pt/body3pt.cpp src/backends/body3pt/body3pt_fk.cpp src/backends/body3pt/body3pt_features.cpp)
target_link_libraries(fht_body3pt_core PUBLIC fht_core)
target_compile_options(fht_body3pt_core PRIVATE -Wall -Wextra)

set_target_properties(fht_core PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(WIN32)
  target_link_libraries(fht_core PUBLIC ws2_32)
endif()
if(MSVC)
  target_compile_options(fht_core PRIVATE /W4)
else()
  target_compile_options(fht_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---- fht_calib_show: prints the Frame's factory camera calibration on the head
add_executable(fht_calib_show tools/fht_calib_show.cpp)
target_link_libraries(fht_calib_show PRIVATE fht_core)

# ---- Fake hand sender (tests the PC driver without a Frame)
add_executable(fht_fakehand tools/fht_fakehand.cpp)
target_link_libraries(fht_fakehand PRIVATE fht_core)

# ---- SteamVR driver
option(FHT_BUILD_STEAMVR_DRIVER "Build the SteamVR driver" ON)
if(FHT_BUILD_STEAMVR_DRIVER)
  set(OPENVR_TAG "v2.5.1" CACHE STRING "OpenVR release for openvr.h and openvr_api (the client programs)")
  # The driver's header: 2.12 or newer has pose components (/pose/tip, the laser, moved every frame).
  set(OPENVR_DRIVER_TAG "v2.15.6" CACHE STRING "OpenVR release for openvr_driver.h")
  set(OPENVR_INCLUDE_DIR "" CACHE PATH "Folder containing openvr_driver.h (downloaded if empty)")
  if(NOT OPENVR_INCLUDE_DIR)
    set(OPENVR_INCLUDE_DIR "${CMAKE_BINARY_DIR}/openvr")
    set(_ovr_have FALSE)
    if(EXISTS "${OPENVR_INCLUDE_DIR}/openvr_driver.h")
      file(STRINGS "${OPENVR_INCLUDE_DIR}/openvr_driver.h" _ovr_pose REGEX "CreatePoseComponent")
      if(_ovr_pose)
        set(_ovr_have TRUE)
      endif()
    endif()
    if(NOT _ovr_have)  # missing, or an older one from an earlier build
      file(DOWNLOAD
        "https://raw.githubusercontent.com/ValveSoftware/openvr/${OPENVR_DRIVER_TAG}/headers/openvr_driver.h"
        "${OPENVR_INCLUDE_DIR}/openvr_driver.h" STATUS dl_status)
      list(GET dl_status 0 dl_code)
      if(NOT dl_code EQUAL 0)
        message(FATAL_ERROR "Couldn't download openvr_driver.h; set OPENVR_INCLUDE_DIR")
      endif()
    endif()
  endif()

  if(WIN32)
    set(FHT_PLATFORM win64)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(FHT_PLATFORM linuxarm64)
  else()
    set(FHT_PLATFORM linux64)
  endif()
  set(FHT_DRIVER_DIR "${CMAKE_BINARY_DIR}/fht")

  add_library(driver_fht SHARED drivers/steamvr/driver_fht.cpp)
  if(NOT WIN32)
    target_sources(driver_fht PRIVATE drivers/steamvr/dashboard_settings.cpp tools/settings/conf_file.cpp)
    target_include_directories(driver_fht PRIVATE "${CMAKE_SOURCE_DIR}")
  endif()
  target_include_directories(driver_fht PRIVATE "${OPENVR_INCLUDE_DIR}")
  target_link_libraries(driver_fht PRIVATE fht_core)
  set_target_properties(driver_fht PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    RUNTIME_OUTPUT_DIRECTORY "${FHT_DRIVER_DIR}/bin/${FHT_PLATFORM}"
    LIBRARY_OUTPUT_DIRECTORY "${FHT_DRIVER_DIR}/bin/${FHT_PLATFORM}")
  foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER ${cfg} CFG)
    set_target_properties(driver_fht PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY_${CFG} "${FHT_DRIVER_DIR}/bin/${FHT_PLATFORM}"
      LIBRARY_OUTPUT_DIRECTORY_${CFG} "${FHT_DRIVER_DIR}/bin/${FHT_PLATFORM}")
  endforeach()
  # Manifest + resources next to the binary: build/fht is a complete driver folder for vrpathreg.
  add_custom_target(fht_driver_resources
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/drivers/steamvr/fht" "${FHT_DRIVER_DIR}"
    VERBATIM)
  add_dependencies(driver_fht fht_driver_resources)

  set(FHT_TRACKERS_DRIVER_DIR "${CMAKE_BINARY_DIR}/fht_trackers")
  add_library(driver_fht_trackers SHARED drivers/steamvr/driver_fht_trackers.cpp)
  target_include_directories(driver_fht_trackers PRIVATE "${OPENVR_INCLUDE_DIR}" src)
  set_target_properties(driver_fht_trackers PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    RUNTIME_OUTPUT_DIRECTORY "${FHT_TRACKERS_DRIVER_DIR}/bin/${FHT_PLATFORM}"
    LIBRARY_OUTPUT_DIRECTORY "${FHT_TRACKERS_DRIVER_DIR}/bin/${FHT_PLATFORM}")
  foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER ${cfg} CFG)
    set_target_properties(driver_fht_trackers PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY_${CFG} "${FHT_TRACKERS_DRIVER_DIR}/bin/${FHT_PLATFORM}"
      LIBRARY_OUTPUT_DIRECTORY_${CFG} "${FHT_TRACKERS_DRIVER_DIR}/bin/${FHT_PLATFORM}")
  endforeach()
  add_custom_target(fht_trackers_driver_resources
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/drivers/steamvr/fht_trackers" "${FHT_TRACKERS_DRIVER_DIR}"
    VERBATIM)
  add_dependencies(driver_fht_trackers fht_trackers_driver_resources)
endif()

# ---- fht_inspect: shows which device holds each hand role (Windows; needs openvr_api)
if(WIN32 AND FHT_BUILD_STEAMVR_DRIVER AND EXISTS "${CMAKE_SOURCE_DIR}/tools/fht_inspect.cpp")  # dev tool: private repo only
  set(OPENVR_API_DIR "${CMAKE_BINARY_DIR}/openvr_api")
  foreach(f headers/openvr.h lib/win64/openvr_api.lib bin/win64/openvr_api.dll)
    get_filename_component(n "${f}" NAME)
    if(NOT EXISTS "${OPENVR_API_DIR}/${n}")
      file(DOWNLOAD "https://raw.githubusercontent.com/ValveSoftware/openvr/${OPENVR_TAG}/${f}" "${OPENVR_API_DIR}/${n}")
    endif()
  endforeach()
  add_executable(fht_inspect tools/fht_inspect.cpp)
  target_include_directories(fht_inspect PRIVATE "${OPENVR_API_DIR}")
  target_link_libraries(fht_inspect PRIVATE "${OPENVR_API_DIR}/openvr_api.lib")
  add_custom_command(TARGET fht_inspect POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OPENVR_API_DIR}/openvr_api.dll" "$<TARGET_FILE_DIR:fht_inspect>")
endif()

# ---- fht_camtest: measures SteamVR's tracked-camera API (Linux / Frame; needs openvr.h + libopenvr_api.so)
if(UNIX AND FHT_BUILD_STEAMVR_DRIVER)
  set(OPENVR_CLIENT_DIR "${CMAKE_BINARY_DIR}/openvr_client")
  if(EXISTS "${OPENVR_INCLUDE_DIR}/openvr.h")
    set(OPENVR_CLIENT_INCLUDE "${OPENVR_INCLUDE_DIR}")
  else()
    set(OPENVR_CLIENT_INCLUDE "${OPENVR_CLIENT_DIR}")
    if(NOT EXISTS "${OPENVR_CLIENT_DIR}/openvr.h")
      file(DOWNLOAD "https://raw.githubusercontent.com/ValveSoftware/openvr/${OPENVR_TAG}/headers/openvr.h"
           "${OPENVR_CLIENT_DIR}/openvr.h")
    endif()
  endif()
  find_library(OPENVR_API_LIB openvr_api PATHS /opt/steamvr/tools/hellovr_vulkan_linux /opt/steamvr/bin/${FHT_PLATFORM}
               /opt/steamvr/bin NO_DEFAULT_PATH)
  if(NOT OPENVR_API_LIB)
    find_library(OPENVR_API_LIB openvr_api)
  endif()
  if(NOT OPENVR_API_LIB)
    set(OPENVR_API_LIB "${OPENVR_CLIENT_DIR}/libopenvr_api.so")
    if(NOT EXISTS "${OPENVR_API_LIB}")
      file(DOWNLOAD "https://raw.githubusercontent.com/ValveSoftware/openvr/${OPENVR_TAG}/bin/${FHT_PLATFORM}/libopenvr_api.so"
           "${OPENVR_API_LIB}" STATUS dl)
    endif()
  endif()
  add_executable(fht_camtest tools/fht_camtest.cpp)
  target_include_directories(fht_camtest PRIVATE "${OPENVR_CLIENT_INCLUDE}" src)
  target_link_libraries(fht_camtest PRIVATE "${OPENVR_API_LIB}")
  set_target_properties(fht_camtest PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
  add_custom_command(TARGET fht_camtest POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OPENVR_API_LIB}" "$<TARGET_FILE_DIR:fht_camtest>/libopenvr_api.so")

  # fht_body3pt: runs the decoded 3-point body model (head + controllers) from SteamVR poses.
  add_executable(fht_body3pt tools/fht_body3pt.cpp)
  target_include_directories(fht_body3pt PRIVATE "${OPENVR_CLIENT_INCLUDE}" src include)
  target_link_libraries(fht_body3pt PRIVATE fht_body3pt_core fht_core "${OPENVR_API_LIB}" pthread)
  set_target_properties(fht_body3pt PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
  add_custom_command(TARGET fht_body3pt POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OPENVR_API_LIB}" "$<TARGET_FILE_DIR:fht_body3pt>/libopenvr_api.so")

  # fht_vrsetting: read / change one SteamVR setting while SteamVR runs.
  add_executable(fht_vrsetting tools/fht_vrsetting.cpp)
  target_include_directories(fht_vrsetting PRIVATE "${OPENVR_CLIENT_INCLUDE}")
  target_link_libraries(fht_vrsetting PRIVATE "${OPENVR_API_LIB}")
  set_target_properties(fht_vrsetting PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")

  # fht_handview: debug skeleton view (an overlay app; Vulkan loaded at run time, headers fetched here).
  set(VK_HEADERS_DIR "${CMAKE_BINARY_DIR}/vulkan_headers")
  foreach(h vulkan_core.h vk_platform.h)
    if(NOT EXISTS "${VK_HEADERS_DIR}/vulkan/${h}")
      file(DOWNLOAD "https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.2.198/include/vulkan/${h}"
           "${VK_HEADERS_DIR}/vulkan/${h}" STATUS vk_dl)
    endif()
  endforeach()
  if(EXISTS "${VK_HEADERS_DIR}/vulkan/vulkan_core.h")
    add_executable(fht_handview tools/fht_handview.cpp)
    target_include_directories(fht_handview PRIVATE "${OPENVR_CLIENT_INCLUDE}" "${VK_HEADERS_DIR}" src include)
    target_include_directories(fht_handview SYSTEM PRIVATE third_party)
    target_link_libraries(fht_handview PRIVATE fht_core "${OPENVR_API_LIB}" ${CMAKE_DL_LIBS})
    set_target_properties(fht_handview PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
  endif()
  # fht_settings: the settings page in the Frame's SteamVR dashboard (RmlUi drawn with OpenGL through EGL; styled like
  # Pyrowave Link). Needs FreeType and EGL; RmlUi 6.1 is fetched unless RmlUi_DIR points at a build of it.
  option(FHT_BUILD_SETTINGS "Build fht_settings (the dashboard settings page)" ON)
  find_package(Freetype QUIET)
  find_library(FHT_EGL_LIB EGL)
  if(FHT_BUILD_SETTINGS AND FREETYPE_FOUND AND FHT_EGL_LIB)
    find_package(RmlUi CONFIG QUIET)
    if(NOT RmlUi_FOUND)
      include(FetchContent)
      set(BUILD_SHARED_LIBS OFF)  # RmlUi built into fht_settings (our own libraries all name their type)
      set(RMLUI_PRECOMPILED_HEADERS OFF)
      set(RMLUI_SAMPLES OFF)
      set(CMAKE_POSITION_INDEPENDENT_CODE ON)
      FetchContent_Declare(rmlui GIT_REPOSITORY https://github.com/mikke89/RmlUi.git
                           GIT_TAG 58c751531f4c1a1eb2dc56f409b8e8a323a0c9ad)  # 6.1
      FetchContent_MakeAvailable(rmlui)
      # RmlUi 6.1's robin_hood.h uses uint64_t without including <cstdint>; GCC 15 (the Frame's SteamOS) no longer
      # pulls it in through other headers. PUBLIC: fht_settings includes it too.
      if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(rmlui_core PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include cstdint>")
        target_compile_options(rmlui_debugger PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include cstdint>")
      endif()
    endif()
    set(RMLUI_BACKENDS "${CMAKE_SOURCE_DIR}/third_party/rmlui_backends")
    add_executable(fht_settings tools/settings/main.cpp tools/settings/settings_ui.cpp tools/settings/conf_file.cpp
                   "${RMLUI_BACKENDS}/RmlUi_Renderer_GL3.cpp")
    target_include_directories(fht_settings PRIVATE "${OPENVR_CLIENT_INCLUDE}" "${RMLUI_BACKENDS}" tools/settings src include
                               third_party/stb)
    target_include_directories(fht_settings SYSTEM PRIVATE third_party)
    target_compile_definitions(fht_settings PRIVATE RMLUI_GL3_CUSTOM_LOADER=<gl_loader.h>)
    target_link_libraries(fht_settings PRIVATE RmlUi::RmlUi "${OPENVR_API_LIB}" "${FHT_EGL_LIB}" ${CMAKE_DL_LIBS})
    set_target_properties(fht_settings PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
    add_custom_target(fht_settings_assets ALL  # the page's files next to it, copied on every build
      COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/tools/settings/assets"
              "${CMAKE_BINARY_DIR}/fht_settings_assets")
    add_dependencies(fht_settings fht_settings_assets)
  else()
    message(STATUS "fht_settings: off (needs FreeType and EGL: apt install libfreetype-dev libegl-dev)")
  endif()
endif()

# ---- camtap (Linux / Frame): XRService camera-buffer tap + dump tool. See docs/CAMTAP.md.
if(UNIX AND NOT APPLE)
  add_library(fht_camtap SHARED src/camtap/camtap_shim.cpp src/camtap/camtap_modeswitch.cpp)
  target_include_directories(fht_camtap PRIVATE src)
  target_link_libraries(fht_camtap PRIVATE dl pthread)
  set_target_properties(fht_camtap PROPERTIES CXX_VISIBILITY_PRESET hidden)
  target_compile_options(fht_camtap PRIVATE -Wall -Wextra -fno-exceptions)
  add_executable(fht_camtap_dump tools/fht_camtap_dump.cpp)
  target_include_directories(fht_camtap_dump PRIVATE src)

  # ---- fht-trackerd: the tracking daemon (camtap frames -> backend -> drivers)
  add_executable(fht-trackerd
    src/daemon/trackerd.cpp
    src/daemon/camtap_source.cpp
    src/daemon/psvr2_source.cpp
    src/daemon/room_view.cpp
    src/daemon/media_topology.cpp
    src/daemon/body3pt_runner.cpp
    src/backends/backend_factory.cpp)
  target_link_libraries(fht-trackerd PRIVATE fht_core fht_daemon_core fht_body3pt_core pthread)
  if(OPENVR_API_LIB)
    target_include_directories(fht-trackerd PRIVATE "${OPENVR_CLIENT_INCLUDE}" src include)
    target_link_libraries(fht-trackerd PRIVATE "${OPENVR_API_LIB}")
    target_compile_definitions(fht-trackerd PRIVATE FHT_WITH_OPENVR)
    set_target_properties(fht-trackerd PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
    add_custom_command(TARGET fht-trackerd POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OPENVR_API_LIB}" "$<TARGET_FILE_DIR:fht-trackerd>/libopenvr_api.so")
  endif()
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(FHT_SYSTEMD QUIET IMPORTED_TARGET libsystemd)
    if(FHT_SYSTEMD_FOUND)
      target_compile_definitions(fht-trackerd PRIVATE FHT_WITH_SYSTEMD_BUS)
      target_link_libraries(fht-trackerd PRIVATE PkgConfig::FHT_SYSTEMD)
    endif()
  endif()
  target_compile_options(fht-trackerd PRIVATE -Wall -Wextra)

  # ---- fht_psvr2_dump: inspect the PSVR2 Toolkit shared memory (calibration, camera poses, camera pictures)
  add_executable(fht_psvr2_dump tools/fht_psvr2_dump.cpp src/daemon/psvr2_source.cpp)
  target_link_libraries(fht_psvr2_dump PRIVATE fht_core pthread)
  target_compile_options(fht_psvr2_dump PRIVATE -Wall -Wextra)

  # ---- fht_psvr2_capture: record PSVR2 camera frames + OpenVR head/controller poses for real-hardware testing
  if(OPENVR_API_LIB)
    add_executable(fht_psvr2_capture tools/fht_psvr2_capture.cpp src/daemon/psvr2_source.cpp)
    target_include_directories(fht_psvr2_capture PRIVATE "${OPENVR_CLIENT_INCLUDE}" src include)
    target_link_libraries(fht_psvr2_capture PRIVATE fht_core "${OPENVR_API_LIB}" pthread)
    target_compile_options(fht_psvr2_capture PRIVATE -Wall -Wextra)
    set_target_properties(fht_psvr2_capture PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
    add_custom_command(TARGET fht_psvr2_capture POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OPENVR_API_LIB}" "$<TARGET_FILE_DIR:fht_psvr2_capture>/libopenvr_api.so")
  endif()

  # ---- fht_psvr2_live: stream PSVR2 frames + head pose over local TCP for psvr2_live_trackers.py
  if(OPENVR_API_LIB)
    add_executable(fht_psvr2_live tools/fht_psvr2_live.cpp src/daemon/psvr2_source.cpp)
    target_include_directories(fht_psvr2_live PRIVATE "${OPENVR_CLIENT_INCLUDE}" src include)
    target_link_libraries(fht_psvr2_live PRIVATE fht_core "${OPENVR_API_LIB}" pthread)
    target_compile_options(fht_psvr2_live PRIVATE -Wall -Wextra)
    set_target_properties(fht_psvr2_live PROPERTIES BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
    add_custom_command(TARGET fht_psvr2_live POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OPENVR_API_LIB}" "$<TARGET_FILE_DIR:fht_psvr2_live>/libopenvr_api.so")
  endif()

  # ---- Model backend: umetrack, with MediaPipe as its hand finder (needs ONNX Runtime; the installer downloads it)
  set(FHT_ONNXRUNTIME_DIR "$ENV{HOME}/.local/share/frame-hand-tracking/onnxruntime" CACHE PATH
      "ONNX Runtime folder (include/ + lib/) for the model backends")
  find_path(ORT_INCLUDE onnxruntime_c_api.h PATHS "${FHT_ONNXRUNTIME_DIR}/include" NO_DEFAULT_PATH)
  find_library(ORT_LIB onnxruntime PATHS "${FHT_ONNXRUNTIME_DIR}/lib" NO_DEFAULT_PATH)
  if(ORT_INCLUDE AND ORT_LIB)
    message(STATUS "model backends: ONNX Runtime ${ORT_LIB}")
    add_library(fht_models STATIC
      src/backends/ort_session.cpp
      src/backends/split_net.cpp
      src/backends/ncnn_net.cpp
      src/backends/mediapipe/mp_hands.cpp
      src/backends/mediapipe/meta_det.cpp
      src/backends/mediapipe/mediapipe_backend.cpp
      src/backends/umetrack/microgestures.cpp
      src/backends/umetrack/surface_touchpad_model.cpp
      src/backends/umetrack/surface_keyboard_model.cpp
      src/backends/umetrack/umetrack_backend.cpp
      src/output/virtual_mouse.cpp
      src/output/virtual_keyboard.cpp)
    target_include_directories(fht_models PUBLIC "${ORT_INCLUDE}")
    target_link_libraries(fht_models PUBLIC fht_core fht_daemon_core "${ORT_LIB}")
    target_compile_options(fht_models PRIVATE -Wall -Wextra)
    # Optional: ncnn (CPU-only, static) for the image backbones of the hand networks (umetrack_backbone).
    set(FHT_NCNN_DIR "$ENV{HOME}/.local/share/frame-hand-tracking/ncnn" CACHE PATH "ncnn install folder (optional)")
    find_package(ncnn CONFIG QUIET PATHS "${FHT_NCNN_DIR}" NO_DEFAULT_PATH)
    if(ncnn_FOUND)
      message(STATUS "model backends: ncnn ${ncnn_DIR} (umetrack_backbone)")
      target_include_directories(fht_models PRIVATE "${FHT_NCNN_DIR}/include")
      target_link_libraries(fht_models PRIVATE ncnn)
      target_compile_definitions(fht_models PRIVATE FHT_WITH_NCNN)
    endif()
    get_filename_component(ORT_LIB_DIR "${ORT_LIB}" DIRECTORY)
    target_link_libraries(fht-trackerd PRIVATE fht_models)
    target_compile_definitions(fht-trackerd PRIVATE FHT_WITH_ORT)
    set_target_properties(fht-trackerd PROPERTIES BUILD_RPATH "\$ORIGIN;${ORT_LIB_DIR}" INSTALL_RPATH "\$ORIGIN;${ORT_LIB_DIR}")
    set_source_files_properties(src/backends/backend_factory.cpp PROPERTIES COMPILE_DEFINITIONS FHT_WITH_ORT)
    # Model tests: MediaPipe's models in ncnn give what they give in ONNX Runtime (the release workflow runs it).
    add_executable(fht_model_tests tests/test_models.cpp)
    target_link_libraries(fht_model_tests PRIVATE fht_models)
    target_compile_definitions(fht_model_tests PRIVATE FHT_MEDIAPIPE_DIR="${CMAKE_SOURCE_DIR}/third_party/mediapipe")
    if(ncnn_FOUND)
      target_compile_definitions(fht_model_tests PRIVATE FHT_WITH_NCNN)
    endif()
    set_target_properties(fht_model_tests PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}")
    # Developer tools (private repo only; the public UmeFrame repo leaves them out)
    if(EXISTS "${CMAKE_SOURCE_DIR}/tools/fht_umetrack_bench.cpp")
      add_executable(fht_umetrack_bench tools/fht_umetrack_bench.cpp)
      add_executable(fht_umetrack_check tools/fht_umetrack_check.cpp)
      target_link_libraries(fht_umetrack_check PRIVATE fht_daemon_core fht_core)
      target_link_libraries(fht_umetrack_bench PRIVATE fht_models)
      set_target_properties(fht_umetrack_bench PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}" INSTALL_RPATH "${ORT_LIB_DIR}")
      add_executable(fht_clip_replay tools/fht_clip_replay.cpp src/backends/backend_factory.cpp)
      target_link_libraries(fht_clip_replay PRIVATE fht_models)
      set_target_properties(fht_clip_replay PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}" INSTALL_RPATH "${ORT_LIB_DIR}")
      add_executable(fht_mediapipe_offline tools/fht_mediapipe_offline.cpp)
      target_link_libraries(fht_mediapipe_offline PRIVATE fht_models)
      set_target_properties(fht_mediapipe_offline PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}" INSTALL_RPATH "${ORT_LIB_DIR}")
      add_executable(fht_mp_score tools/fht_mp_score.cpp)
      target_link_libraries(fht_mp_score PRIVATE fht_models)
      set_target_properties(fht_mp_score PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}" INSTALL_RPATH "${ORT_LIB_DIR}")
    endif()
  else()
    message(STATUS "model backends: off (no ONNX Runtime in ${FHT_ONNXRUNTIME_DIR})")
  endif()
endif()

# ---- Tests
option(FHT_BUILD_TESTS "Build unit tests" ON)
if(FHT_BUILD_TESTS)
  enable_testing()
  add_executable(fht_tests tests/test_main.cpp tools/settings/conf_file.cpp)
  target_link_libraries(fht_tests PRIVATE fht_core fht_daemon_core fht_body3pt_core)
  target_include_directories(fht_tests SYSTEM PRIVATE third_party)
  target_compile_definitions(fht_tests PRIVATE FHT_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data"
                                               FHT_WORDS="${CMAKE_SOURCE_DIR}/third_party/symspell/words_en.txt"
                                               FHT_SWIPE_MODEL="${CMAKE_SOURCE_DIR}/third_party/swipe_typing/swipe-model.bin")
  add_test(NAME fht_tests COMMAND fht_tests)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME conf_merge COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_conf_merge.py)
  endif()
endif()
