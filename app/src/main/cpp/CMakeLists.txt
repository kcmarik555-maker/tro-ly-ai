cmake_minimum_required(VERSION 3.22.1)
project(trolyai_native LANGUAGES C CXX)

include(FetchContent)

set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
# The current delivery is an installable debug APK, but llama.cpp itself must
# not be compiled with CMAKE_BUILD_TYPE=Debug (-O0): that makes CPU inference
# appear to hang on mobile. Keep symbols optional, but optimize all native
# llama.cpp/ggml targets even in the debug Android variant.
set(CMAKE_C_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "Optimized native debug C flags" FORCE)
set(CMAKE_CXX_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "Optimized native debug C++ flags" FORCE)
# Keep generic code at the portable arm64 baseline. Cortex-A55 may implement
# DotProd optionally, so forcing +dotprod globally is unsafe on heterogeneous
# big.LITTLE devices. KleidiAI selects compatible optimized kernels at runtime.
set(GGML_CPU_ARM_ARCH "armv8-a" CACHE STRING "Portable Android arm64 baseline" FORCE)
# Arm KleidiAI kernels are runtime-selected from detected CPU features.
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "Enable Arm KleidiAI CPU kernels" FORCE)

# Experimental Mali-G77 Vulkan path is currently compiled into the APK.
# CI verifies compilation and packaging only; it does not execute inference on a
# physical Mali-G77 device. Keep CPU available as the correctness fallback until
# on-device model-load, inference, output-quality, and stability tests pass.
# A packaged Vulkan library is not proof that the vendor driver can execute inference.
set(GGML_VULKAN ON CACHE BOOL "Enable Android Vulkan backend for Mali-G77" FORCE)
set(GGML_BACKEND_DL ON CACHE BOOL "Load ggml Vulkan backend dynamically" FORCE)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)
if(DEFINED ENV{VULKAN_HEADERS_ROOT})
    set(Vulkan_INCLUDE_DIR "$ENV{VULKAN_HEADERS_ROOT}/include" CACHE PATH "Vulkan headers" FORCE)
endif()
if(DEFINED ENV{SPIRV_HEADERS_DIR})
    set(SPIRV-Headers_DIR "$ENV{SPIRV_HEADERS_DIR}" CACHE PATH "SPIR-V headers package" FORCE)
endif()
if(DEFINED ENV{VULKAN_GLSLC})
    set(Vulkan_GLSLC_EXECUTABLE "$ENV{VULKAN_GLSLC}" CACHE FILEPATH "Host GLSL compiler" FORCE)
endif()
if(CMAKE_ANDROID_NDK)
    set(Vulkan_LIBRARY "${CMAKE_ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/28/libvulkan.so" CACHE FILEPATH "Android Vulkan loader stub" FORCE)
endif()
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)

# Build the upstream libwebp decoder/demuxer from a pinned release commit.
# Keep command-line tools and optional mux/animation utilities out of the APK.
set(WEBP_BUILD_ANIM_UTILS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_CWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_DWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_GIF2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_IMG2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_VWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPINFO OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_LIBWEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
set(WEBP_ENABLE_SWAP_16BIT_CSP ON CACHE BOOL "" FORCE)
set(WEBP_USE_THREAD ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    libwebp
    GIT_REPOSITORY https://github.com/webmproject/libwebp.git
    GIT_TAG a4d7a715337ded4451fec90ff8ce79728e04126c
    GIT_SHALLOW FALSE
)
FetchContent_GetProperties(libwebp)
if(NOT libwebp_POPULATED)
    FetchContent_Populate(libwebp)
endif()
add_subdirectory(${libwebp_SOURCE_DIR} ${libwebp_BINARY_DIR})

FetchContent_Declare(
    llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG 918fe468dbaae80bcdaf975c1b368023f2578ead
    GIT_SHALLOW FALSE
)
FetchContent_GetProperties(llama_cpp)
if(NOT llama_cpp_POPULATED)
    FetchContent_Populate(llama_cpp)
endif()

# Apply known Mali-G77 compatibility workarounds before configuring ggml-vulkan.
include(${CMAKE_CURRENT_LIST_DIR}/patch-mali-vulkan.cmake)
# Add the fetched project explicitly; FetchContent_MakeAvailable does not add an
# already-populated dependency on every supported CMake version.
add_subdirectory(${llama_cpp_SOURCE_DIR} ${llama_cpp_BINARY_DIR})

add_library(trolyai_native SHARED native-ai.cpp native-webp.cpp)
target_compile_features(trolyai_native PRIVATE cxx_std_17)
target_include_directories(trolyai_native PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/tools/mtmd
    ${llama_cpp_SOURCE_DIR}/ggml/include
    ${libwebp_SOURCE_DIR}/src
    ${libwebp_BINARY_DIR}
)
target_link_libraries(trolyai_native PRIVATE llama mtmd webpdemux android log)
