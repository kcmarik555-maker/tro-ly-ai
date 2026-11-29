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
# Dimensity 1200 (Cortex-A78/A55) supports ARMv8.2 dot-product instructions.
# This APK targets the user's arm64 K40 Gaming device.
set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod" CACHE STRING "Target ARM CPU architecture" FORCE)
# Arm KleidiAI kernels are supported by this pinned llama.cpp revision on Android arm64.
# They are runtime-selected where compatible and provide a safer portable optimization
# path than forcing global -march flags across heterogeneous big.LITTLE cores.
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "Enable Arm KleidiAI CPU kernels" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG 918fe468dbaae80bcdaf975c1b368023f2578ead
    GIT_SHALLOW FALSE
)
FetchContent_MakeAvailable(llama_cpp)

add_library(trolyai_native SHARED native-ai.cpp)
target_compile_features(trolyai_native PRIVATE cxx_std_17)
target_include_directories(trolyai_native PRIVATE ${llama_cpp_SOURCE_DIR}/include ${llama_cpp_SOURCE_DIR}/tools/mtmd)
target_link_libraries(trolyai_native PRIVATE llama mtmd android log)
