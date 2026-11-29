cmake_minimum_required(VERSION 3.22.1)
project(trolyai LANGUAGES C CXX)

include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)

FetchContent_Declare(llama
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG b4512
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(llama)

add_library(trolyai SHARED native-lib.cpp)
find_library(log-lib log)
find_library(android-lib android)
target_link_libraries(trolyai PRIVATE llama ${log-lib} ${android-lib})
target_compile_features(trolyai PRIVATE cxx_std_17)
target_compile_options(trolyai PRIVATE -O3)
