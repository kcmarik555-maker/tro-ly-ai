#include <jni.h>
#include <string>
#include "llama.h"

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_runtimeInfo(JNIEnv *env, jobject) {
    llama_backend_init();
    const char *info = llama_print_system_info();
    return env->NewStringUTF(info ? info : "llama.cpp native runtime loaded");
}

extern "C" JNIEXPORT void JNICALL
Java_vn_trolyai_app_NativeAi_releaseBackend(JNIEnv *, jobject) {
    llama_backend_free();
}
