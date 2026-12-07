#include <jni.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <limits>
#include <new>
#include <vector>
#include "webp/demux.h"

namespace {
struct AnimatedWebpState {
    std::vector<uint8_t> encoded;
    WebPData data{};
    WebPAnimDecoder* decoder = nullptr;
    WebPAnimInfo info{};
    int last_timestamp_ms = 0;

    ~AnimatedWebpState() {
        if (decoder) WebPAnimDecoderDelete(decoder);
    }
};

AnimatedWebpState* state_from(jlong handle) {
    return reinterpret_cast<AnimatedWebpState*>(static_cast<intptr_t>(handle));
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_vn_trolyai_app_NativeWebpDecoder_openNative(
    JNIEnv* env, jobject, jbyteArray input) {
    if (input == nullptr) return 0;
    const jsize length = env->GetArrayLength(input);
    if (length <= 0 || length > 100 * 1024 * 1024) return 0;

    std::unique_ptr<AnimatedWebpState> state(new (std::nothrow) AnimatedWebpState());
    if (!state) return 0;
    try {
        state->encoded.resize(static_cast<size_t>(length));
    } catch (...) {
        return 0;
    }
    env->GetByteArrayRegion(input, 0, length,
        reinterpret_cast<jbyte*>(state->encoded.data()));
    if (env->ExceptionCheck()) {
        // Preserve JNI exceptions (especially OutOfMemoryError) for the Kotlin caller.
        return 0;
    }

    state->data.bytes = state->encoded.data();
    state->data.size = state->encoded.size();

    // Inspect canvas metadata before creating the animation decoder, because
    // decoder construction allocates its compositing canvas.
    WebPDemuxer* demux = WebPDemux(&state->data);
    if (!demux) return 0;
    const uint32_t canvas_width = WebPDemuxGetI(demux, WEBP_FF_CANVAS_WIDTH);
    const uint32_t canvas_height = WebPDemuxGetI(demux, WEBP_FF_CANVAS_HEIGHT);
    const uint32_t demux_frames = WebPDemuxGetI(demux, WEBP_FF_FRAME_COUNT);
    const uint64_t pixels = static_cast<uint64_t>(canvas_width) *
                            static_cast<uint64_t>(canvas_height);
    const bool valid_canvas = canvas_width >= 2 && canvas_height >= 2 &&
        canvas_width <= 8192 && canvas_height <= 8192 &&
        pixels <= 8'000'000ULL && demux_frames > 0 && demux_frames <= 6000;
    WebPDemuxDelete(demux);
    if (!valid_canvas) return 0;

    WebPAnimDecoderOptions options;
    if (!WebPAnimDecoderOptionsInit(&options)) return 0;
    options.color_mode = MODE_RGBA;
    options.use_threads = 1;
    state->decoder = WebPAnimDecoderNew(&state->data, &options);
    if (!state->decoder || !WebPAnimDecoderGetInfo(state->decoder, &state->info)) return 0;
    if (state->info.canvas_width != canvas_width ||
        state->info.canvas_height != canvas_height ||
        state->info.frame_count != demux_frames) return 0;
    return static_cast<jlong>(reinterpret_cast<intptr_t>(state.release()));
}

extern "C" JNIEXPORT jintArray JNICALL
Java_vn_trolyai_app_NativeWebpDecoder_infoNative(
    JNIEnv* env, jobject, jlong handle) {
    auto* state = state_from(handle);
    if (!state || !state->decoder) return nullptr;
    jint values[4] = {
        static_cast<jint>(state->info.canvas_width),
        static_cast<jint>(state->info.canvas_height),
        static_cast<jint>(state->info.frame_count),
        static_cast<jint>(state->info.loop_count)
    };
    jintArray result = env->NewIntArray(4);
    if (result) env->SetIntArrayRegion(result, 0, 4, values);
    return result;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_vn_trolyai_app_NativeWebpDecoder_nextFrameNative(
    JNIEnv* env, jobject, jlong handle) {
    auto* state = state_from(handle);
    if (!state || !state->decoder) return nullptr;
    uint8_t* rgba = nullptr;
    int timestamp_ms = 0;
    if (!WebPAnimDecoderHasMoreFrames(state->decoder) ||
        !WebPAnimDecoderGetNext(state->decoder, &rgba, &timestamp_ms) || !rgba) {
        return nullptr;
    }
    const uint64_t byte_count =
        static_cast<uint64_t>(state->info.canvas_width) *
        static_cast<uint64_t>(state->info.canvas_height) * 4ULL;
    if (byte_count > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) return nullptr;
    jbyteArray result = env->NewByteArray(static_cast<jsize>(byte_count));
    if (!result) return nullptr;
    env->SetByteArrayRegion(result, 0, static_cast<jsize>(byte_count),
        reinterpret_cast<const jbyte*>(rgba));
    if (env->ExceptionCheck()) {
        // Do not turn allocation/copy failures into a false end-of-stream signal.
        return nullptr;
    }
    state->last_timestamp_ms = timestamp_ms;
    return result;
}

extern "C" JNIEXPORT jint JNICALL
Java_vn_trolyai_app_NativeWebpDecoder_timestampNative(
    JNIEnv*, jobject, jlong handle) {
    auto* state = state_from(handle);
    return state ? state->last_timestamp_ms : 0;
}

extern "C" JNIEXPORT void JNICALL
Java_vn_trolyai_app_NativeWebpDecoder_closeNative(
    JNIEnv*, jobject, jlong handle) {
    delete state_from(handle);
}
