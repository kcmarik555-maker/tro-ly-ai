#include <jni.h>
#include <string>
#include <mutex>
#include <atomic>
#include <vector>
#include <android/log.h>
#include "llama.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "TroLyAI", __VA_ARGS__)

static std::mutex g_mutex;
static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static std::atomic<bool> g_stop{false};

// llama.cpp invokes this while evaluating CPU graphs. Returning true aborts
// llama_decode(), allowing the Stop button to interrupt prompt evaluation too.
static bool llama_abort_callback(void* /*data*/) {
    return g_stop.load(std::memory_order_relaxed);
}

static std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* p = env->GetStringUTFChars(s, nullptr);
    std::string out = p ? p : "";
    if (p) env->ReleaseStringUTFChars(s, p);
    return out;
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_assistant_ai_NativeEngine_loadModel(JNIEnv* env, jobject, jstring path, jint ctxSize, jint threads) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop.store(false, std::memory_order_relaxed);
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    g_model = llama_model_load_from_file(jstr(env, path).c_str(), mp);
    if (!g_model) return env->NewStringUTF("Không nạp được GGUF. Hãy kiểm tra tệp và dung lượng trống.");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)ctxSize;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.abort_callback = llama_abort_callback;
    cp.abort_callback_data = nullptr;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) {
        llama_model_free(g_model);
        g_model = nullptr;
        return env->NewStringUTF("Không khởi tạo được llama context.");
    }
    return env->NewStringUTF("Đã nạp mô hình offline thành công.");
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_assistant_ai_NativeEngine_generate(JNIEnv* env, jobject, jstring prompt, jint maxTokens, jfloat temperature) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_ctx || !g_model) return env->NewStringUTF("Chưa nạp mô hình.");
    if (g_stop.load(std::memory_order_relaxed)) return env->NewStringUTF("[Đã dừng]");

    std::string input = jstr(env, prompt);
    input = "<|im_start|>system\nBạn là trợ lý AI hữu ích, trả lời bằng tiếng Việt.\n<|im_end|>\n<|im_start|>user\n" + input + "\n<|im_end|>\n<|im_start|>assistant\n";
    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    int n = -llama_tokenize(vocab, input.c_str(), (int)input.size(), nullptr, 0, true, true);
    if (n <= 0) return env->NewStringUTF("Không mã hóa được prompt.");

    std::vector<llama_token> tokens(n);
    if (llama_tokenize(vocab, input.c_str(), (int)input.size(), tokens.data(), n, true, true) < 0)
        return env->NewStringUTF("Lỗi tokenize.");

    // Keep the first on-device smoke test bounded; long prompts can make
    // prefill appear frozen on a phone even before the first token is emitted.
    const int max_prompt_tokens = 512;
    if ((int)tokens.size() > max_prompt_tokens)
        tokens.erase(tokens.begin(), tokens.end() - max_prompt_tokens);

    if (g_stop.load(std::memory_order_relaxed)) return env->NewStringUTF("[Đã dừng]");
    llama_kv_cache_clear(g_ctx);
    llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
    const int decode_result = llama_decode(g_ctx, batch);
    if (g_stop.load(std::memory_order_relaxed)) return env->NewStringUTF("[Đã dừng trong lúc xử lý prompt]");
    if (decode_result != 0) {
        LOGE("llama_decode(prompt) failed: %d", decode_result);
        return env->NewStringUTF("Lỗi xử lý prompt (llama_decode).");
    }

    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!sampler) return env->NewStringUTF("Không tạo được bộ lấy mẫu token.");
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string output;
    for (int i = 0; i < maxTokens && !g_stop.load(std::memory_order_relaxed); ++i) {
        llama_token tok = llama_sampler_sample(sampler, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char piece[256];
        int len = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (len > 0) output.append(piece, len);
        if (g_stop.load(std::memory_order_relaxed)) break;
        llama_batch next = llama_batch_get_one(&tok, 1);
        const int result = llama_decode(g_ctx, next);
        if (g_stop.load(std::memory_order_relaxed)) break;
        if (result != 0) {
            LOGE("llama_decode(token) failed: %d", result);
            break;
        }
    }
    llama_sampler_free(sampler);
    if (g_stop.load(std::memory_order_relaxed)) output += "\n[Đã dừng]";
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_vn_assistant_ai_NativeEngine_beginGeneration(JNIEnv*, jobject) {
    g_stop.store(false, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_vn_assistant_ai_NativeEngine_stop(JNIEnv*, jobject) {
    // Intentionally do not acquire g_mutex: generate() owns it while decoding.
    // The llama.cpp abort callback observes this flag from inside CPU decode.
    g_stop.store(true, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_vn_assistant_ai_NativeEngine_unload(JNIEnv*, jobject) {
    g_stop.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    llama_backend_free();
}
