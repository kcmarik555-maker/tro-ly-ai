#include <jni.h>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <atomic>
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

static llama_model *g_model = nullptr;
static llama_context *g_ctx = nullptr;
static mtmd_context *g_mtmd = nullptr;
static std::mutex g_mutex;
static bool g_backend_initialized = false;
static std::atomic<bool> g_cancel_requested{false};

// llama.cpp invokes this while reading/mapping model tensors. Returning false
// aborts model loading, so Stop also works before token generation begins.
static bool model_load_progress(float, void *) {
    return !g_cancel_requested.load(std::memory_order_relaxed);
}
// llama.cpp can abort CPU graph execution from inside llama_decode. Checking
// only between decode calls is insufficient: a large prompt prefill may spend
// a long time inside one call and make Stop appear unresponsive.
static bool inference_abort(void *) {
    return g_cancel_requested.load(std::memory_order_relaxed);
}
// JNI's GetStringUTFChars uses Modified UTF-8, which differs from UTF-8
// for supplementary characters (for example emoji). llama.cpp expects UTF-8.
static std::string from_java(JNIEnv *e, jstring value) {
    if (!value) return {};
    const jchar *chars = e->GetStringChars(value, nullptr);
    if (!chars) return {};
    const jsize length = e->GetStringLength(value);
    std::string out;
    out.reserve((size_t)length * 3);
    for (jsize i = 0; i < length; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (i + 1 < length) {
                uint32_t low = chars[i + 1];
                if (low >= 0xDC00 && low <= 0xDFFF) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    ++i;
                } else {
                    cp = 0xFFFD;
                }
            } else {
                cp = 0xFFFD;
            }
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    e->ReleaseStringChars(value, chars);
    return out;
}

static jstring to_java(JNIEnv *e, const std::string &value) {
    std::vector<jchar> out;
    out.reserve(value.size());
    size_t i = 0;
    while (i < value.size()) {
        const size_t start = i;
        const uint8_t first = (uint8_t)value[i];
        uint32_t cp = 0xFFFD;
        uint32_t minimum = 0;
        size_t count = 0;
        if (first <= 0x7F) {
            cp = first;
            count = 1;
        } else if ((first & 0xE0) == 0xC0) {
            cp = first & 0x1F; minimum = 0x80; count = 2;
        } else if ((first & 0xF0) == 0xE0) {
            cp = first & 0x0F; minimum = 0x800; count = 3;
        } else if ((first & 0xF8) == 0xF0) {
            cp = first & 0x07; minimum = 0x10000; count = 4;
        }
        bool valid = count != 0 && start + count <= value.size();
        if (valid) {
            for (size_t j = 1; j < count; ++j) {
                const uint8_t next = (uint8_t)value[start + j];
                if ((next & 0xC0) != 0x80) {
                    valid = false;
                    break;
                }
                cp = (cp << 6) | (next & 0x3F);
            }
        }
        if (!valid || (count > 1 && cp < minimum) ||
            cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            cp = 0xFFFD;
            i = start + 1; // Skip only the invalid leading byte.
        } else {
            i = start + count;
        }
        if (cp <= 0xFFFF) {
            out.push_back((jchar)cp);
        } else {
            cp -= 0x10000;
            out.push_back((jchar)(0xD800 + (cp >> 10)));
            out.push_back((jchar)(0xDC00 + (cp & 0x3FF)));
        }
    }
    return e->NewString(out.empty() ? nullptr : out.data(), (jsize)out.size());
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_runtimeInfoNative(JNIEnv *e,jobject,jstring library_dir){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_backend_initialized){
        // Load the packaged Vulkan backend from this app's native library directory
        // before initializing llama.cpp. If the Mali driver/backend is unavailable,
        // llama.cpp keeps the CPU backend as a safe fallback.
        const auto dir = from_java(e, library_dir);
        if (!dir.empty()) ggml_backend_load_all_from_path(dir.c_str());
        llama_backend_init();
        g_backend_initialized=true;
    }
    const bool gpu_available = llama_supports_gpu_offload();
    const std::string info = std::string(gpu_available
        ? "GPU backend detected; "
        : "CPU backend only; ") + llama_print_system_info();
    return to_java(e,info);
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_loadModelNative(JNIEnv *e,jobject,jstring path,jint nctx,jint threads){
    std::lock_guard<std::mutex> lock(g_mutex);
    if (nctx < 512 || nctx > 8192) {
        return to_java(e,"Lỗi: Kích thước ngữ cảnh phải nằm trong khoảng 512 đến 8192 token.");
    }
    if (threads < 1 || threads > 8) {
        return to_java(e,"Lỗi: Số luồng CPU phải nằm trong khoảng 1 đến 8.");
    }
    auto p=from_java(e,path);
    if (p.empty()) return to_java(e,"Lỗi: Đường dẫn mô hình không hợp lệ.");
    if(!g_backend_initialized){llama_backend_init();g_backend_initialized=true;}
    if(g_mtmd){mtmd_free(g_mtmd);g_mtmd=nullptr;} if(g_ctx){llama_free(g_ctx);g_ctx=nullptr;} if(g_model){llama_model_free(g_model);g_model=nullptr;}
    auto mp=llama_model_default_params();
    // Offload all transformer layers when a Vulkan backend is registered.
    // If the device driver rejects Vulkan, retain CPU inference as fallback.
    mp.n_gpu_layers = llama_supports_gpu_offload() ? 99 : 0;
    mp.progress_callback = model_load_progress;
    mp.progress_callback_user_data = nullptr;
    g_model=llama_model_load_from_file(p.c_str(),mp);
    if(!g_model) {
        if (g_cancel_requested.load(std::memory_order_relaxed)) {
            return to_java(e,"Lỗi: Đã dừng nạp mô hình theo yêu cầu.");
        }
        return to_java(e,"Lỗi: Không đọc được mô hình GGUF. Kiểm tra tệp, RAM khả dụng và log native.");
    }
    auto cp=llama_context_default_params(); cp.n_ctx=(uint32_t)nctx; cp.n_batch=128; cp.n_ubatch=128;
    cp.n_threads=threads; cp.n_threads_batch=std::min(threads + 2, 8);
    cp.abort_callback=inference_abort; cp.abort_callback_data=nullptr;
    g_ctx=llama_init_from_model(g_model,cp);
    if(!g_ctx){llama_model_free(g_model);g_model=nullptr;return to_java(e,"Lỗi: Không tạo được ngữ cảnh AI.");}
    return to_java(e,"Đã nạp mô hình GGUF thành công.");
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_generateNative(JNIEnv *e,jobject,jstring prompt,jint max_tokens,jfloat temperature){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_model||!g_ctx)return to_java(e,"Lỗi: Mô hình chưa được nạp.");
    if (max_tokens < 1) return to_java(e,"Lỗi: Số token trả lời phải lớn hơn 0.");
    const int safe_max_tokens = std::min((int)max_tokens, 1024);
    const float safe_temperature = std::isfinite(temperature)
        ? (temperature > 0.0f ? std::clamp(temperature, 0.1f, 2.0f) : 0.7f)
        : 0.7f;
    if (!prompt) return to_java(e,"Lỗi: Nội dung đầu vào không hợp lệ.");
    auto input=from_java(e,prompt);
    constexpr size_t max_prompt_bytes = 1024 * 1024;
    if (input.size() > max_prompt_bytes) {
        return to_java(e,"Lỗi: Nội dung đầu vào vượt giới hạn 1 MB. Hãy rút gọn lịch sử trò chuyện.");
    }
    const auto *v=llama_model_get_vocab(g_model);
    const int context_limit = (int)llama_n_ctx(g_ctx);
    if (context_limit < 8) return to_java(e,"Lỗi: Ngữ cảnh mô hình không hợp lệ.");
    // Never size the token vector from raw prompt bytes: token count is
    // bounded by the configured context, not by an arbitrarily large input.
    std::vector<llama_token> toks((size_t)context_limit);
    int n=llama_tokenize(v,input.c_str(),(int32_t)input.size(),toks.data(),(int32_t)toks.size(),true,true);
    if(n<0) {
        // llama_tokenize reports the required capacity as a negative value.
        // Widen before negation so even an unexpected INT_MIN cannot overflow.
        const int64_t required_signed = -(int64_t)n;
        if (required_signed <= 0 || required_signed > (int64_t)(context_limit - 4)) {
            return to_java(e,"Lỗi: Lịch sử và câu hỏi quá dài so với ngữ cảnh mô hình. Hãy rút gọn nội dung rồi thử lại.");
        }
        const size_t required = (size_t)required_signed;
        toks.resize(required);
        n=llama_tokenize(v,input.c_str(),(int32_t)input.size(),toks.data(),(int32_t)toks.size(),true,true);
    }
    if(n<=0)return to_java(e,"Lỗi: Không mã hóa được nội dung.");
    // Validate the tokenizer's returned count before resizing the vector.
    // This keeps even an unexpected positive return value within the context cap.
    if(n > context_limit - 4 || (size_t)n > toks.size()) {
        return to_java(e,"Lỗi: Lịch sử và câu hỏi quá dài so với ngữ cảnh mô hình. Hãy rút gọn nội dung rồi thử lại.");
    }
    toks.resize((size_t)n);
    llama_memory_clear(llama_get_memory(g_ctx),true);
    // The context can hold thousands of tokens, but the configured decode
    // batch is 512. Prefill in bounded chunks to avoid oversized batches.
    constexpr int decode_chunk = 128;
    for(int offset = 0; offset < n; offset += decode_chunk) {
        if(g_cancel_requested.load(std::memory_order_relaxed)) return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");
        const int chunk = std::min(decode_chunk, n - offset);
        auto batch = llama_batch_get_one(toks.data() + offset, chunk);
        if(llama_decode(g_ctx, batch) != 0) {
            if(g_cancel_requested.load(std::memory_order_relaxed))
                return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");
            return to_java(e,"Lỗi: Lỗi xử lý prompt. Hãy rút gọn nội dung hoặc kiểm tra bộ nhớ.");
        }
    }
    const int generation_limit = std::max(0, std::min(safe_max_tokens, context_limit - n - 1));
    if(generation_limit == 0) return to_java(e,"Lỗi: Không còn dung lượng ngữ cảnh để tạo câu trả lời.");
    auto sp=llama_sampler_chain_default_params();
    auto *sampler=llama_sampler_chain_init(sp);
    if(!sampler) return to_java(e,"Lỗi: Không khởi tạo được bộ lấy mẫu.");
    // A modest top-k/top-p filter plus repetition penalty improves coherence
    // for instruction models without adding meaningful runtime cost.
    // Keep the vocabulary filters before penalties as recommended by llama.cpp.
    auto *top_k_sampler=llama_sampler_init_top_k(40);
    auto *top_p_sampler=llama_sampler_init_top_p(0.90f,1);
    auto *penalty_sampler=llama_sampler_init_penalties(
        llama_vocab_n_tokens(v),64,1.10f,0.0f,0.0f);
    auto *temp_sampler=llama_sampler_init_temp(safe_temperature);
    auto *dist_sampler=llama_sampler_init_dist(LLAMA_DEFAULT_SEED);
    if(!top_k_sampler || !top_p_sampler || !penalty_sampler || !temp_sampler || !dist_sampler) {
        if(top_k_sampler) llama_sampler_free(top_k_sampler);
        if(top_p_sampler) llama_sampler_free(top_p_sampler);
        if(penalty_sampler) llama_sampler_free(penalty_sampler);
        if(temp_sampler) llama_sampler_free(temp_sampler);
        if(dist_sampler) llama_sampler_free(dist_sampler);
        llama_sampler_free(sampler);
        return to_java(e,"Lỗi: Không đủ bộ nhớ để khởi tạo bộ lấy mẫu.");
    }
    llama_sampler_chain_add(sampler,top_k_sampler);
    llama_sampler_chain_add(sampler,top_p_sampler);
    llama_sampler_chain_add(sampler,penalty_sampler);
    llama_sampler_chain_add(sampler,temp_sampler);
    llama_sampler_chain_add(sampler,dist_sampler);
    std::string out;
    constexpr size_t max_output_bytes = 1024 * 1024;
    constexpr size_t max_token_piece_bytes = 64 * 1024;
    char piece[1024];
    for(int i=0;i<generation_limit;i++){
        if(g_cancel_requested.load(std::memory_order_relaxed)) { llama_sampler_free(sampler); return to_java(e,"Lỗi: Đã dừng theo yêu cầu."); }
        auto token=llama_sampler_sample(sampler,g_ctx,-1);
        if(llama_vocab_is_eog(v,token)) break;
        int count=llama_token_to_piece(v,token,piece,(int32_t)sizeof(piece),0,true);
        const char *piece_data = piece;
        std::vector<char> larger;
        if(count < 0) {
            const size_t required = (size_t)(-(int64_t)count);
            if(required == 0 || required > max_token_piece_bytes) {
                llama_sampler_free(sampler);
                return to_java(e,"Lỗi: Token đầu ra vượt giới hạn bộ nhớ an toàn.");
            }
            larger.resize(required);
            count=llama_token_to_piece(v,token,larger.data(),(int32_t)larger.size(),0,true);
            if (count < 0 || (size_t)count > larger.size()) {
                llama_sampler_free(sampler);
                return to_java(e,"Lỗi: Không thể giải mã token đầu ra an toàn.");
            }
            piece_data = larger.data();
        }
        if(count > 0) {
            const size_t piece_capacity = larger.empty() ? sizeof(piece) : larger.size();
            if ((size_t)count > piece_capacity) {
                llama_sampler_free(sampler);
                return to_java(e,"Lỗi: Kích thước token đầu ra không hợp lệ.");
            }
            const size_t remaining = max_output_bytes - out.size();
            // Keep UTF-8 token pieces intact; never truncate in the middle
            // of a multibyte character at the output boundary.
            if ((size_t)count > remaining) break;
            out.append(piece_data,(size_t)count);
            if(out.size() >= max_output_bytes) break;
        }
        if(llama_decode(g_ctx,llama_batch_get_one(&token,1))!=0) {
            llama_sampler_free(sampler);
            if(g_cancel_requested.load(std::memory_order_relaxed))
                return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");
            return to_java(e,"Lỗi: Lỗi giải mã trong lúc tạo câu trả lời. Hãy thử lại hoặc giảm độ dài nội dung.");
        }
    }
    llama_sampler_free(sampler);
    return to_java(e,out);
}
extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_modelInfoNative(JNIEnv *e,jobject){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_model) return to_java(e,"loaded=false");
    auto meta = [](const llama_model *model, const char *key) -> std::string {
        char value[512] = {};
        const int32_t n = llama_model_meta_val_str(model, key, value, sizeof(value));
        if(n <= 0) return {};
        value[sizeof(value)-1] = '\0';
        return std::string(value);
    };
    char desc[512] = {};
    llama_model_desc(g_model, desc, sizeof(desc));
    const std::string arch = meta(g_model,"general.architecture");
    const std::string name = meta(g_model,"general.name");
    const std::string fileType = meta(g_model,"general.file_type");
    std::string out = "loaded=true\n";
    out += "description=" + std::string(desc) + "\n";
    out += "architecture=" + arch + "\n";
    out += "name=" + name + "\n";
    out += "file_type=" + fileType + "\n";
    out += "parameters=" + std::to_string(llama_model_n_params(g_model)) + "\n";
    out += "model_bytes=" + std::to_string(llama_model_size(g_model)) + "\n";
    if(!arch.empty()) {
        const std::string contextKey = arch + ".context_length";
        out += "trained_context=" + meta(g_model,contextKey.c_str()) + "\n";
    }
    return to_java(e,out);
}

extern "C" JNIEXPORT void JNICALL
Java_vn_trolyai_app_NativeAi_releaseBackendNative(JNIEnv *,jobject){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(g_mtmd){mtmd_free(g_mtmd);g_mtmd=nullptr;} if(g_ctx){llama_free(g_ctx);g_ctx=nullptr;} if(g_model){llama_model_free(g_model);g_model=nullptr;}
    if(g_backend_initialized){llama_backend_free();g_backend_initialized=false;}
}

extern "C" JNIEXPORT void JNICALL
Java_vn_trolyai_app_NativeAi_resetCancellationNative(JNIEnv *,jobject){
    g_cancel_requested.store(false, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_vn_trolyai_app_NativeAi_cancelGenerationNative(JNIEnv *,jobject){
    g_cancel_requested.store(true, std::memory_order_relaxed);
}


extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_loadVisionModelNative(JNIEnv *e,jobject,jstring mmproj_path){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_model || !g_ctx) return to_java(e,"Lỗi: Hãy nạp mô hình GGUF chính trước.");
    auto path=from_java(e,mmproj_path);
    if(path.empty()) return to_java(e,"Lỗi: Đường dẫn mmproj không hợp lệ.");
    if(g_mtmd){mtmd_free(g_mtmd);g_mtmd=nullptr;}
    auto params=mtmd_context_params_default();
    params.use_gpu=false;
    params.n_threads=2;
    params.print_timings=false;
    params.warmup=false;
    g_mtmd=mtmd_init_from_file(path.c_str(),g_model,params);
    if(!g_mtmd) return to_java(e,"Lỗi: Không nạp được mmproj. Hãy kiểm tra đúng tệp projector tương thích với mô hình GGUF.");
    if(!mtmd_support_vision(g_mtmd)){mtmd_free(g_mtmd);g_mtmd=nullptr;return to_java(e,"Lỗi: mmproj này không hỗ trợ ảnh.");}
    return to_java(e,"Đã nạp mmproj vision thành công.");
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_generateWithImagesNative(JNIEnv *e,jobject,jstring prompt,jobjectArray image_arrays,jint max_tokens,jfloat temperature){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_model||!g_ctx||!g_mtmd) return to_java(e,"Lỗi: Chưa nạp mô hình vision và mmproj.");
    if(!prompt||!image_arrays) return to_java(e,"Lỗi: Thiếu câu hỏi hoặc dữ liệu ảnh.");
    const jsize count=e->GetArrayLength(image_arrays);
    if(count<1||count>4) return to_java(e,"Lỗi: Chỉ hỗ trợ từ 1 đến 4 ảnh/khung hình mỗi lượt.");
    std::string input=from_java(e,prompt);
    std::vector<mtmd_bitmap*> owned;
    std::vector<const mtmd_bitmap*> bitmaps;
    size_t total_bytes=0;
    for(jsize i=0;i<count;i++){
        auto arr=(jbyteArray)e->GetObjectArrayElement(image_arrays,i);
        if(!arr) { for(auto *b:owned) mtmd_bitmap_free(b); return to_java(e,"Lỗi: Dữ liệu ảnh không hợp lệ."); }
        jsize len=e->GetArrayLength(arr);
        if(len<=0 || len>2*1024*1024 || total_bytes+(size_t)len>8*1024*1024){
            e->DeleteLocalRef(arr); for(auto *b:owned) mtmd_bitmap_free(b);
            return to_java(e,"Lỗi: Ảnh vượt giới hạn 2 MB mỗi ảnh hoặc 8 MB mỗi lượt.");
        }
        total_bytes+=(size_t)len;
        if(g_cancel_requested.load(std::memory_order_relaxed)){
            e->DeleteLocalRef(arr);
            for(auto *b:owned) mtmd_bitmap_free(b);
            return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");
        }
        jbyte *raw=e->GetByteArrayElements(arr,nullptr);
        if(!raw){
            e->DeleteLocalRef(arr);
            for(auto *b:owned) mtmd_bitmap_free(b);
            return to_java(e,"Lỗi: Không đủ bộ nhớ để đọc dữ liệu ảnh.");
        }
        auto opt=mtmd_helper_init_opt_default();
        auto wrapper=mtmd_helper_bitmap_init_from_buf(g_mtmd,(const unsigned char*)raw,(size_t)len,false,opt);
        e->ReleaseByteArrayElements(arr,raw,JNI_ABORT);
        e->DeleteLocalRef(arr);
        if(!wrapper.bitmap){for(auto *b:owned) mtmd_bitmap_free(b);return to_java(e,"Lỗi: Không giải mã được ảnh. Hãy dùng JPEG hoặc PNG.");}
        owned.push_back(wrapper.bitmap);
        bitmaps.push_back(wrapper.bitmap);
    }
    size_t markers=0,pos=0;
    const std::string marker=mtmd_default_marker();
    while((pos=input.find(marker,pos))!=std::string::npos){markers++;pos+=marker.size();}
    if(markers!=(size_t)count){
        for(auto *b:owned) mtmd_bitmap_free(b);
        return to_java(e,"Lỗi: Số dấu ảnh trong prompt không khớp dữ liệu ảnh.");
    }
    mtmd_input_chunks *chunks=mtmd_input_chunks_init();
    mtmd_input_text txt{input.data(),input.size(),true,true};
    int rc=mtmd_tokenize(g_mtmd,chunks,&txt,bitmaps.data(),bitmaps.size());
    for(auto *b:owned) mtmd_bitmap_free(b);
    if(rc!=0){mtmd_input_chunks_free(chunks);return to_java(e,"Lỗi: Không mã hóa được ảnh bằng mmproj.");}
    if(g_cancel_requested.load(std::memory_order_relaxed)){mtmd_input_chunks_free(chunks);return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");}
    if(max_tokens<1){mtmd_input_chunks_free(chunks);return to_java(e,"Lỗi: Số token trả lời phải lớn hơn 0.");}
    llama_memory_clear(llama_get_memory(g_ctx),true);
    llama_pos n_past=0;
    // mtmd's chunk evaluator is synchronous and cannot be interrupted mid-call;
    // check immediately before and after it so cancellation is never ignored.
    if(g_cancel_requested.load(std::memory_order_relaxed)){mtmd_input_chunks_free(chunks);return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");}
    rc=mtmd_helper_eval_chunks(g_mtmd,g_ctx,chunks,0,0,128,true,&n_past);
    mtmd_input_chunks_free(chunks);
    if(g_cancel_requested.load(std::memory_order_relaxed))return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");
    if(rc!=0)return to_java(e,"Lỗi: Engine không xử lý được ảnh. Hãy giảm số ảnh hoặc độ phân giải.");
    const auto *v=llama_model_get_vocab(g_model);
    const int limit=std::min((int)max_tokens,256);
    auto *sampler=llama_sampler_chain_init(llama_sampler_chain_default_params());
    if(!sampler)return to_java(e,"Lỗi: Không khởi tạo được bộ lấy mẫu.");
    auto *top_k=llama_sampler_init_top_k(40);
    auto *top_p=llama_sampler_init_top_p(0.90f,1);
    auto *temp=llama_sampler_init_temp(std::isfinite(temperature)?std::clamp(temperature,0.1f,2.0f):0.7f);
    auto *dist=llama_sampler_init_dist(LLAMA_DEFAULT_SEED);
    if(!top_k||!top_p||!temp||!dist){
        if(top_k)llama_sampler_free(top_k);
        if(top_p)llama_sampler_free(top_p);
        if(temp)llama_sampler_free(temp);
        if(dist)llama_sampler_free(dist);
        llama_sampler_free(sampler);
        return to_java(e,"Lỗi: Không đủ bộ nhớ để khởi tạo bộ lấy mẫu vision.");
    }
    llama_sampler_chain_add(sampler,top_k);
    llama_sampler_chain_add(sampler,top_p);
    llama_sampler_chain_add(sampler,temp);
    llama_sampler_chain_add(sampler,dist);
    std::string out; char piece[1024];
    constexpr size_t max_vision_output_bytes=256*1024;
    for(int i=0;i<limit && n_past<llama_n_ctx(g_ctx)-1;i++){
        if(g_cancel_requested.load(std::memory_order_relaxed)){llama_sampler_free(sampler);return to_java(e,"Lỗi: Đã dừng theo yêu cầu.");}
        auto token=llama_sampler_sample(sampler,g_ctx,-1);
        if(llama_vocab_is_eog(v,token))break;
        int n=llama_token_to_piece(v,token,piece,sizeof(piece),0,true);
        std::vector<char> larger;
        const char *data=piece;
        if(n<0){
            const size_t needed=(size_t)(-(int64_t)n);
            if(needed==0||needed>64*1024){llama_sampler_free(sampler);return to_java(e,"Lỗi: Token vision vượt giới hạn bộ nhớ.");}
            larger.resize(needed);
            n=llama_token_to_piece(v,token,larger.data(),(int32_t)larger.size(),0,true);
            if(n<0||(size_t)n>larger.size()){llama_sampler_free(sampler);return to_java(e,"Lỗi: Không giải mã được token vision.");}
            data=larger.data();
        }
        if(n>0){
            if((size_t)n>max_vision_output_bytes-out.size())break;
            out.append(data,(size_t)n);
        }
        if(llama_decode(g_ctx,llama_batch_get_one(&token,1))!=0){llama_sampler_free(sampler);return to_java(e,"Lỗi: Lỗi giải mã khi tạo câu trả lời.");}
        n_past++;
    }
    llama_sampler_free(sampler);
    return to_java(e,out);
}
