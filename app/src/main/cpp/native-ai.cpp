#include <jni.h>
#include <string>
#include <vector>
#include <algorithm>
#include <mutex>
#include "llama.h"

static llama_model *g_model = nullptr;
static llama_context *g_ctx = nullptr;
static std::mutex g_mutex;
static bool g_backend_initialized = false;
static std::string from_java(JNIEnv *e, jstring s) {
    const char *p=e->GetStringUTFChars(s,nullptr); std::string r=p?p:"";
    if(p)e->ReleaseStringUTFChars(s,p); return r;
}
static jstring to_java(JNIEnv *e,const std::string &s){return e->NewStringUTF(s.c_str());}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_runtimeInfoNative(JNIEnv *e,jobject){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_backend_initialized){llama_backend_init();g_backend_initialized=true;}
    return to_java(e,llama_print_system_info());
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_loadModelNative(JNIEnv *e,jobject,jstring path,jint nctx,jint threads){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_backend_initialized){llama_backend_init();g_backend_initialized=true;}
    if(g_ctx){llama_free(g_ctx);g_ctx=nullptr;} if(g_model){llama_model_free(g_model);g_model=nullptr;}
    auto p=from_java(e,path); auto mp=llama_model_default_params();
    g_model=llama_model_load_from_file(p.c_str(),mp);
    if(!g_model)return to_java(e,"Không đọc được mô hình GGUF.");
    auto cp=llama_context_default_params(); cp.n_ctx=(uint32_t)nctx; cp.n_batch=512;
    cp.n_threads=threads; cp.n_threads_batch=threads;
    g_ctx=llama_init_from_model(g_model,cp);
    if(!g_ctx){llama_model_free(g_model);g_model=nullptr;return to_java(e,"Không tạo được ngữ cảnh AI.");}
    return to_java(e,"Đã nạp mô hình GGUF thành công.");
}

extern "C" JNIEXPORT jstring JNICALL
Java_vn_trolyai_app_NativeAi_generateNative(JNIEnv *e,jobject,jstring prompt,jint max_tokens,jfloat temperature){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(!g_model||!g_ctx)return to_java(e,"Mô hình chưa được nạp.");
    auto input=from_java(e,prompt); const auto *v=llama_model_get_vocab(g_model);
    std::vector<llama_token> toks(input.size()+32);
    int n=llama_tokenize(v,input.c_str(),(int32_t)input.size(),toks.data(),(int32_t)toks.size(),true,true);
    if(n<0){toks.resize((size_t)-n);n=llama_tokenize(v,input.c_str(),(int32_t)input.size(),toks.data(),(int32_t)toks.size(),true,true);}
    if(n<=0)return to_java(e,"Không mã hóa được nội dung.");
    toks.resize((size_t)n);
    const int context_limit = (int)llama_n_ctx(g_ctx);
    if(n > context_limit - 4) {
        return to_java(e,"Lịch sử và câu hỏi quá dài so với ngữ cảnh mô hình. Hãy rút gọn nội dung rồi thử lại.");
    }
    llama_memory_clear(llama_get_memory(g_ctx),true);
    // The context can hold thousands of tokens, but the configured decode
    // batch is 512. Prefill in bounded chunks to avoid oversized batches.
    constexpr int decode_chunk = 512;
    for(int offset = 0; offset < n; offset += decode_chunk) {
        const int chunk = std::min(decode_chunk, n - offset);
        auto batch = llama_batch_get_one(toks.data() + offset, chunk);
        if(llama_decode(g_ctx, batch) != 0)
            return to_java(e,"Lỗi xử lý prompt. Hãy rút gọn nội dung hoặc kiểm tra bộ nhớ.");
    }
    const int generation_limit = std::max(0, std::min((int)max_tokens, context_limit - n - 1));
    if(generation_limit == 0) return to_java(e,"Không còn dung lượng ngữ cảnh để tạo câu trả lời.");
    auto sp=llama_sampler_chain_default_params();
    auto *sampler=llama_sampler_chain_init(sp);
    if(!sampler) return to_java(e,"Không khởi tạo được bộ lấy mẫu.");
    llama_sampler_chain_add(sampler,llama_sampler_init_temp(temperature>0?temperature:0.7f));
    llama_sampler_chain_add(sampler,llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    std::string out; char piece[1024];
    for(int i=0;i<generation_limit;i++){
        auto token=llama_sampler_sample(sampler,g_ctx,-1);
        if(llama_vocab_is_eog(v,token)) break;
        int count=llama_token_to_piece(v,token,piece,sizeof(piece),0,true);
        if(count>0) out.append(piece,(size_t)count);
        if(llama_decode(g_ctx,llama_batch_get_one(&token,1))!=0) {
            llama_sampler_free(sampler);
            return to_java(e,"Lỗi giải mã trong lúc tạo câu trả lời. Hãy thử lại hoặc giảm độ dài nội dung.");
        }
    }
    llama_sampler_free(sampler);
    return to_java(e,out);
}
extern "C" JNIEXPORT void JNICALL
Java_vn_trolyai_app_NativeAi_releaseBackendNative(JNIEnv *,jobject){
    std::lock_guard<std::mutex> lock(g_mutex);
    if(g_ctx){llama_free(g_ctx);g_ctx=nullptr;} if(g_model){llama_model_free(g_model);g_model=nullptr;}
    if(g_backend_initialized){llama_backend_free();g_backend_initialized=false;}
}
