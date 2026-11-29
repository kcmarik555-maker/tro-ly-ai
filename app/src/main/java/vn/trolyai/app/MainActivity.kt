package vn.trolyai.app
import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.core.app.ActivityCompat
import vn.assistant.ai.NativeEngine
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : Activity(), TextToSpeech.OnInitListener {
 private lateinit var web: WebView
 private lateinit var tts: TextToSpeech
 private val executor=Executors.newSingleThreadExecutor()
 private val prefs by lazy { getSharedPreferences("assistant", MODE_PRIVATE) }
 @Volatile private var modelLoaded=false
 override fun onCreate(savedInstanceState:Bundle?){
  super.onCreate(savedInstanceState); tts=TextToSpeech(this,this); web=WebView(this)
  web.settings.javaScriptEnabled=true; web.settings.domStorageEnabled=true
  web.webChromeClient=WebChromeClient(); web.webViewClient=WebViewClient()
  web.addJavascriptInterface(Bridge(),"Android"); setContentView(web); web.loadUrl("file:///android_asset/index.html")
  if(ActivityCompat.checkSelfPermission(this,Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED) ActivityCompat.requestPermissions(this,arrayOf(Manifest.permission.RECORD_AUDIO),100)
 }
 inner class Bridge {
  @JavascriptInterface fun getConfig()=JSONObject().put("mode",prefs.getString("mode","offline")).put("endpoint",prefs.getString("endpoint","https://api.openai.com/v1/chat/completions")).put("model",prefs.getString("model","gpt-4o-mini")).put("key",prefs.getString("key","")).put("modelPath",prefs.getString("modelPath","")).put("modelLoaded",modelLoaded).toString()
  @JavascriptInterface fun saveConfig(mode:String,endpoint:String,model:String,key:String){prefs.edit().putString("mode",mode).putString("endpoint",endpoint).putString("model",model).putString("key",key).apply()}
  @JavascriptInterface fun chooseModel(){runOnUiThread{try{startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply{addCategory(Intent.CATEGORY_OPENABLE);type="*/*"},202)}catch(e:Exception){post("onError","Không mở được trình chọn tệp: ${e.message}")}}}
  @JavascriptInterface fun loadModel(){
   val p=prefs.getString("modelPath","")?: ""; if(p.isBlank()||!File(p).exists()){post("onError","Chưa chọn tệp GGUF.");return}
   executor.execute{modelLoaded=false;post("onStatus","Đang nạp mô hình...");try{val res=NativeEngine.loadModel(p,2048,4);modelLoaded=res.contains("thành công",true);post("onModelLoaded",res)}catch(e:Throwable){modelLoaded=false;post("onError","Nạp model lỗi: ${e.message}")}}
  }
  @JavascriptInterface fun stop(){try{NativeEngine.stop()}catch(_:Throwable){}}
  @JavascriptInterface fun chat(message:String,historyJson:String){
   if((prefs.getString("mode","offline")?:"offline")=="offline"){
    if(!modelLoaded){post("onError","Chưa nạp model. Chọn GGUF và bấm Nạp mô hình.");return}
    executor.execute{try{val prompt=localPrompt(historyJson,message);NativeEngine.beginGeneration();post("onStatus","AI đang suy luận CPU...");val answer=NativeEngine.generate(prompt,256,0.7f);if(answer.isBlank())post("onError","Model không sinh nội dung. Có thể sai chat template hoặc model.");else post("onAnswer",answer.trim())}catch(e:Throwable){post("onError","AI offline lỗi: ${e.message}")}}
   }else executor.execute{var c:HttpURLConnection?=null;try{
    val endpoint=prefs.getString("endpoint","https://api.openai.com/v1/chat/completions")!!;val model=prefs.getString("model","gpt-4o-mini")!!;val key=prefs.getString("key","")?:""
    c=(URL(endpoint).openConnection() as HttpURLConnection).apply{requestMethod="POST";connectTimeout=30000;readTimeout=120000;doOutput=true;setRequestProperty("Content-Type","application/json");if(key.isNotBlank())setRequestProperty("Authorization","Bearer $key")}
    val msgs=JSONArray().put(JSONObject().put("role","system").put("content","Bạn là trợ lý AI trả lời bằng tiếng Việt."))
    val h=JSONArray(historyJson);for(i in (h.length()-20).coerceAtLeast(0) until h.length()){val it=h.getJSONObject(i);val role=if(it.optString("who")=="user")"user" else "assistant";val txt=it.optString("text").take(5000);if(txt.isNotBlank())msgs.put(JSONObject().put("role",role).put("content",txt))}
    c.outputStream.use{it.write(JSONObject().put("model",model).put("messages",msgs).toString().toByteArray(StandardCharsets.UTF_8))}
    val code=c.responseCode;val stream=if(code in 200..299)c.inputStream else c.errorStream;val resp=stream?.bufferedReader()?.use{it.readText()}?:"";if(code !in 200..299)throw Exception("HTTP $code: ${resp.take(400)}")
    post("onAnswer",JSONObject(resp).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content"))
   }catch(e:Exception){post("onError",e.message?:"Lỗi mạng")}finally{c?.disconnect()}}
  }
  @JavascriptInterface fun testConnection(){post("onConnectionTest","Chế độ offline không cần kiểm tra máy chủ. Chế độ online dùng Gửi để thử API.")}
  @JavascriptInterface fun speak(text:String){runOnUiThread{tts.speak(text,TextToSpeech.QUEUE_FLUSH,null,"assistant-answer")}}
  @JavascriptInterface fun listen(){runOnUiThread{if(ActivityCompat.checkSelfPermission(this@MainActivity,Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){ActivityCompat.requestPermissions(this@MainActivity,arrayOf(Manifest.permission.RECORD_AUDIO),100);post("onError","Cấp quyền micro rồi thử lại");return@runOnUiThread};if(!SpeechRecognizer.isRecognitionAvailable(this@MainActivity)){post("onError","Thiếu dịch vụ nhận giọng nói");return@runOnUiThread};try{startActivityForResult(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply{putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL,RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);putExtra(RecognizerIntent.EXTRA_LANGUAGE,"vi-VN")},101)}catch(_:Exception){post("onError","Không mở được nhận giọng nói")}}}
 }
 private fun localPrompt(json:String,msg:String):String{val b=StringBuilder("Bạn là trợ lý AI hữu ích. Trả lời bằng tiếng Việt, rõ ràng và trực tiếp.\n");try{val a=JSONArray(json);for(i in (a.length()-12).coerceAtLeast(0) until a.length()){val o=a.getJSONObject(i);val t=o.optString("text").trim();if(t.isNotEmpty())b.append(if(o.optString("who")=="user")"Người dùng: " else "Trợ lý: ").append(t.take(3000)).append('\n')}}catch(_:Exception){b.append("Người dùng: ").append(msg).append('\n')};b.append("Trợ lý:");return b.toString()}
 private fun post(fn:String,value:String){val s=JSONObject.quote(value);runOnUiThread{if(::web.isInitialized)web.evaluateJavascript("window.$fn($s)",null)}}
 override fun onActivityResult(requestCode:Int,resultCode:Int,data:Intent?){super.onActivityResult(requestCode,resultCode,data);if(requestCode==202&&resultCode==RESULT_OK){val uri=data?.data?:return;executor.execute{try{val f=File(filesDir,"selected-model.gguf");contentResolver.openInputStream(uri)?.use{input->f.outputStream().use{output->input.copyTo(output)}}?:throw Exception("Không đọc tệp");prefs.edit().putString("modelPath",f.absolutePath).apply();post("onModelSelected","Đã chọn GGUF (${f.length()/1048576} MB)") }catch(e:Exception){post("onError","Lỗi tệp model: ${e.message}")}}}else if(requestCode==101&&resultCode==RESULT_OK){post("onRecognized",data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull().orEmpty())}}
 override fun onInit(status:Int){if(status==TextToSpeech.SUCCESS)tts.language=Locale("vi","VN")}
 override fun onDestroy(){try{if(modelLoaded)NativeEngine.stop()}catch(_:Throwable){};if(::tts.isInitialized){tts.stop();tts.shutdown()};executor.shutdown();super.onDestroy()}
}
