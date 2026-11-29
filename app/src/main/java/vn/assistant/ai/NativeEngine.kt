package vn.assistant.ai

/** JNI boundary. Inference is run on a single background worker. */
object NativeEngine {
    init { System.loadLibrary("trolyai") }
    external fun loadModel(path: String, contextSize: Int, threads: Int): String
    external fun beginGeneration()
    external fun generate(prompt: String, maxTokens: Int, temperature: Float): String
    external fun stop()
    external fun unload()
}
