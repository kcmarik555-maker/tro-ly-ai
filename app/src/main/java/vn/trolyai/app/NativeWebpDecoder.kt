package vn.trolyai.app

/**
 * Thin JNI boundary for libwebp's composited animation decoder.
 *
 * The native decoder owns the compressed input and its animation canvas.
 * Only one RGBA frame is copied to the JVM at a time; callers should release
 * each byte array after processing it before requesting the next frame.
 */
internal class NativeWebpDecoder {
    external fun openNative(encoded: ByteArray): Long
    external fun infoNative(handle: Long): IntArray?
    external fun nextFrameNative(handle: Long): ByteArray?
    external fun timestampNative(handle: Long): Int
    external fun closeNative(handle: Long)
}
