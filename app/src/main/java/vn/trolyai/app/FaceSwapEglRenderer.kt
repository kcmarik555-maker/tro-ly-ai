package vn.trolyai.app

import android.graphics.Rect
import android.media.Image
import android.opengl.EGL14
import android.opengl.EGLExt
import android.opengl.GLES20
import android.view.Surface
import org.opencv.core.Mat
import java.io.Closeable
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * GLES2 renderer for Image.YUV_420_888 -> an encoder input Surface.
 *
 * Construct, render, and close this object on the same dedicated GL thread.
 * The caller owns [encoderSurface] and releases it after the encoder is finished.
 * The input Image is read synchronously and is never retained. It handles
 * row/pixel strides and cropRect, applying the supplied BT.601/BT.709/BT.2020
 * matrix and full/limited range. Unspecified metadata uses the documented
 * BT.601 limited fallback shared with the CPU conversion path.
 *
 * This renderer only converts and draws pixels. It does not perform face swap.
 */
internal class FaceSwapEglRenderer(
    private val encoderSurface: Surface,
    private val outputWidth: Int,
    private val outputHeight: Int
) : Closeable {

    companion object {
        private const val EGL_RECORDABLE_ANDROID = 0x3142
        // A full 3840x2160 YUV420 frame needs about 12.45 MiB across Y/U/V.
        private const val MAX_STAGING_BYTES = 13L * 1024L * 1024L
        private const val VERTEX_SHADER = """
            attribute vec4 aPosition;
            attribute vec2 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = aPosition;
                vTexCoord = aTexCoord;
            }
        """
        private const val RGB_FRAGMENT_SHADER = """
            precision mediump float;
            varying vec2 vTexCoord;
            uniform sampler2D uRgb;
            void main() { vec4 bgr = texture2D(uRgb, vTexCoord); gl_FragColor = vec4(bgr.b, bgr.g, bgr.r, 1.0); }
        """
        private const val FRAGMENT_SHADER = """
            precision mediump float;
            varying vec2 vTexCoord;
            uniform sampler2D uY;
            uniform sampler2D uU;
            uniform sampler2D uV;
            uniform vec4 uColorA;
            uniform vec2 uColorB;
            void main() {
                float y = (texture2D(uY, vTexCoord).r - uColorA.x) * uColorA.y;
                // Match the CPU NV21 path: 8-bit digital neutral chroma is code 128.
                float u = texture2D(uU, vTexCoord).r - (128.0 / 255.0);
                float v = texture2D(uV, vTexCoord).r - (128.0 / 255.0);
                float r = y + uColorA.z * v;
                float g = y + uColorA.w * u + uColorB.x * v;
                float b = y + uColorB.y * u;
                gl_FragColor = vec4(r, g, b, 1.0);
            }
        """
        private val POSITIONS = floatArrayOf(
            -1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f
        )
        private val TEX_COORDS = floatArrayOf(
            0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f
        )
    }

    private var display = EGL14.EGL_NO_DISPLAY
    private var context = EGL14.EGL_NO_CONTEXT
    private var eglSurface = EGL14.EGL_NO_SURFACE
    private var colorUniformA = -1
    private var colorUniformB = -1
    private var program = 0
    private var rgbProgram = 0
    private var rgbTexture = 0
    private var rgbSamplerLocation = -1
    private var rgbPositionLocation = -1
    private var rgbTexCoordLocation = -1
    private var rgbTextureWidth = 0
    private var rgbTextureHeight = 0
    private var rgbStaging = ByteBuffer.allocateDirect(0)
    private var rgbBytes = ByteArray(0)
    private var maxTextureSize = 0
    private var positionAttributeLocation = -1
    private var textureAttributeLocation = -1
    private val samplerLocations = IntArray(3) { -1 }
    private var textures = IntArray(3)
    private val textureWidths = IntArray(3)
    private val textureHeights = IntArray(3)
    private var eglClosed = false
    private var closed = false
    private var lastPresentationTimeUs = Long.MIN_VALUE
    private val ownerThread = Thread.currentThread()
    private val positionBuffer = floatBuffer(POSITIONS)
    private val textureBuffer = floatBuffer(TEX_COORDS)
    private val transformedPositionBuffer = floatBuffer(POSITIONS)
    private val transformedTextureBuffer = floatBuffer(TEX_COORDS)
    private val rotatedCoords = FloatArray(8)
    private val planeBuffers = Array(3) { ByteBuffer.allocateDirect(0) }

    init {
        require(outputWidth in 16..3840 && outputHeight in 16..2160)
        require(outputWidth % 2 == 0 && outputHeight % 2 == 0)
        try {
            initializeEgl()
            initializeGl()
        } catch (failure: Exception) {
            close()
            if (failure is IOException) throw failure
            throw IOException("Không khởi tạo được EGL renderer.", failure)
        }
    }

    /** Render one decoded frame and submit it to the encoder surface. */
    @Throws(IOException::class)
    fun render(image: Image, presentationTimeUs: Long, rotationDegrees: Int = 0, colorProfile: FaceSwapColorProfile? = null) {
        checkThread()
        check(!eglClosed && !closed) { "EGL renderer đã đóng." }
        if (image.format != ImageFormatCompat.YUV_420_888) {
            throw IOException("Decoder không trả về ảnh YUV_420_888.")
        }
        if (presentationTimeUs < 0L || rotationDegrees !in setOf(0, 90, 180, 270)) {
            throw IOException("Timestamp hoặc góc xoay khung hình không hợp lệ.")
        }
        if (presentationTimeUs <= lastPresentationTimeUs) {
            throw IOException("Timestamp EGL phải tăng đơn điệu.")
        }
        // EGL expects nanoseconds; reject values that would overflow during conversion.
        val presentationTimeNs = try {
            Math.multiplyExact(presentationTimeUs, 1_000L)
        } catch (_: ArithmeticException) {
            throw IOException("Presentation timestamp vượt giới hạn EGL.")
        }
        if (image.width !in 1..3840 || image.height !in 1..2160) {
            throw IOException("Kích thước ảnh YUV vượt giới hạn.")
        }
        val crop = Rect(image.cropRect)
        if (crop.isEmpty || crop.left < 0 || crop.top < 0 ||
            crop.right > image.width || crop.bottom > image.height ||
            crop.width() > 3840 || crop.height() > 2160) {
            throw IOException("Vùng crop của khung hình không hợp lệ.")
        }
        // YUV 4:2:0 chroma samples cover 2x2 luma regions. An odd crop
        // origin cannot be represented without shifting chroma relative to Y;
        // reject it rather than silently producing color-edge artifacts.
        if (crop.left % 2 != 0 || crop.top % 2 != 0) {
            throw IOException("Vùng crop YUV 4:2:0 phải bắt đầu tại tọa độ chẵn.")
        }
        val planes = image.planes
        if (planes.size != 3) throw IOException("Ảnh YUV không có đủ ba plane.")
        val chromaLeft = crop.left / 2
        val chromaTop = crop.top / 2
        val chromaRight = (crop.right + 1) / 2
        val chromaBottom = (crop.bottom + 1) / 2
        val chromaWidth = chromaRight - chromaLeft
        val chromaHeight = chromaBottom - chromaTop
        val stagingBytes = crop.width().toLong() * crop.height().toLong() +
            2L * chromaWidth.toLong() * chromaHeight.toLong()
        if (stagingBytes <= 0L || stagingBytes > MAX_STAGING_BYTES) {
            throw IOException("Bộ đệm YUV vượt giới hạn bộ nhớ cho phép.")
        }
        val y = extractPlane(0, planes[0], crop.left, crop.top, crop.width(), crop.height())
        val u = extractPlane(1, planes[1], chromaLeft, chromaTop, chromaWidth, chromaHeight)
        val v = extractPlane(2, planes[2], chromaLeft, chromaTop, chromaWidth, chromaHeight)

        try {
            GLES20.glViewport(0, 0, outputWidth, outputHeight)
            GLES20.glClearColor(0f, 0f, 0f, 1f)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
            GLES20.glUseProgram(program)
            val profile = colorProfile ?: FaceSwapColorProfile(FaceSwapColorProfile.Matrix.BT601, FaceSwapColorProfile.Range.LIMITED, null)
            val color = profile.coefficients()
            GLES20.glUniform4f(colorUniformA, color.yOffset, color.yScale, color.redV, color.greenU)
            GLES20.glUniform2f(colorUniformB, color.greenV, color.blueU)

            positionBuffer.position(0)
            textureBuffer.position(0)
            GLES20.glEnableVertexAttribArray(positionAttributeLocation)
            GLES20.glVertexAttribPointer(
                positionAttributeLocation, 2, GLES20.GL_FLOAT, false, 0, positionBuffer
            )
            GLES20.glEnableVertexAttribArray(textureAttributeLocation)
            GLES20.glVertexAttribPointer(
                textureAttributeLocation, 2, GLES20.GL_FLOAT, false, 0, textureBuffer
            )

            uploadPlane(0, y, crop.width(), crop.height(), "uY")
            uploadPlane(1, u, chromaWidth, chromaHeight, "uU")
            uploadPlane(2, v, chromaWidth, chromaHeight, "uV")

            val sourceWidth = if (rotationDegrees == 90 || rotationDegrees == 270) crop.height() else crop.width()
            val sourceHeight = if (rotationDegrees == 90 || rotationDegrees == 270) crop.width() else crop.height()
            val sourceAspect = sourceWidth.toFloat() / sourceHeight.toFloat()
            val outputAspect = outputWidth.toFloat() / outputHeight.toFloat()
            val scaleX = if (sourceAspect > outputAspect) 1f else sourceAspect / outputAspect
            val scaleY = if (sourceAspect > outputAspect) outputAspect / sourceAspect else 1f
            rotatedTextureCoords(rotationDegrees, rotatedCoords)
            transformedPositionBuffer.clear()
            transformedPositionBuffer.put(floatArrayOf(
                -scaleX, -scaleY, scaleX, -scaleY,
                -scaleX, scaleY, scaleX, scaleY
            ))
            transformedPositionBuffer.position(0)
            transformedTextureBuffer.clear()
            transformedTextureBuffer.put(rotatedCoords)
            transformedTextureBuffer.position(0)
            GLES20.glVertexAttribPointer(
                positionAttributeLocation, 2, GLES20.GL_FLOAT, false, 0, transformedPositionBuffer
            )
            GLES20.glVertexAttribPointer(
                textureAttributeLocation, 2, GLES20.GL_FLOAT, false, 0, transformedTextureBuffer
            )
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            checkGl("Vẽ khung hình")

            if (!EGLExt.eglPresentationTimeANDROID(display, eglSurface, presentationTimeNs)) {
                val error = EGL14.eglGetError()
                throw IOException(
                    "Không đặt được presentation timestamp cho khung hình EGL (mã lỗi 0x" +
                        error.toString(16) + ")."
                )
            }
            if (!EGL14.eglSwapBuffers(display, eglSurface)) {
                val error = EGL14.eglGetError()
                throw IOException(
                    "Không gửi được khung hình tới encoder Surface (mã lỗi 0x" +
                        error.toString(16) + ")."
                )
            }
            // Commit the timestamp only after the frame was successfully submitted.
            lastPresentationTimeUs = presentationTimeUs
        } catch (failure: Exception) {
            if (failure is IOException) throw failure
            throw IOException("Render khung hình YUV thất bại.", failure)
        }
    }

    /**
     * Render an already processed BGR frame to the encoder.
     * The input Mat is borrowed and is never retained or released by this renderer.
     */
    @Throws(IOException::class)
    fun renderBgr(frameBgr: Mat, presentationTimeUs: Long, rotationDegrees: Int = 0) {
        checkThread()
        check(!eglClosed && !closed) { "EGL renderer đã đóng." }
        if (frameBgr.empty() || frameBgr.channels() != 3 || frameBgr.depth() != org.opencv.core.CvType.CV_8U ||
            frameBgr.cols() !in 2..3840 || frameBgr.rows() !in 2..3840 ||
            frameBgr.cols().toLong() * frameBgr.rows().toLong() > 8_000_000L
        ) throw IOException("Khung hình BGR đầu vào không hợp lệ hoặc vượt 8 MP.")
        if (presentationTimeUs < 0L || rotationDegrees !in setOf(0, 90, 180, 270) ||
            presentationTimeUs <= lastPresentationTimeUs
        ) throw IOException("Timestamp hoặc góc xoay khung hình không hợp lệ.")
        val presentationTimeNs = try { Math.multiplyExact(presentationTimeUs, 1_000L) }
            catch (_: ArithmeticException) { throw IOException("Timestamp EGL vượt giới hạn.") }
        val width = frameBgr.cols()
        val height = frameBgr.rows()
        if (width > maxTextureSize || height > maxTextureSize) throw IOException("Khung hình vượt giới hạn texture GLES.")
        try {
            val byteCount = try { Math.multiplyExact(Math.multiplyExact(width, height), 3) }
                catch (_: ArithmeticException) { throw IOException("Kích thước RGB vượt giới hạn.") }
            if (rgbBytes.size != byteCount) rgbBytes = ByteArray(byteCount)
            if (frameBgr.get(0, 0, rgbBytes) != byteCount) throw IOException("Không đọc đủ dữ liệu BGR từ khung hình.")
            if (rgbStaging.capacity() < byteCount) rgbStaging = ByteBuffer.allocateDirect(byteCount)
            rgbStaging.clear()
            rgbStaging.put(rgbBytes)
            rgbStaging.flip()
            GLES20.glViewport(0, 0, outputWidth, outputHeight)
            GLES20.glClearColor(0f, 0f, 0f, 1f)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
            GLES20.glUseProgram(rgbProgram)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTexture)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            if (rgbTextureWidth != width || rgbTextureHeight != height) {
                GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGB, width, height, 0, GLES20.GL_RGB, GLES20.GL_UNSIGNED_BYTE, null)
                checkGl("Cấp phát texture RGB")
                rgbTextureWidth = width
                rgbTextureHeight = height
            }
            GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, width, height, GLES20.GL_RGB, GLES20.GL_UNSIGNED_BYTE, rgbStaging)
            checkGl("Tải khung hình RGB")
            GLES20.glUniform1i(rgbSamplerLocation, 0)
            positionBuffer.position(0)
            textureBuffer.position(0)
            GLES20.glEnableVertexAttribArray(rgbPositionLocation)
            GLES20.glVertexAttribPointer(rgbPositionLocation, 2, GLES20.GL_FLOAT, false, 0, positionBuffer)
            GLES20.glEnableVertexAttribArray(rgbTexCoordLocation)
            GLES20.glVertexAttribPointer(rgbTexCoordLocation, 2, GLES20.GL_FLOAT, false, 0, textureBuffer)
            val sourceWidth = if (rotationDegrees == 90 || rotationDegrees == 270) height else width
            val sourceHeight = if (rotationDegrees == 90 || rotationDegrees == 270) width else height
            val sourceAspect = sourceWidth.toFloat() / sourceHeight.toFloat()
            val outputAspect = outputWidth.toFloat() / outputHeight.toFloat()
            val scaleX = if (sourceAspect > outputAspect) 1f else sourceAspect / outputAspect
            val scaleY = if (sourceAspect > outputAspect) outputAspect / sourceAspect else 1f
            rotatedTextureCoords(rotationDegrees, rotatedCoords)
            transformedPositionBuffer.clear()
            transformedPositionBuffer.put(floatArrayOf(-scaleX, -scaleY, scaleX, -scaleY, -scaleX, scaleY, scaleX, scaleY))
            transformedPositionBuffer.position(0)
            transformedTextureBuffer.clear()
            transformedTextureBuffer.put(rotatedCoords)
            transformedTextureBuffer.position(0)
            GLES20.glVertexAttribPointer(rgbPositionLocation, 2, GLES20.GL_FLOAT, false, 0, transformedPositionBuffer)
            GLES20.glVertexAttribPointer(rgbTexCoordLocation, 2, GLES20.GL_FLOAT, false, 0, transformedTextureBuffer)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            checkGl("Vẽ khung hình đã hoán đổi")
            if (!EGLExt.eglPresentationTimeANDROID(display, eglSurface, presentationTimeNs)) throw IOException("Không đặt được timestamp khung hình đã hoán đổi.")
            if (!EGL14.eglSwapBuffers(display, eglSurface)) throw IOException("Không gửi được khung hình đã hoán đổi tới encoder.")
            lastPresentationTimeUs = presentationTimeUs
        } catch (failure: Exception) {
            if (failure is IOException) throw failure
            throw IOException("Render khung hình BGR đã xử lý thất bại.", failure)
        } finally {
            // Reuse staging memory across frames; the renderer owns these buffers.
        }
    }

    /**
     * Destroy EGL resources but keep the Java encoder input Surface alive.
     * Call this after the last eglSwapBuffers() and before signaling encoder EOS.
     */
    fun closeEgl() {
        checkThread()
        if (eglClosed) return
        closeEglInternal()
    }

    override fun close() {
        checkThread()
        if (closed) return
        closeEglInternal()
        closed = true
    }

    private fun initializeEgl() {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        if (display == EGL14.EGL_NO_DISPLAY) throw IOException("Không lấy được EGL display.")
        val versions = IntArray(2)
        if (!EGL14.eglInitialize(display, versions, 0, versions, 1)) {
            val error = EGL14.eglGetError()
            throw IOException("Không khởi tạo được EGL (mã lỗi 0x" + error.toString(16) + ").")
        }
        val configAttributes = intArrayOf(
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL_RECORDABLE_ANDROID, 1,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<android.opengl.EGLConfig>(1)
        val count = IntArray(1)
        if (!EGL14.eglChooseConfig(display, configAttributes, 0, configs, 0, 1, count, 0) || count[0] == 0) {
            val error = EGL14.eglGetError()
            throw IOException("Không tìm được EGL config hỗ trợ encoder (mã lỗi 0x" + error.toString(16) + ").")
        }
        val contextAttributes = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
        context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, contextAttributes, 0)
        if (context == EGL14.EGL_NO_CONTEXT) {
            val error = EGL14.eglGetError()
            throw IOException("Không tạo được EGL context (mã lỗi 0x" + error.toString(16) + ").")
        }
        val surfaceAttributes = intArrayOf(EGL14.EGL_NONE)
        eglSurface = EGL14.eglCreateWindowSurface(display, configs[0], encoderSurface, surfaceAttributes, 0)
        if (eglSurface == EGL14.EGL_NO_SURFACE) {
            val error = EGL14.eglGetError()
            throw IOException("Không tạo được EGL window surface (mã lỗi 0x" + error.toString(16) + ").")
        }
        if (!EGL14.eglMakeCurrent(display, eglSurface, eglSurface, context)) {
            val error = EGL14.eglGetError()
            throw IOException("Không đặt được EGL context hiện hành (mã lỗi 0x" + error.toString(16) + ").")
        }
    }

    private fun initializeGl() {
        val maxTexture = IntArray(1)
        GLES20.glGetIntegerv(GLES20.GL_MAX_TEXTURE_SIZE, maxTexture, 0)
        maxTextureSize = maxTexture[0]
        if (maxTextureSize <= 0) throw IOException("Không đọc được giới hạn kích thước texture GLES.")
        program = createProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        rgbProgram = createProgram(VERTEX_SHADER, RGB_FRAGMENT_SHADER)
        rgbPositionLocation = GLES20.glGetAttribLocation(rgbProgram, "aPosition")
        rgbTexCoordLocation = GLES20.glGetAttribLocation(rgbProgram, "aTexCoord")
        rgbSamplerLocation = GLES20.glGetUniformLocation(rgbProgram, "uRgb")
        if (rgbPositionLocation < 0 || rgbTexCoordLocation < 0 || rgbSamplerLocation < 0) throw IOException("Shader RGB thiếu thuộc tính hoặc sampler.")
        val rgbTextureIds = IntArray(1)
        GLES20.glGenTextures(1, rgbTextureIds, 0)
        rgbTexture = rgbTextureIds[0]
        if (rgbTexture == 0) throw IOException("Không cấp phát được texture RGB.")
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rgbTexture)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        positionAttributeLocation = GLES20.glGetAttribLocation(program, "aPosition")
        textureAttributeLocation = GLES20.glGetAttribLocation(program, "aTexCoord")
        if (positionAttributeLocation < 0 || textureAttributeLocation < 0) {
            throw IOException("Shader GLES thiếu thuộc tính tọa độ đỉnh hoặc texture.")
        }
        colorUniformA = GLES20.glGetUniformLocation(program, "uColorA")
        colorUniformB = GLES20.glGetUniformLocation(program, "uColorB")
        if (colorUniformA < 0 || colorUniformB < 0) throw IOException("Shader YUV thiếu hệ số màu.")
        val samplerNames = arrayOf("uY", "uU", "uV")
        for (unit in samplerNames.indices) {
            samplerLocations[unit] = GLES20.glGetUniformLocation(program, samplerNames[unit])
            if (samplerLocations[unit] < 0) {
                throw IOException("Shader GLES thiếu uniform ${samplerNames[unit]}.")
            }
        }
        checkGl("Kiểm tra sampler shader")
        textures = IntArray(3)
        GLES20.glGenTextures(3, textures, 0)
        checkGl("Cấp phát texture YUV")
        if (textures.any { it == 0 }) {
            throw IOException("Không cấp phát đủ ba texture YUV.")
        }
        for (unit in 0..2) {
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[unit])
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        }
        // Sampler uniforms are assigned during render(), after glUseProgram().
        checkGl("Khởi tạo GLES")
    }

    @Throws(IOException::class)
    private fun uploadPlane(unit: Int, data: ByteBuffer, width: Int, height: Int, uniform: String) {
        if (width <= 0 || height <= 0 || width > maxTextureSize || height > maxTextureSize) {
            throw IOException("Kích thước plane vượt giới hạn texture GLES của thiết bị.")
        }
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[unit])
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
        if (textureWidths[unit] != width || textureHeights[unit] != height) {
            // Allocate GPU storage only when the plane dimensions change. Re-uploading
            // with glTexImage2D on every frame can repeatedly allocate large 4K textures.
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, width, height, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, null
            )
            val allocationError = GLES20.glGetError()
            if (allocationError != GLES20.GL_NO_ERROR) {
                throw IOException("Không cấp phát được texture YUV: 0x" + allocationError.toString(16))
            }
            textureWidths[unit] = width
            textureHeights[unit] = height
        }
        GLES20.glTexSubImage2D(
            GLES20.GL_TEXTURE_2D, 0, 0, 0, width, height,
            GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, data
        )
        val uploadError = GLES20.glGetError()
        if (uploadError != GLES20.GL_NO_ERROR) {
            val reason = when (uploadError) {
                GLES20.GL_OUT_OF_MEMORY -> "GPU không đủ bộ nhớ"
                GLES20.GL_INVALID_VALUE, GLES20.GL_INVALID_OPERATION -> "dữ liệu hoặc texture không hợp lệ"
                else -> "lỗi GLES"
            }
            throw IOException("Không tải được dữ liệu plane YUV ($reason): 0x" + uploadError.toString(16))
        }
        val location = samplerLocations[unit]
        if (location < 0) {
            throw IOException("Shader GLES thiếu uniform $uniform.")
        }
        GLES20.glUniform1i(location, unit)
        checkGl("Thiết lập uniform $uniform")
    }

    private fun extractPlane(
        bufferIndex: Int,
        plane: Image.Plane,
        startX: Int,
        startY: Int,
        width: Int,
        height: Int
    ): ByteBuffer {
        if (bufferIndex !in planeBuffers.indices || width <= 0 || height <= 0 ||
            startX < 0 || startY < 0 || plane.rowStride <= 0 || plane.pixelStride <= 0) {
            throw IOException("Stride hoặc kích thước plane không hợp lệ.")
        }
        val needed = try {
            Math.multiplyExact(width, height)
        } catch (_: ArithmeticException) {
            throw IOException("Kích thước plane YUV vượt giới hạn.")
        }
        var result = planeBuffers[bufferIndex]
        if (result.capacity() < needed) {
            result = ByteBuffer.allocateDirect(needed)
            planeBuffers[bufferIndex] = result
        }
        result.clear()
        val source = plane.buffer.duplicate()
        val base = source.position().toLong()
        val limit = source.limit().toLong()
        for (row in 0 until height) {
            val rowStart = base + (startY.toLong() + row) * plane.rowStride.toLong() +
                startX.toLong() * plane.pixelStride.toLong()
            for (column in 0 until width) {
                val offset = rowStart + column.toLong() * plane.pixelStride.toLong()
                if (offset < base || offset >= limit) {
                    throw IOException("Plane YUV bị thiếu dữ liệu hoặc stride không hợp lệ.")
                }
                result.put(source.get(offset.toInt()))
            }
        }
        result.flip()
        return result
    }

    private fun rotatedTextureCoords(degrees: Int, result: FloatArray) {
        for (i in 0 until 4) {
            val x = TEX_COORDS[i * 2]
            val y = TEX_COORDS[i * 2 + 1]
            when (degrees) {
                90 -> {
                    result[i * 2] = y
                    result[i * 2 + 1] = 1f - x
                }
                180 -> {
                    result[i * 2] = 1f - x
                    result[i * 2 + 1] = 1f - y
                }
                270 -> {
                    result[i * 2] = 1f - y
                    result[i * 2 + 1] = x
                }
                else -> {
                    result[i * 2] = x
                    result[i * 2 + 1] = y
                }
            }
        }
    }

    private fun createProgram(vertex: String, fragment: String): Int {
        val vertexShader = compileShader(GLES20.GL_VERTEX_SHADER, vertex)
        var fragmentShader = 0
        var result = 0
        try {
            fragmentShader = compileShader(GLES20.GL_FRAGMENT_SHADER, fragment)
            result = GLES20.glCreateProgram()
            if (result == 0) throw IOException("Không tạo được GLES program.")
            GLES20.glAttachShader(result, vertexShader)
            GLES20.glAttachShader(result, fragmentShader)
            GLES20.glLinkProgram(result)
            val status = IntArray(1)
            GLES20.glGetProgramiv(result, GLES20.GL_LINK_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES20.glGetProgramInfoLog(result)
                throw IOException("Liên kết shader thất bại: $log")
            }
            return result
        } catch (failure: Exception) {
            if (result != 0) GLES20.glDeleteProgram(result)
            throw failure
        } finally {
            GLES20.glDeleteShader(vertexShader)
            if (fragmentShader != 0) GLES20.glDeleteShader(fragmentShader)
        }
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type)
        if (shader == 0) {
            throw IOException("Không cấp phát được đối tượng shader GLES.")
        }
        GLES20.glShaderSource(shader, source)
        GLES20.glCompileShader(shader)
        val status = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES20.glGetShaderInfoLog(shader)
            GLES20.glDeleteShader(shader)
            throw IOException("Biên dịch shader thất bại: $log")
        }
        return shader
    }

    private fun checkGl(stage: String) {
        val error = GLES20.glGetError()
        if (error != GLES20.GL_NO_ERROR) throw IOException("$stage lỗi GLES: 0x${error.toString(16)}")
    }

    private fun closeEglInternal() {
        if (eglClosed) return
        if (display != EGL14.EGL_NO_DISPLAY) {
            if (context != EGL14.EGL_NO_CONTEXT &&
                EGL14.eglMakeCurrent(display, eglSurface, eglSurface, context)
            ) {
                if (textures.any { it != 0 }) GLES20.glDeleteTextures(textures.size, textures, 0)
                if (rgbTexture != 0) GLES20.glDeleteTextures(1, intArrayOf(rgbTexture), 0)
                if (program != 0) GLES20.glDeleteProgram(program)
                if (rgbProgram != 0) GLES20.glDeleteProgram(rgbProgram)
            }
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            if (eglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, eglSurface)
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
        }
        textures.fill(0)
        program = 0
        rgbProgram = 0
        rgbTexture = 0
        rgbTextureWidth = 0
        rgbTextureHeight = 0
        rgbStaging = ByteBuffer.allocateDirect(0)
        rgbBytes = ByteArray(0)
        textureWidths.fill(0)
        textureHeights.fill(0)
        display = EGL14.EGL_NO_DISPLAY
        context = EGL14.EGL_NO_CONTEXT
        eglSurface = EGL14.EGL_NO_SURFACE
        eglClosed = true
        // Drop references to native direct buffers promptly after GL work ends.
        for (index in planeBuffers.indices) {
            planeBuffers[index] = ByteBuffer.allocateDirect(0)
        }
    }

    private fun checkThread() {
        check(Thread.currentThread() === ownerThread) { "EGL phải được dùng trên cùng một luồng." }
    }

    private fun floatBuffer(values: FloatArray): FloatBuffer =
        ByteBuffer.allocateDirect(values.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(values); position(0) }

    private object ImageFormatCompat {
        const val YUV_420_888 = 35
    }
}
