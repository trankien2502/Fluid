package com.oreca.kotlinbaseforopengles

import android.content.Context
import android.graphics.BitmapFactory
import android.opengl.GLES32
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.util.Log
import android.view.MotionEvent
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random


class Particle2SimulationRenderer(private val context: Context) : GLSurfaceView.Renderer {

    // Configuration
    private var config = Config(
        colorList = mutableListOf(
            // Deep Sky Blue (1E, 90, FF)
            Color(0x1E / 255.0f, 0x90 / 255.0f, 0xFF / 255.0f),
            // Soft Cyan (4D, C3, D9)
            Color(0x4D / 255.0f, 0xC3 / 255.0f, 0xD9 / 255.0f),
            // Azure/Bright Cyan (00, BF, FF)
            Color(0x00 / 255.0f, 0xBF / 255.0f, 0xFF / 255.0f)
        ),
        particleSize = 0.012f,
        maxParticles = 1800,
        spawnRate = 600,
        attractionForce = 1.0f
    )

    // Shader Programs
    private var copyProgram: ShaderProgram? = null
    private var velocity: DoubleFBO? = null

    // Dithering texture for bloom
    private var ditheringTexture: Int? = null

    fun loadTexture(context: Context, resourceId: Int): Int {
        val textureHandle = IntArray(1)
        GLES32.glGenTextures(1, textureHandle, 0)

        if (textureHandle[0] != 0) {
            // Load ảnh thành Bitmap
            val options = BitmapFactory.Options().apply { inScaled = false }
            val bitmap = BitmapFactory.decodeResource(context.resources, resourceId, options)

            // Bind texture
            GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, textureHandle[0])

            // Thiết lập tham số lọc
            GLES32.glTexParameteri(
                GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR
            )
            GLES32.glTexParameteri(
                GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR
            )

            // Nạp bitmap vào GPU
            GLUtils.texImage2D(GLES32.GL_TEXTURE_2D, 0, bitmap, 0)

            // Giải phóng bitmap sau khi load
            bitmap.recycle()
        } else {
            throw RuntimeException("Không tạo được texture.")
        }

        return textureHandle[0]
    }

    // Pointers for touch input
    private val pointers = mutableListOf(Pointer())
    private val splatStack = mutableListOf<Int>()

    // Timing
    private var lastUpdateTime = System.currentTimeMillis()
    private var colorUpdateTimer = 0f

    private var autoSplatTimer = 0f

    // Screen dimensions
    private var width = 0
    private var height = 0

    // Vertex buffer for full-screen quad
    private var quadBuffer: FloatBuffer? = null
    private var quadVBO = 0
    private var quadVAO = 0
    private var isTouching = false

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES32.glClearColor(0f, 0f, 0f, 1f)
        initQuad()
        initShaders()
        initParticleBuffers()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        this.width = width
        this.height = height
        GLES32.glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        val dt = calcDeltaTime()
        totalTime += dt

        spawnParticles(dt)
        updateParticles(dt)
        // 2. RENDERING (Chỉ vẽ Hạt)
        GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, 0)
        GLES32.glViewport(0, 0, width, height)
        GLES32.glClearColor(0f, 0f, 0f, 1f) // Nền đen
        GLES32.glClear(GLES32.GL_COLOR_BUFFER_BIT)

        renderParticles() // Vẽ các hạt
    }

    private fun initQuad() {
        // Full-screen quad vertices
        val vertices = floatArrayOf(
            -1f, -1f, -1f, 1f, 1f, 1f, 1f, -1f
        )

        quadBuffer = ByteBuffer.allocateDirect(vertices.size * 4).order(ByteOrder.nativeOrder())
            .asFloatBuffer().put(vertices)
        quadBuffer?.position(0)

        val vbos = IntArray(1)
        GLES32.glGenBuffers(1, vbos, 0)
        quadVBO = vbos[0]

        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, quadVBO)
        GLES32.glBufferData(
            GLES32.GL_ARRAY_BUFFER, vertices.size * 4, quadBuffer, GLES32.GL_STATIC_DRAW
        )

        val vaos = IntArray(1)
        GLES32.glGenVertexArrays(1, vaos, 0)
        quadVAO = vaos[0]

        GLES32.glBindVertexArray(quadVAO)
        GLES32.glEnableVertexAttribArray(0)
        GLES32.glVertexAttribPointer(0, 2, GLES32.GL_FLOAT, false, 0, 0)
        GLES32.glBindVertexArray(0)
    }

    private fun initShaders() {
        val particleVertexShader = """
            #version 320 es
            precision highp float;
            
            layout(location = 0) in vec2 aVertex;
            layout(location = 1) in vec2 aPosition;
            layout(location = 2) in float aLife;
            layout(location = 3) in float aRotation;
            layout(location = 4) in vec3 aColor;
            layout(location = 5) in float aStretch; // ⭐ MỚI: Hệ số kéo dài
            
            uniform float aspectRatio;
            uniform float particleSize;
            
            out float vLife;
            out vec3 vColor;
            
            void main() {
                vLife = aLife;
                vColor = aColor;
                
                vec2 center = aPosition; 
                
                // ⭐ Lấy Hướng: Dùng hướng mặc định (dọc) vì vận tốc Ziczac quá phức tạp
                // Thay vì dùng aVelocity, chúng ta giả định trục dài là trục Y (dọc)
                vec2 particleDirection = vec2(0.0, 1.0);
                vec2 particlePerpendicular = vec2(1.0, 0.0);
                
                // 1. Áp dụng Kéo dài (Stretch) và Kích thước (Size)
                // aVertex.y (trục dài) * aStretch * size
                // aVertex.x (trục ngắn) * size
                vec2 localOffset = (particleDirection * aVertex.y * aStretch + 
                                    particlePerpendicular * aVertex.x) * particleSize;
                
                // 2. Áp dụng Xoay
                float rad = radians(aRotation);
                float c = cos(rad);
                float s = sin(rad);
                mat2 rotMatrix = mat2(
                    c, -s,
                    s, c
                );
                vec2 rotatedOffset = rotMatrix * localOffset; 
                
                // 3. Điều chỉnh Aspect Ratio
                rotatedOffset.x *= aspectRatio;
                
                vec2 finalPos = center + rotatedOffset;
                
                gl_Position = vec4(finalPos * 2.0 - 1.0, 0.0, 1.0);
            }
        """.trimIndent()

        // ⭐ FRAGMENT SHADER cho Hạt (Sử dụng vColor)
        val particleFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in float vLife;
            in vec3 vColor;
            out vec4 fragColor;
            
            void main() {
                // Tạo hiệu ứng phát sáng nhẹ
                float glow = vLife * 0.5 + 0.5;
                
                // Sử dụng màu cố định và áp dụng hiệu ứng glow/life
                fragColor = vec4(vColor * glow, vLife);
            }
        """.trimIndent()

        // Khởi tạo program
        particlesProgram = ShaderProgram(particleVertexShader, particleFragmentShader)

        // Create dithering texture
//        ditheringTexture = createDitheringTexture()
        ditheringTexture = loadTexture(context, R.drawable.my_texture)
    }

    private fun createDitheringTexture(): Int {
        val size = 128
        val data = ByteArray(size * size * 3)

        // Generate blue noise pattern (simplified)
        for (i in data.indices step 3) {
            val value = (Random.nextFloat() * 255).toInt().toByte()
            data[i] = value
            data[i + 1] = value
            data[i + 2] = value
        }

        val textures = IntArray(1)
        GLES32.glGenTextures(1, textures, 0)
        val texture = textures[0]

        GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, texture)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_S, GLES32.GL_REPEAT)
        GLES32.glTexParameteri(GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_T, GLES32.GL_REPEAT)

        val buffer = ByteBuffer.allocateDirect(data.size).apply {
            put(data)
            position(0)
        }

        GLES32.glTexImage2D(
            GLES32.GL_TEXTURE_2D,
            0,
            GLES32.GL_RGB,
            size,
            size,
            0,
            GLES32.GL_RGB,
            GLES32.GL_UNSIGNED_BYTE,
            buffer
        )

        return texture
    }

    private fun calcDeltaTime(): Float {
        val now = System.currentTimeMillis()
        var dt = (now - lastUpdateTime) / 1000f
        dt = min(dt, 0.016666f)
        lastUpdateTime = now
        return dt
    }
    private fun generateColor(): Color {
        // 1. Kiểm tra xem danh sách có màu nào không
        if (config.colorList.isNotEmpty()) {
            // 2. Chọn ngẫu nhiên một màu từ colorList
            val index = Random.nextInt(config.colorList.size)
            val selectedColor = config.colorList[index]

            // 3. Trả về một bản sao của màu đó (vì chúng ta sửa đổi cường độ sau này)
            // Lưu ý: Chúng ta cần nhân 0.15f sau khi chọn màu
            return Color(
                selectedColor.r * 0.15f,
                selectedColor.g * 0.15f,
                selectedColor.b * 0.15f
            )
        }

        // 4. Fallback (Nếu danh sách rỗng, sử dụng logic HSV cũ hoặc trả về màu đen)
        // Tôi đề xuất sử dụng logic HSV cũ để tránh lỗi nếu danh sách bị xóa.
        val hsv = HSVtoRGB(Random.nextFloat(), 1f, 1f)
        return Color(hsv.r * 0.15f, hsv.g * 0.15f, hsv.b * 0.15f)
    }

    private fun HSVtoRGB(h: Float, s: Float, v: Float): Color {
        val i = floor(h * 6f).toInt()
        val f = h * 6f - i
        val p = v * (1f - s)
        val q = v * (1f - f * s)
        val t = v * (1f - (1f - f) * s)

        return when (i % 6) {
            0 -> Color(v, t, p)
            1 -> Color(q, v, p)
            2 -> Color(p, v, t)
            3 -> Color(p, q, v)
            4 -> Color(t, p, v)
            5 -> Color(v, p, q)
            else -> Color(0f, 0f, 0f)
        }
    }

    private fun getResolution(resolution: Int): Resolution {
        var aspectRatio = width.toFloat() / height.toFloat()
        if (aspectRatio < 1) aspectRatio = 1f / aspectRatio

        val min = resolution
        val max = (resolution * aspectRatio).toInt()

        return if (width > height) {
            Resolution(max, min)
        } else {
            Resolution(min, max)
        }
    }

    // Touch handling
    fun handleTouchEvent(event: MotionEvent): Boolean {
        synchronized(pointers) {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                    isTouching = true
                    val index = event.actionIndex
                    val pointer =
                        if (pointers.size > index) pointers[index] else Pointer().also {
                            pointers.add(
                                it
                            )
                        }
                    updatePointerDown(
                        pointer, event.getPointerId(index), event.getX(index), event.getY(index)
                    )
                }

                MotionEvent.ACTION_MOVE -> {
                    for (i in 0 until event.pointerCount) {
                        val pointerId = event.getPointerId(i)
                        val pointer = pointers.find { it.id == pointerId }

                        if (pointer != null) {
                            updatePointerMove(pointer, event.getX(i), event.getY(i))
                            Log.d("kientt_", "x: ${event.getX(i)} , y: ${event.getY(i)}")
                        }
                    }
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> {
                    val index = event.actionIndex
                    val pointerId = event.getPointerId(index)
                    pointers.removeAll { it.id == pointerId } // Xóa khỏi danh sách
                }
            }
            isTouching = pointers.isNotEmpty()
        }
        return true
    }

    private fun updatePointerDown(pointer: Pointer, id: Int, posX: Float, posY: Float) {
        pointer.id = id
        pointer.down = true
        pointer.moved = false
        pointer.texcoordX = posX / width
        pointer.texcoordY = 1f - posY / height
        pointer.prevTexcoordX = pointer.texcoordX
        pointer.prevTexcoordY = pointer.texcoordY
        pointer.deltaX = 0f
        pointer.deltaY = 0f
        pointer.color = generateColor()
    }

    private fun updatePointerMove(pointer: Pointer, posX: Float, posY: Float) {
        pointer.prevTexcoordX = pointer.texcoordX
        pointer.prevTexcoordY = pointer.texcoordY
        pointer.texcoordX = posX / width
        pointer.texcoordY = 1f - posY / height
        pointer.deltaX = pointer.texcoordX - pointer.prevTexcoordX
        pointer.deltaY = pointer.texcoordY - pointer.prevTexcoordY
        pointer.moved = pointer.deltaX != 0f || pointer.deltaY != 0f
    }

    // Data classes
    data class Config(
        val colorList: MutableList<Color> = mutableListOf(),
        // Tổng số lượng hạt cố định trên màn hình
        var maxParticles: Int = 500,

        // Kích thước cạnh của hạt hình vuông (Normalized screen space, ví dụ 0.005)
        var particleSize: Float = 0.005f,

        // Tốc độ tạo hạt mới để duy trì số lượng cố định (hạt/giây)
        var spawnRate: Int = 50,

        // Cường độ hút/đẩy khi chạm
        var attractionForce: Float = 1.0f,

        // Tốc độ hạt biến mất sau khi thả tay (0.01f là chậm)
        var fadeSpeed: Float = 0.01f
    )

    data class Color(var r: Float, var g: Float, var b: Float)

    data class Pointer(
        var id: Int = -1,
        var texcoordX: Float = 0f,
        var texcoordY: Float = 0f,
        var prevTexcoordX: Float = 0f,
        var prevTexcoordY: Float = 0f,
        var deltaX: Float = 0f,
        var deltaY: Float = 0f,
        var down: Boolean = false,
        var moved: Boolean = false,
        var color: Color = Color(0f, 0f, 0f)
    )

    data class Resolution(val width: Int, val height: Int)

    inner class FBO(val width: Int, val height: Int, internalFormat: Int, format: Int) {
        val texture: Int
        val fbo: Int
        val texelSizeX: Float = 1f / width
        val texelSizeY: Float = 1f / height

        init {
            val textures = IntArray(1)
            GLES32.glGenTextures(1, textures, 0)
            texture = textures[0]

            GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, texture)
            GLES32.glTexParameteri(
                GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MIN_FILTER, GLES32.GL_LINEAR
            )
            GLES32.glTexParameteri(
                GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_MAG_FILTER, GLES32.GL_LINEAR
            )
            GLES32.glTexParameteri(
                GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_S, GLES32.GL_CLAMP_TO_EDGE
            )
            GLES32.glTexParameteri(
                GLES32.GL_TEXTURE_2D, GLES32.GL_TEXTURE_WRAP_T, GLES32.GL_CLAMP_TO_EDGE
            )
            GLES32.glTexImage2D(
                GLES32.GL_TEXTURE_2D,
                0,
                internalFormat,
                width,
                height,
                0,
                format,
                GLES32.GL_HALF_FLOAT,
                null
            )

            val fbos = IntArray(1)
            GLES32.glGenFramebuffers(1, fbos, 0)
            fbo = fbos[0]

            GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, fbo)
            GLES32.glFramebufferTexture2D(
                GLES32.GL_FRAMEBUFFER, GLES32.GL_COLOR_ATTACHMENT0, GLES32.GL_TEXTURE_2D, texture, 0
            )
            GLES32.glViewport(0, 0, width, height)
            GLES32.glClear(GLES32.GL_COLOR_BUFFER_BIT)
            GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, 0)
        }

        fun delete() {
            GLES32.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
            GLES32.glDeleteTextures(1, intArrayOf(texture), 0)
        }
    }

    inner class DoubleFBO(val width: Int, val height: Int, internalFormat: Int, format: Int) {
        var read: FBO = FBO(width, height, internalFormat, format)
        var write: FBO = FBO(width, height, internalFormat, format)
        val texelSizeX: Float = 1f / width
        val texelSizeY: Float = 1f / height

        fun swap() {
            val temp = read
            read = write
            write = temp
        }
    }

    inner class ShaderProgram(vertexShaderSource: String, fragmentShaderSource: String) {
        private val program: Int
        private val uniforms = mutableMapOf<String, Int>()

        init {
            val vertexShader =
                ShaderUtils.compileShader(GLES32.GL_VERTEX_SHADER, vertexShaderSource)
            val fragmentShader =
                ShaderUtils.compileShader(GLES32.GL_FRAGMENT_SHADER, fragmentShaderSource)

            program = ShaderUtils.createProgram(vertexShader, fragmentShader)

            GLES32.glDeleteShader(vertexShader)
            GLES32.glDeleteShader(fragmentShader)
        }

        fun use() {
            GLES32.glUseProgram(program)
        }

        fun delete() {
            GLES32.glDeleteProgram(program)
        }

        fun getUniformLocation(name: String): Int {
            if (!uniforms.containsKey(name)) {
                uniforms[name] = GLES32.glGetUniformLocation(program, name)
            }
            return uniforms[name] ?: -1
        }

        fun setUniform(name: String, value: Float) {
            GLES32.glUniform1f(getUniformLocation(name), value)
        }

        fun setUniform(name: String, value: Int) {
            GLES32.glUniform1i(getUniformLocation(name), value)
        }

        fun setUniform(name: String, x: Float, y: Float) {
            GLES32.glUniform2f(getUniformLocation(name), x, y)
        }

        fun setUniform(name: String, x: Float, y: Float, z: Float) {
            GLES32.glUniform3f(getUniformLocation(name), x, y, z)
        }

        fun setTexture(name: String, texture: Int, unit: Int) {
            GLES32.glActiveTexture(GLES32.GL_TEXTURE0 + unit)
            GLES32.glBindTexture(GLES32.GL_TEXTURE_2D, texture)
            GLES32.glUniform1i(getUniformLocation(name), unit)
        }
    }
    // Trong FluidSimulationRenderer.kt

    fun cleanup() {
        // Dọn dẹp Framebuffers
        velocity?.read?.delete()
        velocity?.write?.delete()

        // Xóa Programs và Quad
        GLES32.glDeleteBuffers(1, intArrayOf(quadVBO), 0)
        GLES32.glDeleteVertexArrays(1, intArrayOf(quadVAO), 0)
    }

    private val particles = mutableListOf<Particle>()
    private var particlesProgram: ShaderProgram? = null // Shader để vẽ hạt
    private var particleTimer = 0f // Timer để tạo hạt mới
    private var particleVBO = 0 // VBO để lưu trữ dữ liệu hạt (vị trí/kích thước)
    private var particleVAO = 0 // VAO cho hạt
    private var baseQuadVBO = 0// Quad cơ sở (4 đỉnh)
    private var totalTime = 0f

    data class Vec2(var x: Float, var y: Float)

    data class Particle(
        var position: Vec2, // Vị trí (x, y) trên màn hình chuẩn hóa [0, 1]
        var velocity: Vec2, // Vận tốc (dx, dy)
        var life: Float = 1.0f, // Tuổi thọ hiện tại (0.0 đến 1.0) - dùng để fade
        var targetLife: Float = 1.0f, // Tuổi thọ mục tiêu (sẽ giảm khi thả tay)
        var size: Float, // Kích thước hạt (dùng để vẽ)
        var active: Boolean = true, // Hạt còn hoạt động hay không
        val color: Color = Color(0.0f, 1.0f, 0.0f),
        var rotation: Float = Random.nextFloat() * 360f,
        var rotationSpeed: Float = Random.nextFloat() * 2f + 0.5f,
        var stretchFactor: Float = 1.0f,
        var lifeTime: Float = 3.0f,
        var maxLifeTime: Float
    )

    private fun initParticleBuffers() {
        // Dữ liệu 4 đỉnh Quad cơ sở (dùng chung cho mọi hạt)
        val quadVertices = floatArrayOf(
            -0.5f, -0.5f, 0.5f, -0.5f,
            -0.5f, 0.5f, 0.5f, 0.5f
        )

        val buffers = IntArray(2)
        GLES32.glGenBuffers(2, buffers, 0)
        baseQuadVBO = buffers[0]
        particleVBO = buffers[1]

        val vaos = IntArray(1)
        GLES32.glGenVertexArrays(1, vaos, 0)
        particleVAO = vaos[0]

        GLES32.glBindVertexArray(particleVAO)

        // A. QUAD VBO (layout location 0)
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, baseQuadVBO)
        GLES32.glBufferData(
            GLES32.GL_ARRAY_BUFFER, quadVertices.size * 4,
            FloatBuffer.wrap(quadVertices), GLES32.GL_STATIC_DRAW
        )
        GLES32.glEnableVertexAttribArray(0)
        GLES32.glVertexAttribPointer(0, 2, GLES32.GL_FLOAT, false, 2 * 4, 0)
        GLES32.glVertexAttribDivisor(0, 0) // Dùng cho TẤT CẢ Instance

        // B. INSTANCE VBO
        // Kích thước mỗi Instance: 8 floats (Pos: 2, Life: 1, Rotation: 1, Color: 3, Stretch: 1)
        val instanceStride = 8 * 4
        val maxInstanceDataSize = config.maxParticles * instanceStride
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, particleVBO)
        GLES32.glBufferData(
            GLES32.GL_ARRAY_BUFFER,
            maxInstanceDataSize,
            null,
            GLES32.GL_DYNAMIC_DRAW
        )

        // 1: aPosition (vec2), Offset 0
        GLES32.glEnableVertexAttribArray(1)
        GLES32.glVertexAttribPointer(1, 2, GLES32.GL_FLOAT, false, instanceStride, 0)
        GLES32.glVertexAttribDivisor(1, 1)

        // 2: aLife (float), Offset 8
        GLES32.glEnableVertexAttribArray(2)
        GLES32.glVertexAttribPointer(2, 1, GLES32.GL_FLOAT, false, instanceStride, 2 * 4)
        GLES32.glVertexAttribDivisor(2, 1)

        // 3: aRotation (float), Offset 12
        GLES32.glEnableVertexAttribArray(3)
        GLES32.glVertexAttribPointer(3, 1, GLES32.GL_FLOAT, false, instanceStride, 3 * 4)
        GLES32.glVertexAttribDivisor(3, 1)

        // 4: aColor (vec3), Offset 16
        GLES32.glEnableVertexAttribArray(4)
        GLES32.glVertexAttribPointer(4, 3, GLES32.GL_FLOAT, false, instanceStride, 4 * 4)
        GLES32.glVertexAttribDivisor(4, 1)

        // ⭐ 5: aStretch (float), Offset 28 (7 * 4)
        GLES32.glEnableVertexAttribArray(5)
        GLES32.glVertexAttribPointer(5, 1, GLES32.GL_FLOAT, false, instanceStride, 7 * 4)
        GLES32.glVertexAttribDivisor(5, 1)

        GLES32.glBindVertexArray(0)
    }

    private fun updateParticles(dt: Float) {
        val activePointersCopy = synchronized(pointers) {
            if (isTouching && pointers.isNotEmpty()) {
                pointers.toList() // Tạo bản sao an toàn
            } else {
                emptyList()
            }
        }
        val friction = 0.75f //ma sát
        val killRadius = config.particleSize * 1.0f //roi vao vung nay sẽ bị kill
        val dampingFactor = 15.0f   // Hệ số ma sát đuổi theo (Kiểm soát overshoot)
        val mass = 0.5f            // Khối lượng của hạt (giả định)
        val attractionStrength = 2f // he so luc keo
        val MIN_DIST_SQ =
            killRadius * killRadius // ngưỡng tính toán lực kéo, nhỏ hơn thì ko tính toán

        val isMultiTouching = activePointersCopy.isNotEmpty()

        for (i in particles.size - 1 downTo 0) {
            val p = particles[i]
            // 1. Giảm bộ đếm thời gian chính xác
            p.lifeTime -= dt

            // 2. Cập nhật giá trị Life cho hiệu ứng mờ dần (Fade Out)
            val normalizedLife = p.lifeTime / p.maxLifeTime
            // Nội suy mượt mà: p.life sẽ giảm dần từ 1.0 về 0.0, dùng cho shader
            p.life = p.life * 0.9f + normalizedLife * 0.1f

            // 3. HARD KILL DỰA TRÊN THỜI GIAN
            if (p.lifeTime <= 0f) {
                particles.removeAt(i)
                continue // Chuyển sang hạt tiếp theo
            }
            // (Logic rotation)
            p.rotation += p.rotationSpeed * dt * 100f
            p.rotation %= 360f

            // =======================================================
            // ⭐ BƯỚC 1: XÁC ĐỊNH ĐIỂM CHẠM GẦN NHẤT ⭐
            // =======================================================
            var closestAttractionPoint: Vec2? = null
            var minDistSq = Float.MAX_VALUE
            var finalDirectionX = 0f
            var finalDirectionY = 0f

            if (isMultiTouching) {
                for (ptr in activePointersCopy) {
                    // Tọa độ của điểm chạm hiện tại
                    val ptrPos = Vec2(ptr.texcoordX, ptr.texcoordY)

                    val directionX = ptrPos.x - p.position.x
                    val directionY = ptrPos.y - p.position.y
                    val currentDistSq = directionX * directionX + directionY * directionY
                    val currentDist = sqrt(currentDistSq)
                    // Nếu điểm chạm này gần hơn điểm gần nhất đã tìm thấy
                    if (currentDist < minDistSq) {
                        minDistSq = currentDistSq
                        closestAttractionPoint = ptrPos
                        finalDirectionX = directionX // Lưu hướng của điểm gần nhất
                        finalDirectionY = directionY // Lưu hướng của điểm gần nhất
                    }
                }
            }
            // Sử dụng điểm gần nhất để áp dụng lực
            val attractionPoint = closestAttractionPoint
            val distSq = minDistSq
            val dist = sqrt(minDistSq)

            if (attractionPoint != null) {
                // --- KỊCH BẢN 1: ĐANG CHẠM (Soft Tracking & Hard Kill) ---
                // 1. HARD KILL DỰA TRÊN KHOẢNG CÁCH (Logic hố đen)
                if (dist < killRadius) {
                    particles.removeAt(i)
                    continue
                }

                // 2. Tính toán Lực
                if (dist > killRadius) {
                    // F_attraction = k / r^2: Mạnh hơn khi gần
                    val clampedDistSq = max(distSq, MIN_DIST_SQ)

                    // Lực hút Tăng cường
                    val attractionAccelerationMagnitude = attractionStrength * dt / clampedDistSq

                    val attractionForceX = finalDirectionX * attractionAccelerationMagnitude
                    val attractionForceY = finalDirectionY * attractionAccelerationMagnitude


                    // Lực Cản/Ma sát Tương đối (Damping Force)
                    val dampingForceX = -dampingFactor * p.velocity.x * dt
                    val dampingForceY = -dampingFactor * p.velocity.y * dt

                    // Tổng lực và Cập nhật vận tốc
                    val totalForceX = attractionForceX + dampingForceX
                    val totalForceY = attractionForceY + dampingForceY

                    p.velocity.x += totalForceX / mass
                    p.velocity.y += totalForceY / mass
                }
            } else {
                // --- KỊCH BẢN 2: KHÔNG CHẠM (Trôi dạt & Tĩnh) ---
                p.velocity.x *= friction
                p.velocity.y *= friction
            }
            // Cập nhật Life và Vị trí
            p.life = p.life * 0.9f + p.targetLife * 0.1f
            p.position.x += p.velocity.x * dt
            p.position.y += p.velocity.y * dt
        }
    }

    private fun renderParticles() {
        if (particles.isEmpty()) return

        particlesProgram?.use()

        // Cấu hình Blending (Addictive Blending cho hiệu ứng phát sáng)
        GLES32.glEnable(GLES32.GL_BLEND)
        GLES32.glBlendFunc(GLES32.GL_ONE, GLES32.GL_ONE)

        // Cung cấp Uniforms
        particlesProgram?.setUniform("aspectRatio", width.toFloat() / height.toFloat())
        particlesProgram?.setUniform("particleSize", config.particleSize)

        // 3. Chuẩn bị Dữ liệu Buffer (Instance Data)
        val floatDataSize = particles.size * 8 // ⭐ 8 floats/hạt
        val particleData = FloatBuffer.allocate(floatDataSize)

        particles.forEach { p ->
            particleData.put(p.position.x)
            particleData.put(p.position.y)
            particleData.put(p.life)
            particleData.put(p.rotation)
            particleData.put(p.color.r)
            particleData.put(p.color.g)
            particleData.put(p.color.b)
            particleData.put(p.stretchFactor) // ⭐ Thêm Stretch Factor
        }

        particleData.flip()

        // 4. Upload Dữ liệu lên VBO (Instance VBO)
        val bytesToUpload = floatDataSize * 4
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, particleVBO)
        GLES32.glBufferSubData(GLES32.GL_ARRAY_BUFFER, 0, bytesToUpload, particleData)

        // 5. Vẽ Hạt bằng Instancing
        GLES32.glBindVertexArray(particleVAO)

        // Vẽ 4 đỉnh của Quad, lặp lại particles.size lần
        GLES32.glDrawArraysInstanced(GLES32.GL_TRIANGLE_STRIP, 0, 4, particles.size)

        // 6. Dọn dẹp
        GLES32.glBindVertexArray(0)
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, 0)
        GLES32.glDisable(GLES32.GL_BLEND)
    }

    private fun spawnParticles(dt: Float) {
        particleTimer += dt
        val targetSpawnCount = (config.spawnRate * particleTimer).toInt()

        if (targetSpawnCount > 0 && particles.size < config.maxParticles) {
            val actualSpawnCount = min(targetSpawnCount, config.maxParticles - particles.size)
            val minSize = config.particleSize / 6.0f
            val sizeRange = config.particleSize - minSize
            repeat(actualSpawnCount) {
                val selectedColor = config.colorList[Random.nextInt(config.colorList.size)]

                val initialPos = Vec2(Random.nextFloat(), Random.nextFloat())

                val randomSpeed = 0.01f
                val randomVx = Random.nextFloat() * 2 * randomSpeed - randomSpeed
                val randomVy = Random.nextFloat() * 2 * randomSpeed - randomSpeed

                // ⭐ TÍNH KÍCH THƯỚC NGẪU NHIÊN ⭐
                val randomSize = minSize + Random.nextFloat() * sizeRange

                val newParticle = Particle(
                    position = initialPos,
                    velocity = Vec2(randomVx, randomVy),
                    life = 1.0f,
                    targetLife = 1.0f,
                    size = randomSize,
                    color = selectedColor,
                    lifeTime = 3f,
                    maxLifeTime = 3f
                )
                particles.add(newParticle)
            }

            particleTimer -= (actualSpawnCount.toFloat() / config.spawnRate)
        }

        if (particles.size > config.maxParticles) {
            val excess = particles.size - config.maxParticles
            repeat(excess) {
                particles.removeAt(0)
            }
        }
    }
}