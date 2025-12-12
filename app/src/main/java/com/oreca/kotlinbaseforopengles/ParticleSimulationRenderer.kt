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


class ParticleSimulationRenderer(private val context: Context) : GLSurfaceView.Renderer {

    // Configuration
    private var config = Config(
        //THUỘC TÍNH VẬT LÝ, LƯỚI TÍNH TOÁN
        // Độ phân giải của lưới tính toán Vận tốc, Áp suất và Độ xoáy.
        // Giá trị thấp (ví dụ: 128) cho hiệu suất cao, nhưng ít chi tiết vật lý hơn.
        simResolution = 128,

        // Độ phân giải của lưới tính toán Màu sắc (Dye).
        // Giá trị cao (ví dụ: 512) giúp hình ảnh đầu ra sắc nét, không bị răng cưa.
        dyeResolution = 512,

        // Tốc độ mà màu sắc (mật độ) mờ đi hoặc tan biến theo thời gian.
        // Giá trị 1f (thấp) giữ màu sắc sống động và lâu hơn.
        densityDissipation = 1f,

        // Tốc độ mà vận tốc (lực) của chất lỏng giảm đi theo thời gian (tương đương với độ nhớt).
        // Giá trị nhỏ (0.2f) tạo ra chất lỏng có độ nhớt thấp, chuyển động mượt mà.
        velocityDissipation = 0.1f,

        // Tỷ lệ áp suất. Điều chỉnh mức độ giải phương trình áp suất.
        // Giá trị gần 1.0f giúp đảm bảo dòng chảy ít bị nén (ổn định) hơn.
        pressure = 0.8f,

        // Số lần lặp được thực hiện để giải phương trình Poisson (tính toán áp suất).
        // Giá trị cao (20) tạo ra mô phỏng chính xác và ổn định, nhưng tốn nhiều GPU.
        pressureIterations = 20,

        // Cường độ Xoáy (Vorticity Confinement). Lực được tiêm vào mô phỏng để duy trì các xoáy nước nhỏ.
        // Giá trị cao (30f) giữ các xoáy rõ ràng và sắc nét hơn.
        curl = 30f,

        // Bán kính tác động của Splat (vết đốm màu hoặc lực).
        // Ảnh hưởng đến kích thước của khu vực tác động khi chạm/tự động tiêm.
        splatRadius = 0.1f,

        // Cường độ Lực Splat. Độ lớn của vận tốc (lực) được tiêm vào mô phỏng.
        // Giá trị cao (6000f) tạo ra các vệt màu dài và nhanh.
        splatForce = 8000f,

        //THUỘC TÍNH HIỂN THỊ, HOẠT HÌNH
        // Bật/Tắt Shading. Áp dụng kỹ thuật đổ bóng giả lập để tạo cảm giác chiều sâu (3D-like).
        shading = true,

        // Bật/Tắt Màu sắc Động. Cho phép các splat được tạo ra với màu sắc ngẫu nhiên và thay đổi.
        colorful = true,

        // Tốc độ thay đổi (quay) của Hue (màu) cho các splat tự động/chạm.
        // Giá trị cao (10f) làm màu sắc thay đổi rất nhanh.
        colorUpdateSpeed = 10f,

        // Tạm dừng Mô phỏng. Nếu true, vòng lặp vật lý (step) sẽ dừng.
        paused = false,

        //THUỘC TÍNH HẬU KÌ, ÁNH SÁNG
        // Bật/Tắt hiệu ứng phát sáng (glow) cho các vùng màu sáng.
        bloom = true,

        // Số lần lặp Blur để tạo hiệu ứng phát sáng mượt mà.
        bloomIterations = 8,

        // Độ phân giải lưới FBO được sử dụng để tính toán hiệu ứng Bloom.
        bloomResolution = 256,

        // Độ lớn của hiệu ứng phát sáng được thêm vào hình ảnh cuối cùng.
        bloomIntensity = 0.8f,

        // Ngưỡng cường độ sáng (từ 0.0 đến 1.0). Chỉ các pixel vượt ngưỡng này mới phát sáng.
        bloomThreshold = 0.6f,

        // Độ mềm của Ngưỡng Bloom. Điều chỉnh độ chuyển tiếp giữa không phát sáng và phát sáng.
        bloomSoftKnee = 0.7f,

        //THUỘC TÍNH TIA SÁNG XUYÊN
        // Bật/Tắt hiệu ứng tia sáng xuyên qua các vùng sáng (God Rays).
        sunrays = true,

        // Độ phân giải lưới FBO dùng để tính toán Sunrays.
        sunraysResolution = 196,

        // Trọng lượng (độ đậm nhạt) của hiệu ứng tia sáng.
        sunraysWeight = 1.0f,

        //THUỘC TÍNH TỰ ĐỘNG SPLAT
        // Bật/Tắt tính năng Tự động Tạo Splat khi không có tương tác.
        autoSplat = true,

        // Khoảng thời gian (giây) giữa các lần tự động tiêm splat mới.
        autoSplatFrequency = 1f,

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
    private var blurProgram: ShaderProgram? = null
    private var copyProgram: ShaderProgram? = null
    private var clearProgram: ShaderProgram? = null
    private var splatProgram: ShaderProgram? = null
    private var advectionProgram: ShaderProgram? = null
    private var divergenceProgram: ShaderProgram? = null
    private var curlProgram: ShaderProgram? = null
    private var vorticityProgram: ShaderProgram? = null
    private var pressureProgram: ShaderProgram? = null
    private var gradientSubtractProgram: ShaderProgram? = null
    private var displayProgram: ShaderProgram? = null
    private var bloomPrefilterProgram: ShaderProgram? = null
    private var bloomBlurProgram: ShaderProgram? = null
    private var bloomFinalProgram: ShaderProgram? = null
    private var sunraysMaskProgram: ShaderProgram? = null
    private var sunraysProgram: ShaderProgram? = null

    // Framebuffers
    private var dye: DoubleFBO? = null
    private var velocity: DoubleFBO? = null
    private var divergence: FBO? = null
    private var curl: FBO? = null
    private var pressure: DoubleFBO? = null
    private var bloom: FBO? = null
    private val bloomFramebuffers = mutableListOf<FBO>()
    private var sunrays: FBO? = null
    private var sunraysTemp: FBO? = null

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

    //  Timer cho việc tự động tạo Splat
    private var autoSplatTimer = 0f
    private val autoSplatInterval = 0.5f // Tự động tạo splat mỗi 0.5 giây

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

        // Initial splats
        multipleSplats(Random.nextInt(20) + 5)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        this.width = width
        this.height = height
        GLES32.glViewport(0, 0, width, height)
        initFramebuffers()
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
        // Base vertex shaders
        val baseVertexShader = """
            #version 320 es
            precision highp float;
            
            layout(location = 0) in vec2 aPosition;
            out vec2 vUv;
            out vec2 vL;
            out vec2 vR;
            out vec2 vT;
            out vec2 vB;
            uniform vec2 texelSize;
            
            void main() {
                vUv = aPosition * 0.5 + 0.5;
                vL = vUv - vec2(texelSize.x, 0.0);
                vR = vUv + vec2(texelSize.x, 0.0);
                vT = vUv + vec2(0.0, texelSize.y);
                vB = vUv - vec2(0.0, texelSize.y);
                gl_Position = vec4(aPosition, 0.0, 1.0);
            }
        """.trimIndent()

        // Blur vertex shaders
        val blurVertexShader = """
            #version 320 es
            precision highp float;
            
            layout(location = 0) in vec2 aPosition;
            out vec2 vUv;
            out vec2 vL;
            out vec2 vR;
            uniform vec2 texelSize;
            
            void main() {
                vUv = aPosition * 0.5 + 0.5;
                float offset = 1.33333333;
                vL = vUv - texelSize * offset;
                vR = vUv + texelSize * offset;
                gl_Position = vec4(aPosition, 0.0, 1.0);
            }
        """.trimIndent()

        // Copy shaders
        val copyFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            
            void main() {
                fragColor = texture(uTexture, vUv);
            }
        """.trimIndent()

        // Splat shaders
        val splatFragmentShader = """
            #version 320 es
            precision highp float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTarget;
            uniform float aspectRatio;
            uniform vec3 color;
            uniform vec2 point;
            uniform float radius;
            
            void main() {
                vec2 p = vUv - point;
                p.x *= aspectRatio;
                vec3 splat = exp(-dot(p, p) / radius) * color;
                vec3 base = texture(uTarget, vUv).xyz;
                fragColor = vec4(base + splat, 1.0);
            }
        """.trimIndent()

        // Advection shaders
        val advectionFragmentShader = """
            #version 320 es
            precision highp float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uVelocity;
            uniform sampler2D uSource;
            uniform vec2 texelSize;
            uniform float dt;
            uniform float dissipation;
            
            void main() {
                vec2 coord = vUv - dt * texture(uVelocity, vUv).xy * texelSize;
                vec4 result = texture(uSource, coord);
                float decay = 1.0 + dissipation * dt;
                fragColor = result / decay;
            }
        """.trimIndent()

        // Divergence shaders
        val divergenceFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uVelocity;
            
            void main() {
                float L = texture(uVelocity, vL).x;
                float R = texture(uVelocity, vR).x;
                float T = texture(uVelocity, vT).y;
                float B = texture(uVelocity, vB).y;
                
                vec2 C = texture(uVelocity, vUv).xy;
                if (vL.x < 0.0) { L = -C.x; }
                if (vR.x > 1.0) { R = -C.x; }
                if (vT.y > 1.0) { T = -C.y; }
                if (vB.y < 0.0) { B = -C.y; }
                
                float div = 0.5 * (R - L + T - B);
                fragColor = vec4(div, 0.0, 0.0, 1.0);
            }
        """.trimIndent()

        // Curl shaders
        val curlFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uVelocity;
            
            void main() {
                float L = texture(uVelocity, vL).y;
                float R = texture(uVelocity, vR).y;
                float T = texture(uVelocity, vT).x;
                float B = texture(uVelocity, vB).x;
                float vorticity = R - L - T + B;
                fragColor = vec4(0.5 * vorticity, 0.0, 0.0, 1.0);
            }
        """.trimIndent()

        // Vorticity shaders
        val vorticityFragmentShader = """
            #version 320 es
            precision highp float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uVelocity;
            uniform sampler2D uCurl;
            uniform float curl;
            uniform float dt;
            
            void main() {
                float L = texture(uCurl, vL).x;
                float R = texture(uCurl, vR).x;
                float T = texture(uCurl, vT).x;
                float B = texture(uCurl, vB).x;
                float C = texture(uCurl, vUv).x;
                
                vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
                force /= length(force) + 0.0001;
                force *= curl * C;
                force.y *= -1.0;
                
                vec2 velocity = texture(uVelocity, vUv).xy;
                velocity += force * dt;
                velocity = min(max(velocity, -1000.0), 1000.0);
                fragColor = vec4(velocity, 0.0, 1.0);
            }
        """.trimIndent()

        // Pressure shaders
        val pressureFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uPressure;
            uniform sampler2D uDivergence;
            
            void main() {
                float L = texture(uPressure, vL).x;
                float R = texture(uPressure, vR).x;
                float T = texture(uPressure, vT).x;
                float B = texture(uPressure, vB).x;
                float divergence = texture(uDivergence, vUv).x;
                float pressure = (L + R + B + T - divergence) * 0.25;
                fragColor = vec4(pressure, 0.0, 0.0, 1.0);
            }
        """.trimIndent()

        // Gradient subtract shaders
        val gradientSubtractFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uPressure;
            uniform sampler2D uVelocity;
            
            void main() {
                float L = texture(uPressure, vL).x;
                float R = texture(uPressure, vR).x;
                float T = texture(uPressure, vT).x;
                float B = texture(uPressure, vB).x;
                vec2 velocity = texture(uVelocity, vUv).xy;
                velocity.xy -= vec2(R - L, T - B);
                fragColor = vec4(velocity, 0.0, 1.0);
            }
        """.trimIndent()

        // Display shaders with all effects
        val displayFragmentShader = """
            #version 320 es
            precision highp float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            uniform sampler2D uBloom;
            uniform sampler2D uSunrays;
            uniform sampler2D uDithering;
            uniform vec2 ditherScale;
            uniform vec2 texelSize;
            uniform bool enableShading;
            uniform bool enableBloom;
            uniform bool enableSunrays;
            
            vec3 linearToGamma(vec3 color) {
                color = max(color, vec3(0.0));
                return max(1.055 * pow(color, vec3(0.416666667)) - 0.055, vec3(0.0));
            }
            
            void main() {
                vec3 c = texture(uTexture, vUv).rgb;
                
                if (enableShading) {
                    vec3 lc = texture(uTexture, vL).rgb;
                    vec3 rc = texture(uTexture, vR).rgb;
                    vec3 tc = texture(uTexture, vT).rgb;
                    vec3 bc = texture(uTexture, vB).rgb;
                    
                    float dx = length(rc) - length(lc);
                    float dy = length(tc) - length(bc);
                    
                    vec3 n = normalize(vec3(dx, dy, length(texelSize)));
                    vec3 l = vec3(0.0, 0.0, 1.0);
                    
                    float diffuse = clamp(dot(n, l) + 0.7, 0.7, 1.0);
                    c *= diffuse;
                }
                
                if (enableBloom) {
                    vec3 bloom = texture(uBloom, vUv).rgb;
                    
                    if (enableSunrays) {
                        float sunrays = texture(uSunrays, vUv).r;
                        c *= sunrays;
                        bloom *= sunrays;
                    }
                    
                    float noise = texture(uDithering, vUv * ditherScale).r;
                    noise = noise * 2.0 - 1.0;
                    bloom += noise / 255.0;
                    bloom = linearToGamma(bloom);
                    c += bloom;
                } else if (enableSunrays) {
                    float sunrays = texture(uSunrays, vUv).r;
                    c *= sunrays;
                }
                
                float a = max(c.r, max(c.g, c.b));
                fragColor = vec4(c, a);
            }
        """.trimIndent()

        // Clear shaders
        val clearFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            uniform float value;
            
            void main() {
                fragColor = value * texture(uTexture, vUv);
            }
        """.trimIndent()

        // Blur shaders
        val blurFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            
            void main() {
                vec4 sum = texture(uTexture, vUv) * 0.29411764;
                sum += texture(uTexture, vL) * 0.35294117;
                sum += texture(uTexture, vR) * 0.35294117;
                fragColor = sum;
            }
        """.trimIndent()

        // Bloom prefilter shaders
        val bloomPrefilterFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            uniform vec3 curve;
            uniform float threshold;
            
            void main() {
                vec3 c = texture(uTexture, vUv).rgb;
                float br = max(c.r, max(c.g, c.b));
                float rq = clamp(br - curve.x, 0.0, curve.y);
                rq = curve.z * rq * rq;
                c *= max(rq, br - threshold) / max(br, 0.0001);
                fragColor = vec4(c, 0.0);
            }
        """.trimIndent()

        // Bloom blur shaders
        val bloomBlurFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            
            void main() {
                vec4 sum = vec4(0.0);
                sum += texture(uTexture, vL);
                sum += texture(uTexture, vR);
                sum += texture(uTexture, vT);
                sum += texture(uTexture, vB);
                sum *= 0.25;
                fragColor = sum;
            }
        """.trimIndent()

        // Bloom final shaders
        val bloomFinalFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vUv;
            in vec2 vL;
            in vec2 vR;
            in vec2 vT;
            in vec2 vB;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            uniform float intensity;
            
            void main() {
                vec4 sum = vec4(0.0);
                sum += texture(uTexture, vL);
                sum += texture(uTexture, vR);
                sum += texture(uTexture, vT);
                sum += texture(uTexture, vB);
                sum *= 0.25;
                fragColor = sum * intensity;
            }
        """.trimIndent()

        // Sunrays mask shaders
        val sunraysMaskFragmentShader = """
            #version 320 es
            precision highp float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            
            void main() {
                vec4 c = texture(uTexture, vUv);
                float br = max(c.r, max(c.g, c.b));
                c.a = 1.0 - min(max(br * 20.0, 0.0), 0.8);
                fragColor = c;
            }
        """.trimIndent()

        // Sunrays shaders
        val sunraysFragmentShader = """
            #version 320 es
            precision highp float;
            
            in vec2 vUv;
            out vec4 fragColor;
            uniform sampler2D uTexture;
            uniform float weight;
            
            #define ITERATIONS 16
            
            void main() {
                float Density = 0.3;
                float Decay = 0.95;
                float Exposure = 0.7;
                
                vec2 coord = vUv;
                vec2 dir = vUv - 0.5;
                
                dir *= 1.0 / float(ITERATIONS) * Density;
                float illuminationDecay = 1.0;
                
                float color = texture(uTexture, vUv).a;
                
                for (int i = 0; i < ITERATIONS; i++) {
                    coord -= dir;
                    float col = texture(uTexture, coord).a;
                    color += col * illuminationDecay * weight;
                    illuminationDecay *= Decay;
                }
                
                fragColor = vec4(color * Exposure, 0.0, 0.0, 1.0);
            }
        """.trimIndent()
        // Trong initShaders() của FluidSimulationRenderer.kt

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
        copyProgram = ShaderProgram(baseVertexShader, copyFragmentShader)
        blurProgram = ShaderProgram(blurVertexShader, blurFragmentShader)
        splatProgram = ShaderProgram(baseVertexShader, splatFragmentShader)
        advectionProgram = ShaderProgram(baseVertexShader, advectionFragmentShader)
        divergenceProgram = ShaderProgram(baseVertexShader, divergenceFragmentShader)
        curlProgram = ShaderProgram(baseVertexShader, curlFragmentShader)
        vorticityProgram = ShaderProgram(baseVertexShader, vorticityFragmentShader)
        pressureProgram = ShaderProgram(baseVertexShader, pressureFragmentShader)
        gradientSubtractProgram = ShaderProgram(baseVertexShader, gradientSubtractFragmentShader)
        displayProgram = ShaderProgram(baseVertexShader, displayFragmentShader)
        clearProgram = ShaderProgram(baseVertexShader, clearFragmentShader)
        bloomPrefilterProgram = ShaderProgram(baseVertexShader, bloomPrefilterFragmentShader)
        bloomBlurProgram = ShaderProgram(baseVertexShader, bloomBlurFragmentShader)
        bloomFinalProgram = ShaderProgram(baseVertexShader, bloomFinalFragmentShader)
        sunraysMaskProgram = ShaderProgram(baseVertexShader, sunraysMaskFragmentShader)
        sunraysProgram = ShaderProgram(baseVertexShader, sunraysFragmentShader)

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

    private fun initFramebuffers() {
        val simRes = getResolution(config.simResolution)
        val dyeRes = getResolution(config.dyeResolution)

        dye = DoubleFBO(dyeRes.width, dyeRes.height, GLES32.GL_RGBA16F, GLES32.GL_RGBA)
        velocity = DoubleFBO(simRes.width, simRes.height, GLES32.GL_RG16F, GLES32.GL_RG)
        divergence = FBO(simRes.width, simRes.height, GLES32.GL_R16F, GLES32.GL_RED)
        curl = FBO(simRes.width, simRes.height, GLES32.GL_R16F, GLES32.GL_RED)
        pressure = DoubleFBO(simRes.width, simRes.height, GLES32.GL_R16F, GLES32.GL_RED)

        initBloomFramebuffers()
        initSunraysFramebuffers()
    }

    private fun initBloomFramebuffers() {
        val res = getResolution(config.bloomResolution)

        bloom = FBO(res.width, res.height, GLES32.GL_RGBA16F, GLES32.GL_RGBA)

        bloomFramebuffers.clear()
        for (i in 0 until config.bloomIterations) {
            val w = res.width shr (i + 1)
            val h = res.height shr (i + 1)

            if (w < 2 || h < 2) break

            bloomFramebuffers.add(FBO(w, h, GLES32.GL_RGBA16F, GLES32.GL_RGBA))
        }
    }

    private fun initSunraysFramebuffers() {
        val res = getResolution(config.sunraysResolution)
        sunrays = FBO(res.width, res.height, GLES32.GL_R16F, GLES32.GL_RED)
        sunraysTemp = FBO(res.width, res.height, GLES32.GL_R16F, GLES32.GL_RED)
    }

    private fun calcDeltaTime(): Float {
        val now = System.currentTimeMillis()
        var dt = (now - lastUpdateTime) / 1000f
        dt = min(dt, 0.016666f)
        lastUpdateTime = now
        return dt
    }

    private fun updateColors(dt: Float) {
        if (!config.colorful) return

        colorUpdateTimer += dt * config.colorUpdateSpeed
        if (colorUpdateTimer >= 1f) {
            colorUpdateTimer = colorUpdateTimer % 1f
            pointers.forEach { it.color = generateColor() }
        }
    }

    private fun applyInputs() {
        if (splatStack.isNotEmpty()) {
            multipleSplats(splatStack.removeAt(splatStack.size - 1))
        }

        pointers.forEach { p ->
            if (p.moved) {
                p.moved = false
                splatPointer(p)
            }
        }
    }

    private fun step(dt: Float) {
        GLES32.glDisable(GLES32.GL_BLEND)

        // Curl
        curlProgram?.use()
        velocity?.read?.let { vel ->
            curlProgram?.setUniform("texelSize", vel.texelSizeX, vel.texelSizeY)
            curlProgram?.setTexture("uVelocity", vel.texture, 0)
            blit(curl)
        }

        // Vorticity
        vorticityProgram?.use()
        velocity?.read?.let { vel ->
            vorticityProgram?.setUniform("texelSize", vel.texelSizeX, vel.texelSizeY)
            vorticityProgram?.setTexture("uVelocity", vel.texture, 0)
            curl?.let { vorticityProgram?.setTexture("uCurl", it.texture, 1) }
            vorticityProgram?.setUniform("curl", config.curl)
            vorticityProgram?.setUniform("dt", dt)
            blit(velocity?.write)
            velocity?.swap()
        }

        // Divergence
        divergenceProgram?.use()
        velocity?.read?.let { vel ->
            divergenceProgram?.setUniform("texelSize", vel.texelSizeX, vel.texelSizeY)
            divergenceProgram?.setTexture("uVelocity", vel.texture, 0)
            blit(divergence)
        }

        // Clear pressure
        clearProgram?.use()
        pressure?.read?.let { press ->
            clearProgram?.setTexture("uTexture", press.texture, 0)
            clearProgram?.setUniform("value", config.pressure)
            blit(pressure?.write)
            pressure?.swap()
        }

        // Pressure
        pressureProgram?.use()
        velocity?.read?.let { vel ->
            pressureProgram?.setUniform("texelSize", vel.texelSizeX, vel.texelSizeY)
            divergence?.let { pressureProgram?.setTexture("uDivergence", it.texture, 0) }

            repeat(config.pressureIterations) {
                pressure?.read?.let { pressureProgram?.setTexture("uPressure", it.texture, 1) }
                blit(pressure?.write)
                pressure?.swap()
            }
        }

        // Gradient subtract
        gradientSubtractProgram?.use()
        velocity?.read?.let { vel ->
            gradientSubtractProgram?.setUniform("texelSize", vel.texelSizeX, vel.texelSizeY)
            pressure?.read?.let { gradientSubtractProgram?.setTexture("uPressure", it.texture, 0) }
            gradientSubtractProgram?.setTexture("uVelocity", vel.texture, 1)
            blit(velocity?.write)
            velocity?.swap()
        }

        // Advection
        advectionProgram?.use()
        velocity?.read?.let { vel ->
            advectionProgram?.setUniform("texelSize", vel.texelSizeX, vel.texelSizeY)
            advectionProgram?.setTexture("uVelocity", vel.texture, 0)
            advectionProgram?.setTexture("uSource", vel.texture, 0)
            advectionProgram?.setUniform("dt", dt)
            advectionProgram?.setUniform("dissipation", config.velocityDissipation)
            blit(velocity?.write)
            velocity?.swap()

            advectionProgram?.setTexture("uVelocity", vel.texture, 0)
            dye?.read?.let { advectionProgram?.setTexture("uSource", it.texture, 1) }
            advectionProgram?.setUniform("dissipation", config.densityDissipation)
            blit(dye?.write)
            dye?.swap()
        }
    }

    private fun render() {
        if (config.bloom) {
            dye?.read?.let { bloom?.let { bloomFBO -> applyBloom(it, bloomFBO) } }
        }

        if (config.sunrays) {
            dye?.read?.let { dyeRead ->
                dye?.write?.let { dyeWrite ->
                    sunrays?.let { sunraysFBO ->
                        sunraysTemp?.let { sunraysTempFBO ->
                            applySunrays(dyeRead, dyeWrite, sunraysFBO)
                            blur(sunraysFBO, sunraysTempFBO, 1)
                        }
                    }
                }
            }
        }

        GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, 0)
        GLES32.glViewport(0, 0, width, height)
        GLES32.glBlendFunc(GLES32.GL_ONE, GLES32.GL_ONE_MINUS_SRC_ALPHA)
        GLES32.glEnable(GLES32.GL_BLEND)

        displayProgram?.use()
        displayProgram?.setUniform("enableShading", if (config.shading) 1 else 0)
        displayProgram?.setUniform("enableBloom", if (config.bloom) 1 else 0)
        displayProgram?.setUniform("enableSunrays", if (config.sunrays) 1 else 0)

        if (config.shading) {
            displayProgram?.setUniform("texelSize", 1f / width, 1f / height)
        }

        dye?.read?.let { displayProgram?.setTexture("uTexture", it.texture, 0) }

        if (config.bloom) {
            bloom?.let { displayProgram?.setTexture("uBloom", it.texture, 1) }
            ditheringTexture?.let {
                displayProgram?.setTexture("uDithering", it, 2)
                val scaleX = width.toFloat() / 128f // Assuming dithering texture is 128x128
                val scaleY = height.toFloat() / 128f
                displayProgram?.setUniform("ditherScale", scaleX, scaleY)
            }
        }

        if (config.sunrays) {
            sunrays?.let { displayProgram?.setTexture("uSunrays", it.texture, 3) }
        }

        GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, 0)
        GLES32.glClearColor(0f, 0f, 0f, 1f)
        GLES32.glClear(GLES32.GL_COLOR_BUFFER_BIT)
        blit(null)
    }

    private fun applyBloom(source: FBO, destination: FBO) {
        if (bloomFramebuffers.size < 2) return

        var last = destination

        GLES32.glDisable(GLES32.GL_BLEND)

        // Prefilter
        bloomPrefilterProgram?.use()
        val knee = config.bloomThreshold * config.bloomSoftKnee + 0.0001f
        val curve0 = config.bloomThreshold - knee
        val curve1 = knee * 2f
        val curve2 = 0.25f / knee
        bloomPrefilterProgram?.setUniform("curve", curve0, curve1, curve2)
        bloomPrefilterProgram?.setUniform("threshold", config.bloomThreshold)
        bloomPrefilterProgram?.setTexture("uTexture", source.texture, 0)
        blit(last)

        // Blur down
        bloomBlurProgram?.use()
        for (i in bloomFramebuffers.indices) {
            val dest = bloomFramebuffers[i]
            bloomBlurProgram?.setUniform("texelSize", last.texelSizeX, last.texelSizeY)
            bloomBlurProgram?.setTexture("uTexture", last.texture, 0)
            blit(dest)
            last = dest
        }

        // Blur up
        GLES32.glBlendFunc(GLES32.GL_ONE, GLES32.GL_ONE)
        GLES32.glEnable(GLES32.GL_BLEND)

        for (i in bloomFramebuffers.size - 2 downTo 0) {
            val baseTex = bloomFramebuffers[i]
            bloomBlurProgram?.setUniform("texelSize", last.texelSizeX, last.texelSizeY)
            bloomBlurProgram?.setTexture("uTexture", last.texture, 0)
            GLES32.glViewport(0, 0, baseTex.width, baseTex.height)
            blit(baseTex)
            last = baseTex
        }

        // Final
        GLES32.glDisable(GLES32.GL_BLEND)
        bloomFinalProgram?.use()
        bloomFinalProgram?.setUniform("texelSize", last.texelSizeX, last.texelSizeY)
        bloomFinalProgram?.setTexture("uTexture", last.texture, 0)
        bloomFinalProgram?.setUniform("intensity", config.bloomIntensity)
        blit(destination)
    }

    private fun applySunrays(source: FBO, mask: FBO, destination: FBO) {
        GLES32.glDisable(GLES32.GL_BLEND)

        sunraysMaskProgram?.use()
        sunraysMaskProgram?.setTexture("uTexture", source.texture, 0)
        blit(mask)

        sunraysProgram?.use()
        sunraysProgram?.setUniform("weight", config.sunraysWeight)
        sunraysProgram?.setTexture("uTexture", mask.texture, 0)
        blit(destination)
    }

    private fun blur(target: FBO, temp: FBO, iterations: Int) {
        blurProgram?.use()
        repeat(iterations) {
            blurProgram?.setUniform("texelSize", target.texelSizeX, 0f)
            blurProgram?.setTexture("uTexture", target.texture, 0)
            blit(temp)

            blurProgram?.setUniform("texelSize", 0f, target.texelSizeY)
            blurProgram?.setTexture("uTexture", temp.texture, 0)
            blit(target)
        }
    }

    private fun blit(target: FBO?) {
        if (target == null) {
            GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, 0)
            GLES32.glViewport(0, 0, width, height)
        } else {
            GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, target.fbo)
            GLES32.glViewport(0, 0, target.width, target.height)
        }

        GLES32.glBindVertexArray(quadVAO)
        GLES32.glDrawArrays(GLES32.GL_TRIANGLE_FAN, 0, 4)
        GLES32.glBindVertexArray(0)
    }

    private fun splatPointer(pointer: Pointer) {
        val dx = pointer.deltaX * config.splatForce
        val dy = pointer.deltaY * config.splatForce
        splat(pointer.texcoordX, pointer.texcoordY, dx, dy, pointer.color)
    }

    private fun multipleSplats(amount: Int) {
        repeat(amount) {
            val color = generateColor()
            color.r *= 10f
            color.g *= 10f
            color.b *= 10f
            val x = Random.nextFloat()
            val y = Random.nextFloat()
            val dx = 1000f * (Random.nextFloat() - 0.5f)
            val dy = 1000f * (Random.nextFloat() - 0.5f)
            splat(x, y, dx, dy, color)
        }
    }

    private fun splat(x: Float, y: Float, dx: Float, dy: Float, color: Color) {
        splatProgram?.use()
        velocity?.read?.let { vel ->
            splatProgram?.setTexture("uTarget", vel.texture, 0)
            splatProgram?.setUniform("aspectRatio", width.toFloat() / height.toFloat())
            splatProgram?.setUniform("point", x, y)
            splatProgram?.setUniform("color", dx, dy, 0f)
            splatProgram?.setUniform("radius", correctRadius(config.splatRadius / 100f))
            blit(velocity?.write)
            velocity?.swap()
        }

        dye?.read?.let { d ->
            splatProgram?.setTexture("uTarget", d.texture, 0)
            splatProgram?.setUniform("color", color.r, color.g, color.b)
            blit(dye?.write)
            dye?.swap()
        }
    }

    private fun correctRadius(radius: Float): Float {
        val aspectRatio = width.toFloat() / height.toFloat()
        return if (aspectRatio > 1) radius * aspectRatio else radius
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
                            Log.d("kientt_","x: ${event.getX(i)} , y: ${event.getY(i)}")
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
        var simResolution: Int,
        var dyeResolution: Int,
        var densityDissipation: Float,
        var velocityDissipation: Float,
        var pressure: Float,
        var pressureIterations: Int,
        var curl: Float,
        var splatRadius: Float,
        var splatForce: Float,
        var shading: Boolean,
        var colorful: Boolean,
        var colorUpdateSpeed: Float,
        var paused: Boolean,
        var bloom: Boolean,
        var bloomIterations: Int,
        var bloomResolution: Int,
        var bloomIntensity: Float,
        var bloomThreshold: Float,
        var bloomSoftKnee: Float,
        var sunrays: Boolean,
        var sunraysResolution: Int,
        var sunraysWeight: Float,
        var autoSplat: Boolean = true, // Bật/Tắt tự động tạo splat
        var autoSplatFrequency: Float = 0.5f,// Tần suất (giây),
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
        dye?.read?.delete()
        dye?.write?.delete()
        velocity?.read?.delete()
        velocity?.write?.delete()
        divergence?.delete()
        curl?.delete()
        pressure?.read?.delete()
        pressure?.write?.delete()
        bloom?.delete()
        sunrays?.delete()
        sunraysTemp?.delete()
        bloomFramebuffers.forEach { it.delete() }

        // Xóa Programs và Quad
        GLES32.glDeleteBuffers(1, intArrayOf(quadVBO), 0)
        GLES32.glDeleteVertexArrays(1, intArrayOf(quadVAO), 0)

        // Các ShaderProgram cần được xóa Program ID
        // Cần thêm hàm delete() vào ShaderProgram
        // Ví dụ: blurProgram?.delete()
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
        // ⭐ MỚI: Góc xoay hiện tại (radian hoặc độ)
        var rotation: Float = Random.nextFloat() * 360f,
        // ⭐ MỚI: Tốc độ xoay
        var rotationSpeed: Float = Random.nextFloat() * 2f + 0.5f,
        var stretchFactor: Float = 1.0f,
        var lifeTime: Float = 3.0f,      // ⭐ MỚI/CẬP NHẬT: Thời gian sống còn lại (giây)
        var maxLifeTime: Float           // ⭐ MỚI/CẬP NHẬT: Thời gian sống tối đa (giây)
    )
    // Trong initShaders() hoặc onSurfaceCreated()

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
        // ⭐ LƯU Ý: Vận tốc (aVelocity) sẽ được truyền qua CPU, không phải qua VBO do logic phức tạp.
        // Chúng ta sẽ tính toán hướng trong Vertex Shader dựa trên KÉO DÀI.

        GLES32.glBindVertexArray(0)
    }

    private fun updateParticles(dt: Float) {
        val activePointersCopy = synchronized(pointers) {
            // Tạo một bản sao bất biến (immutable copy) để làm việc
            // Đồng thời kiểm tra isTouching tại thời điểm này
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
        val attractionStrength = 1.2f // he so luc keo
        val MIN_DIST_SQ =
            killRadius * killRadius // ngưỡng tính toán lực kéo, nhỏ hơn thì ko tính toán

        // Nếu không có điểm chạm nào, logic sẽ trở về KỊCH BẢN 2 (Trôi dạt)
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
                // Áp dụng Ma sát nhẹ để hạt dừng lại sau khi tương tác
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

                // Vị trí Ngẫu nhiên toàn màn hình
                val initialPos = Vec2(Random.nextFloat(), Random.nextFloat())

                // Vận tốc ban đầu Ngẫu nhiên và NHỎ (Trôi nhẹ)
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
                    // KHÔNG CÓ stretchFactor ở đây (hoặc mặc định là 1.0f)
                )
                particles.add(newParticle)
            }

            particleTimer -= (actualSpawnCount.toFloat() / config.spawnRate)
        }

        // Logic xóa hạt cũ (Giữ nguyên)
        if (particles.size > config.maxParticles) {
            val excess = particles.size - config.maxParticles
            repeat(excess) {
                particles.removeAt(0)
            }
        }
    }
}