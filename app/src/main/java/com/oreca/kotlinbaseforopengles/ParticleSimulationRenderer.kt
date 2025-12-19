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

private const val FLOATS_PER_PARTICLE = 16
private const val MAX_TOUCH_POINTS = 10
private const val PARTICLE_SIZE_BYTES = FLOATS_PER_PARTICLE * 4 // 64 bytes

class ParticleSimulationRenderer(private val context: Context) : GLSurfaceView.Renderer {

    // Configuration
    private var config = Config(
        colorList = mutableListOf(
            Color(0.0f, 0.5f, 0.0f),   // Xanh lá cây đậm
            Color(0.3f, 0.8f, 0.2f),   // Xanh lá cây tươi
            Color(1.0f, 1.0f, 0.0f)    // Vàng
        ),
        particleSize = 0.0025f,
        maxParticles = 2400,
        attractionForce = 1.0f,
        maxLifeTime = 4f,
        lifeTime = 4f
    )

    // --- GPU States (Compute & Rendering) ---
    private var computeProgramWrapper: ComputeProgram? = null
    private var particlesProgram: ShaderProgram? = null
    private var touchGlowProgram: ShaderProgram? = null
    private var computeProgram: Int = 0
    private val ssbo = IntArray(2) // NEW: SSBOs cho Ping-Pong
    private var currentReadSSBO = 0 // NEW: Index của buffer đọc hiện tại
    private var maxParticleDataSize = 0 // Kích thước dữ liệu tối đa

    // Quad rendering (Base shape for particles)
    private var quadVBO = 0 // VBO cho full-screen quad (Giữ lại để vẽ nếu cần)
    private var quadVAO = 0
    private var quadBuffer: FloatBuffer? = null

    private var particleVAO = 0 // VAO cho hạt (dùng baseQuadVBO)
    private var baseQuadVBO = 0 // Quad cơ sở (4 đỉnh)

    // Timing and Dithering
    private var lastUpdateTime = System.currentTimeMillis()
    private var ditheringTexture: Int? = null
    private var totalTime = 0f

    // Screen dimensions
    private var width = 0
    private var height = 0

    // Touch handling
    private val pointers = mutableListOf<Pointer>()
    private var isTouching = false

    // --- Hằng số Vật lý (Dùng cho Compute Shader) ---
    private val friction = 0.9995f
    private val killRadius = config.particleSize * 2.0f
    private val dampingFactor = 15.0f
    private val mass = 0.5f

    // Pointers for touch input
    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        ssbo[0] = 0
        ssbo[1] = 0
        GLES32.glClearColor(0f, 0f, 0f, 1f)
        initShaders()
        initQuad()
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

        // 1. TÍNH TOÁN VẬT LÝ TRÊN GPU (Compute Shader)
        dispatchComputeShader(dt)

        // 2. RENDERING
        GLES32.glBindFramebuffer(GLES32.GL_FRAMEBUFFER, 0)
        GLES32.glViewport(0, 0, width, height)
        GLES32.glClearColor(0f, 0f, 0f, 1f)
        GLES32.glClear(GLES32.GL_COLOR_BUFFER_BIT)
        renderTouchGlows()
        // Buffer vừa được ghi (currentReadSSBO sau khi lật) sẽ được dùng để vẽ
        renderParticles(ssbo[currentReadSSBO])
    }

    private fun initQuad() {
        // Full-screen quad vertices
        val vertices = floatArrayOf(
//            -1f,-1f,-1f,1f,1f,1f,1f,-1f
            // Tam giác 1 (Dưới trái)
            -1f, -1f, // V0
            -1f, 1f,  // V1
            1f, -1f,  // V3
            // Tam giác 2 (Trên phải)
            1f, -1f,  // V3
            -1f, 1f,  // V1
            1f, 1f    // V2
        )
        quadBuffer = ByteBuffer.allocateDirect(vertices.size * 4).order(ByteOrder.nativeOrder())
            .asFloatBuffer().put(vertices)
        quadBuffer?.position(0)

        val vbos = IntArray(1)
        GLES32.glGenBuffers(1, vbos, 0)
        baseQuadVBO = vbos[0]
        quadVBO = vbos[0]

        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, baseQuadVBO)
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
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, 0)
    }

    // --- KHỞI TẠO SHADERS ---
    private fun initShaders() {
        // --- VERTEX SHADER cho Hạt ---
        val particleVertexShader = """
            #version 320 es
            precision highp float;
            
            layout(location = 0) in vec2 aVertex;
            layout(location = 1) in vec2 aPosition;
            layout(location = 2) in float aLife;
            layout(location = 3) in float aRotation;
            layout(location = 4) in vec3 aColor;
            layout(location = 5) in float aStretch; 
            layout(location = 6) in vec2 aVelocity; 
            layout(location = 7) in float aSize;
            layout(location = 11) in float aAppearDuration;
            
            uniform float aspectRatio;
                                                        
            out float vLife;
            out vec3 vColor;
            out float vSpeed; 
            out float vSpeedAlpha;
            // Hàm tạo ma trận xoay quanh trục Y (Lật trái-phải)
            mat4 rotationY(float angle) {
                return mat4(cos(angle), 0, sin(angle), 0,
                            0, 1, 0, 0,
                            -sin(angle), 0, cos(angle), 0,
                            0, 0, 0, 1);
            }

            // Hàm tạo ma trận xoay quanh trục X (Lật lên-xuống)
            mat4 rotationX(float angle) {
                return mat4(1, 0, 0, 0,
                            0, cos(angle), -sin(angle), 0,
                            0, sin(angle), cos(angle), 0,
                            0, 0, 0, 1);
            }

            // Hàm tạo ma trận xoay quanh trục Z (Xoay 2D như cũ)
            mat4 rotationZ(float angle) {
                return mat4(cos(angle), -sin(angle), 0, 0,
                            sin(angle), cos(angle), 0, 0,
                            0, 0, 1, 0,
                            0, 0, 0, 1);
            }
            
            void main() {
            
                float age = aLife;
                float duration = aAppearDuration; // slot3.w
                float appearFactor = clamp(age / duration, 0.0, 1.0);
                // Dùng smoothstep để hiệu ứng nở ra trông tự nhiên, "mềm" hơn
                float smoothAppear = smoothstep(0.0, 1.0, appearFactor);
            
                vLife = smoothAppear;
                vColor = aColor;
                vec2 center = aPosition; 
                float rotation = aRotation; 
                float stretchFactor = 1.0;
                
                // 1. TÍNH TOÁN MOTION BLUR (STRETCH)
                float speed = length(aVelocity);
                // Hệ số kéo giãn: Tốc độ càng cao, hạt càng dài. 
                // 1.0 là mặc định, speed * 10.0 là độ dài thêm vào.
                float stretch = 1.0 + speed * 20.0; 
                
                // Giới hạn độ dài tối đa để không bị vệt quá dài che hết màn hình
                stretch = min(stretch, 20.0);
                
                // Tạo một hệ số "đang bị kéo" (0.0 là đứng yên, 1.0 là đang bay nhanh)
                float pullFactor = clamp(speed * 15.0, 0.0, 1.0);
                
                // --- TRẠNG THÁI 1: XOAY 3D TỰ DO (Khi không bị kéo) ---
                float angleX = aLife * 5.0 + (aPosition.x * 10.0);
                float angleY = aLife * 3.0 + (aPosition.y * 10.0);
                float angleZ = radians(aRotation); // Xoay ngẫu nhiên ban đầu
                
                mat4 idleRotation = rotationZ(angleZ) * rotationY(angleY) * rotationX(angleX);
                
                // --- TRẠNG THÁI 2: HƯỚNG TÂM (Khi bị kéo) ---
                // Tính toán góc dựa trên vận tốc để hạt luôn hướng đầu vào điểm chạm
                float targetAngleZ = 0.0;
                if(speed > 0.05) {
                    vec2 nv = normalize(aVelocity);
                    targetAngleZ = atan(nv.x, nv.y); // Góc theo radian
                }
                // Ma trận này không xoay X, Y (để hạt nằm phẳng nhìn rõ nhất)
                mat4 pullRotation = rotationZ(targetAngleZ);
    
                               
                // 3. ÁP DỤNG SCALE (Kích thước nở dần khi xuất hiện)
                float dynamicSize = aSize * smoothAppear;
                               
                // 2. ÁP DỤNG XOAY 3D (Nhân các ma trận)
                // --- TRỘN HAI TRẠNG THÁI ---
                // Khi pullFactor tăng (đang bị kéo), nó sẽ bỏ xoay 3D và dùng pullRotation
                
                // Khởi tạo vị trí local (aVertex.x: dày, aVertex.y: dài)
                vec4 localPos = vec4(aVertex.x * dynamicSize ,aVertex.y * dynamicSize* stretch , 0.0, 1.0);
                
                // Áp dụng xoay dựa trên trạng thái
                vec4 rotatedPos;
                if (pullFactor > 0.4) {
                    // Đang bị kéo: Hướng về tâm, giữ phẳng để thấy vệt sáng rõ nhất
                    rotatedPos = pullRotation * localPos;
                } else {
                    // Đứng yên: Xoay 3D lung linh
                    rotatedPos = idleRotation * localPos;
                }
                rotatedPos.x *= aspectRatio;
                vec2 finalPos = center + rotatedPos.xy;
                vSpeedAlpha = clamp(speed * 10.0, 0.2, 0.7);
                // Chuyển từ [0, 1] sang [-1, 1]
                gl_Position = vec4(finalPos * 2.0 - 1.0, 0.0, 1.0);
            }
        """.trimIndent()

        // ⭐ FRAGMENT SHADER cho Hạt (Sử dụng vColor)
        val particleFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in float vLife;
            in vec3 vColor;
            in float vSpeedAlpha;
            in float vSpeed; // ⭐ MỚI: Nhận tốc độ
            out vec4 fragColor;
            
            void main() {
                // Tốc độ tối đa ước tính để chuẩn hóa vSpeed (Điều chỉnh để đạt hiệu ứng chói)
                float MAX_SPEED = 0.2; 
                
                // Hệ số phát sáng Tăng cường (Multiplier) theo Tốc độ. Max 2.0
                float speedMultiplier = clamp(vSpeed / MAX_SPEED, 0.0, 3.0); 
                
                // Base glow từ life
                float baseGlow = vLife; // * 0.5 + 0.5
                
                // Final Alpha: Tăng cường độ mờ theo tốc độ (cho hiệu ứng chói)
                float finalAlpha = vLife * (1.0 + speedMultiplier * 0.1); 
                finalAlpha = clamp(finalAlpha, 0.0, 1.2); // Cho phép over-exposure
                
                // Màu cuối cùng: vColor * baseGlow * (1 + speedMultiplier)
                vec3 finalColor = vColor;// * baseGlow * (1.0 + speedMultiplier * 0.5);
                
                // Độ trong suốt giảm nhẹ khi bay cực nhanh để trông giống vệt mờ (blur)
                float alpha = vSpeedAlpha; 
        
                fragColor = vec4(vColor, alpha);
            }
        """.trimIndent()

        // --- COMPUTE SHADER GLSL (Mã hóa logic vật lý) ---
        val computeShaderCode = """
            #version 320 es
            layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
            const float APPEAR_DURATION = 0.8;
            // Cấu trúc Particle (16 floats = 4 vec4s)
            struct Particle {
                vec4 slot0; // .xy: position, .zw: velocity (2D)
                vec4 slot1; // .xyz: color, .w: alpha (ignored)
                vec4 slot2; // .x: life, .y: size, .z: maxLifeTime, .w: currentLifeTime
                vec4 slot3; // .x: rotation, .y: rotationSpeed, .z: stretchFactor, .w: padding
            };
            
            layout(std430, binding = 0) readonly buffer InputBuffer {
                Particle particlesIn[];
            };
            
            layout(std430, binding = 1) writeonly buffer OutputBuffer {
                Particle particlesOut[];
            };
            
            uniform int uActiveTouchCount;
            // vec3: .xy = position, .z = active (mặc định 1.0f khi truyền)
            uniform vec3 uTouchPoints[10];
            uniform float uTimeStep;
            uniform float uNumParticles;
            uniform float uAttractionForce;
            uniform float uKillRadius;
            uniform float uDampingFactor;
            uniform float uFriction;
            uniform float uMass;
            uniform float uKillMargin;
            
            float hash(float n) {
                return fract(sin(n) * 43758.5453123);
            }
            
            vec2 hash2D(float n) {
                // Sử dụng hai hằng số khác nhau để đảm bảo X và Y độc lập hơn
                return vec2(hash(n), hash(n + 1.0)); 
            }
            // ⭐ KHAI BÁO HẰNG SỐ DELAY JITTER ⭐
            const float MAX_DRIFT_SPEED = 0.08;
             // Độ trễ tối đa (ví dụ: 0.5 giây)
            const float MAX_RESPAWN_DELAY = 0.5;
            void respawnParticle(inout Particle p) {
                float idx = float(gl_GlobalInvocationID.x);
                // Seed thay đổi theo thời gian để tránh lặp lại vị trí
                float seed = idx + uTimeStep; 
                
                // 1. Lấy vector ngẫu nhiên [0.0, 1.0]
                vec2 rand = hash2D(seed);
                
                // 2. Mở rộng phạm vi ra vùng KillMargin
                // Ví dụ: nếu uKillMargin = 0.1, dải giá trị sẽ từ -0.1 đến 1.1
                float range = 1.0 + 2.0 * uKillMargin;
                vec2 newPos = rand * range - vec2(uKillMargin);
                
                p.slot0.xy = newPos;
                p.slot0.zw = vec2(0.0); 
                p.slot2.x = 0.0; // Reset Age về 0 để bắt đầu hiệu ứng Scale
                
                // 3. Tính toán Duration dựa trên khoảng cách đến điểm chạm (như cũ)
                float minSourceDist = 1.0;
                if (uActiveTouchCount > 0) {
                    for (int i = 0; i < uActiveTouchCount; ++i) {
                        float d = distance(newPos, uTouchPoints[i].xy);
                        minSourceDist = min(minSourceDist, d);
                    }
                }
                // Càng xa điểm chạm, nở ra càng chậm
                float dynamicDuration = 0.0 + minSourceDist * 0.05;
                p.slot3.w = dynamicDuration; 
            
                // Reset Life Time
                p.slot2.w = p.slot2.z + (hash(idx + 3.14) * MAX_RESPAWN_DELAY); 
            }
            void main() {
                uint index = gl_GlobalInvocationID.x;
        
                if (index >= uint(uNumParticles)) {
                    return;
                }
        
                Particle pIn = particlesIn[index];
                Particle pOut = pIn; 
        
                // Extract values
                vec2 pos = pIn.slot0.xy;
                vec2 vel = pIn.slot0.zw;
                float life = pIn.slot2.x;
                float maxLifeTime = pIn.slot2.z;
                float currentLifeTime = pIn.slot2.w;
                float appearDuration = pIn.slot3.w; // Lấy duration riêng của hạt này
                float age = pIn.slot2.x; // Lấy age hiện tại
                
                 // 1. Cập nhật Life Time và Life Normalized
                currentLifeTime -= uTimeStep;
                float normalizedLife = currentLifeTime / maxLifeTime;
                
                // 1. TÍCH LŨY AGE VÀ CẬP NHẬT LIFE TIME
                age += uTimeStep; // Tăng dần theo thời gian thực
                
                float appearFactor = clamp(age / appearDuration, 0.0, 1.0);
                
                // Hard Kill dựa trên thời gian (và logic hồi sinh)
                if (currentLifeTime <= 0.0) {
                    // Logic hồi sinh: đặt lại vị trí ngẫu nhiên
                    respawnParticle(pOut);   
                    particlesOut[index] = pOut;
                    return; 
                }
                
                // Cập nhật Life Normalized
                life = 1.0;//life * 0.9 + normalizedLife * 0.1 
                
                // 2. TÍNH TOÁN LỰC (Đa Chạm)
                vec2 force = vec2(0.0);
                float killRadius = uKillRadius;
                float MIN_DIST_SQ = killRadius * killRadius;
                
                // Cờ kiểm tra nếu có bất kỳ điểm chạm nào ở gần
                bool isNearAnyTouch = false;
                
                // ⭐ BỔ SUNG: KHAI BÁO LỰC TRÔI DẠT ⭐
                vec2 driftForce = vec2(0.0);
                if (uActiveTouchCount > 0 && age >= appearDuration) { // Đã hiện ra xong hoàn toàn
                // ⭐ Vòng lặp qua các điểm chạm hoạt động ⭐
                    for (int i = 0; i < uActiveTouchCount; ++i) {
                        vec2 touchPos = uTouchPoints[i].xy;
                        // vec2 touchActive = uTouchPoints[i].zw;
            
                        vec2 dir = touchPos - pos;
                        float distSq = dot(dir, dir);
                        float dist = sqrt(distSq);
                        
                        // Hệ số làm mềm (Softening Factor)
                        // Giá trị càng lớn, lực ở gần càng yếu đi và đồng đều hơn
                        float softening = 0.02;
            
                        // HARD KILL DỰA TRÊN KHOẢNG CÁCH
                        // 1. Nới rộng bán kính tiêu diệt một chút (ví dụ 1.2x) để bù đắp sai số vận tốc
                        float effectiveKillRadius = uKillRadius * 1.2;
                        
                        // 2. LOGIC TIÊU DIỆT : 
                        // Nếu hạt cực gần tâm HOẶC vận tốc đang hướng ra xa tâm khi ở rất gần (đã lỡ bay quá)
                        bool isOvershot = (dist < effectiveKillRadius);
                        
                        // Nếu tích vô hướng của vận tốc và hướng tới tâm là âm, nghĩa là hạt đang bay rời xa tâm
                        if (dist < effectiveKillRadius * 2.0) {
                            if (dot(vel, dir) < 0.0 && length(vel) > 0.1) { 
                                isOvershot = true; // Hạt đã bay quá tâm, tiêu diệt ngay
                            }
                        }
                        
                        if (isOvershot) {
                            respawnParticle(pOut);
                            particlesOut[index] = pOut;
                            return;
                        }
            
                        // Tính toán Lực Hút/Đẩy (nếu ở ngoài killRadius)
                        if (dist > killRadius) {
                            isNearAnyTouch = true;
                            float clampedDistSq = max(distSq, MIN_DIST_SQ);
                            
                            // Lực hút Tăng cường (F=k/(r^2 + epsilon))
                            float attractionAccelerationMagnitude = uAttractionForce * uTimeStep / (clampedDistSq + softening);
                            
                            // (Tùy chọn) Thêm một chút lực tuyến tính để "kéo" các hạt ở cực xa
                             float constantPush = 0.1;
                             attractionAccelerationMagnitude += constantPush * uTimeStep;
                            
                            force += normalize(dir) * attractionAccelerationMagnitude;
                        }
                    }
                } else {
                    // Trong lúc đang xuất hiện: hạt trôi dạt nhẹ nhàng, không bị hút
                    force = driftForce; 
                }
                
                // Lực Cản/Ma sát (Áp dụng nếu đang tương tác hoặc không)
                if (isNearAnyTouch) {
                    // Lực Cản/Ma sát Tương đối
                    force -= uDampingFactor * vel * uTimeStep;
                } else {
                    // ⭐ KHÔNG CHẠM: THÊM LỰC TRÔI DẠT TẠO HIỆU ỨNG MẶT NƯỚC ⭐

                    // 3a. Tính toán Lực nhiễu động (Noise)
                    // Lực nhiễu động dựa trên vị trí (pos) và chỉ số hạt (index) để đảm bảo hướng đi thay đổi
                    // Điều chỉnh hệ số 10.0 để kiểm soát cường độ nhiễu động.
                    float noiseFactor = 0.4; 

                    // Sử dụng một hàm băm dựa trên vị trí và index để tạo hướng ngẫu nhiên
                    float angleSeed = pos.x * 123.45 + pos.y * 789.01 + float(index);
                    vec2 randomVector = normalize(hash2D(angleSeed) * 2.0 - 1.0); // Vector ngẫu nhiên hướng [-1, 1]

                    driftForce = randomVector * noiseFactor * uTimeStep;

                    force += driftForce; // Cộng lực trôi dạt vào tổng lực

                    // 3b. Áp dụng Ma sát/Lực cản nhẹ nhàng hơn (hoặc bỏ hẳn ma sát)
                    // Giảm ma sát cũ: vel *= uFriction; (Nếu uFriction gần 1.0, hạt sẽ trôi dạt)
                    // Hoặc áp dụng lực cản nhẹ để ngăn tốc độ tăng vô hạn
                  
                    // KHÔNG CHẠM: Áp dụng Ma sát trôi dạt
                    vel *= uFriction; 
                    // ⭐ BỔ SUNG: Giới hạn tốc độ tối đa (rất quan trọng cho hiệu ứng trôi dạt) ⭐
                    // Điều chỉnh giá trị này
                    if (length(vel) > MAX_DRIFT_SPEED) {
                         vel = normalize(vel) * MAX_DRIFT_SPEED;
                    }
                }
        
                // 3. CẬP NHẬT VẬN TỐC (Euler Integration)
                vel += force / uMass;
                
                // 4. CẬP NHẬT VỊ TRÍ
                pos += vel * uTimeStep;
        
                // 5. KIỂM TRA BIÊN (Boundary Check)
                // Kiểm tra nếu hạt nằm ngoài biên [0.0 - uKillMargin] đến [1.0 + uKillMargin]
                if (pos.x < -uKillMargin || pos.x > (1.0 + uKillMargin) || 
                    pos.y < -uKillMargin || pos.y > (1.0 + uKillMargin)) 
                {
                    // Logic hồi sinh (dùng hash2D đã định nghĩa)
                    respawnParticle(pOut);
                    particlesOut[index] = pOut;
                    return; // Thoát khỏi hạt này sau khi hồi sinh
                }
                
                // 6. Cập nhật Rotation
                float rotation = pIn.slot3.x;
                float rotationSpeed = pIn.slot3.y;
                rotation += rotationSpeed * uTimeStep * 100.0;
                rotation = mod(rotation, 360.0);
        
                // Ghi kết quả vào Output Buffer
                pOut.slot0.xy = pos;
                pOut.slot0.zw = vel;
                pOut.slot2.x = age;
                pOut.slot2.w = currentLifeTime;
                pOut.slot3.x = rotation;
                pOut.slot3.w = appearDuration;
                particlesOut[index] = pOut;
            }
        """.trimIndent()
        val touchGlowVertexShader = """
            #version 320 es
            layout(location = 0) in vec2 aVertex; // [-1, 1]
            layout(location = 1) in vec2 aCenter; // Vị trí điểm chạm [0, 1]
            
            uniform float aspectRatio;
            uniform float glowSize; // Kích thước quầng sáng
            
            out vec2 vTexCoord;
        
            void main() {
                vTexCoord = aVertex; // Tọa độ từ -1 đến 1 để tính gradient hình tròn
                vec2 offset = aVertex * glowSize;
                offset.x /= aspectRatio; // Giữ quầng sáng luôn tròn
                
                vec2 finalPos = aCenter + offset;
                gl_Position = vec4(finalPos * 2.0 - 1.0, 0.0, 1.0);
            }
        """.trimIndent()

        // --- TOUCH GLOW FRAGMENT SHADER (Trung tâm nhỏ, rực rỡ) ---
        val touchGlowFragmentShader = """
            #version 320 es
            precision mediump float;
            
            in vec2 vTexCoord;
            uniform vec3 glowColor;
            out vec4 fragColor;
        
            void main() {
                float dist = length(vTexCoord);
                
                // 1. Lớp Core: Rất nhỏ và cực gắt
                // Hệ số 20.0 khiến vùng trung tâm thu nhỏ lại
                float core = exp(-dist * 60.0) * 3.0; 
                
                // 2. Lớp Glow: Tỏa rộng ra xung quanh
                float halo = pow(max(0.0, 1.0 - dist), 3.0) * 1.5;
                
                // Tổng hợp cường độ
                float intensity = core + halo;
                
                // 3. Tính toán Alpha
                float edgeMask = 1.0 - smoothstep(0.6, 1.0, dist);
                float finalAlpha = clamp(intensity * 0.6, 0.0, 1.0) * edgeMask;
        
                // Thêm một hệ số nhân tổng thể (Boost)
                float boost = 1.0;
                
                // Màu sắc thuần khiết, rực rỡ
                fragColor = vec4(glowColor * intensity * boost, finalAlpha);
            }
        """.trimIndent()
        // Khởi tạo program
        particlesProgram = ShaderProgram(particleVertexShader, particleFragmentShader)
        touchGlowProgram = ShaderProgram(touchGlowVertexShader, touchGlowFragmentShader)
        // ⭐ KHỞI TẠO COMPUTE PROGRAM ⭐
        computeProgramWrapper = ComputeProgram(computeShaderCode)
        computeProgram = computeProgramWrapper?.program ?: 0
        // Nếu chương trình Compute thất bại, bạn sẽ thấy lỗi Logcat và program ID = 0
        if (computeProgramWrapper?.program == 0) {
            Log.e("GLES", "FATAL: Compute Shader program is invalid. Disabling compute features.")
            // Tùy chọn: Có thể quay lại dùng logic CPU nếu cần.
        }

        // Create dithering texture
        ditheringTexture = loadTexture(context, R.drawable.my_texture)
    }

    // --- XỬ LÝ TOUCH (Đã cập nhật) ---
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
                        }
                    }
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP, MotionEvent.ACTION_CANCEL -> {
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

    private fun renderTouchGlows() {
        val activePointers: List<Pointer>
        synchronized(pointers) {
            activePointers = pointers.take(MAX_TOUCH_POINTS)
        }
        if (activePointers.isEmpty()) return


        touchGlowProgram?.use() // Program sử dụng 2 shader ở trên

        // Bật chế độ cộng dồn màu (Additive Blending) để quầng sáng lung linh
        GLES32.glEnable(GLES32.GL_BLEND)
        GLES32.glBlendFunc(GLES32.GL_ONE, GLES32.GL_ONE)

        GLES32.glBindVertexArray(quadVAO) // Dùng chung VAO của hình vuông cơ sở
        touchGlowProgram?.setUniform("glowSize", 0.6f) // Độ rộng quầng sáng (20% màn hình)
        touchGlowProgram?.setUniform("aspectRatio", width.toFloat() / height.toFloat())


        touchGlowProgram?.setUniform(
            "glowColor",
            0.6f,
            0.7f,
            0.1f
        )

        for (p in activePointers) {
            GLES32.glVertexAttrib2f(1, p.texcoordX, p.texcoordY)
            GLES32.glDrawArrays(GLES32.GL_TRIANGLES, 0, 6)
        }


        GLES32.glDisable(GLES32.GL_BLEND)
    }

    // --- KHỞI TẠO VÀ DISPATCH SSBO (Đã thay thế logic cũ) ---
    private fun initParticleBuffers() {
        maxParticleDataSize = config.maxParticles * PARTICLE_SIZE_BYTES

        // 1. Tạo 2 SSBOs (Ping-Pong)
        GLES32.glGenBuffers(2, ssbo, 0)
        // Kiểm tra lỗi: Xác định xem việc tạo buffer có thành công không
        if (ssbo[0] == 0 || ssbo[1] == 0) {
            Log.e("GLES", "LỖI FATAL: Không thể tạo đủ 2 SSBOs.")
            // Tùy chọn: Xử lý lỗi nghiêm trọng tại đây (ví dụ: tắt renderer)
            return
        }

        // 2. Khởi tạo dữ liệu hạt ban đầu (trên CPU)
        val initialData = FloatBuffer.allocate(config.maxParticles * FLOATS_PER_PARTICLE)
        val minSize = config.particleSize / 3.0f
        val sizeRange = config.particleSize - minSize

        val margin = config.killMargin
        val range = 1.0f + 2.0f * margin

        repeat(config.maxParticles) {
            val selectedColor = config.colorList[Random.nextInt(config.colorList.size)]
            val randomSize = minSize + Random.nextFloat() * sizeRange

            // --- CĂN CHỈNH DỮ LIỆU (16 floats) ---

            // 0-3: Position (vec2) + Velocity (vec2) => slot0
            initialData.put(Random.nextFloat() * range - margin) // Pos X
            initialData.put(Random.nextFloat() * range - margin) // Pos Y
            initialData.put(0.0f) // 2: Vel X
            initialData.put(0.0f) // 3: Vel Y

            // 4-7: Color (vec3) + Alpha (padding) => slot1
            initialData.put(selectedColor.r) // 4: R
            initialData.put(selectedColor.g) // 5: G
            initialData.put(selectedColor.b) // 6: B
            initialData.put(1.0f) // 7: A

            // 8-11: Life (float), Size (float), MaxLifeTime (float), CurrentLifeTime (float) => slot2
            initialData.put(1.0f) // 8: life (normalized)
            initialData.put(randomSize) // 9: size
            initialData.put(config.maxLifeTime) // 10: maxLifeTime

            // ⭐ MỚI: Randomize CurrentLifeTime ban đầu ⭐
            // Giúp phân tán thời điểm hồi sinh ngay từ khung hình đầu tiên.
            val initialLifeTime =
                config.maxLifeTime / 2.0f + Random.nextFloat() * config.maxLifeTime / 2.0f
            initialData.put(initialLifeTime) // 11: currentLifeTime

            // 12-15: Rotation (float), RotationSpeed (float), Stretch (float), Padding (float) => slot3
            initialData.put(Random.nextFloat() * 360f) // 12: rotation
            initialData.put(Random.nextFloat() * 2f + 0.5f) // 13: rotationSpeed
            initialData.put(1.0f) // 14: stretchFactor (Dùng mặc định, Compute Shader sẽ thay đổi)
            initialData.put(0.0f) // 15: padding
        }

        initialData.flip()

        // 3. Cấp phát bộ nhớ cho cả hai SSBO
        GLES32.glBindBuffer(GLES32.GL_SHADER_STORAGE_BUFFER, ssbo[0])
        GLES32.glBufferData(
            GLES32.GL_SHADER_STORAGE_BUFFER,
            maxParticleDataSize,
            initialData, // Dữ liệu ban đầu nạp vào SSBO[0]
            GLES32.GL_DYNAMIC_DRAW
        )

        GLES32.glBindBuffer(GLES32.GL_SHADER_STORAGE_BUFFER, ssbo[1])
        GLES32.glBufferData(
            GLES32.GL_SHADER_STORAGE_BUFFER,
            maxParticleDataSize,
            null, // SSBO[1] chỉ cần cấp phát bộ nhớ
            GLES32.GL_DYNAMIC_DRAW
        )
        GLES32.glBindBuffer(GLES32.GL_SHADER_STORAGE_BUFFER, 0)

        // Kiểm tra trạng thái lỗi OpenGL
        val error = GLES32.glGetError()
        if (error != GLES32.GL_NO_ERROR) {
            Log.e("GLES", "LỖI OpenGL sau khi cấp phát SSBO: 0x" + Integer.toHexString(error))
        }

        // 4. Setup VAO cho Rendering
        val vaos = IntArray(1)
        GLES32.glGenVertexArrays(1, vaos, 0)
        particleVAO = vaos[0]

        GLES32.glBindVertexArray(particleVAO)

        // Base Quad VBO (location 0)
        // Đây là VBO chứa 4 đỉnh của Quad cơ sở.
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, baseQuadVBO)
        GLES32.glEnableVertexAttribArray(0)
        // 2*4 là stride của 2 float (x, y) * 4 bytes/float = 8 bytes.
        GLES32.glVertexAttribPointer(0, 2, GLES32.GL_FLOAT, false, 2 * 4, 0)
        GLES32.glVertexAttribDivisor(0, 0) // ⭐ QUAN TRỌNG: Divisor 0 cho đỉnh cơ sở ⭐

        // KHÔNG LIÊN KẾT CÁC THUỘC TÍNH INSTANCING (LOCATION 1-6) VÀO particleVAO NGAY BÂY GIỜ.
        // Chúng sẽ được liên kết ĐỘNG trong renderParticles() ngay trước glDrawArraysInstanced,
        // vì chúng sử dụng readSSBO (luôn thay đổi).

        GLES32.glBindVertexArray(0)
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, 0)
    }

    inner class ShaderProgram(vertexShaderSource: String, fragmentShaderSource: String) {
        val program: Int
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

    // Thêm class này vào bên trong hoặc bên cạnh class ShaderProgram
    inner class ComputeProgram(computeShaderSource: String) {
        var program: Int = 0
        private val uniforms = mutableMapOf<String, Int>()

        init {
            val computeShader =
                ShaderUtils.compileShader(GLES32.GL_COMPUTE_SHADER, computeShaderSource)
            if (computeShader == 0) {
                program = 0
                Log.e("GLES", "Compute Shader compilation failed.")
            } else {
                program = GLES32.glCreateProgram()
                GLES32.glAttachShader(program, computeShader)
                GLES32.glLinkProgram(program)

                val linkStatus = IntArray(1)
                GLES32.glGetProgramiv(program, GLES32.GL_LINK_STATUS, linkStatus, 0)
                if (linkStatus[0] == 0) {
                    Log.e(
                        "GLES",
                        "Compute Program Linking Failed: ${GLES32.glGetProgramInfoLog(program)}"
                    )
                    GLES32.glDeleteProgram(program)
                    program = 0
                }
                GLES32.glDeleteShader(computeShader)
            }
        }

        fun use() {
            GLES32.glUseProgram(program)
        }

        fun getUniformLocation(name: String): Int {
            if (!uniforms.containsKey(name)) {
                uniforms[name] = GLES32.glGetUniformLocation(program, name)
            }
            return uniforms[name] ?: -1
        }
    }

    fun cleanup() {

        // Xóa Programs và Quad
        GLES32.glDeleteBuffers(1, intArrayOf(quadVBO), 0)
        GLES32.glDeleteVertexArrays(1, intArrayOf(quadVAO), 0)
    }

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

    private fun dispatchComputeShader(dt: Float) {
        val program = computeProgramWrapper?.program
        if (program == null || program == 0) {
            Log.e("GLES", "Compute Program is invalid, skipping dispatch.")
            return
        }

        GLES32.glUseProgram(program)

        // --- Cập nhật Uniforms Đa Chạm ---

        val activePointers: List<Pointer>
        synchronized(pointers) {
            // Lấy danh sách các điểm chạm đang hoạt động
            activePointers = pointers.toList()
        }

        // 1. Cập nhật Uniform uActiveTouchCount
        val activeTouchCount = min(activePointers.size, MAX_TOUCH_POINTS)
        GLES32.glUniform1i(
            GLES32.glGetUniformLocation(program, "uActiveTouchCount"),
            activeTouchCount
        )

        // 2. Cập nhật Uniform Array uTouchPoints
        touchPointsBuffer.clear()

        // Đóng gói dữ liệu (x, y, 1.0) cho mỗi điểm chạm hoạt động
        for (i in 0 until activeTouchCount) {
            val pointer = activePointers[i]
            touchPointsBuffer.put(pointer.texcoordX)
            touchPointsBuffer.put(pointer.texcoordY)
            touchPointsBuffer.put(1.0f) // Dùng 1.0f để chỉ ra điểm này đang hoạt động
        }

        // Đổ đầy phần còn lại của buffer bằng (0, 0, 0) nếu cần
        while (touchPointsBuffer.hasRemaining()) {
            touchPointsBuffer.put(0.0f)
        }
        touchPointsBuffer.flip()

        // Truyền mảng vec3[10]
        val touchPointsLoc = GLES32.glGetUniformLocation(program, "uTouchPoints[0]")
        if (touchPointsLoc != -1) {
            GLES32.glUniform3fv(touchPointsLoc, MAX_TOUCH_POINTS, touchPointsBuffer)
        }

        // 1. Thiết lập Uniforms
        GLES32.glUniform1f(
            GLES32.glGetUniformLocation(program, "uTimeStep"),
            dt
        ) // SỬA: Dùng 'program'
        GLES32.glUniform1f(
            GLES32.glGetUniformLocation(program, "uNumParticles"),
            config.maxParticles.toFloat()
        ) // SỬA
        // ⭐ MỚI: Truyền Uniform cho Biên Kill ⭐
        GLES32.glUniform1f(GLES32.glGetUniformLocation(program, "uKillMargin"), config.killMargin)
        // Các Uniforms vật lý
        GLES32.glUniform1f(
            GLES32.glGetUniformLocation(program, "uAttractionForce"),
            config.attractionForce * 1.0f
        ) // SỬA
        GLES32.glUniform1f(GLES32.glGetUniformLocation(program, "uKillRadius"), killRadius) // SỬA
        GLES32.glUniform1f(
            GLES32.glGetUniformLocation(program, "uDampingFactor"),
            dampingFactor
        ) // SỬA
        GLES32.glUniform1f(GLES32.glGetUniformLocation(program, "uFriction"), friction) // SỬA
        GLES32.glUniform1f(GLES32.glGetUniformLocation(program, "uMass"), mass) // SỬA


        // 2. Thiết lập SSBO Đọc (Input) và Ghi (Output)
        val readSSBO = ssbo[currentReadSSBO]
        val writeSSBO = ssbo[1 - currentReadSSBO]

        // Ràng buộc SSBO Đọc vào binding 0 (InputBuffer)
        GLES32.glBindBufferBase(GLES32.GL_SHADER_STORAGE_BUFFER, 0, readSSBO)
        // Ràng buộc SSBO Ghi vào binding 1 (OutputBuffer)
        GLES32.glBindBufferBase(GLES32.GL_SHADER_STORAGE_BUFFER, 1, writeSSBO)

        // 3. Chạy Compute Shader
        val numGroups = (config.maxParticles + 128 - 1) / 128
        GLES32.glDispatchCompute(numGroups, 1, 1)

        // 4. Đợi Compute Shader hoàn tất
        GLES32.glMemoryBarrier(GLES32.GL_SHADER_STORAGE_BARRIER_BIT)

        // 5. Lật Buffer (Ping-Pong)
        currentReadSSBO = 1 - currentReadSSBO

        // Hủy ràng buộc SSBO
        GLES32.glBindBufferBase(GLES32.GL_SHADER_STORAGE_BUFFER, 0, 0)
        GLES32.glBindBufferBase(GLES32.GL_SHADER_STORAGE_BUFFER, 1, 0)
    }

    private fun renderParticles(readSSBO: Int) {
        val program = particlesProgram?.program
        if (program == null || program == 0) return
        particlesProgram?.use()

        GLES32.glBindVertexArray(particleVAO)

        // Cấu hình Blending
        GLES32.glEnable(GLES32.GL_BLEND)
        GLES32.glBlendFunc(GLES32.GL_ONE, GLES32.GL_ONE)
        GLES32.glDisable(GLES32.GL_CULL_FACE) // Đảm bảo hạt nhìn thấy được từ cả 2 mặt

        // Cung cấp Uniforms
        particlesProgram?.setUniform("aspectRatio", width.toFloat() / height.toFloat())
        // ⭐ RÀNG BUỘC SSBO LÀM VBO ⭐
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, readSSBO)

        val instanceStride = PARTICLE_SIZE_BYTES // 64 bytes
        val posLoc = 1
        val lifeLoc = 2
        val rotLoc = 3
        val colorLoc = 4
        val stretchLoc = 5
        val velLoc = 6
        val sizeLoc = 7

        // *** THUỘC TÍNH INSTANCING (TỪ SSBO) ***

        // 1. aPosition (vec2), Offset 0
        GLES32.glEnableVertexAttribArray(posLoc)
        GLES32.glVertexAttribPointer(posLoc, 2, GLES32.GL_FLOAT, false, instanceStride, 0)
        GLES32.glVertexAttribDivisor(posLoc, 1)

        // 6. aVelocity (vec2), Offset 8
        GLES32.glEnableVertexAttribArray(velLoc)
        GLES32.glVertexAttribPointer(velLoc, 2, GLES32.GL_FLOAT, false, instanceStride, 8)
        GLES32.glVertexAttribDivisor(velLoc, 1)

        // 4. aColor (vec3), Offset 16
        GLES32.glEnableVertexAttribArray(colorLoc)
        GLES32.glVertexAttribPointer(colorLoc, 3, GLES32.GL_FLOAT, false, instanceStride, 16)
        GLES32.glVertexAttribDivisor(colorLoc, 1)

        // 2. aLife (float), Offset 32
        GLES32.glEnableVertexAttribArray(lifeLoc)
        GLES32.glVertexAttribPointer(lifeLoc, 1, GLES32.GL_FLOAT, false, instanceStride, 32)
        GLES32.glVertexAttribDivisor(lifeLoc, 1)

        // ⭐ 7. aSize (float), Offset 36 (slot2.y) ⭐
        GLES32.glEnableVertexAttribArray(sizeLoc)
        GLES32.glVertexAttribPointer(sizeLoc, 1, GLES32.GL_FLOAT, false, instanceStride, 36)
        GLES32.glVertexAttribDivisor(sizeLoc, 1)

        // 3. aRotation (float), Offset 48
        GLES32.glEnableVertexAttribArray(rotLoc)
        GLES32.glVertexAttribPointer(rotLoc, 1, GLES32.GL_FLOAT, false, instanceStride, 48)
        GLES32.glVertexAttribDivisor(rotLoc, 1)

        // 5. aStretch (float), Offset 56
        GLES32.glEnableVertexAttribArray(stretchLoc)
        GLES32.glVertexAttribPointer(stretchLoc, 1, GLES32.GL_FLOAT, false, instanceStride, 56)
        GLES32.glVertexAttribDivisor(stretchLoc, 1)

        // 5. Vẽ Hạt bằng Instancing
        // particleVAO đã chứa liên kết đến baseQuadVBO cho Location 0
        //quad
        GLES32.glBindVertexArray(particleVAO)
        GLES32.glDrawArraysInstanced(GLES32.GL_TRIANGLE_STRIP, 0, 6, config.maxParticles)

        // 6. Dọn dẹp
        GLES32.glDisableVertexAttribArray(posLoc)
        GLES32.glDisableVertexAttribArray(lifeLoc)
        GLES32.glDisableVertexAttribArray(rotLoc)
        GLES32.glDisableVertexAttribArray(colorLoc)
        GLES32.glDisableVertexAttribArray(stretchLoc)
        GLES32.glDisableVertexAttribArray(velLoc)

        GLES32.glBindVertexArray(0)
        GLES32.glBindBuffer(GLES32.GL_ARRAY_BUFFER, 0)
        GLES32.glDisable(GLES32.GL_BLEND)
    }

    // Data classes
    data class Config(
        val colorList: MutableList<Color> = mutableListOf(),
        var maxParticles: Int = 500,
        var particleSize: Float = 0.005f,
        var attractionForce: Float = 1.0f,
        var life: Float = 1.0f, // Tuổi thọ hiện tại (0.0 đến 1.0) - dùng để fade
        var targetLife: Float = 1.0f, // Tuổi thọ mục tiêu (sẽ giảm khi thả tay)
        var rotation: Float = Random.nextFloat() * 360f,
        var rotationSpeed: Float = Random.nextFloat(),
        var stretchFactor: Float = 1.0f,
        var lifeTime: Float = 3.0f,
        var maxLifeTime: Float = 3.0f,
        var killMargin: Float = 0.015f
    )

    data class Color(var r: Float, var g: Float, var b: Float)

    private val touchPointsBuffer: FloatBuffer =
        ByteBuffer.allocateDirect(MAX_TOUCH_POINTS * 3 * 4) // 10 points * 3 floats * 4 bytes/float
            .order(ByteOrder.nativeOrder()).asFloatBuffer()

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

    private fun calcDeltaTime(): Float {
        val now = System.currentTimeMillis()
        var dt = (now - lastUpdateTime) / 1000f
        dt = min(dt, 0.333333f)
        lastUpdateTime = now
        return dt
    }

    private fun generateColor(): Color {
        if (config.colorList.isNotEmpty()) {
            val index = Random.nextInt(config.colorList.size)
            val selectedColor = config.colorList[index]
            return Color(
                selectedColor.r * 0.15f,
                selectedColor.g * 0.15f,
                selectedColor.b * 0.15f
            )
        }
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

    data class Resolution(val width: Int, val height: Int)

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
}