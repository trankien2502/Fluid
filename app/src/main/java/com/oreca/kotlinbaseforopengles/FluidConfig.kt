package com.oreca.kotlinbaseforopengles

data class RgbColor(
    var r: Int,
    var g: Int,
    var b: Int
)

object Config {
    var SIM_RESOLUTION: Int = 128
    var DYE_RESOLUTION: Int = 1024
    var CAPTURE_RESOLUTION: Int = 512

    var DENSITY_DISSIPATION: Float = 1f
    var VELOCITY_DISSIPATION: Float = 0.2f
    var PRESSURE: Float = 0.8f
    var PRESSURE_ITERATIONS: Int = 20
    var CURL: Float = 30f
    var SPLAT_RADIUS: Float = 0.25f
    var SPLAT_FORCE: Float = 6000f

    var SHADING: Boolean = true
    var COLORFUL: Boolean = true
    var COLOR_UPDATE_SPEED: Float = 10f
    var PAUSED: Boolean = false

    var BACK_COLOR: RgbColor = RgbColor(r = 0, g = 0, b = 0)
    var TRANSPARENT: Boolean = false

    var BLOOM: Boolean = true
    var BLOOM_ITERATIONS: Int = 8
    var BLOOM_RESOLUTION: Int = 256
    var BLOOM_INTENSITY: Float = 0.8f
    var BLOOM_THRESHOLD: Float = 0.6f
    var BLOOM_SOFT_KNEE: Float = 0.7f

    var SUNRAYS: Boolean = true
    var SUNRAYS_RESOLUTION: Int = 196
    var SUNRAYS_WEIGHT: Float = 1.0f
}
