package com.oreca.kotlinbaseforopengles

import android.content.Context
import android.opengl.GLSurfaceView
import android.util.AttributeSet
import android.view.MotionEvent

class FluidSimulationView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs) {

    private val renderer: FluidSimulationRenderer

    init {
        setEGLContextClientVersion(3)
        renderer = FluidSimulationRenderer(context)
        setRenderer(renderer)

        renderMode = RENDERMODE_CONTINUOUSLY
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        return renderer.handleTouchEvent(event)
    }

    fun cleanup() {
        renderer.cleanup()
    }
}