package com.oreca.kotlinbaseforopengles

import android.opengl.GLSurfaceView
import android.service.wallpaper.WallpaperService
import android.util.Log
import android.view.MotionEvent
import android.view.SurfaceHolder

class FluidWallpaperService : WallpaperService() {

    override fun onCreateEngine(): Engine {
        return FluidWallpaperEngine()
    }

    inner class FluidWallpaperEngine : Engine() {

        private var glSurfaceView: WallpaperGLSurfaceView? = null

        override fun onCreate(surfaceHolder: SurfaceHolder) {
            super.onCreate(surfaceHolder)
            glSurfaceView = WallpaperGLSurfaceView()
        }

        override fun onVisibilityChanged(visible: Boolean) {
            super.onVisibilityChanged(visible)
            if (visible) {
                glSurfaceView?.onResume()
            } else {
                glSurfaceView?.onPause()
            }
        }

        override fun onTouchEvent(event: MotionEvent) {
            super.onTouchEvent(event)
            glSurfaceView?.onTouchEvent(event)
        }

        override fun onDestroy() {
            super.onDestroy()
            glSurfaceView?.cleanup()
            glSurfaceView = null
        }

        inner class WallpaperGLSurfaceView() : GLSurfaceView(this@FluidWallpaperService) {

            private val renderer: ParticleSimulationRenderer

            init {
                setEGLContextClientVersion(3)
                preserveEGLContextOnPause = true
                renderer = ParticleSimulationRenderer(this@FluidWallpaperService)
                setRenderer(renderer)
                renderMode = RENDERMODE_CONTINUOUSLY
            }

            override fun getHolder(): SurfaceHolder {
                return surfaceHolder
            }

            fun cleanup() {
                renderer.cleanup()
            }

            override fun onTouchEvent(event: MotionEvent): Boolean {
                return renderer.handleTouchEvent(event)
            }
        }
    }
}