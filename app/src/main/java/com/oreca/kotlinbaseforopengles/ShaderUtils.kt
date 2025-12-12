package com.oreca.kotlinbaseforopengles

import android.opengl.GLES32
import android.util.Log

object ShaderUtils {
    private const val TAG = "ShaderUtils"

    fun compileShader(type: Int, source: String): Int {
        val shader = GLES32.glCreateShader(type)
        if (shader == 0) {
            throw RuntimeException("Error creating shaders")
        }

        GLES32.glShaderSource(shader, source)
        GLES32.glCompileShader(shader)

        val compileStatus = IntArray(1)
        GLES32.glGetShaderiv(shader, GLES32.GL_COMPILE_STATUS, compileStatus, 0)

        if (compileStatus[0] == 0) {
            val error = GLES32.glGetShaderInfoLog(shader)
            val shaderType = if (type == GLES32.GL_VERTEX_SHADER) "VERTEX" else "FRAGMENT"

            Log.e(TAG, "==========================================")
            Log.e(TAG, "Error compiling $shaderType shaders:")
            Log.e(TAG, error)
            Log.e(TAG, "==========================================")
            Log.e(TAG, "Shader source:")
            Log.e(TAG, "==========================================")

            // Print shaders source with line numbers
            source.lines().forEachIndexed { index, line ->
                Log.e(TAG, "${String.format("%3d", index + 1)}: $line")
            }
            Log.e(TAG, "==========================================")

            GLES32.glDeleteShader(shader)
            throw RuntimeException("Error compiling $shaderType shaders: $error")
        }

        return shader
    }

    fun createProgram(vertexShader: Int, fragmentShader: Int): Int {
        val program = GLES32.glCreateProgram()
        if (program == 0) {
            throw RuntimeException("Error creating program")
        }

        GLES32.glAttachShader(program, vertexShader)
        GLES32.glAttachShader(program, fragmentShader)
        GLES32.glLinkProgram(program)

        val linkStatus = IntArray(1)
        GLES32.glGetProgramiv(program, GLES32.GL_LINK_STATUS, linkStatus, 0)

        if (linkStatus[0] == 0) {
            val error = GLES32.glGetProgramInfoLog(program)
            Log.e(TAG, "Error linking program: $error")
            GLES32.glDeleteProgram(program)
            throw RuntimeException("Error linking program: $error")
        }

        return program
    }

    fun checkGLError(operation: String) {
        var error: Int
        while (GLES32.glGetError().also { error = it } != GLES32.GL_NO_ERROR) {
            Log.e(TAG, "$operation: glError $error")
        }
    }
}