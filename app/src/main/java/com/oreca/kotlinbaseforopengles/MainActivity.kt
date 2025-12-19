package com.oreca.kotlinbaseforopengles

import android.app.Activity
import android.app.ActivityManager
import android.app.WallpaperManager
import android.content.ComponentName
import android.content.Intent
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.oreca.kotlinbaseforopengles.databinding.ActivityMainBinding
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private var rendererSet = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        initOpenGLES()
        binding.btnApply.setOnClickListener { view -> changeToLiveWallpaperNextGen() }
    }

    private val startForResult =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == Activity.RESULT_OK) {
                Toast.makeText(this, "success", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "failed", Toast.LENGTH_SHORT).show()
            }
        }

    private fun initOpenGLES() {
        val activityManager = getSystemService(ACTIVITY_SERVICE) as ActivityManager
        val configurationInfo = activityManager.deviceConfigurationInfo
        val supportsEs32 = configurationInfo.reqGlEsVersion >= 0x30002

        if (supportsEs32) {
//            binding.myGLSurfaceView.setEGLContextClientVersion(3)
//            binding.myGLSurfaceView.setRenderer(MyBaseRenderer(this@MainActivity))
            rendererSet = true
        } else {
            Toast.makeText(
                this@MainActivity,
                "This device doesn't support OpenGL ES 3.2",
                Toast.LENGTH_SHORT
            ).show()
            return
        }
    }

    private fun changeToLiveWallpaperNextGen() {
        try {
            WallpaperManager.getInstance(this).clear()
            val componentName = ComponentName(packageName, FluidWallpaperService::class.java.name)
            val intent = Intent(WallpaperManager.ACTION_CHANGE_LIVE_WALLPAPER).apply {
                putExtra(WallpaperManager.EXTRA_LIVE_WALLPAPER_COMPONENT, componentName)
            }
            startForResult.launch(intent)
            // Check if the intent can be resolved
            if (intent.resolveActivity(packageManager) != null) {
//            startForResult.launch(intent)
            } else {
                // Show an error or fallback behavior
//                Logs.d("can not launch")
            }
        } catch (e: Exception) {
            Log.e("Error", "Error: $e")
        }
    }

    override fun onResume() {
        super.onResume()
        if (rendererSet) {

        }
        binding.myGLSurfaceView.onResume()
    }

    override fun onPause() {
        super.onPause()
        if (rendererSet) {

        }
        binding.myGLSurfaceView.onPause()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (rendererSet) {
            binding.myGLSurfaceView.cleanup()
        }
    }
}