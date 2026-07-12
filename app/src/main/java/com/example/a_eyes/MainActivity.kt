package com.example.a_eyes

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        private const val TAG = "A-Eyes"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)

        // TTS cooldown: don't repeat the same currency within this interval
        private const val TTS_COOLDOWN_MS = 3000L
        // How long to wait with no detection before announcing "no currency"
        private const val NO_DETECTION_TIMEOUT_MS = 5000L
    }

    private lateinit var viewFinder: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var detector: Yolov8Detector
    private lateinit var cameraExecutor: ExecutorService

    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var vibrator: Vibrator? = null

    // Debounce state for TTS
    private var lastSpokenLabel = ""
    private var lastSpeakTime = 0L
    private var lastDetectionTime = 0L
    private var announcedNoDetection = false

    // Currency label → spoken name mapping (Indonesian Rupiah)
    private val currencySpeechMap = mapOf(
        "1k" to "seribu rupiah",
        "2k" to "dua ribu rupiah",
        "5k" to "lima ribu rupiah",
        "10k" to "sepuluh ribu rupiah",
        "20k" to "dua puluh ribu rupiah",
        "50k" to "lima puluh ribu rupiah",
        "100k" to "seratus ribu rupiah"
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        overlayView = findViewById(R.id.overlayView)
        cameraExecutor = Executors.newSingleThreadExecutor()

        // Initialize TTS (will call onInit when ready)
        tts = TextToSpeech(this, this)

        // Initialize vibrator
        vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vibratorManager = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vibratorManager.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }

        // Initialize detector on background thread to avoid blocking UI
        cameraExecutor.execute {
            try {
                detector = Yolov8Detector(this)
                Log.d(TAG, "Detector initialized successfully")
                runOnUiThread {
                    speak("A-Eyes siap digunakan. Arahkan kamera ke uang kertas.")
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to initialize detector", e)
                runOnUiThread {
                    speak("Gagal memuat model deteksi.")
                    Toast.makeText(this, "Model load failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }

        // Request camera permission immediately
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            // Speak guidance before permission dialog appears
            speak("Aplikasi membutuhkan izin kamera. Silakan izinkan akses kamera.")
            ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
        }
    }

    /**
     * TTS initialization callback.
     */
    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            // Set Indonesian locale, fall back to default if unavailable
            val indonesian = Locale("id", "ID")
            val result = tts?.setLanguage(indonesian)
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                Log.w(TAG, "Indonesian TTS not available, using default locale")
                tts?.setLanguage(Locale.getDefault())
            }
            // Slightly slower speech rate for clarity
            tts?.setSpeechRate(0.9f)
            ttsReady = true
            Log.d(TAG, "TTS initialized successfully")
        } else {
            Log.e(TAG, "TTS initialization failed with status: $status")
        }
    }

    /**
     * Speak text using TTS with queue flush (interrupts previous speech).
     */
    private fun speak(text: String) {
        if (ttsReady) {
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "aeyes_${System.currentTimeMillis()}")
        }
    }

    /**
     * Trigger haptic feedback when currency is detected.
     */
    private fun vibrateOnDetection() {
        vibrator?.let { v ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                // Short double-tap pattern for detection confirmation
                val pattern = longArrayOf(0, 80, 60, 80)
                v.vibrate(VibrationEffect.createWaveform(pattern, -1))
            } else {
                @Suppress("DEPRECATION")
                v.vibrate(100)
            }
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { imageProxy ->
                        if (!::detector.isInitialized) {
                            imageProxy.close()
                            return@setAnalyzer
                        }

                        try {
                            val buffer = imageProxy.planes[0].buffer
                            buffer.rewind()
                            val bitmap = Bitmap.createBitmap(
                                imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888
                            )
                            bitmap.copyPixelsFromBuffer(buffer)
                            
                            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                            val rotatedBitmap = if (rotationDegrees != 0) {
                                val matrix = android.graphics.Matrix().apply {
                                    postRotate(rotationDegrees.toFloat())
                                }
                                val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                                bitmap.recycle()
                                rotated
                            } else {
                                bitmap
                            }
                            
                            imageProxy.close()

                            val results = detector.detect(rotatedBitmap)
                            rotatedBitmap.recycle()
                            val now = System.currentTimeMillis()

                            runOnUiThread {
                                overlayView.setResults(results, 640f, 640f)

                                if (results.isNotEmpty()) {
                                    lastDetectionTime = now
                                    announcedNoDetection = false

                                    // Get the best detection
                                    val best = results.maxByOrNull { it.score }!!
                                    val isNewLabel = best.label != lastSpokenLabel
                                    val cooldownPassed = (now - lastSpeakTime) > TTS_COOLDOWN_MS

                                    if (isNewLabel || cooldownPassed) {
                                        // Speak the detected currency
                                        val spokenName = currencySpeechMap[best.label] ?: best.label
                                        val confidence = (best.score * 100).toInt()
                                        speak("$spokenName, akurasi $confidence persen")

                                        // Vibrate to confirm detection
                                        vibrateOnDetection()

                                        lastSpokenLabel = best.label
                                        lastSpeakTime = now
                                    }
                                } else {
                                    // No detection — announce after timeout
                                    if (!announcedNoDetection &&
                                        lastDetectionTime > 0 &&
                                        (now - lastDetectionTime) > NO_DETECTION_TIMEOUT_MS
                                    ) {
                                        speak("Tidak ada uang terdeteksi. Arahkan kamera ke uang kertas.")
                                        announcedNoDetection = true
                                        lastSpokenLabel = ""
                                    }
                                }
                            }
                        } catch (e: Exception) {
                            Log.e(TAG, "Frame analysis error", e)
                            imageProxy.close()
                        }
                    }
                }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageAnalyzer)
                Log.d(TAG, "Camera started successfully")
            } catch (exc: Exception) {
                Log.e(TAG, "Camera binding failed", exc)
                speak("Gagal membuka kamera.")
                Toast.makeText(this, "Gagal membuka kamera", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                speak("Izin kamera diberikan. Memulai kamera.")
                startCamera()
            } else {
                speak("Izin kamera ditolak. Aplikasi membutuhkan kamera untuk mendeteksi uang.")
                Toast.makeText(this, "Izin kamera ditolak oleh pengguna.", Toast.LENGTH_SHORT).show()
                finish()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        if (::detector.isInitialized) {
            detector.close()
        }
        tts?.stop()
        tts?.shutdown()
    }
}
