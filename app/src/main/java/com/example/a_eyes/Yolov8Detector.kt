package com.example.a_eyes

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.BufferedReader
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.zip.ZipInputStream

class Yolov8Detector(private val context: Context) {

    companion object {
        private const val TAG = "Yolov8Detector"
    }

    private var interpreter: Interpreter? = null
    private val labels = mutableListOf<String>()

    private var inputWidth = 640
    private var inputHeight = 640
    private var numChannels = 3
    private var numElements = 8400
    private var numAttributes = 11
    private var isNCHW = false
    private var isTransposed = false

    private val confidenceThreshold = 0.5f
    private val iouThreshold = 0.45f

    private val inputBuffer: ByteBuffer
    private val outputBuffer: ByteBuffer
    private val intValues: IntArray

    init {
        val modelFile = loadModelFile()

        // Load labels with multiple fallback strategies:
        // 1. TFLite MetadataExtractor (official API)
        // 2. Ultralytics ZIP-appended metadata.json (read model asset as ZIP)
        // 3. assets/labels.txt fallback
        var labelsLoaded = false

        // Strategy 1: Official TFLite metadata API
        try {
            val extractor = org.tensorflow.lite.support.metadata.MetadataExtractor(modelFile)
            val jsonStream = extractor.getAssociatedFile("metadata.json")
            if (jsonStream != null) {
                labelsLoaded = parseMetadataJson(jsonStream.bufferedReader().use { it.readText() })
                if (labelsLoaded) {
                    Log.d(TAG, "Loaded ${labels.size} labels via MetadataExtractor: $labels")
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "MetadataExtractor failed: ${e.message}")
        }

        // Strategy 2: Ultralytics appends metadata.json as a ZIP at the end of the .tflite file
        if (!labelsLoaded) {
            try {
                val modelStream = context.assets.open("best_int8.tflite")
                val zipInput = ZipInputStream(modelStream)
                var entry = zipInput.nextEntry
                while (entry != null) {
                    if (entry.name == "metadata.json") {
                        val jsonText = zipInput.bufferedReader().use { it.readText() }
                        labelsLoaded = parseMetadataJson(jsonText)
                        if (labelsLoaded) {
                            Log.d(TAG, "Loaded ${labels.size} labels from Ultralytics ZIP metadata: $labels")
                        }
                        break
                    }
                    entry = zipInput.nextEntry
                }
                zipInput.close()
            } catch (e: Exception) {
                Log.w(TAG, "Ultralytics ZIP metadata extraction failed: ${e.message}")
            }
        }

        // Strategy 3: Fallback to assets/labels.txt
        if (!labelsLoaded) {
            val reader = BufferedReader(InputStreamReader(context.assets.open("labels.txt")))
            labels.clear()
            reader.useLines { lines -> lines.forEach { line -> if (line.isNotBlank()) labels.add(line.trim()) } }
            Log.d(TAG, "Loaded ${labels.size} labels from assets/labels.txt fallback: $labels")
        }

        // Use CPU interpreter with multiple threads
        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        interpreter = Interpreter(modelFile, options)
        Log.d(TAG, "Interpreter initialized with CPU (4 threads)")

        // Detect input tensor shape and type dynamically
        val inputTensor = interpreter!!.getInputTensor(0)
        val inputShape = inputTensor.shape()
        val inputDataType = inputTensor.dataType()
        Log.d(TAG, "Input type: $inputDataType, shape: ${inputShape.contentToString()}")

        if (inputShape.size == 4) {
            if (inputShape[3] == 3 || inputShape[3] == 1) {
                // NHWC layout (channels last)
                inputHeight = inputShape[1]
                inputWidth = inputShape[2]
                numChannels = inputShape[3]
                isNCHW = false
            } else if (inputShape[1] == 3 || inputShape[1] == 1) {
                // NCHW layout (channels first)
                numChannels = inputShape[1]
                inputHeight = inputShape[2]
                inputWidth = inputShape[3]
                isNCHW = true
            }
        }

        // Detect output tensor shape and type dynamically
        val outputTensor = interpreter!!.getOutputTensor(0)
        val outputShape = outputTensor.shape()
        val outputDataType = outputTensor.dataType()
        Log.d(TAG, "Output type: $outputDataType, shape: ${outputShape.contentToString()}")

        if (outputShape.size == 3) {
            val dim1 = outputShape[1]
            val dim2 = outputShape[2]

            // YOLOv8 output: one dimension is class count + 4 box coords (numAttributes),
            // the other is the number of elements/anchors (numElements).
            if (dim1 < dim2) {
                numAttributes = dim1
                numElements = dim2
                isTransposed = false
            } else {
                numAttributes = dim2
                numElements = dim1
                isTransposed = true
            }
        }

        Log.d(
            TAG,
            "Configured Yolov8Detector: input=$inputWidth x $inputHeight x $numChannels (isNCHW=$isNCHW), " +
                    "output attributes=$numAttributes, elements=$numElements (isTransposed=$isTransposed)"
        )

        val elementSize = if (inputDataType == org.tensorflow.lite.DataType.FLOAT32) 4 else 1
        inputBuffer = ByteBuffer.allocateDirect(inputWidth * inputHeight * numChannels * elementSize).apply {
            order(ByteOrder.nativeOrder())
        }
        outputBuffer = ByteBuffer.allocateDirect(outputTensor.numBytes()).apply {
            order(ByteOrder.nativeOrder())
        }
        intValues = IntArray(inputWidth * inputHeight)
    }

    private fun loadModelFile(): ByteBuffer {
        val fileDescriptor = context.assets.openFd("best_int8.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, fileDescriptor.startOffset, fileDescriptor.declaredLength)
    }

    /**
     * Parse Ultralytics metadata.json to extract label names in correct class index order.
     * Returns true if labels were successfully loaded.
     */
    private fun parseMetadataJson(jsonText: String): Boolean {
        return try {
            val jsonObject = org.json.JSONObject(jsonText)
            if (jsonObject.has("names")) {
                val namesObj = jsonObject.getJSONObject("names")
                val namesMap = mutableMapOf<Int, String>()
                val keys = namesObj.keys()
                while (keys.hasNext()) {
                    val key = keys.next()
                    val index = key.toIntOrNull()
                    if (index != null) {
                        namesMap[index] = namesObj.getString(key)
                    }
                }
                labels.clear()
                val sortedIndices = namesMap.keys.sorted()
                for (idx in sortedIndices) {
                    labels.add(namesMap[idx]!!)
                }
                labels.isNotEmpty()
            } else {
                false
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse metadata.json: ${e.message}")
            false
        }
    }

    fun detect(bitmap: Bitmap): List<Prediction> {
        if (interpreter == null) return emptyList()

        inputBuffer.rewind()
        convertBitmapToBuffer(bitmap, inputBuffer)
        inputBuffer.rewind()

        outputBuffer.rewind()

        val startTime = System.currentTimeMillis()
        interpreter?.run(inputBuffer, outputBuffer)
        val inferenceTime = System.currentTimeMillis() - startTime

        outputBuffer.rewind()
        return postProcess(outputBuffer, inferenceTime)
    }

    private fun convertBitmapToBuffer(bitmap: Bitmap, byteBuffer: ByteBuffer) {
        val inputTensor = interpreter!!.getInputTensor(0)
        val inputDataType = inputTensor.dataType()
        val quantizationParams = inputTensor.quantizationParams()
        val scale = if (quantizationParams.scale == 0f) 1f else quantizationParams.scale
        val zeroPoint = quantizationParams.zeroPoint

        val resizedBitmap = if (bitmap.width == inputWidth && bitmap.height == inputHeight) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
        }

        resizedBitmap.getPixels(intValues, 0, resizedBitmap.width, 0, 0, resizedBitmap.width, resizedBitmap.height)

        if (isNCHW) {
            val totalPixels = inputWidth * inputHeight
            if (inputDataType == org.tensorflow.lite.DataType.FLOAT32) {
                val rOffset = 0
                val gOffset = totalPixels * 4
                val bOffset = totalPixels * 8
                for (i in intValues.indices) {
                    val pixelValue = intValues[i]
                    val r = (pixelValue shr 16 and 0xFF) / 255.0f
                    val g = (pixelValue shr 8 and 0xFF) / 255.0f
                    val b = (pixelValue and 0xFF) / 255.0f
                    byteBuffer.putFloat(rOffset + i * 4, r)
                    byteBuffer.putFloat(gOffset + i * 4, g)
                    byteBuffer.putFloat(bOffset + i * 4, b)
                }
            } else if (inputDataType == org.tensorflow.lite.DataType.INT8) {
                val rOffset = 0
                val gOffset = totalPixels
                val bOffset = totalPixels * 2
                for (i in intValues.indices) {
                    val pixelValue = intValues[i]
                    val r = (pixelValue shr 16 and 0xFF) / 255.0f
                    val g = (pixelValue shr 8 and 0xFF) / 255.0f
                    val b = (pixelValue and 0xFF) / 255.0f
                    byteBuffer.put(rOffset + i, ((r / scale) + zeroPoint).toInt().coerceIn(-128, 127).toByte())
                    byteBuffer.put(gOffset + i, ((g / scale) + zeroPoint).toInt().coerceIn(-128, 127).toByte())
                    byteBuffer.put(bOffset + i, ((b / scale) + zeroPoint).toInt().coerceIn(-128, 127).toByte())
                }
            } else if (inputDataType == org.tensorflow.lite.DataType.UINT8) {
                val rOffset = 0
                val gOffset = totalPixels
                val bOffset = totalPixels * 2
                for (i in intValues.indices) {
                    val pixelValue = intValues[i]
                    val r = (pixelValue shr 16 and 0xFF) / 255.0f
                    val g = (pixelValue shr 8 and 0xFF) / 255.0f
                    val b = (pixelValue and 0xFF) / 255.0f
                    byteBuffer.put(rOffset + i, ((r / scale) + zeroPoint).toInt().coerceIn(0, 255).toByte())
                    byteBuffer.put(gOffset + i, ((g / scale) + zeroPoint).toInt().coerceIn(0, 255).toByte())
                    byteBuffer.put(bOffset + i, ((b / scale) + zeroPoint).toInt().coerceIn(0, 255).toByte())
                }
            }
        } else {
            for (pixelValue in intValues) {
                val r = (pixelValue shr 16 and 0xFF) / 255.0f
                val g = (pixelValue shr 8 and 0xFF) / 255.0f
                val b = (pixelValue and 0xFF) / 255.0f

                if (inputDataType == org.tensorflow.lite.DataType.FLOAT32) {
                    byteBuffer.putFloat(r)
                    byteBuffer.putFloat(g)
                    byteBuffer.putFloat(b)
                } else if (inputDataType == org.tensorflow.lite.DataType.INT8) {
                    val qr = ((r / scale) + zeroPoint).toInt().coerceIn(-128, 127).toByte()
                    val qg = ((g / scale) + zeroPoint).toInt().coerceIn(-128, 127).toByte()
                    val qb = ((b / scale) + zeroPoint).toInt().coerceIn(-128, 127).toByte()
                    byteBuffer.put(qr)
                    byteBuffer.put(qg)
                    byteBuffer.put(qb)
                } else if (inputDataType == org.tensorflow.lite.DataType.UINT8) {
                    val qr = ((r / scale) + zeroPoint).toInt().coerceIn(0, 255).toByte()
                    val qg = ((g / scale) + zeroPoint).toInt().coerceIn(0, 255).toByte()
                    val qb = ((b / scale) + zeroPoint).toInt().coerceIn(0, 255).toByte()
                    byteBuffer.put(qr)
                    byteBuffer.put(qg)
                    byteBuffer.put(qb)
                }
            }
        }

        if (resizedBitmap != bitmap) {
            resizedBitmap.recycle()
        }
    }

    private fun postProcess(outputBuffer: ByteBuffer, inferenceTime: Long): List<Prediction> {
        val predictions = mutableListOf<Prediction>()

        val outputTensor = interpreter!!.getOutputTensor(0)
        val dataType = outputTensor.dataType()
        val quantizationParams = outputTensor.quantizationParams()
        val scale = if (quantizationParams.scale == 0f) 1f else quantizationParams.scale
        val zeroPoint = quantizationParams.zeroPoint

        // Helper function to get value at (c, i) dequantized to float
        fun getValue(c: Int, i: Int): Float {
            val flatIndex = if (isTransposed) {
                i * numAttributes + c
            } else {
                c * numElements + i
            }

            return if (dataType == org.tensorflow.lite.DataType.FLOAT32) {
                outputBuffer.getFloat(flatIndex * 4)
            } else if (dataType == org.tensorflow.lite.DataType.INT8) {
                val byteVal = outputBuffer.get(flatIndex)
                (byteVal.toFloat() - zeroPoint) * scale
            } else if (dataType == org.tensorflow.lite.DataType.UINT8) {
                val byteVal = outputBuffer.get(flatIndex)
                val unsignedVal = byteVal.toInt() and 0xFF
                (unsignedVal.toFloat() - zeroPoint) * scale
            } else {
                0f
            }
        }

        // YOLOv8 always outputs bounding box coordinates in pixel space [0, inputSize]
        // (The previous heuristic using sampleCx <= 1.0 was unreliable because
        // edge anchors often have cx near 0, falsely triggering normalization mode)

        for (i in 0 until numElements) {
            var maxClassScore = 0f
            var classId = -1
            for (c in 4 until numAttributes) {
                val score = getValue(c, i)
                if (score > maxClassScore) {
                    maxClassScore = score
                    classId = c - 4
                }
            }

            if (maxClassScore >= confidenceThreshold && classId >= 0 && classId < labels.size) {
                var cx = getValue(0, i)
                var cy = getValue(1, i)
                var w = getValue(2, i)
                var h = getValue(3, i)

                val rect = RectF(
                    (cx - w / 2f),
                    (cy - h / 2f),
                    (cx + w / 2f),
                    (cy + h / 2f)
                )
                predictions.add(Prediction(labels[classId], maxClassScore, rect, inferenceTime))
            }
        }
        return nms(predictions)
    }

    private fun nms(predictions: List<Prediction>): List<Prediction> {
        if (predictions.isEmpty()) return emptyList()

        val sorted = predictions.sortedByDescending { it.score }.toMutableList()
        val selected = mutableListOf<Prediction>()

        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            selected.add(best)
            sorted.removeAll { other ->
                best.label == other.label && computeIoU(best.boundingBox, other.boundingBox) > iouThreshold
            }
        }
        return selected
    }

    private fun computeIoU(a: RectF, b: RectF): Float {
        val interLeft = maxOf(a.left, b.left)
        val interTop = maxOf(a.top, b.top)
        val interRight = minOf(a.right, b.right)
        val interBottom = minOf(a.bottom, b.bottom)
        val interArea = maxOf(0f, interRight - interLeft) * maxOf(0f, interBottom - interTop)
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val unionArea = areaA + areaB - interArea
        return if (unionArea > 0f) interArea / unionArea else 0f
    }

    fun close() {
        interpreter?.close()
        interpreter = null
    }

    data class Prediction(val label: String, val score: Float, val boundingBox: RectF, val inferenceTime: Long)
}
