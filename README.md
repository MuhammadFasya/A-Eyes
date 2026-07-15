# A-Eyes — Indonesian Currency Detector

A-Eyes is an Android application that uses real-time object detection to identify Indonesian Rupiah banknotes through the device camera. Designed with accessibility as a priority, the app provides voice feedback (Text-to-Speech) and haptic vibration so that visually impaired users can independently identify currency denominations.

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Android-3DDC84?logo=android&logoColor=white" />
  <img src="https://img.shields.io/badge/Min%20SDK-24-blue" />
  <img src="https://img.shields.io/badge/Model-YOLOv8-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Language-Kotlin-7F52FF?logo=kotlin&logoColor=white" />
</p>

---

## Download

**[Download APK (v1.0)](A-Eyes-v1.0.apk)** — Install directly on any Android device running API 24+.

> You may need to enable *Install from Unknown Sources* in your device settings.

---

## Features

- **Real-time detection** — YOLOv8 model (INT8 quantized TFLite) runs inference on live camera frames
- **Voice announcements** — Detected denominations are spoken aloud in Indonesian via Android TTS
- **Haptic confirmation** — Short vibration pattern on each new detection
- **Visual overlay** — Bounding boxes with confidence scores and color-coded labels drawn on the camera preview
- **Performance monitoring** — On-screen inference time indicator with color-coded speed feedback

## Supported Denominations

| Label | Denomination |
|-------|-------------|
| 1k    | Rp 1.000    |
| 2k    | Rp 2.000    |
| 5k    | Rp 5.000    |
| 10k   | Rp 10.000   |
| 20k   | Rp 20.000   |
| 50k   | Rp 50.000   |
| 100k  | Rp 100.000  |

---

## Technology Stack

| Component      | Technology                             |
|----------------|----------------------------------------|
| Language       | Kotlin                                 |
| UI             | Android Views, Custom Canvas Overlay   |
| Camera         | CameraX                                |
| ML Model       | YOLOv8 (INT8 quantized TFLite)         |
| Inference      | TensorFlow Lite — CPU, 4 threads       |
| Accessibility  | Android TextToSpeech (Indonesian)      |

---

## Build from Source

### Prerequisites

- Android Studio Hedgehog (2023.1) or newer
- JDK 17
- Android SDK 34

### Steps

1. Clone the repository:
   ```bash
   git clone https://github.com/MuhammadFasya/A-Eyes.git
   cd A-Eyes
   ```

2. Open the project in Android Studio and allow Gradle to sync.

3. Build the debug APK:
   ```bash
   ./gradlew assembleDebug
   ```
   Output: `app/build/outputs/apk/debug/app-debug.apk`

4. Install on a connected device:
   ```bash
   adb install app/build/outputs/apk/debug/app-debug.apk
   ```

---

## Project Structure

```
A-Eyes/
├── app/src/main/
│   ├── java/com/example/a_eyes/
│   │   ├── MainActivity.kt        # Camera lifecycle, TTS, haptics, detection loop
│   │   ├── OverlayView.kt         # Custom view for bounding boxes and info badges
│   │   └── Yolov8Detector.kt      # TFLite inference engine with pre/post-processing
│   ├── assets/
│   │   ├── best_int8.tflite        # Quantized YOLOv8 detection model
│   │   └── labels.txt              # Class label definitions
│   └── res/layout/
│       └── activity_main.xml       # Camera preview + overlay layout
└── README.md
```

---

## License

This project is open source. You are free to use, modify, and distribute it.

## Contributing

Contributions are welcome. Please open an issue or submit a pull request.
