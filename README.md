# 👁️ A-Eyes — Indonesian Currency Detector

**A-Eyes** is an Android app that uses real-time camera detection to identify Indonesian Rupiah banknotes. Built with accessibility in mind, it provides **voice feedback (TTS)** and **haptic vibration** so visually impaired users can identify currency denominations independently.

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Android-3DDC84?logo=android&logoColor=white" />
  <img src="https://img.shields.io/badge/Min%20SDK-24-blue" />
  <img src="https://img.shields.io/badge/Model-YOLOv8-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Language-Kotlin-7F52FF?logo=kotlin&logoColor=white" />
</p>

---

## 📥 Download

👉 **[Download APK (v1.0)](A-Eyes-v1.0.apk)** — click to download, then install on your Android device.

> **Note:** You may need to enable "Install from Unknown Sources" in your device settings to install the APK.

---

## ✨ Features

- 🔍 **Real-time currency detection** using YOLOv8 (INT8 quantized TFLite model)
- 🗣️ **Text-to-Speech** announces detected currency in Indonesian
- 📳 **Haptic feedback** on detection for tactile confirmation
- 🎯 **Bounding boxes** with confidence scores drawn on camera preview
- ⚡ **Inference time display** for performance monitoring
- 🎨 **Color-coded labels** for each denomination
- 📱 **Portrait-locked** for consistent user experience

## 💰 Supported Denominations

| Label | Currency |
|-------|----------|
| 1k    | Rp 1.000 |
| 2k    | Rp 2.000 |
| 5k    | Rp 5.000 |
| 10k   | Rp 10.000 |
| 20k   | Rp 20.000 |
| 50k   | Rp 50.000 |
| 100k  | Rp 100.000 |

---

## 🏗️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language  | Kotlin |
| UI        | Android Views + Custom Canvas Overlay |
| Camera    | CameraX |
| ML Model  | YOLOv8 (INT8 quantized TFLite) |
| Inference | TensorFlow Lite (CPU, 4 threads) |
| TTS       | Android TextToSpeech (Indonesian) |

---

## 🚀 Build from Source

### Prerequisites
- Android Studio (Hedgehog or newer)
- JDK 17
- Android SDK 34

### Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MuhammadFasya/A-Eyes.git
   cd A-Eyes
   ```

2. **Open in Android Studio** and let Gradle sync.

3. **Build the APK:**
   ```bash
   ./gradlew assembleDebug
   ```
   The APK will be at `app/build/outputs/apk/debug/app-debug.apk`.

4. **Install on device:**
   ```bash
   adb install app/build/outputs/apk/debug/app-debug.apk
   ```

---

## 📂 Project Structure

```
A-Eyes/
├── app/src/main/
│   ├── java/com/example/a_eyes/
│   │   ├── MainActivity.kt        # Camera, TTS, haptics, detection loop
│   │   ├── OverlayView.kt         # Custom view for bounding boxes & badges
│   │   └── Yolov8Detector.kt      # TFLite YOLOv8 inference engine
│   ├── assets/
│   │   ├── best_int8.tflite        # Quantized YOLOv8 model
│   │   └── labels.txt              # Class labels
│   └── res/layout/
│       └── activity_main.xml       # Camera preview + overlay layout
└── README.md
```

---

## 📝 License

This project is open source. Feel free to use, modify, and distribute.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.
