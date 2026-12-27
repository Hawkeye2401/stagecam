# StageCam — Desktop & Phone Auto-Framing Camera

Center Stage–style real-time face-tracking camera that smoothly pans and zooms to follow your face (and automatically zooms out when multiple people enter the frame). Works 100% on-device — no video is ever uploaded.

## 1. Windows Desktop App
Double-click **`Launch StageCam.bat`** or run:
```
D:\stagecam\dist\win-unpacked\StageCam.exe
```
*(Or from source: `npm install` → `npm start` → `npm run build:dir`.)*

## 2. Phone App (iPhone & Android — Installable PWA)
Mobile browsers require **HTTPS** for camera access. Host this folder on **GitHub Pages** (free HTTPS):
1. Push this folder to a public GitHub repo (e.g. `https://github.com/Hawkeye2401/stagecam`).
2. In GitHub → **Settings → Pages → Source: Deploy from branch (`main` / `/ (root)`)**.
3. Open `https://hawkeye2401.github.io/stagecam/` on your phone:
   - **iPhone (Safari):** Tap **Share** → **Add to Home Screen** → opens full-screen like a native app!
   - **Android (Chrome):** Tap **⋮** → **Install app** / **Add to Home screen**!

## Features
- Real-time on-device **MediaPipe FaceDetector** (`GPU` with automatic `CPU` fallback)
- Spring-damped **auto-pan & auto-zoom** with multi-face group framing
- **Wide Sensor PiP** minimap showing green face boxes and the moving yellow crop window
- Aspect ratios: **9:16**, **16:9**, **4:5**, **1:1**
- **Video Recording** (`.mp4` on Safari/iOS, `.webm` on Chrome/Android/Desktop) and **PNG Snapshot**
- Front / Rear camera flip & tuning sliders (**Smoothness**, **Solo Zoom Target**, **Headroom**, **Deadzone**)
