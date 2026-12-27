import {
  FilesetResolver,
  FaceDetector,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';

const video = document.getElementById('raw-video');
const stageCanvas = document.getElementById('stage-canvas');
const stageCtx = stageCanvas.getContext('2d');
const pipWrap = document.getElementById('pip-wrap');
const pipCanvas = document.getElementById('pip-canvas');
const pipCtx = pipCanvas.getContext('2d');

const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const startOverlay = document.getElementById('start-overlay');
const faceCountEl = document.getElementById('face-count');
const zoomReadoutEl = document.getElementById('zoom-readout');
const recBadge = document.getElementById('rec-badge');
const recTimer = document.getElementById('rec-timer');
const recordBtn = document.getElementById('btn-record');
const stagePill = document.getElementById('btn-center-toggle');
const stageLabel = document.getElementById('stage-label');
const settingsSheet = document.getElementById('settings-sheet');
const toastEl = document.getElementById('toast');

const ASPECTS = [
  { label: '9:16', w: 1080, h: 1920 },
  { label: '16:9', w: 1920, h: 1080 },
  { label: '4:5', w: 1080, h: 1350 },
  { label: '1:1', w: 1080, h: 1080 },
];

const state = {
  facingMode: 'user',
  aspectIdx: 0,
  trackEnabled: true,
  mirrorFront: true,
  showPip: true,
  showDebug: true,
  smoothness: 0.1, // exponential spring lerp factor
  soloZoomTarget: 1.8,
  headroom: 0.08, // lift target slightly above face center
  deadzone: 0.03,
  stream: null,
  detector: null,
  detectorReady: false,
  lastVideoTime: -1,
  lastDetections: [],
  lostSince: 0,
  // Smoothed virtual camera state in normalized video coordinates [0..1]
  cam: { cx: 0.5, cy: 0.5, zoom: 1.0 },
  target: { cx: 0.5, cy: 0.5, zoom: 1.0 },
  // Recording state
  recorder: null,
  chunks: [],
  recStartMs: 0,
  recInterval: null,
};

let toastTimer = null;
function toast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add('hidden'), 2400);
}

function setStatus(kind, msg) {
  statusDot.className = `status-dot ${kind}`;
  statusText.textContent = msg;
}

function applyOutputAspect() {
  const a = ASPECTS[state.aspectIdx];
  stageCanvas.width = a.w;
  stageCanvas.height = a.h;
  document.getElementById('btn-aspect').textContent = a.label;
}

async function initFaceDetector() {
  try {
    setStatus('loading', 'Loading face tracker…');
    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
    );
    state.detector = await FaceDetector.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      minDetectionConfidence: 0.5,
    });
    state.detectorReady = true;
    setStatus('ready', 'Center Stage Ready');
  } catch (err) {
    console.warn('GPU delegate fallback to CPU:', err);
    try {
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
      );
      state.detector = await FaceDetector.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        minDetectionConfidence: 0.5,
      });
      state.detectorReady = true;
      setStatus('ready', 'Center Stage Ready');
    } catch (e2) {
      console.error('FaceDetector failed:', e2);
      setStatus('error', 'Tracker unavailable');
      toast('Could not load face model (check internet)');
    }
  }
}

async function openCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: state.facingMode },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: true,
    });
    state.stream = stream;
    video.srcObject = stream;
    await video.play();
    pipWrap.classList.toggle('hidden', !state.showPip);

    // Match PiP aspect ratio to raw camera sensor
    const ratio = (video.videoHeight || 9) / (video.videoWidth || 16);
    pipCanvas.width = 160;
    pipCanvas.height = Math.max(80, Math.round(160 * ratio));
    return true;
  } catch (err) {
    // Fallback without mic if user denied audio
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: state.facingMode },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
      state.stream = stream;
      video.srcObject = stream;
      await video.play();
      pipWrap.classList.toggle('hidden', !state.showPip);
      toast('Camera active (no microphone)');
      return true;
    } catch (e2) {
      setStatus('error', 'Camera blocked');
      toast('Please allow camera access in browser settings');
      return false;
    }
  }
}

// Compute union target frame around all detected faces (just like Apple Center Stage)
function computeCenterStageTarget(detections, vw, vh) {
  const now = performance.now();

  if (!state.trackEnabled) {
    return { cx: 0.5, cy: 0.5, zoom: 1.0 };
  }

  if (!detections || detections.length === 0) {
    if (!state.lostSince) state.lostSince = now;
    // Gently pull back out to wide view if nobody is visible for > 1.4s
    if (now - state.lostSince > 1400) {
      return { cx: 0.5, cy: 0.5, zoom: 1.0 };
    }
    return state.target;
  }

  state.lostSince = 0;

  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const det of detections) {
    const b = det.boundingBox;
    if (!b) continue;
    const x0 = b.originX / vw;
    const y0 = b.originY / vh;
    const x1 = (b.originX + b.width) / vw;
    const y1 = (b.originY + b.height) / vh;
    minX = Math.min(minX, x0);
    minY = Math.min(minY, y0);
    maxX = Math.max(maxX, x1);
    maxY = Math.max(maxY, y1);
  }

  const groupW = Math.max(0.08, maxX - minX);
  const groupH = Math.max(0.08, maxY - minY);
  let cx = (minX + maxX) * 0.5;
  // Add natural headroom so the top of the head isn't cropped
  let cy = (minY + maxY) * 0.5 + groupH * (state.headroom * 2.2 - 0.12);

  // Auto-zoom: zoom closer on 1 person, smoothly zoom out as multiple people enter frame
  let desiredZoom;
  if (detections.length === 1) {
    const fitByFace = 0.28 / groupH;
    desiredZoom = Math.min(state.soloZoomTarget, Math.max(1.12, fitByFace));
  } else {
    // Keep all faces comfortably padded inside frame
    const padSpan = Math.max(groupW * 1.48, groupH * 2.15);
    desiredZoom = Math.min(1.65, Math.max(1.0, 0.92 / padSpan));
  }

  // Apply deadzone so tiny micro-movements don't cause jitter
  if (Math.hypot(cx - state.target.cx, cy - state.target.cy) < state.deadzone) {
    cx = state.target.cx;
    cy = state.target.cy;
  }
  if (Math.abs(desiredZoom - state.target.zoom) < 0.08) {
    desiredZoom = state.target.zoom;
  }

  return { cx, cy, zoom: desiredZoom };
}

function clampCropRect(cx, cy, cropW, cropH, vw, vh) {
  let sx = cx * vw - cropW / 2;
  let sy = cy * vh - cropH / 2;
  sx = Math.max(0, Math.min(vw - cropW, sx));
  sy = Math.max(0, Math.min(vh - cropH, sy));
  return { sx, sy, sw: cropW, sh: cropH };
}

function loop(now) {
  if (video.readyState >= 2 && video.videoWidth > 0) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;

    // Run on-device face detection once per new camera frame
    if (state.detectorReady && state.trackEnabled && video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = video.currentTime;
      try {
        const res = state.detector.detectForVideo(video, now);
        state.lastDetections = res.detections || [];
      } catch {
        // skip transient frame errors
      }
    } else if (!state.trackEnabled) {
      state.lastDetections = [];
    }

    state.target = computeCenterStageTarget(state.lastDetections, vw, vh);

    // Smooth gimbal-like interpolation
    const k = state.smoothness;
    state.cam.cx += (state.target.cx - state.cam.cx) * k;
    state.cam.cy += (state.target.cy - state.cam.cy) * k;
    state.cam.zoom += (state.target.zoom - state.cam.zoom) * (k * 0.72);

    // Compute crop window matching output aspect ratio inside raw sensor
    const outW = stageCanvas.width;
    const outH = stageCanvas.height;
    const outAspect = outW / outH;
    const srcAspect = vw / vh;

    let baseCropW, baseCropH;
    if (srcAspect > outAspect) {
      baseCropH = vh;
      baseCropW = vh * outAspect;
    } else {
      baseCropW = vw;
      baseCropH = vw / outAspect;
    }

    const cropW = baseCropW / state.cam.zoom;
    const cropH = baseCropH / state.cam.zoom;
    const rect = clampCropRect(state.cam.cx, state.cam.cy, cropW, cropH, vw, vh);

    const mirror = state.facingMode === 'user' && state.mirrorFront;

    // Draw main auto-framed virtual camera output
    stageCtx.save();
    stageCtx.clearRect(0, 0, outW, outH);
    if (mirror) {
      stageCtx.translate(outW, 0);
      stageCtx.scale(-1, 1);
    }
    stageCtx.drawImage(video, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, outW, outH);
    stageCtx.restore();

    // Update wide sensor PiP minimap
    if (state.showPip) {
      const pw = pipCanvas.width;
      const ph = pipCanvas.height;
      pipCtx.save();
      pipCtx.clearRect(0, 0, pw, ph);
      if (mirror) {
        pipCtx.translate(pw, 0);
        pipCtx.scale(-1, 1);
      }
      pipCtx.drawImage(video, 0, 0, pw, ph);

      if (state.showDebug) {
        // Draw tracked face boxes
        pipCtx.strokeStyle = 'rgba(48, 209, 88, 0.85)';
        pipCtx.lineWidth = 1.5;
        for (const det of state.lastDetections) {
          const b = det.boundingBox;
          if (!b) continue;
          pipCtx.strokeRect(
            (b.originX / vw) * pw,
            (b.originY / vh) * ph,
            (b.width / vw) * pw,
            (b.height / vh) * ph
          );
        }

        // Draw moving virtual camera crop rectangle
        pipCtx.strokeStyle = '#ffd60a';
        pipCtx.lineWidth = 2;
        pipCtx.strokeRect(
          (rect.sx / vw) * pw,
          (rect.sy / vh) * ph,
          (rect.sw / vw) * pw,
          (rect.sh / vh) * ph
        );
      }
      pipCtx.restore();
    }

    const n = state.lastDetections.length;
    faceCountEl.textContent = `${n} ${n === 1 ? 'face' : 'faces'}`;
    zoomReadoutEl.textContent = `${state.cam.zoom.toFixed(1)}×`;
  }

  requestAnimationFrame(loop);
}

// Record auto-framed canvas video + live mic audio
function toggleRecording() {
  if (state.recorder && state.recorder.state === 'recording') {
    state.recorder.stop();
    return;
  }

  const canvasStream = stageCanvas.captureStream(30);
  const audioTracks = state.stream ? state.stream.getAudioTracks() : [];
  audioTracks.forEach((t) => canvasStream.addTrack(t));

  const candidates = [
    'video/mp4;codecs=avc1,mp4a.40.2',
    'video/mp4',
    'video/webm;codecs=vp9,opus',
    'video/webm;codecs=vp8,opus',
    'video/webm',
  ];
  const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';

  try {
    state.chunks = [];
    state.recorder = new MediaRecorder(canvasStream, mimeType ? { mimeType } : undefined);
  } catch (err) {
    toast('Recording not supported in this browser');
    return;
  }

  state.recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) state.chunks.push(e.data);
  };

  state.recorder.onstop = () => {
    clearInterval(state.recInterval);
    recordBtn.classList.remove('recording');
    recBadge.classList.add('hidden');

    const isMp4 = (state.recorder.mimeType || '').includes('mp4');
    const ext = isMp4 ? 'mp4' : 'webm';
    const blob = new Blob(state.chunks, { type: state.recorder.mimeType || `video/${ext}` });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `stagecam-${Date.now()}.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    toast(`Saved ${ext.toUpperCase()} video!`);
  };

  state.recorder.start();
  state.recStartMs = Date.now();
  recordBtn.classList.add('recording');
  recBadge.classList.remove('hidden');
  recTimer.textContent = '00:00';
  state.recInterval = setInterval(() => {
    const s = Math.floor((Date.now() - state.recStartMs) / 1000);
    recTimer.textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }, 500);
}

function saveSnapshot() {
  stageCanvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `stagecam-${Date.now()}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast('Photo saved!');
  }, 'image/png');
}

function syncCenterStageUi() {
  stagePill.classList.toggle('active', state.trackEnabled);
  stageLabel.textContent = state.trackEnabled ? 'Center Stage ON' : 'Center Stage OFF';
  document.getElementById('chk-track').checked = state.trackEnabled;
}

// Wire UI
document.getElementById('btn-start').onclick = async () => {
  applyOutputAspect();
  const ok = await openCamera();
  if (!ok) return;
  startOverlay.classList.add('hidden');
  requestAnimationFrame(loop);
  initFaceDetector();
};

document.getElementById('btn-flip').onclick = async () => {
  state.facingMode = state.facingMode === 'user' ? 'environment' : 'user';
  await openCamera();
  toast(state.facingMode === 'user' ? 'Front camera' : 'Rear camera');
};

document.getElementById('btn-record').onclick = toggleRecording;
document.getElementById('btn-snap').onclick = saveSnapshot;

stagePill.onclick = () => {
  state.trackEnabled = !state.trackEnabled;
  syncCenterStageUi();
};

document.getElementById('btn-pip').onclick = (e) => {
  state.showPip = !state.showPip;
  e.currentTarget.classList.toggle('active', state.showPip);
  pipWrap.classList.toggle('hidden', !state.showPip);
};

document.getElementById('btn-aspect').onclick = () => {
  state.aspectIdx = (state.aspectIdx + 1) % ASPECTS.length;
  applyOutputAspect();
  toast(`Aspect: ${ASPECTS[state.aspectIdx].label}`);
};

document.getElementById('btn-settings').onclick = () => settingsSheet.classList.toggle('hidden');
document.getElementById('btn-close-settings').onclick = () => settingsSheet.classList.add('hidden');

document.getElementById('chk-track').onchange = (e) => {
  state.trackEnabled = e.target.checked;
  syncCenterStageUi();
};
document.getElementById('chk-mirror').onchange = (e) => { state.mirrorFront = e.target.checked; };
document.getElementById('chk-debug').onchange = (e) => { state.showDebug = e.target.checked; };

document.getElementById('rng-smooth').oninput = (e) => {
  state.smoothness = Number(e.target.value) / 100;
  document.getElementById('val-smooth').textContent = `${e.target.value}%`;
};
document.getElementById('rng-zoom').oninput = (e) => {
  state.soloZoomTarget = Number(e.target.value) / 100;
  document.getElementById('val-zoom').textContent = `${state.soloZoomTarget.toFixed(1)}×`;
};
document.getElementById('rng-head').oninput = (e) => {
  state.headroom = Number(e.target.value) / 100;
  document.getElementById('val-head').textContent = `${e.target.value}%`;
};
document.getElementById('rng-dead').oninput = (e) => {
  state.deadzone = Number(e.target.value) / 100;
  document.getElementById('val-dead').textContent = `${e.target.value}%`;
};

applyOutputAspect();
