const EMOTION_META = {
  Happy: { emoji: "😊", color: "#22c55e" },
  Sad: { emoji: "😢", color: "#3b82f6" },
  Angry: { emoji: "😠", color: "#ef4444" },
  Fear: { emoji: "😨", color: "#a855f7" },
  Surprise: { emoji: "😲", color: "#f59e0b" },
  Disgust: { emoji: "🤢", color: "#10b981" },
  Neutral: { emoji: "😐", color: "#94a3b8" },
};

const EMOTIONS = Object.keys(EMOTION_META);

const el = {
  modelStatus: document.getElementById("modelStatus"),
  modelStatusText: document.getElementById("modelStatusText"),
  tabUpload: document.getElementById("tabUpload"),
  tabCamera: document.getElementById("tabCamera"),
  modeEmotion: document.getElementById("modeEmotion"),
  modeAnimal: document.getElementById("modeAnimal"),
  uploadPanel: document.getElementById("uploadPanel"),
  cameraPanel: document.getElementById("cameraPanel"),
  dropzone: document.getElementById("dropzone"),
  dropzonePrompt: document.getElementById("dropzonePrompt"),
  fileInput: document.getElementById("fileInput"),
  browseBtn: document.getElementById("browseBtn"),
  imagePreviewWrapper: document.getElementById("imagePreviewWrapper"),
  imageCanvas: document.getElementById("imageCanvas"),
  changeImageBtn: document.getElementById("changeImageBtn"),
  analyzeImageBtn: document.getElementById("analyzeImageBtn"),
  cameraVideo: document.getElementById("cameraVideo"),
  cameraOverlay: document.getElementById("cameraOverlay"),
  cameraPlaceholder: document.getElementById("cameraPlaceholder"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  stopCameraBtn: document.getElementById("stopCameraBtn"),
  flipCameraBtn: document.getElementById("flipCameraBtn"),
  snapshotBtn: document.getElementById("snapshotBtn"),
  facesCount: document.getElementById("facesCount"),
  inferenceTime: document.getElementById("inferenceTime"),
  deviceType: document.getElementById("deviceType"),
  dominantEmoji: document.getElementById("dominantEmoji"),
  dominantLabel: document.getElementById("dominantLabel"),
  dominantConfidence: document.getElementById("dominantConfidence"),
  activeFaceBadge: document.getElementById("activeFaceBadge"),
  emotionBars: document.getElementById("emotionBars"),
  facesList: document.getElementById("facesList"),
};

let currentFile = null;
let loadedImage = null;
let lastResult = null;
let selectedFaceIndex = 0;
let analysisType = "emotion"; // "emotion" | "animal"

let cameraStream = null;
let facingMode = "user";
let cameraLoopActive = false;
let isAnalyzingFrame = false;
const offscreenCanvas = document.createElement("canvas");

function initBars() {
  el.emotionBars.innerHTML = EMOTIONS.map((name) => {
    const meta = EMOTION_META[name];
    return `
      <div class="bar-row" data-emotion="${name}">
        <span>${meta.emoji} ${name}</span>
        <div class="bar-track">
          <div class="bar-fill" style="background:${meta.color}; width:0%"></div>
        </div>
        <span class="bar-pct">0.0%</span>
      </div>
    `;
  }).join("");
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const dot = el.modelStatus.querySelector(".dot");
    if (data.status === "ok") {
      dot.className = "dot ready";
      el.modelStatusText.textContent = "AI Engine Ready";
      el.deviceType.textContent = data.device.toUpperCase();
    } else {
      dot.className = "dot loading";
      el.modelStatusText.textContent = "Loading AI Model...";
      setTimeout(checkHealth, 2000);
    }
  } catch {
    el.modelStatus.querySelector(".dot").className = "dot error";
    el.modelStatusText.textContent = "Backend Offline";
  }
}

function switchTab(mode) {
  const isUpload = mode === "upload";
  el.tabUpload.classList.toggle("active", isUpload);
  el.tabCamera.classList.toggle("active", !isUpload);
  el.uploadPanel.classList.toggle("active", isUpload);
  el.cameraPanel.classList.toggle("active", !isUpload);
  if (isUpload && cameraStream) {
    stopCamera();
  }
}

el.tabUpload.addEventListener("click", () => switchTab("upload"));
el.tabCamera.addEventListener("click", () => switchTab("camera"));

function switchAnalysisType(type) {
  analysisType = type;
  const isEmotion = type === "emotion";
  el.modeEmotion.classList.toggle("active", isEmotion);
  el.modeAnimal.classList.toggle("active", !isEmotion);
  if (isEmotion) {
    initBars();
    el.dominantEmoji.textContent = "😐";
    el.dominantLabel.textContent = "Waiting for input";
  } else {
    el.emotionBars.innerHTML = `<p class="empty-note">Upload an animal photo or use Live Camera to identify.</p>`;
    el.dominantEmoji.textContent = "🐾";
    el.dominantLabel.textContent = "Animal Identity Mode";
    el.activeFaceBadge.textContent = "Top 5";
    el.facesList.innerHTML = `<p class="empty-note">Animal species classification active.</p>`;
  }
  el.dominantConfidence.textContent = "Upload an image or start camera";
  if (currentFile && el.uploadPanel.classList.contains("active")) {
    analyzeUploadedImage();
  }
}

el.modeEmotion.addEventListener("click", () => switchAnalysisType("emotion"));
el.modeAnimal.addEventListener("click", () => switchAnalysisType("animal"));

el.browseBtn.addEventListener("click", () => el.fileInput.click());
el.changeImageBtn.addEventListener("click", () => el.fileInput.click());

el.fileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) handleImageFile(e.target.files[0]);
});

el.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropzone.classList.add("dragover");
});

el.dropzone.addEventListener("dragleave", () => {
  el.dropzone.classList.remove("dragover");
});

el.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) handleImageFile(e.dataTransfer.files[0]);
});

function handleImageFile(file) {
  currentFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      drawImageOnCanvas(img, []);
      el.dropzonePrompt.classList.add("hidden");
      el.imagePreviewWrapper.classList.remove("hidden");
      el.changeImageBtn.disabled = false;
      el.analyzeImageBtn.disabled = false;
      analyzeUploadedImage();
    };
    img.src = ev.target.result;
  };
  reader.readAsDataURL(file);
}

function drawImageOnCanvas(img, faces) {
  const canvas = el.imageCanvas;
  const ctx = canvas.getContext("2d");
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  drawFaceBoxes(ctx, faces);
}

function drawFaceBoxes(ctx, faces) {
  faces.forEach((face, idx) => {
    const { x, y, w, h } = face.box;
    const color = EMOTION_META[face.dominant_emotion]?.color || "#6366f1";
    const lineWidth = Math.max(2, Math.round(ctx.canvas.width / 220));
    ctx.strokeStyle = idx === selectedFaceIndex ? color : "rgba(255,255,255,0.65)";
    ctx.lineWidth = lineWidth;
    ctx.strokeRect(x, y, w, h);

    const label = `${face.dominant_emotion} ${face.confidence.toFixed(1)}%`;
    const fontSize = Math.max(14, Math.round(ctx.canvas.width / 36));
    ctx.font = `700 ${fontSize}px Inter, sans-serif`;
    const textWidth = ctx.measureText(label).width;
    const pad = 8;
    const boxY = Math.max(0, y - fontSize - pad * 1.6);

    ctx.fillStyle = color;
    ctx.fillRect(x, boxY, textWidth + pad * 2, fontSize + pad * 1.4);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, x + pad, boxY + fontSize + pad * 0.35);
  });
}

async function analyzeUploadedImage() {
  if (!currentFile) return;
  el.analyzeImageBtn.disabled = true;
  el.analyzeImageBtn.textContent = "Analyzing...";

  try {
    const formData = new FormData();
    formData.append("file", currentFile);
    const endpoint = analysisType === "animal" ? "/api/analyze-animal" : "/api/analyze";
    const res = await fetch(endpoint, { method: "POST", body: formData });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (analysisType === "animal") {
      if (loadedImage) drawImageOnCanvas(loadedImage, []);
      renderAnimalAnalytics(data);
    } else {
      selectedFaceIndex = 0;
      lastResult = data;
      if (loadedImage) drawImageOnCanvas(loadedImage, data.faces);
      renderAnalytics(data);
    }
  } catch (err) {
    el.dominantLabel.textContent = "Analysis Failed";
    el.dominantConfidence.textContent = err.message;
  } finally {
    el.analyzeImageBtn.disabled = false;
    el.analyzeImageBtn.textContent = "Analyze Expression";
  }
}

el.analyzeImageBtn.addEventListener("click", analyzeUploadedImage);

function renderAnalytics(data) {
  el.facesCount.textContent = data.faces_detected;
  el.inferenceTime.textContent = `${data.inference_ms} ms`;

  if (!data.faces || data.faces.length === 0) {
    el.dominantEmoji.textContent = "🔍";
    el.dominantLabel.textContent = "No Face Detected";
    el.dominantConfidence.textContent = "Try a clearer, front-facing image";
    el.activeFaceBadge.textContent = "No Face";
    el.facesList.innerHTML = `<p class="empty-note">No faces detected.</p>`;
    EMOTIONS.forEach((name) => updateBar(name, 0));
    return;
  }

  const face = data.faces[selectedFaceIndex] || data.faces[0];
  const meta = EMOTION_META[face.dominant_emotion] || EMOTION_META.Neutral;

  el.dominantEmoji.textContent = meta.emoji;
  el.dominantLabel.textContent = face.dominant_emotion;
  el.dominantConfidence.textContent = `Confidence: ${face.confidence.toFixed(1)}%`;
  el.activeFaceBadge.textContent = `Face #${face.face_id}`;

  EMOTIONS.forEach((name) => {
    updateBar(name, face.emotions[name] ?? 0);
  });

  el.facesList.innerHTML = data.faces
    .map(
      (f, idx) => `
      <button type="button" class="face-chip ${idx === selectedFaceIndex ? "active" : ""}" data-idx="${idx}">
        Face #${f.face_id}: ${EMOTION_META[f.dominant_emotion]?.emoji || ""} ${f.dominant_emotion} (${f.confidence.toFixed(0)}%)
      </button>
    `
    )
    .join("");

  el.facesList.querySelectorAll(".face-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      selectedFaceIndex = Number(chip.dataset.idx);
      if (loadedImage && lastResult) {
        drawImageOnCanvas(loadedImage, lastResult.faces);
      }
      renderAnalytics(lastResult);
    });
  });
}

function renderAnimalAnalytics(data) {
  el.facesCount.textContent = data.is_human ? "Human" : "Not Human";
  el.inferenceTime.textContent = `${data.inference_ms} ms`;
  el.dominantEmoji.textContent = data.is_human ? "🧑" : "🐾";
  el.dominantLabel.textContent = data.top_prediction || "Unknown";
  el.dominantConfidence.textContent = `Confidence: ${(data.confidence ?? 0).toFixed(1)}%`;
  el.activeFaceBadge.textContent = data.is_human ? "Human Detected" : "Animal Match";

  const preds = data.predictions || [];
  el.emotionBars.innerHTML = preds
    .map(
      (p) => `
      <div class="bar-row">
        <span title="${p.label}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${p.label}</span>
        <div class="bar-track">
          <div class="bar-fill" style="background:#6366f1; width:${Math.min(100, Math.max(0, p.confidence))}%"></div>
        </div>
        <span class="bar-pct">${p.confidence.toFixed(1)}%</span>
      </div>
    `
    )
    .join("");

  el.facesList.innerHTML = `<p class="empty-note">Identified via MobileNetV2 ONNX.</p>`;
}

function updateBar(name, pct) {
  const row = el.emotionBars.querySelector(`[data-emotion="${name}"]`);
  if (!row) return;
  row.querySelector(".bar-fill").style.width = `${Math.min(100, Math.max(0, pct))}%`;
  row.querySelector(".bar-pct").textContent = `${pct.toFixed(1)}%`;
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    alert("Camera API is not supported in this browser or requires HTTPS.");
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    el.cameraVideo.srcObject = cameraStream;
    await el.cameraVideo.play();
    el.cameraPlaceholder.classList.add("hidden");
    el.startCameraBtn.classList.add("hidden");
    el.stopCameraBtn.classList.remove("hidden");
    el.flipCameraBtn.disabled = false;
    el.snapshotBtn.disabled = false;
    cameraLoopActive = true;
    requestAnimationFrame(processCameraLoop);
  } catch (err) {
    alert(`Could not access camera: ${err.message}`);
  }
}

function stopCamera() {
  cameraLoopActive = false;
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
  }
  el.cameraVideo.srcObject = null;
  const ctx = el.cameraOverlay.getContext("2d");
  ctx.clearRect(0, 0, el.cameraOverlay.width, el.cameraOverlay.height);
  el.cameraPlaceholder.classList.remove("hidden");
  el.startCameraBtn.classList.remove("hidden");
  el.stopCameraBtn.classList.add("hidden");
  el.flipCameraBtn.disabled = true;
  el.snapshotBtn.disabled = true;
}

async function processCameraLoop() {
  if (!cameraLoopActive) return;

  if (!isAnalyzingFrame && el.cameraVideo.readyState >= 2) {
    isAnalyzingFrame = true;
    const vw = el.cameraVideo.videoWidth;
    const vh = el.cameraVideo.videoHeight;

    if (vw > 0 && vh > 0) {
      offscreenCanvas.width = vw;
      offscreenCanvas.height = vh;
      offscreenCanvas.getContext("2d").drawImage(el.cameraVideo, 0, 0, vw, vh);

      offscreenCanvas.toBlob(
        async (blob) => {
          if (!blob || !cameraLoopActive) {
            isAnalyzingFrame = false;
            return;
          }
          try {
            const formData = new FormData();
            formData.append("file", blob, "frame.jpg");
            const endpoint = analysisType === "animal" ? "/api/analyze-animal" : "/api/analyze";
            const res = await fetch(endpoint, { method: "POST", body: formData });
            if (res.ok && cameraLoopActive) {
              const data = await res.json();
              el.cameraOverlay.width = vw;
              el.cameraOverlay.height = vh;
              const octx = el.cameraOverlay.getContext("2d");
              octx.clearRect(0, 0, vw, vh);
              if (analysisType === "animal") {
                renderAnimalAnalytics(data);
              } else {
                lastResult = data;
                selectedFaceIndex = 0;
                drawFaceBoxes(octx, data.faces);
                renderAnalytics(data);
              }
            }
          } catch {
            // Ignore transient frame errors
          } finally {
            isAnalyzingFrame = false;
          }
        },
        "image/jpeg",
        0.75
      );
    } else {
      isAnalyzingFrame = false;
    }
  }

  setTimeout(() => {
    if (cameraLoopActive) requestAnimationFrame(processCameraLoop);
  }, 220);
}

el.startCameraBtn.addEventListener("click", startCamera);
el.stopCameraBtn.addEventListener("click", stopCamera);
el.flipCameraBtn.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  stopCamera();
  await startCamera();
});

el.snapshotBtn.addEventListener("click", () => {
  if (!el.cameraVideo.videoWidth) return;
  const snap = document.createElement("canvas");
  snap.width = el.cameraVideo.videoWidth;
  snap.height = el.cameraVideo.videoHeight;
  const ctx = snap.getContext("2d");
  ctx.drawImage(el.cameraVideo, 0, 0);
  if (lastResult?.faces) drawFaceBoxes(ctx, lastResult.faces);
  const link = document.createElement("a");
  link.download = `face-emotion-${Date.now()}.png`;
  link.href = snap.toDataURL("image/png");
  link.click();
});

initBars();
checkHealth();
