/* ==========================================================================
   WasteVision AI — Client Logic
   - Chuyển đổi mượt Landing <-> Workspace (không trống khoảng đầu)
   - Collapsible Left Sidebar (Desktop) & Drawer (Mobile)
   - Upload Image (Drag & Drop + Validation) & WebRTC Camera Capture ổn định
   - Hàm predictImage(imageFile, modelId) tách biệt, sẵn sàng kết nối Backend
   ========================================================================== */

(() => {
  "use strict";

  const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
  const ALLOWED_EXT_RE = /\.(jpe?g|png|webp)$/i;

  const FORCE_CLIENT_MOCK = false;

  const FALLBACK_MODELS = [
    {
      id: "resnet18_cbam",
      name: "ResNet18 + CBAM",
      description:
        "Kết hợp tuần tự Channel Attention và Spatial Attention tại tầng Conv4_x.",
      badge: "Tốt nhất",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_eca",
      name: "ResNet18 + ECA-Net",
      description:
        "Chú ý theo kênh siêu nhẹ dùng Conv1D thích ứng, không nén kênh giúp hạn chế overfit.",
      badge: "Siêu nhẹ",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_se",
      name: "ResNet18 + SE-Block",
      description:
        "Squeeze-and-Excitation chú ý theo kênh chuẩn mực tại tầng Conv4_x.",
      badge: "Attention",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_smm_layer4",
      name: "ResNet18 + SMM (Layer 4)",
      description:
        "Di chuyển SMM sang tầng Conv5_x (8x8, 512 kênh), ma trận không gian gọn hơn 16 lần.",
      badge: "SMM-L4",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_smm",
      name: "ResNet18 + SMM",
      description:
        "Tích hợp Self-Monitoring Module ở tầng Conv4_x tăng cường chú ý không gian và kênh.",
      badge: "SMM-L3",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_fine_tune",
      name: "ResNet18 Fine-Tune",
      description:
        "Tinh chỉnh toàn bộ trọng số pretrained giúp mô hình thích nghi sâu với dữ liệu rác thải.",
      badge: "Ổn định",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_scratch",
      name: "ResNet18 Scratch",
      description:
        "Huấn luyện trực tiếp từ đầu trên tập dữ liệu phân loại rác làm mốc so sánh.",
      badge: "Baseline",
      has_checkpoint: false,
      mode: "mock",
    },
    {
      id: "resnet18_frozen",
      name: "ResNet18 Frozen",
      description:
        "Đóng băng backbone pretrained, chỉ huấn luyện lớp phân loại cuối gọn nhẹ.",
      badge: "Nhẹ",
      has_checkpoint: false,
      mode: "mock",
    },
  ];

  const CLASS_META = {
    cardboard: {
      display_name: "Bìa các-tông",
      category: "Tái chế",
      tip: "Gấp phẳng hộp giấy và giữ khô ráo trước khi bỏ vào thùng rác tái chế.",
    },
    glass: {
      display_name: "Thủy tinh",
      category: "Tái chế",
      tip: "Tráng sạch chai/lọ thủy tinh, tránh làm vỡ và tách riêng nắp kim loại.",
    },
    metal: {
      display_name: "Kim loại",
      category: "Tái chế",
      tip: "Rửa sạch và ép gọn lon nhôm, vỏ hộp thiếc để tối ưu không gian thu gom.",
    },
    paper: {
      display_name: "Giấy",
      category: "Tái chế",
      tip: "Thu gom giấy sạch, khô; tách riêng giấy dính dầu mỡ hoặc thức ăn.",
    },
    plastic: {
      display_name: "Nhựa",
      category: "Tái chế",
      tip: "Đổ hết chất lỏng bên trong, bóp dẹt chai nhựa và đậy lại nắp nếu có thể.",
    },
    trash: {
      display_name: "Rác thải khác",
      category: "Không tái chế",
      tip: "Bỏ vào thùng rác sinh hoạt thông thường theo quy định thu gom địa phương.",
    },
  };

  // State
  const state = {
    models: [...FALLBACK_MODELS],
    selectedModelId: "resnet18_smm",
    activeTab: "upload", // "upload" | "camera"
    uploadedFile: null,
    uploadedPreviewUrl: null,
    capturedFile: null,
    capturedPreviewUrl: null,
    cameraStream: null,
    videoDevices: [],
    currentDeviceIndex: 0,
    facingMode: "environment",
    isPredicting: false,
    sidebarCollapsedDesktop: false,
    mobileDrawerOpen: false,
  };

  // DOM References
  const dom = {
    landingView: document.getElementById("landing-view"),
    workspaceView: document.getElementById("workspace-view"),
    headerEnterBtn: document.getElementById("header-enter-btn"),
    landingEnterBtn: document.getElementById("landing-enter-btn"),
    backToLandingBtn: document.getElementById("back-to-landing-btn"),

    workspaceShell: document.getElementById("workspace-shell"),
    sidebar: document.getElementById("model-sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    sidebarToggleBtn: document.getElementById("sidebar-toggle-btn"),
    sidebarCloseBtn: document.getElementById("sidebar-close-btn"),
    modelList: document.getElementById("model-list"),
    activeModelPill: document.getElementById("active-model-pill"),
    activeModelPillName: document.getElementById("active-model-pill-name"),
    engineModeDot: document.getElementById("engine-mode-dot"),
    engineModeText: document.getElementById("engine-mode-text"),

    tabUpload: document.getElementById("tab-upload"),
    tabCamera: document.getElementById("tab-camera"),
    panelUpload: document.getElementById("panel-upload"),
    panelCamera: document.getElementById("panel-camera"),

    errorAlert: document.getElementById("error-alert"),
    errorAlertTitle: document.getElementById("error-alert-title"),
    errorAlertMessage: document.getElementById("error-alert-message"),
    errorAlertClose: document.getElementById("error-alert-close"),

    fileInput: document.getElementById("file-input"),
    dropzone: document.getElementById("dropzone"),
    uploadPreviewWrap: document.getElementById("upload-preview-wrap"),
    uploadPreviewFrame: document.getElementById("upload-preview-frame"),
    uploadPreviewImg: document.getElementById("upload-preview-img"),
    uploadFileName: document.getElementById("upload-file-name"),
    changeImageBtn: document.getElementById("change-image-btn"),
    clearImageBtn: document.getElementById("clear-image-btn"),

    cameraStage: document.getElementById("camera-stage"),
    cameraPlaceholder: document.getElementById("camera-placeholder"),
    cameraVideo: document.getElementById("camera-video"),
    cameraPreviewFrame: document.getElementById("camera-preview-frame"),
    cameraPreviewImg: document.getElementById("camera-preview-img"),
    cameraCanvas: document.getElementById("camera-canvas"),
    startCameraBtn: document.getElementById("start-camera-btn"),
    switchCameraBtn: document.getElementById("switch-camera-btn"),
    captureBtn: document.getElementById("capture-btn"),
    retakeBtn: document.getElementById("retake-btn"),
    stopCameraBtn: document.getElementById("stop-camera-btn"),

    predictBtn: document.getElementById("predict-btn"),
    predictSpinner: document.getElementById("predict-spinner"),
    predictIcon: document.getElementById("predict-icon"),
    predictBtnLabel: document.getElementById("predict-btn-label"),
    predictHint: document.getElementById("predict-hint"),

    resultsSection: document.getElementById("results-section"),
    resultCategory: document.getElementById("result-category"),
    resultTopName: document.getElementById("result-top-name"),
    resultTopRaw: document.getElementById("result-top-raw"),
    resultTopTip: document.getElementById("result-top-tip"),
    resultTopPercent: document.getElementById("result-top-percent"),
    resultModelName: document.getElementById("result-model-name"),
    probList: document.getElementById("prob-list"),
  };

  /* ========================================================================
     1. TÁCH RIÊNG HÀM predictImage(imageFile, modelId)
     ======================================================================== */
  async function mockPredictClientSide(imageFile, modelId) {
    await new Promise((resolve) => setTimeout(resolve, 1200));

    const classes = Object.keys(CLASS_META);
    const seedStr = `${imageFile.name}-${imageFile.size}-${modelId}`;
    let hash = 0;
    for (let i = 0; i < seedStr.length; i += 1) {
      hash = (hash * 31 + seedStr.charCodeAt(i)) >>> 0;
    }

    const topIdx = hash % classes.length;
    const raw = classes.map((_, idx) => {
      const n = ((hash >> (idx * 3)) & 255) / 255;
      return idx === topIdx ? 3.5 + n * 1.3 : -0.5 + n * 1.5;
    });
    const maxVal = Math.max(...raw);
    const exps = raw.map((v) => Math.exp(v - maxVal));
    const sum = exps.reduce((a, b) => a + b, 0);

    const predictions = classes
      .map((label, idx) => ({
        label,
        display_name: CLASS_META[label].display_name,
        category: CLASS_META[label].category,
        tip: CLASS_META[label].tip,
        probability: Number(((exps[idx] / sum) * 100).toFixed(2)),
      }))
      .sort((a, b) => b.probability - a.probability);

    const modelObj = state.models.find((m) => m.id === modelId) || state.models[0];
    return {
      model_id: modelId,
      model_name: modelObj.name,
      mode: "mock",
      top_prediction: predictions[0],
      predictions,
    };
  }

  async function predictImage(imageFile, modelId) {
    if (FORCE_CLIENT_MOCK) {
      return mockPredictClientSide(imageFile, modelId);
    }

    const formData = new FormData();
    formData.append("image", imageFile);
    formData.append("model_id", modelId);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let detail = "Không thể thực hiện dự đoán. Vui lòng thử lại.";
        try {
          const errJson = await response.json();
          if (errJson && errJson.detail) detail = errJson.detail;
        } catch (_) {
          // ignore parse error
        }
        throw new Error(detail);
      }
      return await response.json();
    } catch (err) {
      if (window.location.protocol === "file:") {
        return mockPredictClientSide(imageFile, modelId);
      }
      throw err;
    }
  }

  /* ========================================================================
     2. VIEW TRANSITION (Landing <-> Workspace)
     ======================================================================== */
  function showWorkspace() {
    dom.landingView.classList.remove("view--active");
    dom.landingView.hidden = true;
    dom.workspaceView.hidden = false;
    window.scrollTo({ top: 0, behavior: "instant" });
    requestAnimationFrame(() => {
      dom.workspaceView.classList.add("view--active");
    });
  }

  function showLanding() {
    stopCamera();
    closeMobileDrawer();
    dom.workspaceView.classList.remove("view--active");
    dom.workspaceView.hidden = true;
    dom.landingView.hidden = false;
    window.scrollTo({ top: 0, behavior: "instant" });
    requestAnimationFrame(() => {
      dom.landingView.classList.add("view--active");
    });
  }

  /* ========================================================================
     3. SIDEBAR & MODEL SELECTION
     ======================================================================== */
  function isMobileViewport() {
    return window.innerWidth < 1024;
  }

  function openMobileDrawer() {
    state.mobileDrawerOpen = true;
    dom.workspaceShell.classList.add("is-mobile-drawer-open");
    dom.sidebarBackdrop.hidden = false;
    dom.sidebarToggleBtn.setAttribute("aria-expanded", "true");
  }

  function closeMobileDrawer() {
    state.mobileDrawerOpen = false;
    dom.workspaceShell.classList.remove("is-mobile-drawer-open");
    dom.sidebarBackdrop.hidden = true;
    if (isMobileViewport()) {
      dom.sidebarToggleBtn.setAttribute("aria-expanded", "false");
    }
  }

  function toggleSidebar() {
    if (isMobileViewport()) {
      if (state.mobileDrawerOpen) {
        closeMobileDrawer();
      } else {
        openMobileDrawer();
      }
      return;
    }

    state.sidebarCollapsedDesktop = !state.sidebarCollapsedDesktop;
    dom.workspaceShell.classList.toggle("is-sidebar-collapsed", state.sidebarCollapsedDesktop);
    dom.sidebarToggleBtn.setAttribute("aria-expanded", String(!state.sidebarCollapsedDesktop));
  }

  function renderModels() {
    dom.modelList.innerHTML = "";
    state.models.forEach((model) => {
      const isSelected = model.id === state.selectedModelId;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `model-card${isSelected ? " model-card--active" : ""}`;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(isSelected));
      btn.dataset.modelId = model.id;

      btn.innerHTML = `
        <div class="model-card__top">
          <span class="model-card__name-wrap">
            <span class="model-card__radio" aria-hidden="true"></span>
            <span class="model-card__name">${model.name}</span>
          </span>
          <span class="model-card__badge">${model.badge}</span>
        </div>
        <p class="model-card__desc">${model.description}</p>
      `;

      btn.addEventListener("click", () => selectModel(model.id));
      dom.modelList.appendChild(btn);
    });

    updateActiveModelUI();
  }

  function selectModel(modelId) {
    state.selectedModelId = modelId;
    renderModels();
    if (isMobileViewport()) {
      closeMobileDrawer();
    }
  }

  function updateActiveModelUI() {
    const active = state.models.find((m) => m.id === state.selectedModelId) || state.models[0];
    dom.activeModelPillName.textContent = active.name;

    if (active.has_checkpoint) {
      dom.engineModeDot.classList.add("sidebar-note__dot--live");
      dom.engineModeText.textContent = "Đã kết nối mô hình PyTorch";
    } else {
      dom.engineModeDot.classList.remove("sidebar-note__dot--live");
      dom.engineModeText.textContent = "Chế độ mô phỏng (Mock API)";
    }
  }

  async function fetchModelsFromApi() {
    try {
      const res = await fetch("/api/models");
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.models) && data.models.length > 0) {
        state.models = data.models;
        if (data.default_model && state.models.some((m) => m.id === data.default_model)) {
          state.selectedModelId = data.default_model;
        }
        renderModels();
      }
    } catch (_) {
      renderModels();
    }
  }

  /* ========================================================================
     4. ERROR & STATE HELPERS
     ======================================================================== */
  function showError(title, message) {
    dom.errorAlertTitle.textContent = title;
    dom.errorAlertMessage.textContent = message;
    dom.errorAlert.hidden = false;
  }

  function clearError() {
    dom.errorAlert.hidden = true;
  }

  function getActiveImageFile() {
    return state.activeTab === "upload" ? state.uploadedFile : state.capturedFile;
  }

  function updatePredictButtonState() {
    const hasImage = Boolean(getActiveImageFile());
    dom.predictBtn.disabled = !hasImage || state.isPredicting;

    if (state.isPredicting) {
      dom.predictSpinner.hidden = false;
      dom.predictIcon.hidden = true;
      dom.predictBtnLabel.textContent = "Đang phân tích...";
      dom.predictHint.textContent = "Hệ thống AI đang phân tích hình ảnh và tính toán xác suất...";
      return;
    }

    dom.predictSpinner.hidden = true;
    dom.predictIcon.hidden = false;
    dom.predictBtnLabel.textContent = "Bắt đầu dự đoán";
    dom.predictHint.textContent = hasImage
      ? "Ảnh đã sẵn sàng. Nhấn nút 'Bắt đầu dự đoán' để xem kết quả."
      : "Hãy tải lên một bức ảnh hoặc chụp bằng camera để kích hoạt nút dự đoán.";
  }

  function hideResults() {
    dom.resultsSection.hidden = true;
  }

  /* ========================================================================
     5. TAB SWITCHING (Upload <-> Camera)
     ======================================================================== */
  function switchTab(tabName) {
    if (state.activeTab === tabName) return;
    clearError();
    state.activeTab = tabName;

    const isUpload = tabName === "upload";
    dom.tabUpload.classList.toggle("segmented-control__btn--active", isUpload);
    dom.tabCamera.classList.toggle("segmented-control__btn--active", !isUpload);
    dom.tabUpload.setAttribute("aria-selected", String(isUpload));
    dom.tabCamera.setAttribute("aria-selected", String(!isUpload));

    dom.panelUpload.hidden = !isUpload;
    dom.panelCamera.hidden = isUpload;

    if (isUpload) {
      stopCamera();
    }

    hideResults();
    updatePredictButtonState();
  }

  /* ========================================================================
     6. UPLOAD IMAGE (Drag & Drop + Validation)
     ======================================================================== */
  function handleSelectedFile(file) {
    clearError();
    if (!file) return;

    const validType = ALLOWED_TYPES.has(file.type) || ALLOWED_EXT_RE.test(file.name);
    if (!validType) {
      showError(
        "Định dạng tệp không hợp lệ",
        "Vui lòng chỉ chọn tệp hình ảnh có định dạng JPG, PNG hoặc WEBP."
      );
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      showError(
        "Dung lượng ảnh quá lớn",
        "Ảnh tải lên vượt quá dung lượng cho phép. Vui lòng chọn ảnh nhỏ hơn."
      );
      return;
    }

    if (state.uploadedPreviewUrl) {
      URL.revokeObjectURL(state.uploadedPreviewUrl);
    }

    state.uploadedFile = file;
    state.uploadedPreviewUrl = URL.createObjectURL(file);

    dom.uploadPreviewImg.src = state.uploadedPreviewUrl;
    dom.uploadFileName.textContent = file.name;

    dom.dropzone.hidden = true;
    dom.uploadPreviewWrap.hidden = false;
    hideResults();
    updatePredictButtonState();
  }

  function clearUploadedImage() {
    if (state.uploadedPreviewUrl) {
      URL.revokeObjectURL(state.uploadedPreviewUrl);
    }
    state.uploadedFile = null;
    state.uploadedPreviewUrl = null;
    dom.fileInput.value = "";
    dom.uploadPreviewImg.removeAttribute("src");
    dom.uploadPreviewWrap.hidden = true;
    dom.dropzone.hidden = false;
    hideResults();
    updatePredictButtonState();
  }

  /* ========================================================================
     7. CAMERA CAPTURE (WebRTC getUserMedia — có fallback an toàn & play())
     ======================================================================== */
  async function requestCameraStream(preferredDeviceId = null) {
    const constraintsList = [];
    if (preferredDeviceId) {
      constraintsList.push({ video: { deviceId: { exact: preferredDeviceId } }, audio: false });
    } else {
      constraintsList.push({
        video: { facingMode: { ideal: state.facingMode } },
        audio: false,
      });
    }
    // Fallback chung cho mọi webcam laptop / desktop
    constraintsList.push({ video: true, audio: false });

    let lastError = null;
    for (const constraints of constraintsList) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        lastError = err;
        // Nếu người dùng từ chối quyền thì dừng luôn, không thử lại
        if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
          throw err;
        }
      }
    }
    throw lastError;
  }

  async function refreshVideoDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      state.videoDevices = devices.filter((d) => d.kind === "videoinput");
    } catch (_) {
      state.videoDevices = [];
    }
  }

  async function startCamera(preferredDeviceId = null) {
    clearError();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(
        "Trình duyệt không hỗ trợ Camera",
        "Vui lòng mở ứng dụng bằng trình duyệt hiện đại trên http://localhost:8000 hoặc HTTPS để sử dụng Camera."
      );
      return;
    }

    stopCamera(false);
    clearCapturedPhoto(false);

    try {
      const stream = await requestCameraStream(preferredDeviceId);
      state.cameraStream = stream;

      dom.cameraVideo.srcObject = stream;
      dom.cameraPlaceholder.hidden = true;
      dom.cameraPreviewFrame.hidden = true;
      dom.cameraVideo.hidden = false;
      dom.cameraStage.classList.add("is-live");
      dom.cameraStage.classList.remove("has-capture");

      // Đợi video sẵn sàng và chủ động gọi play()
      await new Promise((resolve) => {
        if (dom.cameraVideo.readyState >= 1) {
          resolve();
        } else {
          dom.cameraVideo.onloadedmetadata = () => resolve();
        }
      });
      await dom.cameraVideo.play().catch(() => {});

      await refreshVideoDevices();

      dom.startCameraBtn.hidden = true;
      dom.captureBtn.hidden = false;
      dom.switchCameraBtn.hidden = state.videoDevices.length <= 1;
      dom.stopCameraBtn.hidden = false;
      dom.retakeBtn.hidden = true;
    } catch (err) {
      stopCamera(true);
      let message = "Không thể khởi động camera. Vui lòng kiểm tra kết nối thiết bị và thử lại.";
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        message =
          "Trình duyệt đã từ chối quyền truy cập Camera. Hãy bấm vào biểu tượng ổ khóa trên thanh địa chỉ, chọn Cho phép Camera rồi tải lại trang.";
      } else if (err && (err.name === "NotFoundError" || err.name === "DevicesNotFoundError")) {
        message =
          "Không tìm thấy thiết bị Camera trên máy của bạn. Bạn có thể chuyển sang tab 'Ảnh tải lên' để kiểm thử.";
      } else if (err && err.name === "NotReadableError") {
        message = "Camera đang được sử dụng bởi ứng dụng khác. Hãy đóng ứng dụng đó rồi thử lại.";
      }
      showError("Không thể bật Camera", message);
    }
  }

  function stopCamera(resetUI = true) {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((track) => track.stop());
      state.cameraStream = null;
    }
    dom.cameraVideo.srcObject = null;
    dom.cameraStage.classList.remove("is-live");

    if (resetUI && !state.capturedFile) {
      dom.cameraVideo.hidden = true;
      dom.cameraPlaceholder.hidden = false;
      dom.cameraStage.classList.remove("has-capture");
      dom.startCameraBtn.hidden = false;
      dom.captureBtn.hidden = true;
      dom.switchCameraBtn.hidden = true;
      dom.stopCameraBtn.hidden = true;
      dom.retakeBtn.hidden = true;
    }
  }

  function clearCapturedPhoto(updateBtn = true) {
    if (state.capturedPreviewUrl) {
      URL.revokeObjectURL(state.capturedPreviewUrl);
    }
    state.capturedFile = null;
    state.capturedPreviewUrl = null;
    dom.cameraPreviewImg.removeAttribute("src");
    dom.cameraPreviewFrame.hidden = true;
    dom.cameraStage.classList.remove("has-capture");
    if (updateBtn) {
      hideResults();
      updatePredictButtonState();
    }
  }

  function captureFromCamera() {
    if (!state.cameraStream || dom.cameraVideo.readyState < 2 || dom.cameraVideo.videoWidth === 0) {
      showError("Camera chưa sẵn sàng", "Vui lòng đợi hình ảnh camera hiển thị ổn định rồi nhấn Chụp ảnh.");
      return;
    }

    const width = dom.cameraVideo.videoWidth;
    const height = dom.cameraVideo.videoHeight;
    dom.cameraCanvas.width = width;
    dom.cameraCanvas.height = height;

    const ctx = dom.cameraCanvas.getContext("2d");
    ctx.drawImage(dom.cameraVideo, 0, 0, width, height);

    dom.cameraCanvas.toBlob(
      (blob) => {
        if (!blob) {
          showError("Lỗi chụp ảnh", "Không thể tạo ảnh từ luồng camera. Vui lòng thử lại.");
          return;
        }
        const file = new File([blob], `camera_${Date.now()}.jpg`, { type: "image/jpeg" });
        if (state.capturedPreviewUrl) {
          URL.revokeObjectURL(state.capturedPreviewUrl);
        }
        state.capturedFile = file;
        state.capturedPreviewUrl = URL.createObjectURL(blob);

        dom.cameraPreviewImg.src = state.capturedPreviewUrl;
        dom.cameraVideo.hidden = true;
        dom.cameraPlaceholder.hidden = true;
        dom.cameraPreviewFrame.hidden = false;
        dom.cameraStage.classList.remove("is-live");
        dom.cameraStage.classList.add("has-capture");

        stopCamera(false);
        dom.startCameraBtn.hidden = true;
        dom.captureBtn.hidden = true;
        dom.switchCameraBtn.hidden = true;
        dom.stopCameraBtn.hidden = true;
        dom.retakeBtn.hidden = false;

        hideResults();
        updatePredictButtonState();
      },
      "image/jpeg",
      0.92
    );
  }

  async function switchCameraFacing() {
    if (state.videoDevices.length > 1) {
      state.currentDeviceIndex = (state.currentDeviceIndex + 1) % state.videoDevices.length;
      const nextDevice = state.videoDevices[state.currentDeviceIndex];
      await startCamera(nextDevice.deviceId);
      return;
    }
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    await startCamera();
  }

  /* ========================================================================
     8. PREDICTION FLOW & RESULT RENDERING
     ======================================================================== */
  function setScanningVisual(active) {
    dom.uploadPreviewFrame.classList.toggle("is-scanning", active && state.activeTab === "upload");
    dom.cameraPreviewFrame.classList.toggle("is-scanning", active && state.activeTab === "camera");
  }

  function renderPredictionResult(data) {
    const top = data.top_prediction;
    dom.resultCategory.textContent = top.category || "Phân loại";
    dom.resultTopName.textContent = top.display_name || top.label;
    dom.resultTopRaw.textContent = top.label;
    dom.resultTopTip.textContent = top.tip || "";
    dom.resultTopPercent.textContent = `${Number(top.probability).toFixed(1)}%`;
    dom.resultModelName.textContent = data.model_name;

    dom.probList.innerHTML = "";
    data.predictions.forEach((item, index) => {
      const isTop = index === 0;
      const pct = Math.max(0, Math.min(100, Number(item.probability)));
      const row = document.createElement("div");
      row.className = `prob-row${isTop ? " prob-row--top" : ""}`;
      row.innerHTML = `
        <div class="prob-row__head">
          <span class="prob-row__label">
            <span>${item.display_name}</span>
            <span class="prob-row__sub mono">${item.label}</span>
          </span>
          <span class="prob-row__pct mono">${pct.toFixed(1)}%</span>
        </div>
        <div class="prob-row__track" role="progressbar" aria-valuenow="${pct.toFixed(1)}" aria-valuemin="0" aria-valuemax="100" aria-label="${item.display_name}">
          <div class="prob-row__bar" data-width="${pct}"></div>
        </div>
      `;
      dom.probList.appendChild(row);
    });

    dom.resultsSection.hidden = false;

    requestAnimationFrame(() => {
      dom.probList.querySelectorAll(".prob-row__bar").forEach((bar) => {
        bar.style.width = `${bar.dataset.width}%`;
      });
    });

    dom.resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function handlePredict() {
    const file = getActiveImageFile();
    if (!file || state.isPredicting) return;

    clearError();
    state.isPredicting = true;
    hideResults();
    setScanningVisual(true);
    updatePredictButtonState();

    try {
      const result = await predictImage(file, state.selectedModelId);
      renderPredictionResult(result);
    } catch (err) {
      showError(
        "Dự đoán thất bại",
        err && err.message ? err.message : "Đã có lỗi xảy ra khi phân tích ảnh."
      );
    } finally {
      state.isPredicting = false;
      setScanningVisual(false);
      updatePredictButtonState();
    }
  }

  /* ========================================================================
     9. EVENT BINDINGS & INIT
     ======================================================================== */
  function bindEvents() {
    dom.headerEnterBtn.addEventListener("click", showWorkspace);
    dom.landingEnterBtn.addEventListener("click", showWorkspace);
    dom.backToLandingBtn.addEventListener("click", showLanding);

    dom.sidebarToggleBtn.addEventListener("click", toggleSidebar);
    dom.sidebarCloseBtn.addEventListener("click", toggleSidebar);
    dom.sidebarBackdrop.addEventListener("click", closeMobileDrawer);
    dom.activeModelPill.addEventListener("click", () => {
      if (isMobileViewport()) {
        openMobileDrawer();
      } else if (state.sidebarCollapsedDesktop) {
        toggleSidebar();
      }
    });

    dom.tabUpload.addEventListener("click", () => switchTab("upload"));
    dom.tabCamera.addEventListener("click", () => switchTab("camera"));
    dom.errorAlertClose.addEventListener("click", clearError);

    dom.dropzone.addEventListener("click", () => dom.fileInput.click());
    dom.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleSelectedFile(e.target.files[0]);
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dom.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dom.dropzone.classList.add("dropzone--dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dom.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dom.dropzone.classList.remove("dropzone--dragover");
      });
    });
    dom.dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) {
        handleSelectedFile(files[0]);
      }
    });

    dom.changeImageBtn.addEventListener("click", () => dom.fileInput.click());
    dom.clearImageBtn.addEventListener("click", clearUploadedImage);

    dom.startCameraBtn.addEventListener("click", () => startCamera());
    dom.switchCameraBtn.addEventListener("click", switchCameraFacing);
    dom.captureBtn.addEventListener("click", captureFromCamera);
    dom.retakeBtn.addEventListener("click", () => startCamera());
    dom.stopCameraBtn.addEventListener("click", () => stopCamera(true));

    dom.predictBtn.addEventListener("click", handlePredict);

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && state.mobileDrawerOpen) {
        closeMobileDrawer();
      }
    });

    window.addEventListener("resize", () => {
      if (!isMobileViewport() && state.mobileDrawerOpen) {
        closeMobileDrawer();
      }
    });
  }

  window.WasteVision = { predictImage };

  bindEvents();
  renderModels();
  fetchModelsFromApi();
  updatePredictButtonState();
})();
