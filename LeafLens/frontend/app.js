(() => {
  "use strict";

  const MAX_FILE_BYTES = 10 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = new Set(["jpg", "jpeg", "png", "webp", "bmp"]);
  const ALLOWED_MIME_TYPES = new Set([
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
  ]);

  const els = {
    statusBox: document.getElementById("instrument-status"),
    statusText: document.getElementById("instrument-status-text"),
    ollamaStatusBox: document.getElementById("ollama-status"),
    ollamaStatusText: document.getElementById("ollama-status-text"),
    thresholdMeta: document.getElementById("threshold-meta"),
    classesCountValue: document.getElementById("classes-count-value"),

    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    cameraDialog: document.getElementById("camera-dialog"),
    cameraVideo: document.getElementById("camera-video"),
    cameraError: document.getElementById("camera-error"),
    cameraCloseBtn: document.getElementById("camera-close-btn"),
    cameraCancelBtn: document.getElementById("camera-cancel-btn"),
    cameraFileBtn: document.getElementById("camera-file-btn"),
    cameraCaptureBtn: document.getElementById("camera-capture-btn"),
    emptyStage: document.getElementById("empty-stage"),
    previewStage: document.getElementById("preview-stage"),
    specimenPreview: document.getElementById("specimen-preview"),
    fileName: document.getElementById("file-name"),
    fileSize: document.getElementById("file-size"),

    chooseFileBtn: document.getElementById("choose-file-btn"),
    cameraBtn: document.getElementById("camera-btn"),
    replaceBtn: document.getElementById("replace-btn"),
    cameraReplaceBtn: document.getElementById("camera-replace-btn"),
    removeBtn: document.getElementById("remove-btn"),

    setupErrorBox: document.getElementById("setup-error-box"),
    setupErrorMessage: document.getElementById("setup-error-message"),
    requestErrorBox: document.getElementById("request-error-box"),
    requestErrorMessage: document.getElementById("request-error-message"),
    retryBtn: document.getElementById("retry-btn"),

    recordIdle: document.getElementById("record-idle"),
    recordLoading: document.getElementById("record-loading"),
    recordResult: document.getElementById("record-result"),

    confidencePill: document.getElementById("confidence-status-pill"),
    primaryConfidence: document.getElementById("primary-confidence"),
    primaryCrop: document.getElementById("primary-crop"),
    primaryCondition: document.getElementById("primary-condition"),
    primaryRawLabel: document.getElementById("primary-raw-label"),
    primaryBar: document.getElementById("primary-bar"),

    uncertainBox: document.getElementById("uncertain-box"),
    uncertainMessage: document.getElementById("uncertain-message"),
    differentialList: document.getElementById("differential-list"),

    adviceSection: document.getElementById("advice-section"),
    adviceHeading: document.getElementById("advice-heading"),
    adviceSourceNote: document.getElementById("advice-source-note"),
    adviceLoading: document.getElementById("advice-loading"),
    adviceErrorBox: document.getElementById("advice-error-box"),
    adviceErrorMessage: document.getElementById("advice-error-message"),
    retryAdviceBtn: document.getElementById("retry-advice-btn"),
    advicePlainNote: document.getElementById("advice-plain-note"),
    adviceContent: document.getElementById("advice-content"),
    adviceDefinition: document.getElementById("advice-definition"),
    adviceDefinitionUrdu: document.getElementById("advice-definition-urdu"),
    adviceDefinitionUrduWrap: document.getElementById("advice-definition-urdu-wrap"),
    adviceSymptomsBlock: document.getElementById("advice-symptoms-block"),
    adviceSymptomsList: document.getElementById("advice-symptoms-list"),
    adviceSymptomsUrduList: document.getElementById("advice-symptoms-urdu-list"),
    adviceSymptomsUrduWrap: document.getElementById("advice-symptoms-urdu-wrap"),
    adviceActionsRow: document.getElementById("advice-actions-row"),
    advicePreventionList: document.getElementById("advice-prevention-list"),
    advicePreventionUrduList: document.getElementById("advice-prevention-urdu-list"),
    advicePreventionUrduWrap: document.getElementById("advice-prevention-urdu-wrap"),
    adviceTreatmentList: document.getElementById("advice-treatment-list"),
    adviceTreatmentUrduList: document.getElementById("advice-treatment-urdu-list"),
    adviceTreatmentUrduWrap: document.getElementById("advice-treatment-urdu-wrap"),
    adviceCareBlock: document.getElementById("advice-care-block"),
    adviceCareList: document.getElementById("advice-care-list"),
    adviceCareUrduList: document.getElementById("advice-care-urdu-list"),
    adviceCareUrduWrap: document.getElementById("advice-care-urdu-wrap"),
    adviceUrduNote: document.getElementById("advice-urdu-note"),
  };

  let currentFile = null;
  let currentPreviewUrl = null;
  let predictAbortController = null;
  let adviceAbortController = null;
  let specimenToken = 0;
  let lastAdviceInput = null;
  let modelReady = false;
  let confidenceThreshold = 0.6;
  let cameraStream = null;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    const kb = bytes / 1024;
    if (kb < 1024) return `${kb.toFixed(1)} KB`;
    return `${(kb / 1024).toFixed(2)} MB`;
  }

  function formatPercent(probability) {
    return `${(probability * 100).toFixed(1)}%`;
  }

  function parseClassLabel(rawLabel, fallbackCrop, fallbackCondition) {
    if (fallbackCrop && fallbackCondition) {
      return { crop: fallbackCrop, condition: fallbackCondition };
    }
    const parts = String(rawLabel || "").split("___");
    const clean = (s) =>
      s
        .replace(/_/g, " ")
        .replace(/\s+/g, " ")
        .replace(/ ,/g, ",")
        .trim();
    if (parts.length >= 2) {
      return {
        crop: clean(parts[0]),
        condition: clean(parts.slice(1).join(" ")),
      };
    }
    return {
      crop: "Plant specimen",
      condition: clean(rawLabel),
    };
  }

  function revokePreviewUrl() {
    if (currentPreviewUrl) {
      URL.revokeObjectURL(currentPreviewUrl);
      currentPreviewUrl = null;
    }
  }

  function abortActiveRequests() {
    if (predictAbortController) {
      predictAbortController.abort();
      predictAbortController = null;
    }
    if (adviceAbortController) {
      adviceAbortController.abort();
      adviceAbortController = null;
    }
  }

  function setRecordView(view) {
    els.recordIdle.hidden = view !== "idle";
    els.recordLoading.hidden = view !== "loading";
    els.recordResult.hidden = view !== "result";
  }

  function resetAdviceView() {
    lastAdviceInput = null;
    els.adviceSection.hidden = true;
    els.adviceLoading.hidden = true;
    els.adviceErrorBox.hidden = true;
    els.adviceErrorMessage.textContent = "";
    els.advicePlainNote.hidden = true;
    els.advicePlainNote.textContent = "";
    els.adviceContent.hidden = true;
    els.adviceDefinition.textContent = "";
    els.adviceDefinitionUrdu.textContent = "";
    els.adviceDefinitionUrduWrap.hidden = true;
    els.adviceSymptomsBlock.hidden = true;
    els.adviceSymptomsList.innerHTML = "";
    els.adviceSymptomsUrduList.innerHTML = "";
    els.adviceSymptomsUrduWrap.hidden = true;
    els.adviceActionsRow.hidden = true;
    els.advicePreventionList.innerHTML = "";
    els.advicePreventionUrduList.innerHTML = "";
    els.advicePreventionUrduWrap.hidden = true;
    els.adviceTreatmentList.innerHTML = "";
    els.adviceTreatmentUrduList.innerHTML = "";
    els.adviceTreatmentUrduWrap.hidden = true;
    els.adviceCareBlock.hidden = true;
    els.adviceCareList.innerHTML = "";
    els.adviceCareUrduList.innerHTML = "";
    els.adviceCareUrduWrap.hidden = true;
    els.adviceUrduNote.hidden = true;
    els.adviceSourceNote.textContent = "";
  }

  function showRequestError(message, canRetry) {
    els.requestErrorMessage.textContent = message;
    els.requestErrorBox.hidden = false;
    els.retryBtn.hidden = !canRetry;
  }

  function clearRequestError() {
    els.requestErrorBox.hidden = true;
    els.requestErrorMessage.textContent = "";
    els.retryBtn.hidden = true;
  }

  function updateSetupState(health) {
    if (health && health.model_loaded) {
      modelReady = true;
      els.statusBox.dataset.state = "ready";
      els.statusText.textContent = "Model ready";
      els.setupErrorBox.hidden = true;

      if (typeof health.confidence_threshold === "number") {
        confidenceThreshold = health.confidence_threshold;
        els.thresholdMeta.textContent = `Threshold ${Math.round(confidenceThreshold * 100)}%`;
      }
      if (typeof health.num_classes === "number") {
        els.classesCountValue.textContent = `${health.num_classes} plant conditions`;
      }
    } else {
      modelReady = false;
      els.statusBox.dataset.state = "error";
      els.statusText.textContent = "Model not loaded";
      els.setupErrorMessage.textContent =
        (health && health.error) ||
        "The trained model checkpoint could not be loaded. Check MODEL_PATH and restart the server.";
      els.setupErrorBox.hidden = false;
      if (health && typeof health.confidence_threshold === "number") {
        confidenceThreshold = health.confidence_threshold;
        els.thresholdMeta.textContent = `Threshold ${Math.round(confidenceThreshold * 100)}%`;
      }
      els.classesCountValue.textContent = "Unavailable";
    }
  }

  function updateOllamaStatus(health) {
    if (health && health.ollama_reachable && health.model_installed) {
      els.ollamaStatusBox.dataset.state = "ready";
      els.ollamaStatusText.textContent = `Advice ready (${health.model})`;
    } else if (health && health.ollama_reachable && !health.model_installed) {
      els.ollamaStatusBox.dataset.state = "error";
      els.ollamaStatusText.textContent = "Advice model missing";
    } else {
      els.ollamaStatusBox.dataset.state = "error";
      els.ollamaStatusText.textContent = "Advice offline";
    }
  }

  async function checkHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      const data = await response.json();
      updateSetupState(data);
    } catch (_err) {
      modelReady = false;
      els.statusBox.dataset.state = "error";
      els.statusText.textContent = "Server unreachable";
      els.setupErrorMessage.textContent =
        "Cannot reach the LeafLens backend API. Start the FastAPI server and reload this page.";
      els.setupErrorBox.hidden = false;
    }
  }

  async function checkOllamaHealth() {
    try {
      const response = await fetch("/api/health/ollama", { cache: "no-store" });
      const data = await response.json();
      updateOllamaStatus(data);
    } catch (_err) {
      updateOllamaStatus(null);
    }
  }

  function validateFileClient(file) {
    if (!file) {
      return "No file was selected.";
    }
    if (file.size === 0) {
      return "This file is empty (0 bytes). Choose a valid leaf photo.";
    }
    if (file.size > MAX_FILE_BYTES) {
      return `File is too large (${formatBytes(file.size)}). Maximum allowed size is 10 MB.`;
    }
    const nameParts = file.name ? file.name.toLowerCase().split(".") : [];
    const ext = nameParts.length > 1 ? nameParts.pop() : "";
    const mime = (file.type || "").toLowerCase();

    const extOk = ext ? ALLOWED_EXTENSIONS.has(ext) : false;
    const mimeOk = mime ? ALLOWED_MIME_TYPES.has(mime) : false;

    if (!extOk && !mimeOk) {
      return "Unsupported file type. Upload a JPG, JPEG, PNG, WEBP, or BMP image.";
    }
    return null;
  }

  function showPreview(file) {
    revokePreviewUrl();
    currentPreviewUrl = URL.createObjectURL(file);
    els.specimenPreview.src = currentPreviewUrl;
    els.fileName.textContent = file.name || "Camera photo";
    els.fileSize.textContent = formatBytes(file.size);
    els.emptyStage.hidden = true;
    els.previewStage.hidden = false;
    els.dropzone.classList.add("has-preview");
  }

  function clearSpecimen() {
    specimenToken += 1;
    abortActiveRequests();
    currentFile = null;
    revokePreviewUrl();
    els.specimenPreview.removeAttribute("src");
    els.fileName.textContent = "—";
    els.fileSize.textContent = "—";
    els.fileInput.value = "";
    els.previewStage.hidden = true;
    els.emptyStage.hidden = false;
    els.dropzone.classList.remove("has-preview");
    clearRequestError();
    resetAdviceView();
    setRecordView("idle");
  }

  function populateListItems(listEl, items) {
    listEl.innerHTML = "";
    if (!Array.isArray(items)) return 0;
    for (const text of items) {
      if (!text) continue;
      const li = document.createElement("li");
      li.textContent = text;
      listEl.appendChild(li);
    }
    return listEl.children.length;
  }

  function populateBilingualList(englishEl, urduEl, urduWrap, english, urdu) {
    const englishCount = populateListItems(englishEl, english);
    const hasPairing =
      Array.isArray(english) &&
      Array.isArray(urdu) &&
      english.length === urdu.length &&
      english.length > 0;
    const urduCount = hasPairing ? populateListItems(urduEl, urdu) : 0;
    urduWrap.hidden = urduCount !== englishCount || englishCount === 0;
    return { englishCount, hasUrdu: urduWrap.hidden === false };
  }

  function renderAdvice(data) {
    els.adviceSection.hidden = false;
    els.adviceLoading.hidden = true;
    els.adviceErrorBox.hidden = true;

    if (data.mode === "no_guidance" || data.mode === "low_confidence") {
      els.adviceHeading.textContent = "Field Guidance";
      els.adviceSourceNote.textContent = "";
      els.adviceContent.hidden = true;
      els.advicePlainNote.textContent =
        data.message ||
        "Reliable advice is unavailable. Please consult a local agricultural expert.";
      els.advicePlainNote.hidden = false;
      return;
    }

    const fallbackSections = data.sections || {};
    const source = data.guidance && data.guidance.english
      ? data.guidance.english
      : fallbackSections;
    const urdu = (data.guidance && data.guidance.urdu) || {};
    const isHealthy = data.mode === "healthy_care_only";
    els.adviceHeading.textContent = "Field Guidance";
    els.adviceSourceNote.textContent = data.guidance ? "Reviewed clinic notes" : (data.model ? `Clinic notes · ${data.model}` : "");
    els.advicePlainNote.hidden = true;

    els.adviceDefinition.textContent = source.what_it_is || "";
    const hasUrdu = [];
    const definitionUrdu = typeof urdu.what_it_is === "string" ? urdu.what_it_is.trim() : "";
    els.adviceDefinitionUrdu.textContent = definitionUrdu;
    els.adviceDefinitionUrduWrap.hidden = !definitionUrdu;
    hasUrdu.push(Boolean(definitionUrdu));

    if (isHealthy) {
      els.adviceSymptomsBlock.hidden = true;
      els.adviceActionsRow.hidden = true;
    } else {
      const symptoms = populateBilingualList(
        els.adviceSymptomsList, els.adviceSymptomsUrduList,
        els.adviceSymptomsUrduWrap, source.symptoms, urdu.symptoms
      );
      els.adviceSymptomsBlock.hidden = symptoms.englishCount === 0;
      hasUrdu.push(symptoms.hasUrdu);

      const prevention = populateBilingualList(
        els.advicePreventionList, els.advicePreventionUrduList,
        els.advicePreventionUrduWrap, source.prevention, urdu.prevention
      );
      const treatment = populateBilingualList(
        els.adviceTreatmentList, els.adviceTreatmentUrduList,
        els.adviceTreatmentUrduWrap, source.treatment, urdu.treatment
      );
      els.adviceActionsRow.hidden = prevention.englishCount === 0 && treatment.englishCount === 0;
      hasUrdu.push(prevention.hasUrdu, treatment.hasUrdu);
    }

    const care = populateBilingualList(
      els.adviceCareList, els.adviceCareUrduList,
      els.adviceCareUrduWrap, source.care, urdu.care
    );
    els.adviceCareBlock.hidden = care.englishCount === 0;
    hasUrdu.push(care.hasUrdu);
    els.adviceUrduNote.hidden = hasUrdu.every(Boolean);

    els.adviceContent.hidden = false;
  }

  function showAdviceError(message) {
    els.adviceSection.hidden = false;
    els.adviceLoading.hidden = true;
    els.adviceContent.hidden = true;
    els.advicePlainNote.hidden = true;
    els.adviceSourceNote.textContent = "";
    els.adviceErrorMessage.textContent = message;
    els.adviceErrorBox.hidden = false;
  }

  async function fetchAdvice(label, confidence, token) {
    if (token !== specimenToken) return;

    if (adviceAbortController) {
      adviceAbortController.abort();
    }
    const controller = new AbortController();
    adviceAbortController = controller;
    lastAdviceInput = { label, confidence };

    els.adviceSection.hidden = false;
    els.adviceHeading.textContent = "Field Guidance";
    els.adviceSourceNote.textContent = "";
    els.adviceLoading.hidden = false;
    els.adviceErrorBox.hidden = true;
    els.advicePlainNote.hidden = true;
    els.adviceContent.hidden = true;

    try {
      const response = await fetch("/api/advice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label, confidence }),
        signal: controller.signal,
      });

      if (token !== specimenToken) return;

      let body = null;
      try {
        body = await response.json();
      } catch (_parseErr) {
        body = null;
      }

      if (!response.ok) {
        const detail =
          (body && (body.detail || body.message || body.error)) ||
          `Guidance server returned status ${response.status}.`;
        showAdviceError(detail);
        checkOllamaHealth();
        return;
      }

      renderAdvice(body);
      checkOllamaHealth();
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (token !== specimenToken) return;
      showAdviceError(
        "Could not load field guidance. Check that local Ollama is running and retry."
      );
      checkOllamaHealth();
    } finally {
      if (adviceAbortController === controller) {
        adviceAbortController = null;
      }
    }
  }

  function renderPredictions(payload, token) {
    const predictions = Array.isArray(payload.predictions) ? payload.predictions : [];
    if (predictions.length === 0) {
      showRequestError("No prediction classes were returned by the server.", true);
      setRecordView("idle");
      return;
    }

    const top = predictions[0];
    const parsedTop = parseClassLabel(top.raw_label || top.label, top.crop, top.condition);
    const uncertain = Boolean(payload.is_uncertain);
    const pct = Math.max(0, Math.min(100, top.confidence * 100));

    els.primaryCrop.textContent = parsedTop.crop;
    els.primaryCondition.textContent = parsedTop.condition;
    els.primaryRawLabel.textContent =
      top.raw_label && top.raw_label !== `${parsedTop.crop} — ${parsedTop.condition}`
        ? `Class key: ${top.raw_label}`
        : "";
    els.primaryConfidence.textContent = formatPercent(top.confidence);
    els.primaryBar.style.width = `${pct.toFixed(1)}%`;

    els.confidencePill.textContent = uncertain ? "Uncertain match" : "Top match";
    els.confidencePill.classList.toggle("is-uncertain", uncertain);
    els.primaryBar.classList.toggle("is-uncertain", uncertain);

    if (uncertain) {
      const threshPct = Math.round((payload.confidence_threshold ?? confidenceThreshold) * 100);
      els.uncertainMessage.textContent =
        payload.uncertainty_note ||
        `Confidence (${formatPercent(top.confidence)}) is below the ${threshPct}% threshold. Take a sharper, closer photo of a single leaf in even daylight.`;
      els.uncertainBox.hidden = false;
    } else {
      els.uncertainBox.hidden = true;
    }

    els.differentialList.innerHTML = "";
    const runnerUps = predictions.slice(1, 3);
    for (const item of runnerUps) {
      const parsed = parseClassLabel(item.raw_label || item.label, item.crop, item.condition);
      const li = document.createElement("li");
      li.className = "differential-item";

      const nameWrap = document.createElement("div");
      const cropSpan = document.createElement("span");
      cropSpan.className = "diff-crop";
      cropSpan.textContent = parsed.crop;
      const condSpan = document.createElement("span");
      condSpan.className = "diff-condition";
      condSpan.textContent = parsed.condition;
      nameWrap.appendChild(cropSpan);
      nameWrap.appendChild(condSpan);

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "diff-score";
      scoreSpan.textContent = formatPercent(item.confidence);

      li.appendChild(nameWrap);
      li.appendChild(scoreSpan);
      els.differentialList.appendChild(li);
    }

    resetAdviceView();
    setRecordView("result");

    // Low-confidence results skip disease advice and ask for a clearer photo.
    if (!uncertain && top.raw_label) {
      fetchAdvice(top.raw_label, top.confidence, token);
    }
  }

  async function runPrediction(file, token) {
    if (!file) return;
    if (predictAbortController) {
      predictAbortController.abort();
    }
    if (adviceAbortController) {
      adviceAbortController.abort();
    }

    clearRequestError();
    resetAdviceView();

    if (!modelReady) {
      await checkHealth();
      if (token !== specimenToken) return;
      if (!modelReady) {
        setRecordView("idle");
        showRequestError(
          "Cannot screen this photo while the model is unavailable. Fix the setup error above first.",
          false
        );
        return;
      }
    }

    const controller = new AbortController();
    predictAbortController = controller;
    setRecordView("loading");

    try {
      const formData = new FormData();
      formData.append("file", file, file.name || "specimen.jpg");

      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      if (token !== specimenToken) return;

      let body = null;
      try {
        body = await response.json();
      } catch (_parseErr) {
        body = null;
      }

      if (!response.ok) {
        if (response.status === 503) {
          await checkHealth();
        }
        if (token !== specimenToken) return;
        const detail =
          (body && (body.detail || body.message || body.error)) ||
          `Server returned status ${response.status}.`;
        setRecordView("idle");
        showRequestError(detail, response.status >= 500);
        return;
      }

      renderPredictions(body, token);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (token !== specimenToken) return;
      setRecordView("idle");
      showRequestError(
        "Could not reach the screening server. Check that the backend is running and try again.",
        true
      );
    } finally {
      if (predictAbortController === controller) {
        predictAbortController = null;
      }
    }
  }

  function handleSelectedFile(file) {
    clearRequestError();
    const clientError = validateFileClient(file);
    if (clientError) {
      showRequestError(clientError, false);
      if (!currentFile) {
        setRecordView("idle");
      }
      return;
    }

    specimenToken += 1;
    const token = specimenToken;
    currentFile = file;
    showPreview(file);
    runPrediction(file, token);
  }

  function stopCameraStream() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    els.cameraVideo.srcObject = null;
    els.cameraCaptureBtn.disabled = true;
  }

  function closeCameraDialog() {
    if (els.cameraDialog.open) {
      els.cameraDialog.close();
    }
    stopCameraStream();
  }

  function waitForCameraFrame(video) {
    return new Promise((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        video.removeEventListener("loadeddata", onLoadedData);
        reject(new Error("Camera preview did not start."));
      }, 10000);

      function onLoadedData() {
        window.clearTimeout(timeoutId);
        resolve();
      }

      video.addEventListener("loadeddata", onLoadedData, { once: true });
    });
  }

  async function startCamera() {
    els.cameraError.hidden = true;
    els.cameraError.textContent = "";
    els.cameraCaptureBtn.disabled = true;
    els.cameraCaptureBtn.textContent = "Starting camera…";

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      els.cameraError.textContent =
        "Camera access is not available here. Open LeafLens on localhost or HTTPS, or choose a photo instead.";
      els.cameraError.hidden = false;
      els.cameraCaptureBtn.textContent = "Camera unavailable";
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });

      if (!els.cameraDialog.open) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      stopCameraStream();
      cameraStream = stream;
      els.cameraVideo.srcObject = stream;
      await els.cameraVideo.play();
      if (els.cameraVideo.readyState < 2) {
        await waitForCameraFrame(els.cameraVideo);
      }
      if (!els.cameraDialog.open) {
        stopCameraStream();
        return;
      }
      els.cameraCaptureBtn.disabled = false;
      els.cameraCaptureBtn.textContent = "Take photo";
    } catch (error) {
      stopCameraStream();
      if (!els.cameraDialog.open) {
        return;
      }
      if (error && error.name === "NotAllowedError") {
        els.cameraError.textContent =
          "Camera access was blocked. Allow camera permission in your browser settings, or choose a photo instead.";
      } else if (error && error.name === "NotFoundError") {
        els.cameraError.textContent =
          "No camera was found. Connect a camera or choose a photo instead.";
      } else if (error && error.name === "NotReadableError") {
        els.cameraError.textContent =
          "The camera is busy in another app. Close that app and try again, or choose a photo instead.";
      } else {
        els.cameraError.textContent =
          "The camera could not be started. Check browser permissions and try again, or choose a photo instead.";
      }
      els.cameraError.hidden = false;
      els.cameraCaptureBtn.disabled = false;
      els.cameraCaptureBtn.textContent = "Try camera again";
    }
  }

  async function captureCameraPhoto() {
    const video = els.cameraVideo;
    if (!cameraStream || !video.videoWidth || !video.videoHeight) {
      return;
    }

    els.cameraCaptureBtn.disabled = true;
    els.cameraCaptureBtn.textContent = "Capturing…";
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

    const imageBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!imageBlob) {
      els.cameraError.textContent = "The photo could not be captured. Please try again.";
      els.cameraError.hidden = false;
      els.cameraCaptureBtn.disabled = false;
      els.cameraCaptureBtn.textContent = "Take photo";
      return;
    }

    const file = new File([imageBlob], `leaflens-${Date.now()}.jpg`, { type: "image/jpeg" });
    closeCameraDialog();
    handleSelectedFile(file);
  }

  // Event listeners
  els.chooseFileBtn.addEventListener("click", () => els.fileInput.click());
  els.replaceBtn.addEventListener("click", () => els.fileInput.click());
  els.cameraBtn.addEventListener("click", () => {
    els.cameraDialog.showModal();
    startCamera();
  });
  els.cameraReplaceBtn.addEventListener("click", () => {
    els.cameraDialog.showModal();
    startCamera();
  });
  els.cameraCloseBtn.addEventListener("click", closeCameraDialog);
  els.cameraCancelBtn.addEventListener("click", closeCameraDialog);
  els.cameraDialog.addEventListener("close", stopCameraStream);
  els.cameraFileBtn.addEventListener("click", () => {
    closeCameraDialog();
    els.fileInput.click();
  });
  els.cameraCaptureBtn.addEventListener("click", () => {
    if (cameraStream) {
      captureCameraPhoto();
    } else {
      startCamera();
    }
  });
  els.removeBtn.addEventListener("click", clearSpecimen);
  els.retryBtn.addEventListener("click", () => {
    if (currentFile) {
      specimenToken += 1;
      runPrediction(currentFile, specimenToken);
    }
  });
  els.retryAdviceBtn.addEventListener("click", () => {
    if (lastAdviceInput) {
      fetchAdvice(lastAdviceInput.label, lastAdviceInput.confidence, specimenToken);
    }
  });

  els.fileInput.addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) handleSelectedFile(file);
    event.target.value = "";
  });

  // Drag and drop on specimen stage
  let dragDepth = 0;

  els.dropzone.addEventListener("dragenter", (event) => {
    event.preventDefault();
    dragDepth += 1;
    els.dropzone.classList.add("is-dragover");
  });

  els.dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = "copy";
    }
  });

  els.dropzone.addEventListener("dragleave", (event) => {
    event.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      els.dropzone.classList.remove("is-dragover");
    }
  });

  els.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    els.dropzone.classList.remove("is-dragover");
    const file =
      event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) {
      handleSelectedFile(file);
    }
  });

  // Initialize classifier and Ollama health checks on page load
  checkHealth();
  checkOllamaHealth();
})();
