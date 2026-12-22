(() => {
  "use strict";

  const els = {
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    fileInfo: document.getElementById("file-info"),
    fileName: document.getElementById("file-name"),
    clearFileBtn: document.getElementById("clear-file-btn"),
    audioPreview: document.getElementById("audio-preview"),
    recordBtn: document.getElementById("record-btn"),
    recordLabel: document.getElementById("record-label"),
    recordTimer: document.getElementById("record-timer"),
    modelSelect: document.getElementById("model-select"),
    modelHint: document.getElementById("model-hint"),
    languageSelect: document.getElementById("language-select"),
    taskSelect: document.getElementById("task-select"),
    transcribeBtn: document.getElementById("transcribe-btn"),
    resetBtn: document.getElementById("reset-btn"),
    progressWrap: document.getElementById("progress-wrap"),
    progressBar: document.getElementById("progress-bar"),
    progressLabel: document.getElementById("progress-label"),
    resultWrap: document.getElementById("result-wrap"),
    resultText: document.getElementById("result-text"),
    detectedLang: document.getElementById("detected-lang"),
    errorBanner: document.getElementById("error-banner"),
    copyBtn: document.getElementById("copy-btn"),
    downloadTxt: document.getElementById("download-txt"),
    downloadSrt: document.getElementById("download-srt"),
    downloadVtt: document.getElementById("download-vtt"),
    tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
    tabPanels: Array.from(document.querySelectorAll(".tab-panel")),
  };

  const state = {
    file: null,
    previewUrl: null,
    jobId: null,
    pollTimer: null,
    mediaRecorder: null,
    recordedChunks: [],
    recordStart: null,
    recordTimerInterval: null,
  };

  const JOB_KEY = "whisper-job";

  let MODEL_META = {};
  let LANGUAGE_NAMES = {};

  const STATUS_LABELS = {
    queued: "In coda...",
    loading_model: "Caricamento del modello...",
    processing: "Trascrizione in corso...",
    done: "Completato",
    error: "Errore",
  };

  function showError(message) {
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.hidden = true;
    els.errorBanner.textContent = "";
  }

  async function loadMeta() {
    const res = await fetch("/api/models");
    if (!res.ok) throw new Error("Impossibile caricare la configurazione dal server");
    const data = await res.json();
    MODEL_META = data.models;

    els.modelSelect.innerHTML = "";
    Object.entries(MODEL_META).forEach(([key, meta]) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = `${meta.label} (${meta.size})`;
      if (key === "small") opt.selected = true;
      els.modelSelect.appendChild(opt);
    });
    updateModelHint();

    els.languageSelect.innerHTML = "";
    data.languages.forEach(([code, name]) => {
      LANGUAGE_NAMES[code] = name;
      const opt = document.createElement("option");
      opt.value = code;
      opt.textContent = name;
      if (code === "it") opt.selected = true;
      els.languageSelect.appendChild(opt);
    });
  }

  function updateModelHint() {
    const meta = MODEL_META[els.modelSelect.value];
    els.modelHint.textContent = meta ? meta.desc : "";
  }

  function switchTab(tabName) {
    els.tabBtns.forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabName));
    els.tabPanels.forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${tabName}`));
  }

  function setFile(file) {
    state.file = file;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);
    els.audioPreview.src = state.previewUrl;
    els.fileName.textContent = `${file.name} · ${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    els.fileInfo.hidden = false;
    els.transcribeBtn.disabled = false;
    clearError();
  }

  function clearFile() {
    state.file = null;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
    els.audioPreview.src = "";
    els.fileInfo.hidden = true;
    els.fileInput.value = "";
    els.transcribeBtn.disabled = true;
  }

  // --- Upload / dropzone ---
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files[0]) setFile(els.fileInput.files[0]);
  });
  ["dragenter", "dragover"].forEach((evt) =>
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
    })
  );
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });
  els.clearFileBtn.addEventListener("click", clearFile);

  // --- Tabs ---
  els.tabBtns.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  // --- Recording ---
  function formatTimer(ms) {
    const totalSec = Math.floor(ms / 1000);
    const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const s = String(totalSec % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  async function startRecording() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.recordedChunks = [];
      const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
      state.mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.mediaRecorder.addEventListener("dataavailable", (e) => {
        if (e.data.size > 0) state.recordedChunks.push(e.data);
      });
      state.mediaRecorder.addEventListener("stop", () => {
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(state.recordedChunks, { type: state.mediaRecorder.mimeType || "audio/webm" });
        // Safari su iPhone registra in mp4/AAC, non in webm
        const ext = blob.type.includes("mp4") ? "m4a" : "webm";
        const file = new File([blob], `registrazione-${Date.now()}.${ext}`, { type: blob.type });
        setFile(file);
      });
      state.mediaRecorder.start();
      state.recordStart = Date.now();
      state.recordTimerInterval = setInterval(() => {
        els.recordTimer.textContent = formatTimer(Date.now() - state.recordStart);
      }, 250);
      els.recordBtn.classList.add("recording");
      els.recordLabel.textContent = "Ferma registrazione";
      clearError();
    } catch (err) {
      showError("Impossibile accedere al microfono: " + err.message);
    }
  }

  function stopRecording() {
    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
    }
    clearInterval(state.recordTimerInterval);
    els.recordBtn.classList.remove("recording");
    els.recordLabel.textContent = "Avvia registrazione";
  }

  els.recordBtn.addEventListener("click", () => {
    if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
      stopRecording();
    } else {
      startRecording();
    }
  });

  // --- Transcription ---
  els.modelSelect.addEventListener("change", updateModelHint);

  function resetResultUI() {
    els.resultWrap.hidden = true;
    els.progressWrap.hidden = true;
    els.progressBar.style.width = "0%";
    els.resultText.value = "";
    els.detectedLang.textContent = "";
    clearError();
  }

  function fullReset() {
    localStorage.removeItem(JOB_KEY);
    clearFile();
    resetResultUI();
    els.resetBtn.hidden = true;
    els.transcribeBtn.hidden = false;
    if (state.pollTimer) clearInterval(state.pollTimer);
    switchTab("upload");
  }
  els.resetBtn.addEventListener("click", fullReset);

  async function submitTranscription() {
    if (!state.file) return;
    clearError();
    resetResultUI();
    els.transcribeBtn.disabled = true;
    els.progressWrap.hidden = false;
    els.progressLabel.textContent = STATUS_LABELS.queued;

    const formData = new FormData();
    formData.append("file", state.file);
    formData.append("model", els.modelSelect.value);
    formData.append("language", els.languageSelect.value);
    formData.append("task", els.taskSelect.value);

    try {
      const res = await fetch("/api/transcribe", { method: "POST", body: formData });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Errore server (${res.status})`);
      }
      const data = await res.json();
      state.jobId = data.job_id;
      localStorage.setItem(JOB_KEY, state.jobId);
      pollJob();
    } catch (err) {
      showError(err.message || "Errore durante l'invio del file");
      els.progressWrap.hidden = true;
      els.transcribeBtn.disabled = false;
    }
  }

  function pollJob() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      let res, job;
      try {
        res = await fetch(`/api/jobs/${state.jobId}`);
        if (res.ok) job = await res.json();
      } catch {
        // iOS interrompe le richieste a schermo bloccato: il server intanto continua
        els.progressLabel.textContent = "Connessione interrotta, riprovo...";
        return;
      }
      try {
        if (!res.ok) throw new Error("Job non trovato");

        els.progressBar.style.width = `${job.progress}%`;
        els.progressLabel.textContent = `${STATUS_LABELS[job.status] || job.status} (${job.progress}%)`;

        if (job.text) {
          els.resultWrap.hidden = false;
          els.resultText.value = job.text;
        }
        if (job.detected_language) {
          const name = LANGUAGE_NAMES[job.detected_language] || job.detected_language;
          els.detectedLang.textContent = `Lingua rilevata: ${name}`;
        }

        if (job.status === "done") {
          clearInterval(state.pollTimer);
          els.progressWrap.hidden = true;
          els.resultWrap.hidden = false;
          els.transcribeBtn.hidden = true;
          els.resetBtn.hidden = false;
          setupDownloadLinks();
        } else if (job.status === "error") {
          clearInterval(state.pollTimer);
          els.progressWrap.hidden = true;
          localStorage.removeItem(JOB_KEY);
          showError(job.error || "Si è verificato un errore durante la trascrizione");
          els.transcribeBtn.disabled = false;
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        localStorage.removeItem(JOB_KEY);
        showError(err.message);
        els.progressWrap.hidden = true;
        els.transcribeBtn.disabled = false;
      }
    }, 1000);
  }

  // Safari può scaricare la pagina durante una trascrizione lunga: alla riapertura si riprende
  async function resumeJob() {
    const jobId = localStorage.getItem(JOB_KEY);
    if (!jobId) return;
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) {
      localStorage.removeItem(JOB_KEY);
      return;
    }
    state.jobId = jobId;
    els.transcribeBtn.hidden = true;
    els.resetBtn.hidden = false;
    els.progressWrap.hidden = false;
    els.progressLabel.textContent = "Riprendo la trascrizione...";
    pollJob();
  }

  function setupDownloadLinks() {
    [
      [els.downloadTxt, "txt"],
      [els.downloadSrt, "srt"],
      [els.downloadVtt, "vtt"],
    ].forEach(([btn, format]) => {
      btn.onclick = () => {
        window.location.href = `/api/jobs/${state.jobId}/download?format=${format}`;
      };
    });
  }

  els.transcribeBtn.addEventListener("click", submitTranscription);

  els.copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.resultText.value);
      const original = els.copyBtn.textContent;
      els.copyBtn.textContent = "✅ Copiato";
      setTimeout(() => (els.copyBtn.textContent = original), 1500);
    } catch {
      els.resultText.select();
      document.execCommand("copy");
    }
  });

  loadMeta().then(resumeJob).catch((err) => showError(err.message));
})();
