"""Whisper Web - interfaccia web per la trascrizione audio con faster-whisper."""
import asyncio
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import av
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("whisper-web")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_BYTES = 300 * 1024 * 1024  # 300 MB
JOB_TTL_SECONDS = 60 * 60  # 1 ora

MODELS = {
    "tiny": {"label": "Tiny", "size": "~75 MB", "desc": "Velocissimo, precisione bassa"},
    "base": {"label": "Base", "size": "~145 MB", "desc": "Veloce, precisione discreta"},
    "small": {"label": "Small", "size": "~480 MB", "desc": "Buon compromesso velocità/precisione (consigliato)"},
    "medium": {"label": "Medium", "size": "~1.5 GB", "desc": "Alta precisione, più lento"},
    "large-v3": {"label": "Large v3", "size": "~3 GB", "desc": "Massima precisione, richiede più risorse"},
}

_enabled = os.environ.get("WHISPER_MODELS")
if _enabled:
    _wanted = [m.strip() for m in _enabled.split(",") if m.strip()]
    MODELS = {k: v for k, v in MODELS.items() if k in _wanted}

LANGUAGES = [
    ("auto", "Rilevamento automatico"),
    ("it", "Italiano"),
    ("en", "Inglese"),
    ("fr", "Francese"),
    ("de", "Tedesco"),
    ("es", "Spagnolo"),
    ("pt", "Portoghese"),
    ("nl", "Olandese"),
    ("ru", "Russo"),
    ("zh", "Cinese"),
    ("ja", "Giapponese"),
    ("ko", "Coreano"),
    ("ar", "Arabo"),
    ("hi", "Hindi"),
    ("pl", "Polacco"),
    ("tr", "Turco"),
    ("sv", "Svedese"),
    ("uk", "Ucraino"),
    ("el", "Greco"),
    ("cs", "Ceco"),
    ("ro", "Rumeno"),
]
VALID_LANGUAGE_CODES = {code for code, _ in LANGUAGES}

app = FastAPI(title="Whisper Web")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_executor = ThreadPoolExecutor(max_workers=1)
_model_cache = {}
_model_lock = threading.Lock()


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued, loading_model, processing, done, error
    progress: float = 0.0
    language: Optional[str] = None
    detected_language: Optional[str] = None
    text: str = ""
    segments: list = field(default_factory=list)
    error: Optional[str] = None
    file_path: Optional[Path] = None
    created_at: float = field(default_factory=time.time)


jobs: dict = {}
jobs_lock = threading.Lock()


def _cleanup_old_jobs():
    cutoff = time.time() - JOB_TTL_SECONDS
    with jobs_lock:
        stale = [jid for jid, j in jobs.items() if j.created_at < cutoff]
        for jid in stale:
            jobs.pop(jid, None)


def get_model(model_size: str):
    with _model_lock:
        if model_size not in _model_cache:
            from faster_whisper import WhisperModel

            device, compute_type = "cpu", "int8"
            try:
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    device, compute_type = "cuda", "float16"
            except Exception:
                pass
            # Un solo modello in memoria alla volta: sui server piccoli la RAM è il limite
            _model_cache.clear()
            logger.info("Caricamento modello '%s' su %s (%s)", model_size, device, compute_type)
            _model_cache[model_size] = WhisperModel(model_size, device=device, compute_type=compute_type)
        return _model_cache[model_size]


def run_transcription(job_id: str, model_size: str, language: Optional[str], task: str):
    job = jobs[job_id]
    try:
        job.status = "loading_model"
        model = get_model(model_size)

        job.status = "processing"
        lang_arg = None if language in (None, "auto", "") else language

        segments_gen, info = model.transcribe(
            str(job.file_path),
            language=lang_arg,
            task=task,
            vad_filter=True,
            beam_size=5,
        )
        job.detected_language = info.language
        duration = info.duration or 1.0

        text_parts = []
        for seg in segments_gen:
            cleaned = seg.text.strip()
            text_parts.append(cleaned)
            job.segments.append({"start": seg.start, "end": seg.end, "text": cleaned})
            job.text = " ".join(text_parts).strip()
            job.progress = min(99.0, (seg.end / duration) * 100)

        job.progress = 100.0
        job.status = "done"
    except (av.error.InvalidDataError, IndexError):
        # IndexError: contenitore valido ma senza traccia audio
        logger.warning("File non decodificabile per il job %s", job_id)
        job.status = "error"
        job.error = "Il file non contiene audio leggibile. Prova con un file mp3, m4a, wav o mp4."
    except Exception as exc:  # noqa: BLE001
        logger.exception("Trascrizione fallita per il job %s", job_id)
        job.status = "error"
        job.error = str(exc)
    finally:
        try:
            if job.file_path and job.file_path.exists():
                job.file_path.unlink()
        except Exception:
            pass


@app.get("/api/models")
def list_models():
    return {"models": MODELS, "languages": LANGUAGES}


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("small"),
    language: str = Form("it"),
    task: str = Form("transcribe"),
):
    _cleanup_old_jobs()

    if model not in MODELS:
        raise HTTPException(400, f"Modello non valido: {model}")
    if language not in VALID_LANGUAGE_CODES:
        raise HTTPException(400, f"Lingua non valida: {language}")
    if task not in ("transcribe", "translate"):
        raise HTTPException(400, "Task non valido")

    job_id = uuid.uuid4().hex
    suffix = Path(file.filename or "audio").suffix or ".audio"
    dest_path = UPLOAD_DIR / f"{job_id}{suffix}"

    size = 0
    try:
        with dest_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "File troppo grande (limite 300 MB)")
                out.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if size == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(400, "File vuoto")

    job = Job(id=job_id, language=language, file_path=dest_path)
    with jobs_lock:
        jobs[job_id] = job

    loop = asyncio.get_running_loop()
    loop.run_in_executor(_executor, run_transcription, job_id, model, language, task)

    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job non trovato")
    return {
        "id": job.id,
        "status": job.status,
        "progress": round(job.progress, 1),
        "language": job.language,
        "detected_language": job.detected_language,
        "text": job.text,
        "error": job.error,
    }


def _format_timestamp(seconds: float, comma: bool) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    sep = "," if comma else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@app.get("/api/jobs/{job_id}/download")
def download_job(job_id: str, format: str = "txt"):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job non trovato")
    if job.status != "done":
        raise HTTPException(409, "Trascrizione non ancora completata")

    if format == "txt":
        content = job.text
        media_type = "text/plain"
    elif format == "srt":
        lines = []
        for i, seg in enumerate(job.segments, 1):
            lines.append(str(i))
            lines.append(f"{_format_timestamp(seg['start'], True)} --> {_format_timestamp(seg['end'], True)}")
            lines.append(seg["text"])
            lines.append("")
        content = "\n".join(lines)
        media_type = "text/plain"
    elif format == "vtt":
        lines = ["WEBVTT", ""]
        for seg in job.segments:
            lines.append(f"{_format_timestamp(seg['start'], False)} --> {_format_timestamp(seg['end'], False)}")
            lines.append(seg["text"])
            lines.append("")
        content = "\n".join(lines)
        media_type = "text/vtt"
    else:
        raise HTTPException(400, "Formato non valido (usa txt, srt o vtt)")

    headers = {"Content-Disposition": f'attachment; filename="trascrizione-{job_id}.{format}"'}
    return PlainTextResponse(content, media_type=media_type, headers=headers)


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
