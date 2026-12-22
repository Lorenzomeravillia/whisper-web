"""Decodifica e trascrizione di un singolo file, eseguite in un processo dedicato."""
import itertools
import logging
from pathlib import Path

import av
import numpy as np

logger = logging.getLogger("whisper-web")

SAMPLE_RATE = 16000
CHUNK_SECONDS = 600
CUT_WINDOW_SECONDS = 30


def audio_duration(path: Path) -> float:
    with av.open(str(path), metadata_errors="ignore") as container:
        if container.duration:
            return container.duration / av.time_base
        # Le registrazioni fatte dal browser spesso non dichiarano la durata
        last = 0.0
        for packet in container.demux(container.streams.audio[0]):
            if packet.pts is not None:
                last = float(packet.pts * packet.time_base)
        return last or 1.0


def decode_frames(container):
    frames = container.decode(container.streams.audio[0])
    while True:
        try:
            yield next(frames)
        except StopIteration:
            return
        except av.error.InvalidDataError:
            continue


def quietest_cut(samples: np.ndarray) -> int:
    """Indice del punto più silenzioso nella parte finale, per non tagliare una parola."""
    step = SAMPLE_RATE // 4
    start = len(samples) - CUT_WINDOW_SECONDS * SAMPLE_RATE
    tail = samples[start:]
    blocks = tail[: len(tail) // step * step].reshape(-1, step)
    return start + int(np.argmin((blocks**2).mean(axis=1))) * step + step // 2


def iter_chunks(path: Path):
    """Audio mono 16 kHz a blocchi: due ore decodificate insieme superano i 2 GB di RAM."""
    limit = CHUNK_SECONDS * SAMPLE_RATE
    offset, size, parts = 0, 0, []
    with av.open(str(path), metadata_errors="ignore") as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in itertools.chain(decode_frames(container), [None]):
            if frame is not None:
                frame.pts = None
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray().reshape(-1).astype(np.float32) / 32768.0)
                size += len(parts[-1])
            if size >= limit:
                samples = np.concatenate(parts)
                cut = quietest_cut(samples)
                yield offset / SAMPLE_RATE, samples[:cut]
                offset += cut
                parts = [samples[cut:].copy()]
                size = len(parts[0])
    if size:
        yield offset / SAMPLE_RATE, np.concatenate(parts)


def load_model(model_size: str):
    import ctranslate2
    from faster_whisper import WhisperModel

    device, compute_type = ("cuda", "float16") if ctranslate2.get_cuda_device_count() > 0 else ("cpu", "int8")
    logger.info("Caricamento modello '%s' su %s (%s)", model_size, device, compute_type)
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def work(conn, path: Path, model_size: str, language: str, task: str):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        conn.send({"status": "loading_model"})
        model = load_model(model_size)

        conn.send({"status": "processing"})
        lang_arg = None if language == "auto" else language
        duration = audio_duration(path)
        for offset, samples in iter_chunks(path):
            segments, info = model.transcribe(
                samples,
                language=lang_arg,
                task=task,
                vad_filter=True,
                beam_size=5,
            )
            for seg in segments:
                lang_arg = info.language
                start, end = offset + seg.start, offset + seg.end
                conn.send({
                    "segment": {"start": start, "end": end, "text": seg.text.strip()},
                    "detected_language": info.language,
                    "progress": min(99.0, end / duration * 100),
                })
        conn.send({"progress": 100.0, "status": "done"})
    except (av.error.InvalidDataError, IndexError):
        # IndexError: contenitore valido ma senza traccia audio
        logger.warning("File non decodificabile: %s", path.name)
        conn.send({
            "error": "Il file non contiene audio leggibile. Prova con un file mp3, m4a, wav o mp4.",
            "status": "error",
        })
    except Exception as exc:  # noqa: BLE001
        logger.exception("Trascrizione fallita: %s", path.name)
        conn.send({"error": str(exc), "status": "error"})
