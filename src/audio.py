import glob
import os
import site
import time
from pathlib import Path
import torch

for _sp in site.getsitepackages():
    for _bin in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
        os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")

import av
from faster_whisper import WhisperModel



ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}
MAX_FILE_SIZE_MB = 25
MAX_DURATION_SEC = 900

_model = None



def get_whisper_model(model_size: str = "small.en") -> WhisperModel:
    global _model
    if _model is None:
        if torch.cuda.is_available():
            _model = WhisperModel(model_size, device="cuda", compute_type="float16")
        else:
            _model = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _model

def validate_audio(file_path: str) -> dict:
    """Validate extension, size, decodability, and duration before inference."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported format '{ext}'. Allwed {sorted(ALLOWED_EXTENSIONS)}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise ValueError("Audio file is empty (0 bytes).")
    size_mb = size_bytes/(1024*1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File too large ({size_mb:.2f} MB). Max is {MAX_FILE_SIZE_MB}")
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("No audio stream found in file.")
            duration_sec = float(container.duration / av.time_base) if container.duration else 0.0
    except av.FFmpegError as e:
        raise ValueError(f"COrrupt or unreadeable audio file: {e}") from e

    if duration_sec <= 0:
        raise ValueError("Audio duration is 0 seconds.")
    if duration_sec > MAX_DURATION_SEC:
        raise ValueError(f"Audio too long ({duration_sec:.1f}s). Max is {MAX_DURATION_SEC}s.")

    return {
        "file_name": path.name,
        "format": ext,
        "size_mb": round(size_mb, 3),
        "duration_sec": round(duration_sec, 2),
    }

def transcribe_audio(file_path: str, model_size: str = "small.en") -> dict:
    """Validate and transcribe an audio file with timestamps."""
    meta = validate_audio(file_path)
    model = get_whisper_model(model_size)

    t0 = time.perf_counter()
    segments_gen, info = model.transcribe(
        str(file_path),
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments = []
    for idx, seg in enumerate(segments_gen):
        text = seg.text.strip()
        if not text:
            continue
        segments.append({
            "segment_id": idx,
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": text,
        })

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "metadata": meta,
        "language": info.language,
        "inference_time_sec": elapsed,
        "segments": segments,
    }


if __name__ == "__main__":
    result = transcribe_audio("data/sample_call.wav")
    print("Metadata:", result["metadata"])
    print(f"Inference time: {result['inference_time_sec']}s")
    for s in result["segments"]:
        print(f"[{s['start']:5.2f}s -> {s['end']:5.2f}s] {s['text']}")