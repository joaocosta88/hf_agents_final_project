import base64
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

GAIA_API_URL = "https://agents-course-unit4-scoring.hf.space"
DOWNLOAD_DIR = Path(tempfile.gettempdir()) / "gaia_files"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
AUDIO_TYPES = {".mp3", ".wav", ".m4a"}


def attachment_content(task_id, file_name):
    try:
        path = download(task_id, file_name)
    except Exception as e:
        return [{"type": "text", "text": f"The question has an attached file ({file_name}), but downloading it failed: {e}"}]

    note = f"Attached file saved at {path}. You can open it with run_python."
    ext = path.suffix.lower()

    if ext in IMAGE_TYPES:
        source = {"type": "base64", "media_type": IMAGE_TYPES[ext], "data": to_base64(path)}
        return [{"type": "text", "text": note}, {"type": "image", "source": source}]
    if ext == ".pdf":
        source = {"type": "base64", "media_type": "application/pdf", "data": to_base64(path)}
        return [{"type": "text", "text": note}, {"type": "document", "source": source}]

    if ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)
        body = "\n\n".join(f"Sheet '{name}':\n{df.to_string()}" for name, df in sheets.items())
    elif ext == ".csv":
        body = pd.read_csv(path).to_string()
    elif ext in AUDIO_TYPES:
        body = "Transcript of the audio (automatic, may have small errors):\n" + transcribe(path)
    else:
        body = path.read_text(errors="replace")
    return [{"type": "text", "text": f"{note}\n\n{body}"}]


def download(task_id, file_name):
    path = DOWNLOAD_DIR / task_id / file_name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(f"{GAIA_API_URL}/files/{task_id}", timeout=60)
    if response.ok:
        path.write_bytes(response.content)
    else:
        # course server 404s a lot, fall back to the GAIA dataset on the hub.
        # it's gated, HF_TOKEN needs to have accepted the terms
        cached = hf_hub_download("gaia-benchmark/GAIA", f"2023/validation/{file_name}",
                                 repo_type="dataset", token=os.getenv("HF_TOKEN"))
        shutil.copy(cached, path)
    return path


def transcribe(path):
    from faster_whisper import WhisperModel  # slow import

    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(path))
    return " ".join(s.text.strip() for s in segments)


def to_base64(path):
    return base64.standard_b64encode(path.read_bytes()).decode()
