"""Whisper transcription service.

Upload an audio file, queue it for transcription and download the text
result. Transcription runs in a background worker so requests return
immediately.
"""

import logging
import os
import time
from pathlib import Path
from queue import Queue
from threading import Thread

import torch
import whisper
from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
PROCESSED_DIR = BASE_DIR / "processed"
ALLOWED_EXTENSIONS = {"mp3", "wav"}
MODEL_NAME = os.environ.get("WHISPER_MODEL", "medium")
PORT = int(os.environ.get("PORT", "5000"))
POLL_INTERVAL_MS = 5000

UPLOAD_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("whisper")

app = Flask(__name__)

# Files waiting to be transcribed, processed one at a time.
job_queue: Queue[str] = Queue()

# The file currently being transcribed; kept separately because the worker
# pulls it out of the queue before it starts.
in_flight: str | None = None


def allowed_file(filename: str) -> bool:
    """True when the name has one of the accepted audio extensions."""
    if "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def transcribe(filename: str) -> None:
    """Run Whisper on one uploaded file and write the text next to it."""
    source = UPLOAD_DIR / filename
    target = PROCESSED_DIR / f"{filename}.txt"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Transcribing %s on %s", filename, device)

    started = time.monotonic()
    model = whisper.load_model(MODEL_NAME, device=device)
    result = model.transcribe(str(source), language="ru", fp16=False, beam_size=5)
    elapsed = time.monotonic() - started

    target.write_text(result["text"].strip(), encoding="utf-8")
    log.info("Finished %s in %.1f s", filename, elapsed)


def worker() -> None:
    """Consume the queue until a None sentinel arrives."""
    global in_flight
    while True:
        filename = job_queue.get()
        if filename is None:
            job_queue.task_done()
            break
        in_flight = filename
        try:
            transcribe(filename)
        except Exception:
            log.exception("Transcription failed for %s", filename)
        finally:
            in_flight = None
            job_queue.task_done()


def pending_files() -> list[str]:
    """Files still waiting plus the one being transcribed right now."""
    waiting = list(job_queue.queue)
    return ([in_flight] if in_flight else []) + waiting


def list_processed() -> list[str]:
    """Transcript files currently available for download, newest first."""
    files = [p.name for p in PROCESSED_DIR.glob("*.txt")]
    return sorted(files, key=lambda name: (PROCESSED_DIR / name).stat().st_mtime, reverse=True)


@app.get("/")
def index():
    """Upload form plus the list of ready transcripts."""
    return render_template(
        "index.html",
        processed=list_processed(),
        pending=pending_files(),
        model=MODEL_NAME,
        poll_interval=POLL_INTERVAL_MS,
    )


@app.post("/upload")
def upload():
    """Accept one audio file and put it on the queue."""
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return redirect(url_for("index", error="no-file"))

    filename = os.path.basename(uploaded.filename)
    if not allowed_file(filename):
        return redirect(url_for("index", error="bad-extension"))

    uploaded.save(UPLOAD_DIR / filename)
    job_queue.put(filename)
    log.info("Queued %s", filename)
    return redirect(url_for("index"))


@app.get("/files")
def files():
    """JSON list used by the page to refresh the transcript list."""
    return jsonify({"processed": list_processed(), "pending": pending_files()})


@app.get("/download/<path:filename>")
def download(filename: str):
    """Serve a finished transcript as a text file."""
    return send_from_directory(PROCESSED_DIR, filename, as_attachment=True)


@app.post("/delete/<path:filename>")
def delete(filename: str):
    """Remove a transcript from disk."""
    path = PROCESSED_DIR / os.path.basename(filename)
    if not path.exists():
        return jsonify({"ok": False, "error": "not found"}), 404
    path.unlink()
    return jsonify({"ok": True})


def start_worker() -> None:
    thread = Thread(target=worker, daemon=True, name="transcriber")
    thread.start()


if __name__ == "__main__":
    start_worker()
    app.run(host="0.0.0.0", port=PORT, debug=False)
