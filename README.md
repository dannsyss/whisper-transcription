# Whisper transcription service

Web service for audio transcription: upload a file, Whisper runs in the
background, and the finished text is available for download from the page.

## How it works

- `GET /` — upload form and the list of transcripts.
- `POST /upload` — accepts `.mp3` or `.wav` and puts the file on a queue.
- `GET /files` — JSON with the ready and pending files; the page polls it every
  few seconds.
- `GET /download/<name>` — serves the `.txt`.
- `POST /delete/<name>` — removes a transcript.

Transcription runs in a single background thread: files are processed one at a
time, so the server stays responsive and does not load several models at once.

## Requirements

```bash
pip install -r requirements.txt
```

**ffmpeg must be on `PATH`** — Whisper calls it to decode audio. Without it every
job fails with `FileNotFoundError: ffmpeg`.

```bash
brew install ffmpeg          # macOS
sudo apt install ffmpeg      # Debian / Ubuntu
```

The first run also downloads the model (~1.5 GB for `medium`), which takes time
and disk space.

## Run

```bash
python main.py
```

Then open <http://127.0.0.1:5000>.

Two environment variables control the service:

```bash
WHISPER_MODEL=small PORT=5050 python main.py
```

- `WHISPER_MODEL` — model size: `tiny`, `base`, `small`, `medium`, `large`.
  Default is `medium`.
- `PORT` — HTTP port, default `5000`. On macOS port 5000 is taken by AirPlay
  Receiver, so use another one.

## Structure

```
main.py              Flask app, queue and worker
templates/index.html upload form and file list
static/css/style.css styling
uploads/             uploaded audio (not tracked)
processed/           finished transcripts (not tracked)
```

## Notes

- The recognition language is fixed to Russian (`language="ru"`).
- On CPU the `medium` model handles a minute of audio in roughly 30–60 seconds;
  on a GPU it is faster.
- `uploads/` and `processed/` are created automatically on start.
