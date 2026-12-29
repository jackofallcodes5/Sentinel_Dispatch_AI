# Sentinel Dispatch AI

**Real-time, AI-assisted emergency call dispatch console (desktop prototype).**

Sentinel Dispatch AI listens to live emergency call audio, transcribes speech offline with speaker identification, extracts structured incident data using Google Gemini, resolves incident locations onto an interactive map, speaks real-time follow-up prompts to the caller, and logs reports to MySQL — with built-in human-in-the-loop operator takeover.

> **Project note:** This is an **applied AI / AI systems prototype** built by orchestrating pretrained local speech models (Vosk) and LLM APIs (`gemini-2.5-flash`). It is not a custom-trained model and is intended as a prototype/hackathon project rather than a production emergency system.

---

## Architecture

```mermaid
flowchart LR
    Mic["Microphone Audio<br/>(16 kHz Mono PCM)"] --> Audio["audio_stream.py<br/>(sounddevice)"]
    Audio --> Vosk["vosk_handler.py<br/>(Offline ASR + Spk Embeddings)"]
    Audio --> FFT["FFT Pitch Heuristic<br/>(gui_main.py)"]
    Vosk --> Spk["speaker_manager.py<br/>(Cosine Similarity)"]
    Spk --> Hist["Transcript History"]
    FFT --> Hist
    Hist --> Gemini["gemini_analyzer.py<br/>(Gemini 2.5 Flash)"]
    Gemini --> Schema["Structured JSON Triage<br/>+ Spoken Reply"]
    Schema --> TTS["tts_engine.py<br/>(pyttsx3)"]
    Schema --> DB["mysql_logger.py<br/>(MySQL UPSERT)"]
    Schema --> Loc["location_ai.py<br/>(Gemini 2.5 Flash Geocoding)"]
    Loc --> Map["Live Map Pin<br/>(tkintermapview)"]
    Schema --> UI["gui_main.py<br/>(Operations Console UI)"]
    Map --> UI
    Hist --> UI
```

---

## Key Features

- **Offline Real-Time Speech Recognition & Diarization** — Uses bundled local Vosk models (`model/` and `model-spk/`) to transcribe speech and separate speakers via cosine similarity.
- **Dual Parallel Gemini Pipeline**
  - **Incident Extractor** (`gemini_analyzer.py`): Extracts structured JSON fields (category, sub-type, severity, casualties, injuries, weapons/hazards, caller details, location, dispatch flag/reason) and generates a concise spoken `system_reply`.
  - **Location Resolver** (`location_ai.py`): Runs in a separate background thread to convert extracted address text into latitude/longitude coordinates.
- **Operations Console UI** (`gui_main.py`)
  - Dark command-console layout with status pills (**AI Status**, **Operator State**, **Call Timer**, **Session ID**).
  - Interactive live map (`tkintermapview`) that updates when coordinates change without interrupting manual pan/zoom.
  - Grouped triage parameter panel (**Incident**, **Caller**, **Location**, **Risk Assessment**) with severity badges and risk highlighting.
  - Timestamped live transcript console with distinct tags for `SPEAKER`, `AI`, `SYSTEM`, `ALERT`, and `READY`.
  - Structured dispatch alert cards with an active count badge.
- **Human-in-the-Loop Safety** — Automatically triggers **Operator Takeover** (disabling AI speech output) if a location is not resolved within `10s` of first speech, plus a manual **TAKEOVER** button in the header.
- **Voice Feedback** — Speaks AI follow-up questions/confirmations asynchronously via `pyttsx3`.
- **Database Persistence** — Continuously UPSERTs the structured incident payload and conversation history into MySQL (`sentinel_db`).

---

## Quick Start

### 1. System Dependencies (Ubuntu/Debian)

```bash
sudo apt update && sudo apt install -y \
  python3-tk python3-pil.imagetk python3-venv libportaudio2 espeak-ng
```

### 2. Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt google-genai
```

> **Note:** `requirements.txt` currently lists `google-generativeai`, while `gemini_analyzer.py` and `location_ai.py` import the newer `google-genai` SDK (`from google import genai`). Install `google-genai` as shown above.

### 3. Environment Variables

Copy `.env.template` to `.env` (never commit `.env`):

```env
GEMINI_API_KEY="your_gemini_api_key"
GEMINI_API_KEY_2="your_second_key_or_same_key"   # Optional; falls back to GEMINI_API_KEY
DB_HOST="localhost"
DB_USER="root"
DB_PASSWORD="your_mysql_password"
DB_NAME="sentinel_db"
```

### 4. MySQL Setup *(Optional)*

The app runs without MySQL (it logs a connection warning and continues), or you can initialize the schema with:

```bash
mysql -u root -p < database_setup.sql
```

### 5. Run the Application

```bash
python gui_main.py
```

> **Tip:** Use headphones during live demos so the TTS output does not loop back into the microphone.

For more details, see [run.md](run.md) (local setup) and [run_container.md](run_container.md) (Docker/noVNC notes).

---

## Project Structure

| File / Folder | Purpose |
| --- | --- |
| `gui_main.py` | Main Tkinter operations console, polling loop, map widget, threading, and takeover logic |
| `audio_stream.py` | Captures live 16 kHz mono PCM audio chunks via `sounddevice` |
| `vosk_handler.py` | Loads local Vosk ASR and speaker embedding models (auto-downloads if missing) |
| `speaker_manager.py` | Groups speaker embeddings using cosine similarity |
| `gemini_analyzer.py` | Primary Gemini `2.5-flash` extractor returning structured incident JSON and `system_reply` |
| `location_ai.py` | Parallel Gemini `2.5-flash` geocoder converting location text to `(latitude, longitude)` |
| `tts_engine.py` | Background `pyttsx3` text-to-speech queue |
| `mysql_logger.py` | MySQL connector handling UPSERT logging to `emergency_reports` |
| `database_setup.sql` | SQL schema for `sentinel_db.emergency_reports` |
| `model/` & `model-spk/` | Bundled offline Vosk English ASR and speaker models |
| `Dockerfile` | Container definition for running the GUI via Xvfb + noVNC |
| `.env.template` | Template for required environment variables |

---

## Tech Stack

- **Language:** Python 3.12+
- **UI & Mapping:** Tkinter, `ttk`, `tkintermapview`, Pillow
- **Speech & Audio:** Vosk (offline ASR + speaker embeddings), `sounddevice`, NumPy (FFT pitch estimate), `pyttsx3` (offline TTS)
- **Generative AI:** Google Gemini (`gemini-2.5-flash`) via `google-genai`
- **Database:** MySQL (`mysql-connector-python`)

---

## Known Limitations & Roadmap

- **Geocoding verification:** Coordinates are currently estimated by an LLM; pairing with a deterministic geocoder (e.g., Nominatim / Google Maps Geocoding API) would prevent hallucinated locations.
- **Docker entrypoint:** `Dockerfile` references `start.sh` and `curl` (for `HEALTHCHECK`), which are not currently included in the repo.
- **Dependency alignment:** Update `requirements.txt` from `google-generativeai` to `google-genai` and expand `.env.template` to include `DB_*` and `GEMINI_API_KEY_2`.
- **Testing & evaluation:** Add sample-transcript tests, extraction accuracy benchmarks, and end-to-end latency metrics.
- **Git hygiene:** Remove tracked `__pycache__/` bytecode files and ignore them in `.gitignore`.
