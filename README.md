# Elysia — Beyond What Is Said

**Elysia** is an end-to-end customer support call intelligence platform that transcribes audio recordings, attributes speaker turns, runs fine-tuned DistilBERT intent and emotion classifiers, computes an explainable 0–100 call risk score, and generates policy-grounded Gemini reports with clickable transcript and policy citations.

---

## Architecture

```text
Audio Upload (.wav/.mp3/.m4a)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ FastAPI Backend (JWT Auth + Async BackgroundTasks)       │
│                                                          │
│  1. Audio Validation (PyAV) + Transcription              │
│     └─ faster-whisper (small.en, FP16 CUDA / INT8 CPU)   │
│  2. Speaker Attribution (heuristic_v1)                   │
│  3. Per-Turn NLP Inference (PyTorch / DistilBERT)        │
│     ├─ Intent Classifier (27 Bitext classes)             │
│     └─ Emotion Classifier (5 GoEmotions classes)         │
│  4. Explainable Call Risk Engine (0–100)                 │
│     └─ neg_emotion_prob + high-risk intents + escalation │
│  5. Policy RAG (TF-IDF) + Structured Report (Gemini)     │
│     └─ JSON output with segment_id & policy_id citations │
└─────────────────────────┬────────────────────────────────┘
                          │
            ┌─────────────┴─────────────┐
            ▼                           ▼
     PostgreSQL / SQLite         React + Vite Dashboard
     (SQLAlchemy ORM)            (Live Polling + Evidence Jump)
```

---

## Model Evaluation & Engineering Decisions

Designed for a **4 GB VRAM budget (RTX 2050)** with reproducible, inspectable components instead of opaque black-box prompts.

### 1. Intent Classification (`intent_distilbert_v2`)
* **Base Model:** `distilbert-base-uncased` (27 classes, cleaned & deduplicated Bitext dataset)
* **Augmentation:** 60% spoken-style training augmentation to bridge the gap between templated Bitext text and conversational speech
* **Metrics:**
  * Bitext Test Macro-F1: **0.9956**
  * Spoken Dev Macro-F1: **0.741 → 0.789** after augmentation
  * Held-out Spoken Check (20 utterances): **0.850 accuracy / 0.800 macro-F1**

### 2. Emotion Classification (`emotion_go_distilbert`)
* **Base Model:** `distilbert-base-uncased` (5 classes mapped from GoEmotions with class weighting, including an explicit `neutral` class)
* **Test Macro-F1:** **0.7007**
* **Risk Signal:** Aggregates `P(anger) + P(sadness) + P(fear)` per customer turn rather than relying solely on top-1 emotion labels, preventing split probability mass from masking customer frustration.

### 3. Known Limitations & Trade-Offs
* **Diarization:** Uses a deterministic heuristic (`heuristic_v1`) to stay within 4 GB VRAM; isolated in `src/diarization.py` for drop-in replacement with `pyannote`.
* **Retrieval:** Uses TF-IDF (`src/rag.py`) for zero-VRAM deterministic policy retrieval; swappable with dense embeddings (`pgvector`).
* **Lexical Shortcutting:** Short-context classifiers can miss contrast clauses (e.g., *"I loved shopping here before, but I want to delete my account"*). Elysia mitigates this by combining intent + emotion in the risk score and verifying against the full transcript in the Gemini report.

---

## Quick Start

### Environment Variables
Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
JWT_SECRET=a_random_secret_string_at_least_32_characters_long
# Optional: defaults to local SQLite (sqlite:///./data/elysia.db)
# DATABASE_URL=postgresql+psycopg2://elysia:elysia_password@localhost:5432/elysia
```

### Option 1: Docker Compose (PostgreSQL + Backend + Frontend)
```bash
docker compose up --build
```
* Frontend: `http://localhost:5173`
* Backend API / Swagger: `http://localhost:8000/docs`

### Option 2: Local Development (CUDA GPU)
```bash
# Backend
python -m venv .venv312
.\.venv312\Scripts\activate
pip install -r requirements.txt
uvicorn src.api:app --reload

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

### Running Tests
```bash
pytest -v
```
Covers audio validation edge cases (missing file, unsupported extension, 0-byte file, corrupt WAV header) and API authentication / multi-user isolation (**5/5 passing**).