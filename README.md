# Resume Score Checker
### Llama-3 · HuggingFace Transformers Pipeline · Flask API · Streamlit

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   Streamlit UI  ──POST──►  Flask API  ──►  Llama-3      │
│   (localhost:8501)         (localhost:5000)  Pipeline   │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
resume_scorer/
├── flask_api/
│   ├── app.py            ← Flask REST API
│   ├── pipeline.py       ← Llama transformer pipeline wrapper
│   └── requirements.txt
│
├── streamlit_app/
│   ├── streamlit_app.py  ← Streamlit frontend
│   └── requirements.txt
│
└── README.md
```

---

## Setup & Run

### Step 1 — Get a Free Groq API Key (Llama-3 hosted)
1. Go to https://console.groq.com
2. Sign up (free) → Create API Key
3. Export it:
```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

> **Why Groq?** Groq hosts `meta-llama/Meta-Llama-3-8B-Instruct` — same weights as running
> Llama locally, but no GPU required. For true local inference, see Local Setup below.

---

### Step 2 — Install & Run Flask API

```bash
cd flask_api
pip install -r requirements.txt
python app.py
```

API runs at → `http://localhost:5000`

Test it:
```bash
curl http://localhost:5000/api/health
```

---

### Step 3 — Install & Run Streamlit App

Open a new terminal:

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run streamlit_app.py
```

App runs at → `http://localhost:8501`

---

## API Reference

### `POST /api/score`
```json
// Request
{
  "resume": "Full resume text...",
  "job_description": "Job description text..."
}

// Response
{
  "overall_score": 82,
  "grade": "A",
  "pipeline_label": "STRONG_MATCH",
  "pipeline_confidence": 0.9134,
  "ats_score": 85,
  "keyword_score": 78,
  "experience_score": 80,
  "skills_score": 88,
  "matched_keywords": ["Python", "Django", "REST API"],
  "missing_keywords": ["Docker", "Kubernetes"],
  "strengths": ["Strong Python backend", "..."],
  "improvements": ["Add Docker experience", "..."],
  "hr_verdict": "Strong candidate with solid backend skills...",
  "processing_time_ms": 1240,
  "model_used": "meta-llama/Meta-Llama-3-8B-Instruct"
}
```

### `GET /api/health`
```json
{ "status": "ok", "model": "meta-llama/...", "pipeline_type": "text-classification" }
```

### `GET /api/model-info`
```json
{ "model_name": "...", "task": "text-classification", "labels": [...] }
```

---

## Local Llama Setup (GPU Required)

To run Llama-3 weights locally instead of Groq API:

```bash
pip install torch transformers accelerate bitsandbytes
```

In `pipeline.py`, replace the Groq client with:

```python
from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto",
    load_in_4bit=True  # 4-bit quantization — runs on 8GB VRAM
)
self.pipe = hf_pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=1024,
    temperature=0.1
)
```

---

## Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| AI Model   | meta-llama/Meta-Llama-3-8B-Instruct     |
| Pipeline   | HuggingFace Transformers (text-classification) |
| Backend    | Flask REST API (Python)                 |
| Frontend   | Streamlit                               |
| Hosting    | Groq API (Llama-3 inference)            |

---

## Resume Portfolio Description

> *"Built a full-stack Resume Score Checker using a Llama-3 Transformer text-classification
> pipeline (HuggingFace). Flask REST API backend exposes scoring endpoints; Streamlit frontend
> provides interactive UI. Outputs ATS score, keyword gap analysis, confidence-weighted
> classification labels (STRONG_MATCH → WEAK_MATCH), and actionable HR feedback."*
