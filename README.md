<div align="center">

<img src="public/assets/logo-full.png" width="240" alt="Surfin' logo">

# Surfin'

**Notice the dip before it becomes a slump.**
Personal-baseline emotional drift detection from journal text, with NLP, a transformer research engine and explainable output.

![Python](https://img.shields.io/badge/python-3.10+-3b82f6) ![NLP](https://img.shields.io/badge/NLP-emotion%20classification-14b8a6) ![Transformer](https://img.shields.io/badge/model-DistilRoBERTa-6366f1) ![Privacy](https://img.shields.io/badge/data-stays%20in%20browser-0c8678) ![Deploy](https://img.shields.io/badge/deploy-Vercel-000) ![Visitors](https://visitor-badge.laobi.icu/badge?page_id=adithedev.Surfin)

</div>

## Why

Mood apps score today. Surfin' asks a better question: *is today different from **your** normal?* It learns your own emotional baseline from journal entries and flags sustained drift, and shows which words drove every result.

## By the numbers

| | |
|---|---|
| Emotion classes per entry | **7** (joy, sadness, anger, fear, disgust, surprise, neutral) |
| Research model | **DistilRoBERTa**, 6 layers, ~82M parameters |
| Drift signals fused (research engine) | **5** |
| Drift levels | **4** (normal / watch or mild / moderate or elevated / severe or high) |
| Crisis detection | **2 layers**: pattern gate + model-score integration |
| Server-side journal storage | **0** (stateless API, history in `localStorage`) |
| Demo journey | **19 entries**; first dip (entry 7 → 8, valence +0.93 → −0.36) flagged immediately |

## Results (research engine, 19-entry demo journal)

![Emotional journey](docs/emotional_journey.png)
![Emotion distribution](docs/emotion_distribution.png)

> **Known limit:** the prototype's EWMA baseline kept adapting to sustained low mood, so drift fell back to *normal* after entry 11 while valence stayed near −0.9. The live engine freezes a median/MAD baseline on the first 7 entries to avoid this.

## Architecture

```mermaid
flowchart LR
  A[Journal text] --> B[Emotion model<br/>7-class probabilities]
  B --> C[Valence -1..+1]
  C --> D[Personal baseline<br/>median + MAD]
  D --> E[Drift score<br/>EWMA z · CUSUM · slope · streak]
  B --> F[Safety gate<br/>negation-aware crisis detection]
  E --> F
  E --> G[Explainable UI<br/>token-level reasons]
  F --> G
```

## Two engines

| | Research engine (`research/`) | Live engine (`api/surfin_ml.py`) |
|---|---|---|
| Emotion model | DistilRoBERTa transformer (Hugging Face) | Explainable lexicon model with negation, intensifiers, emoji, Hinglish |
| Drift signals | valence, negative ratio, moving average, dominant emotion, negative streak | EWMA z-score, CUSUM, trend slope, low-mood streak |
| Baseline | EWMA | frozen median + MAD |
| Dependencies | PyTorch + transformers | Flask only |
| Best for | experiments, figures | free serverless demo, mobile app |

## Safety

Negation-aware crisis detection (`"I would never kill myself"` does not fire; `"my knee hurt"` does not fire) routes to India helplines: Tele-MANAS 14416, iCall 9152987821, emergency 112. Surfin' is a wellbeing-awareness project and **not** a medical or diagnostic tool.

## Run locally

```bash
pip install -r requirements.txt
python app.py              # web demo http://localhost:5000 · mobile app /phone
pip install pytest && pytest
# research engine (optional, needs PyTorch)
pip install -r research/requirements.txt
```
Place `emotion_classifier.py`, `baseline_modeler.py`, `drift_detector.py` and `crisis_detector.py` in `research/models/`.

## Deploy

Push to GitHub → Vercel → **Add New Project** → Deploy. No settings needed.

## API

`GET /api/health` · `POST /api/analyze` · `POST /api/chat` · `POST /api/insights` · `GET /api/sample`

## Roadmap

- [ ] Benchmark the emotion model on a public dataset (GoEmotions) and publish real accuracy and F1
- [ ] Swap the live engine's classifier for a quantised transformer
- [ ] Clinician-reviewed crisis phrase list

Built by [Adi](https://adi-thedev-portfolio.vercel.app) · [GitHub](https://github.com/adithedev) · [LinkedIn](https://www.linkedin.com/in/adi-thedev/)
