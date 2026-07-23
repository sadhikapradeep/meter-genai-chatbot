<div align="center">

# ⚡ Meter Activity GenAI Chatbot

**A chatbot that reads your smart meter like a utility engineer would.**

Learns household usage patterns, catches billing anomalies, and traces EV
charging sessions straight out of the raw meter stream — then lets you ask
about all of it in plain English.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![Gemini](https://img.shields.io/badge/Gemini-flash--latest-4285F4?style=flat-square&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Deployed on Render](https://img.shields.io/badge/Deployed-Render-46E3B7?style=flat-square&logo=render&logoColor=white)](https://render.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

**[→ Live demo](https://meter-genai-chatbot.onrender.com)** &nbsp;·&nbsp; free-tier hosting, give it ~30s to wake up

</div>

---

### The problem it solves

Utility bills are opaque. A number goes up and nobody can tell you why —
was it the AC, a heat wave, or the EV charging overnight? This project
builds the layer that *can* tell you why: it learns what "normal" looks
like for each household, flags the days that broke the pattern, and
isolates EV charging directly from the electrical signature in the meter
data — no separate EV telemetry required.

## Contents

- [What it actually does](#what-it-actually-does)
- [See it think](#see-it-think)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Run it locally](#run-it-locally)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)

## What it actually does

| | |
|---|---|
| 🧠 **Learns a baseline** | Average kWh by hour-of-day, per household — the "normal" curve everything else is measured against |
| 🚩 **Flags anomalies** | Z-score against the learned baseline surfaces the exact day a bill spiked, and by how much |
| 🔌 **Detects EV sessions** | Finds sustained high-draw blocks in the raw 15-minute meter stream — the same core idea behind real non-intrusive load monitoring (NILM) |
| 💬 **Answers in plain English** | A Gemini agent calls these functions as tools — it never invents a number, it looks it up |
| 📊 **Visual dashboard** | Live gauge, EV stats, flagged days, and an hourly profile chart, alongside the chat |

## See it think

```
> you       why was user_2's bill high in june?

sys         user_2's June bill was high primarily due to heavy EV
            charging activity and a couple of large usage spikes:

            EV energy usage:  726.45 kWh  (~60% of total usage)
            EV charging cost: $116.23     (of $193.77 total)
```

That answer isn't generated — it's the model calling `detect_anomalies` and
`detect_ev_charging_events` against real simulated meter data, then
narrating the result.

## Architecture

```mermaid
flowchart TD
    A[Data simulator<br/>synthetic meter + EV readings] --> B[Analytics & learning layer<br/>baseline profiles, anomaly detection, EV session inference]
    B --> C[LangChain tools<br/>typed wrappers around each analytics function]
    C --> D[Gemini agent<br/>LangGraph create_react_agent]
    D --> E[FastAPI<br/>/api/chat · /api/insights · /api/users]
    E --> F[Dashboard UI<br/>gauge · EV card · anomalies · hourly chart]
```

The agent only ever sees the *outputs* of the analytics layer — it has no
way to hallucinate a kWh figure, because every number in its answer came
from a real function call.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| LLM / agent | Google Gemini (`gemini-flash-latest`) via LangChain + LangGraph | Genuinely free tier, no card required |
| Backend | FastAPI | Fast to build, typed, async-ready |
| Analytics | pandas | Simple, transparent baseline/anomaly math — no black-box ML needed for this scope |
| Frontend | Vanilla HTML/CSS/JS | No build step, deploys as-is inside the same container |
| Deployment | Docker → Render (free tier) | One `Dockerfile`, works anywhere |

## Run it locally

```bash
git clone https://github.com/sadhikapradeep/meter-genai-chatbot.git
cd meter-genai-chatbot

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
python data/generate_data.py
```

Get a free key at **[ai.google.dev](https://ai.google.dev)** (no credit card), then:

```bash
echo "GOOGLE_API_KEY=your-real-key-here" > .env
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000**.

## Deployment

Ships with a `Dockerfile`. Currently deployed on **Render's free tier**:
push to `main`, set `GOOGLE_API_KEY` as an environment variable in the
Render dashboard, and it rebuilds automatically on every push.

## Project structure

```
app/
├─ analytics.py     learning + anomaly + EV detection logic
├─ tools.py         LangChain tool wrappers around analytics.py
├─ chatbot.py        Gemini agent (LangGraph create_react_agent)
└─ main.py          FastAPI app — /api/chat, /api/insights/{user_id}, /api/users
data/
└─ generate_data.py synthetic meter + EV data simulator
static/
└─ index.html       dashboard UI
Dockerfile
requirements.txt
```

## Roadmap

- [ ] Swap the CSV-backed store for a real time-series DB (e.g. TimescaleDB)
- [ ] Replace threshold-based EV detection with a clustering/classifier approach
- [ ] Stream chat responses instead of returning the full answer at once
- [ ] Per-user auth so the agent doesn't need to be told a `user_id` explicitly

---

<div align="center">
<sub>Built as a portfolio project — from an idea, to a working analytics layer, to a deployed GenAI agent.</sub>
</div>
