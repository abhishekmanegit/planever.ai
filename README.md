<div align="center">

# Planever.ai

### Plan the journey. From temple streets to the last mile.

A local-first India trip planning platform that compares trains, buses, autos, cabs, and walking legs to build clear, ranked door-to-door routes.

![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-6-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Local First](https://img.shields.io/badge/Local--First-Route%20Engine-0F766E?style=for-the-badge)

</div>

---

## 🌟 About The Project

Planever.ai is an India-focused trip planner for comparing multi-modal routes in plain language.

Enter an origin and destination, or describe the trip naturally:

> “cheapest family route from Hatkangale to Tirupati avoiding buses”

Planever.ai turns that request into structured route constraints, searches a curated local route graph, and returns ranked alternatives with journey timelines, fares, durations, changes, confidence levels, and honest warnings.

The project was built around a simple idea:

> Planning a trip in India should not require jumping between five apps to compare a train, a bus, and the last-mile auto.

The route engine runs locally. No external LLM, paid inference API, or API key is required for route planning. The assistant experience is dedicated to trip planning only: natural-language requests become route constraints, not general chat.

---

## ✨ Features

- 🧭 **Door-to-door India route planning** across trains, buses, autos, cabs, and walking legs
- 💬 **Smart trip queries** — parse natural language such as “fastest route from Pune to Tirupati via Hubballi”
- 🚉 **Multi-leg alternatives** with duration, fare, transfers, distance, frequency, and service details
- ⚡ **Preference-aware ranking** — Fastest, Cheapest, Fewest changes, and Comfortable
- 👨‍👩‍👧 **Traveler profiles** — Regular, Family, Senior, and Budget
- 🚫 **Avoid-mode filters** — skip buses, trains, autos, or cabs
- 📍 **Place autocomplete** for supported stops, plus OpenStreetMap-powered village and city search
- 📌 **Use current location** to snap to the nearest supported stop
- 🧠 **Explainable results** — “Why it was ranked here”, highlights, warnings, confidence, and provenance
- 🗺 **Journey timeline** with per-leg mode, service, time, fare, distance, frequency, and notes
- 📋 **Copy plan** as plain text
- 👍 **Route feedback loop** — “Worked well” / “Not ideal” stored for local ranker training
- 🧪 **Source freshness checks** and validated licensed export overlays
- 🌗 **Dark and light themes** with a responsive, animated heritage-inspired UI
- 🔒 **Local-first routing** with no external LLM calls and no API keys

---

## 🛠 Tech Stack

### Frontend

- React 18
- Vite 6
- Plain CSS with custom-property design tokens
- Fetch API
- Lucide-style SVG icons

### Backend

- FastAPI
- Uvicorn
- Pydantic
- Python 3.12
- Deterministic trip intent parser and route planner

### Routing & Data

- Curated India route graph (`data/routes/`)
- Source registry with licenses and provenance
- NumPy-based local pairwise route ranker
- Append-only route feedback log
- OpenStreetMap / Photon for optional global place search

### Tooling

- pytest
- Git & GitHub
- Postman / curl

---

## 🏗 Project Architecture

```text
Frontend (React + Vite)
        ↓
REST API Communication
        ↓
FastAPI Backend
   ├── Natural-language trip intent parser
   ├── Local route graph + multi-leg planner
   ├── Explainable ranking + optional learned ranker
   ├── Route feedback store
   ├── Source freshness + licensed overlay checks
   └── Place suggestions (curated network + OpenStreetMap)
        ↓
data/routes + data/ranker
```

The trip planner is deterministic and graph-based, so the same inputs produce repeatable, explainable plans. OpenStreetMap search is only used to resolve general villages, towns, or landmarks to the nearest supported stop.

---

## 📂 Project Structure

```text
planever.ai/
│
├── backend/
│   ├── app.py                 # FastAPI routes, CORS, static frontend serving
│   ├── schemas.py             # Request/response models
│   ├── trip_planner.py        # Multi-leg route search and ranking
│   ├── trip_intent.py         # Natural-language trip query parser
│   ├── route_graph.py         # Loads the compiled route graph
│   ├── route_feedback.py      # Append-only route feedback store
│   ├── ranker.py              # Local route ranker features and scoring
│   ├── route_sources.py       # Source registry + freshness cache
│   ├── route_overlays.py      # Licensed local export validation + merge
│   ├── place_search.py        # Curated place autocomplete / nearest stop
│   └── photon_geocoder.py     # OpenStreetMap/Photon global place search
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # App shell, navigation, themes
│   │   ├── api.js             # Backend API client
│   │   ├── main.jsx
│   │   ├── home.css
│   │   ├── styles.css
│   │   ├── design-refresh.css
│   │   ├── splash.css
│   │   └── components/
│   │       ├── HomePage.jsx
│   │       ├── TripPlanner.jsx
│   │       ├── PlaceAutocomplete.jsx
│   │       ├── SplashScreen.jsx
│   │       ├── BrandMark.jsx
│   │       └── Icons.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── data/
│   ├── routes/
│   │   ├── sources.json       # Provenance, licenses, freshness rules
│   │   ├── places.json        # Places, aliases, coordinates, source ids
│   │   ├── edges.json         # Source edges with mode, time, fare, confidence
│   │   └── graph.json         # Compiled route graph
│   └── ranker/
│       └── weights.json       # Locally trained route ranker weights
│
├── scripts/
│   ├── build_route_graph.py   # Validate/compile the route graph
│   ├── train_route_ranker.py  # Train the local pairwise ranker
│   ├── check_route_sources.py # Cached source reachability checks
│   └── check_route_overlays.py# Validate licensed local overlays
│
├── tests/
├── start.sh                   # Starts backend + frontend together
├── requirements.txt
└── README.md
```

---

## 🔌 API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status |
| `POST` | `/plan_trip` | Build ranked route alternatives |
| `GET` | `/place_suggestions` | Autocomplete supported stops |
| `GET` | `/geocode_suggestions` | Search villages/cities via OpenStreetMap |
| `GET` | `/nearby_places` | Find nearest supported stops to coordinates |
| `POST` | `/route_feedback` | Save feedback for a selected route |
| `GET` | `/route_feedback/stats` | Feedback counts by outcome/rating |
| `GET` | `/route_sources/status` | Cached source freshness summary |
| `GET` | `/route_overlays/status` | Local licensed overlay summary |

### Plan a trip

```bash
curl -s -X POST http://localhost:8000/plan_trip \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "cheapest family route from Hatkangale to Tirupati avoiding buses"
  }'
```

You can also use structured fields:

```bash
curl -s -X POST http://localhost:8000/plan_trip \
  -H 'Content-Type: application/json' \
  -d '{
    "origin": "Hatkangale",
    "destination": "Tirupati",
    "preference": "fastest",
    "traveler_profile": "family",
    "avoid_modes": ["bus"],
    "limit": 4
  }'
```

Supported request options:

| Field | Values |
| --- | --- |
| `origin`, `destination` | Place names from the supported network |
| `query` | Natural-language trip request |
| `preference` | `fastest`, `cheapest`, `least_transfers`, `comfortable` |
| `traveler_profile` | `regular`, `family`, `senior`, `budget` |
| `avoid_modes` | `train`, `bus`, `auto`, `cab`, `walk` |
| `require_modes` | Modes that must appear in the route |
| `via` | Intermediate stops that must be visited |
| `limit` | Number of alternatives (1–6) |

Errors are returned as JSON: `{ "detail": "..." }`.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/abhishekmanegit/planever.ai.git
cd planever.ai
```

### 2️⃣ Backend Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3️⃣ Frontend Setup

```bash
cd frontend
npm install
cd ..
```

### 4️⃣ Run Everything With One Command

```bash
./start.sh
```

This starts:

- Backend → `http://localhost:8000`
- Frontend → `http://localhost:5173`

Open `http://localhost:5173` in your browser. Press `Ctrl+C` to stop both services.

On Windows/WSL systems where Node is installed on Windows, `start.sh` automatically finds the Windows Node binary while keeping npm commands inside the frontend directory.

### Manual Run

Backend:

```bash
.venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Frontend:

```bash
cd frontend
npm run dev
```

API docs: `http://localhost:8000/docs`

### Production Build

```bash
cd frontend
npm run build
cd ..
.venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

---

## 🧭 Route Data & Setup

Rebuild and validate the compiled route graph after editing `data/routes/`:

```bash
python scripts/build_route_graph.py
python scripts/build_route_graph.py --check
```

Check route source freshness:

```bash
python scripts/check_route_sources.py
```

Optional licensed overlays:

```bash
python scripts/check_route_overlays.py
```

Train the local route ranker from stored feedback and policy demonstrations:

```bash
python scripts/train_route_ranker.py
```

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ABHIAI_RANKER_ENABLED` | off | Enable the learned ranker (`1` to enable) |
| `ABHIAI_RANKER_PATH` | `data/ranker/weights.json` | Ranker weights file |
| `ABHIAI_ROUTE_FEEDBACK` | `~/.abhiai/feedback/routes.jsonl` | Feedback log path |
| `ABHIAI_ROUTE_SOURCES_STATUS` | `~/.abhiai/route_sources/status.json` | Source freshness cache |
| `ABHIAI_ROUTE_OVERLAY_DIR` | `~/.abhiai/route_sources/overlays` | Licensed overlay directory |
| `VITE_API_BASE` | same-origin | Frontend API base override |

---

## 🧪 Tests

```bash
.venv/bin/python -m pytest
```

---

## ⚠️ Disclaimer

Route timings and fares are indicative estimates compiled from public references and curated data. They are not live schedules. Confirm train and bus timings, availability, and local travel conditions before starting a journey.

---

## 🚀 Future Improvements

- Live train and bus schedule providers with explicit user consent
- Richer village and landmark coverage across India
- Import UI for licensed local timetable overlays
- Saved trips and shareable plan links
- More detailed accessibility and senior-friendly transfer guidance
- Multi-day itinerary planning with halts and sightseeing
- Better offline caching for global place search

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to your branch
5. Open a Pull Request

---

## 👨‍💻 Author

**Abhishek**

- GitHub: [https://github.com/abhishekmanegit](https://github.com/abhishekmanegit)
- Project Repository: [https://github.com/abhishekmanegit/planever.ai](https://github.com/abhishekmanegit/planever.ai)
