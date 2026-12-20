---
name: abhiai-code
description: Use when implementing or fixing features in AbhiAI, including React/Vite frontend work, FastAPI endpoints, the local model service, trip planner and route data, scripts, or pytest coverage. Encodes repository layout, commands, conventions, and safety rules.
---

# AbhiAI Coding

This is the implementation loop for this repository. Read the relevant code first; make the smallest coherent change; run the real checks; report exact results.

Use the `abhiai-design` skill for visual/theme work and `abhiai-qa` for browser and API verification.

## Repository map

- `frontend/src/App.jsx` — app shell, chat state, theme, sidebar, localStorage.
- `frontend/src/api.js` — every backend HTTP call; add new endpoints here.
- `frontend/src/components/` — `TripPlanner`, `PlaceAutocomplete`, `MarkdownMessage`, `CodeBlock`, `Icons`.
- `frontend/src/styles.css` then `frontend/src/design-refresh.css` — plain CSS; the second file loads last.
- `backend/app.py` — `create_app()`, API routes, CORS, gzip, static mount.
- `backend/schemas.py` — Pydantic request/response models with validation.
- `backend/service.py` — local model loading, intent routing, chat orchestration.
- `backend/trip_planner.py`, `trip_intent.py`, `route_graph.py` — deterministic route planning.
- `backend/route_*.py`, `backend/ranker.py` — feedback, overlays, freshness, ranking.
- `backend/math_replies.py`, `common_replies.py`, `scope.py`, `retrieval.py` — deterministic and grounded paths before generation.
- `tests/` — pytest suite; `tests/test_backend.py` shows the FastAPI test pattern.
- `data/routes/` — source graph, places, edges, compiled graph.
- `configs/`, `training/`, `scripts/` — model and data tooling; change only when the task is model/data related.
- `frontend/dist/` — generated build output. Never edit by hand; rebuild.

## Commands

Run backend commands from the repository root:

```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
.venv/bin/python -m pytest
.venv/bin/python -m pytest tests/test_backend.py -q
python scripts/build_route_graph.py --check
python scripts/check_route_overlays.py
```

Run frontend commands from `frontend/`. WSL has no Node; use Windows Node:

```bash
cmd.exe /c npm run dev
cmd.exe /c npm run build
```

Health checks:

```bash
curl -s http://127.0.0.1:8000/health
curl.exe -s -o /dev/null -w "%{http_code}\n" http://localhost:5173/
curl.exe -s http://localhost:5173/api/health
```

There is no frontend lint script and no frontend unit-test runner. The build and a real browser pass are the gates. Do not claim lint passed if no lint was run.

## Frontend conventions

- React 18 function components and hooks; plain JSX, no TypeScript, no router or state library.
- Keep HTTP in `src/api.js`. Reuse its `request()` error handling so FastAPI `detail` reaches the UI.
- In development, `VITE_API_BASE` defaults to `/api` and Vite rewrites it to the backend. Production uses same-origin requests.
- Use the guarded `safeGetItem`/`safeSetItem` helpers for storage. Preserve the existing keys: `abhiai-theme`, `abhiai-chats-v1`, `abhiai-active-chat-v1`, `abhiai-sidebar-collapsed-v1`.
- Theme is applied via `document.documentElement.dataset.theme`; keep the `<meta name="theme-color">` value in sync.
- CSS is plain and token-driven. Add overrides in `design-refresh.css`; verify the responsive and reduced-motion/media blocks at the end still win.
- Preserve keyboard focus, labels, 44×44px touch targets, live-region announcements, and reduced-motion behavior.
- Use `copyText()` rather than calling `navigator.clipboard` directly.
- Do not add comments to code.

## Backend conventions

- Build the app through `create_app(service=...)` so tests can inject a fake service. Keep `app = create_app()` at module level.
- Add request/response types in `schemas.py` with bounds and patterns; declare `response_model` on routes.
- Raise `HTTPException(status_code=400, detail=...)` for user input errors. Missing model state is `503` through `get_service`.
- Preserve camelCase response fields the frontend already consumes; use Pydantic aliases where Python naming differs, as in `TripLeg.from_`.
- Keep the project local-first: no external LLM calls, no pretrained LLM weights, no hidden API keys. Search is extractive; deterministic paths run before generation.
- Route planning is deterministic and data-backed. Do not answer travel facts from the language model.
- Persist user data append-only under `~/.abhiai` (or the documented `ABHIAI_*` override) and never log secrets or full private payloads.
- The backend serves `frontend/dist` when present: `/` is no-cache, `/assets/*` is immutable. Rebuild the frontend after UI changes.
- Use `ABHIAI_*` environment variables for runtime overrides; document new ones in the README when they become user-facing.

## Testing

- Backend tests use `TestClient(create_app(service=FakeService()))`; no live model or network is required.
- Isolate state with `tmp_path` and `monkeypatch.setenv(...)`, especially feedback, overlays, source status, and checkpoints.
- Add a focused test for every new API contract or routing rule. Run the targeted file first, then the full suite.
- Frontend changes need a production build and a rendered browser check. Use `abhiai-qa` for the screenshot and interaction matrix.
- Model or training claims need measured evaluation output, not one generated sample.

## Workflow

1. Read the files that own the behavior; check existing tests and data contracts.
2. State the intended change and any API/data impact before editing.
3. Implement the smallest coherent pass; do not refactor unrelated code.
4. Run the relevant pytest file, then the full suite; run the frontend build for UI changes.
5. For visual changes, capture light/dark desktop and mobile screenshots and verify focus, overflow, and reduced motion.
6. Report commands, results, and any check that could not be run.

## Guardrails

- Never commit, amend, push, or create a PR unless explicitly asked.
- Do not add a dependency until you confirm it is absent and genuinely needed; update `requirements.txt` or `package.json` deliberately.
- Do not edit generated checkpoints, tokenized bins, `frontend/dist`, or `node_modules`.
- Do not weaken validation, provenance, or honesty/refusal behavior to make a demo look better.
- Ask before destructive data, checkpoint, schema, or large refactor changes.
- Stop and ask if the request conflicts with the local-first or deterministic-routing architecture.
