---
name: abhiai-qa
description: Use when verifying AbhiAI frontend or backend changes, especially design refreshes, responsive layout, route-planner and chat flows, theme switching, accessibility, or before claiming work is done. Runs build, API health, browser screenshots, and interaction checks.
license: Apache-2.0
---

# AbhiAI QA

Adapted from Anthropic's `webapp-testing` skill (Apache-2.0), rewritten for this repository. See `../licenses/APACHE-2.0.txt` and `../NOTICE.md`.

## Environment

- Frontend: Vite at `http://localhost:5173`.
- Backend: FastAPI at `http://127.0.0.1:8000`; Vite proxies `/api`.
- Chat and planning use the local model; health is exposed at `/api/health`.
- WSL may not have `node` on `PATH`. Use Windows Node from the `frontend` directory:
  `cmd.exe /c npm run build` and `cmd.exe /c npm run dev`.
- Do not rely on a temporary Chrome profile or screenshot script as a permanent test. Move repeatable checks into the repository when they stabilize.

## Baseline checks

Run from `frontend` unless noted:

```bash
curl.exe -s -o /dev/null -w "frontend %{http_code}\n" http://localhost:5173/
curl.exe -s http://localhost:5173/api/health
cmd.exe /c npm run build
```

A healthy API response includes `"status":"ok"` and `"model_loaded":true`. If the frontend or backend is down, start it with the project’s documented command before testing.

## Browser workflow

1. Reuse running servers if possible.
2. Wait for the app shell and the first interactive content. For this app, wait for `.app-shell` and either `.planner-samples` or `.composer`.
3. Take a screenshot before interacting. Inspect the rendered DOM instead of guessing selectors.
4. Perform the smallest user journey that covers the change.
5. Capture console errors and failed network requests.
6. Verify at the end, not just the beginning.

Playwright is preferred for new tests:

```python
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.goto("http://localhost:5173")
    page.wait_for_load_state("networkidle")
    page.wait_for_selector(".app-shell")
    page.screenshot(path="/tmp/abhiai-home.png", full_page=True)
    browser.close()
```

If Playwright is unavailable, use Chrome DevTools Protocol or an existing browser automation harness. Always wait for the dynamic app before inspecting selectors.

## Test matrix

Run the relevant rows, not necessarily all of them for a one-line CSS change.

| Area | Check |
| --- | --- |
| Build | `npm run build` completes with no errors. |
| Health | Frontend returns 200; `/api/health` returns `status: ok`. |
| Planner | Hero, sample chips, From/To fields, preference chips, and Plan button render. |
| Planning | Click a sample, submit, wait for `.route-card`; verify cards and selected detail. |
| Route cards | Select each card; verify title, summary, metrics, mode pills, labels, and copy action update. |
| Chat | Switch views; send or seed a message; verify user/assistant rendering, markdown, code blocks, and copy. |
| Themes | Toggle light/dark; verify persistence and readable contrast in both. |
| Responsive | 1440×1000 and 390×844; no horizontal overflow. |
| Sidebar | Mobile drawer opens, closes via overlay and Escape, and does not leak unreadable content through its surface. |
| Accessibility | Keyboard focus is visible; skip link works; controls have names; reduced motion is respected. |
| Empty/error | Empty chat and offline/error states give a clear next action. |

## Interaction details

- Route planner: the first `.planner-samples button` fills a sample. The submit button reads `Plan my route`. Wait for at least one `.route-card` rather than a fixed timeout.
- Chat view: the segmented control button reads `Chat`. The composer input has `aria-label="Message"`; Enter sends.
- Sidebar: mobile menu uses `.menu-button`; the drawer has a close button and an overlay.
- Theme: persisted in `localStorage` under `abhiai-theme`. The app defaults to dark.
- For a seeded chat, set `abhiai-chats-v1` and `abhiai-active-chat-v1` in `localStorage`, reload, then click `Chat`. Remove test data afterward if it is not the user’s own browser profile.
- Do not invent API responses to prove the UI works when the backend is available; test the real path.

## What to report

- List what passed, what failed, and the exact viewport/theme where it failed.
- Include screenshot paths.
- Fix regressions before reporting success.
- Re-run the build and the affected browser journey after fixes.
- Mention any check that could not be run and why.

Never claim “done” from a successful build alone. The minimum for a visual change is a rendered screenshot in the affected theme and viewport.
