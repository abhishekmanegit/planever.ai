---
name: abhiai-design
description: Use when changing AbhiAI's frontend visual design, theme, palette, typography, layout, glass/3D treatment, components, or responsive UI. Applies a design-lead process and anti-template critique so AbhiAI feels specific to Indian rail/temple travel and local AI, not like a generic AI product.
license: Apache-2.0
---

# AbhiAI Design Lead

Adapted from Anthropic's `frontend-design` skill (Apache-2.0), rewritten for AbhiAI. See `../licenses/APACHE-2.0.txt` and `../NOTICE.md`.

## Design brief

AbhiAI is a local-first, browser-based India trip planner and computer-science tutor. Its audience wants practical route comparisons and clear answers without sending data to a cloud service.

The design should feel like a small design studio built a tool for Indian travel: observant, warm, precise, and a little ceremonial. Reference the subject matter directly:

- temple gopuram silhouettes, kolam geometry, brass lamps, and stone textures;
- railway signage, route lines, platform numbering, and timetable rhythm;
- the contrast between dense Indian streets and a calm, private workspace;
- the honesty of a local model: no fake cloud gloss, no generic chatbot theatre.

The current implementation lives in `frontend/src/styles.css` and `frontend/src/design-refresh.css`. `design-refresh.css` loads last. Treat the brief and the real product content as the source of truth, not a moodboard.

## Two passes before code

### 1. Write a compact design plan

State it in the response before editing:

- **Color:** 4–6 named hex values and their jobs.
- **Type:** display and body families and their roles.
- **Layout:** one-sentence concept plus a small ASCII wireframe or alignment note.
- **Principles:** what makes this pass specific to AbhiAI.

If the request is small, keep the plan to a few lines. Do not skip it for a theme or layout change.

### 2. Critique the plan against the template test

Ask: would this plan be the same for any local AI app? If yes, revise it before coding. Common generated-design tells:

- near-black plus one acid-green/vermilion accent;
- warm cream plus high-contrast serif plus terracotta;
- the same rounded card, border, and soft shadow for every level of hierarchy;
- all-caps eyebrow labels above every heading;
- metadata strings joined with middle dots;
- monospace for small labels because it looks technical;
- an arrow appended to every button or link;
- decorative numbered markers when the content is not a sequence;
- particles, aurora blobs, or glass on every surface as a substitute for composition.

Any of these can be right for a specific brief. They are wrong when they are the default. For AbhiAI, spend boldness in one place: the heritage route scene, a route card's selected state, or a single typographic moment. Keep the rest quiet.

## AbhiAI visual language

- Prefer a compositional idea from the subject over an effect: a route line through the layout, a platform-edge rule, a kolam-derived divider, a ticket-like fare block, a temple silhouette.
- Typography carries personality. Use the existing Bahnschrift/Aptos pairing or propose a clearly distinct pair. Keep body lines under about 80 characters. Avoid all-caps labels unless the label is genuinely a sign or sequence.
- Glass and 3D are supporting materials, not the concept. They should suggest depth and privacy, not turn every panel into the same frosted rectangle.
- Use color with hierarchy: ink for structure, mint/teal for action and provenance, copper/brass for warmth and heritage, blue for information. Check contrast rather than relying on saturation.
- Copy is design content. Use plain, active, specific language. A button says exactly what happens: “Plan my route”, “Copy plan”, “Stop generating”. Empty states invite the next action; errors say what failed and how to recover.
- Preserve the Meenakshi-inspired scene and the local-model provenance cues. They are differentiators, not decoration to remove.

## Implementation rules

- Read the current CSS before editing. Prefer tokens in `design-refresh.css` over hard-coded values.
- Because `styles.css` loads first and `design-refresh.css` loads last, add overrides in the latter and re-check responsive rules and reduced-motion rules at the end of the file.
- Keep the app usable without glass: respect `prefers-reduced-transparency` and `prefers-contrast`.
- Meet 4.5:1 for normal text, 3:1 for large text and UI, and 44×44px touch targets. Keep keyboard focus visible.
- Do not add code comments. Do not create a design report markdown file unless the user asks.
- Use `font-display`/`font-sans` roles consistently. Do not introduce a third typeface without a reason.
- On mobile, test 390×844 and 360×800. Check the sidebar drawer against real content, not an empty background.

## Review loop

1. Implement the smallest coherent pass.
2. Run the build.
3. Capture desktop and mobile screenshots in light and dark.
4. Review for template tells, contrast, overflow, and one clear focal point.
5. Remove one accessory before shipping. If a glow, badge, gradient, or border is not doing informational work, cut it.

Use the `abhiai-qa` skill for the browser and API verification loop.
