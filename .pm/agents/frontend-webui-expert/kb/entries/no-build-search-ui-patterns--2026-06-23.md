---
topic: No-build, dependency-free offline search UI patterns (fetch, result cards + score breakdown, a11y, safe DOM)
expert: frontend-webui-expert
date: 2026-06-23
sources:
  - https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Guides/Live_regions
  - https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Reference/Roles/status_role
  - https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Reference/Roles/alert_role
  - https://www.w3.org/WAI/WCAG21/Techniques/aria/ARIA22
  - https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/search
  - https://www.w3.org/WAI/ARIA/apg/patterns/feed/
  - https://www.w3.org/WAI/ARIA/apg/patterns/listbox/
  - https://www.w3.org/WAI/ARIA/apg/practices/keyboard-interface/
  - https://cheatsheetseries.owasp.org/cheatsheets/DOM_based_XSS_Prevention_Cheat_Sheet.html
  - https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html
  - https://developer.mozilla.org/en-US/docs/Web/API/AbortController
  - https://developer.mozilla.org/en-US/docs/Web/CSS/:focus-visible
  - https://modern-web.dev/guides/going-buildless/es-modules/
confidence: high
---

# No-build, dependency-free offline search UI patterns (2026-06-23)

Scope of this entry: patterns for the TabCL search page (`web/index.html`) — a single-file,
dependency-free, **offline** (airgapped, no CDN/no web fonts/no bundler) vanilla-JS UI that POSTs
to the FastAPI `/search` endpoint and renders result cards with provenance, a per-channel score
breakdown (`hybrid_rrf`, `tabicl_sim`, `fused_rrf`, `cross`), parsed filters, and free-text snippets.
Findings are grounded against the current `web/index.html` (read 2026-06-23); gaps are noted as
*recommendations only* — this entry does not change the page.

## Key takeaways

1. **No-build is the correct, durable choice here** and remains mainstream best practice in 2025–2026
   for small, long-lived, offline tools. Plain HTML/CSS/JS with no bundler "works, and is often the
   right call" for sites that "need to last decades without maintenance" (modern-web.dev / 2026
   ecosystem write-ups). The one hard rule for *offline*: **inline everything or reference only
   same-origin relative paths — never a CDN, web font, or bare-module specifier** (browsers can't
   resolve `import "pkg"` without a bundler or an import map). The current page already does this
   correctly (inline `<style>` + inline `<script>`, system-ui font stack).

2. **A search box must have a programmatic accessible name and a search landmark.** Use the native
   `<search>` element (Baseline-wide since Oct 2023) instead of `role="search"` on a `<form>`; it
   "removes the need for adding `role=search`". A `placeholder` is **not** an accessible name — pair
   the input with a `<label for>` (visually-hidden is fine) or `aria-label`. Note: `<search>` is for
   the *search controls*, **not** the results — "The `<search>` element is not for presenting search
   results … results should be presented as part of the main content."

3. **Announce loading / results / errors via pre-existing ARIA live regions.** The container must be
   in the DOM **before** content is injected ("Start with an empty live region, then – in a separate
   step – change the content"); injecting an already-populated node generally is *not* announced. Use
   `role="status"` (implicit `aria-live="polite"`, `aria-atomic="true"`) for the loading line and the
   "N results" count; use `role="alert"` (assertive) for errors. WCAG technique **ARIA22** is the
   normative reference for `role="status"` status messages (satisfies SC 4.1.3 Status Messages). MDN
   recommends adding a redundant explicit `aria-live="polite"` alongside `role="status"` for AT
   compatibility, but avoid pairing `aria-live` with `role="alert"` (double-speak on iOS VoiceOver).

4. **Debounce and request-cancellation solve different problems — you need both only when typing
   triggers requests.** Debounce (a `setTimeout` cleared on each keystroke, ~200–300 ms) limits *how
   often* you fire; it does **not** cancel an in-flight request. `AbortController` + `fetch(url,
   {signal})` cancels the previous request so a slow earlier `/search` can't resolve after a faster
   later one and overwrite correct results (the classic fetch race). Catch `err.name === "AbortError"`
   and ignore it. An `AbortController` is single-use: make a fresh one per request. `AbortSignal.timeout(ms)`
   gives a client-side timeout. (TabCL currently fires only on Enter/Search-click, so debounce is
   optional today — but cancellation still matters: a user can re-submit before the first call returns.)

5. **Prefer `textContent`/`createElement` over `innerHTML` string-interpolation for untrusted data.**
   OWASP DOM-XSS Rule #1 lists `innerHTML`/`outerHTML`/`document.write` as dangerous sinks; Rules #6–7
   say populate the DOM with safe sinks — `element.textContent = untrustedData` "does not execute
   code". On Chromium you can harden further with **Trusted Types** (`Content-Security-Policy:
   require-trusted-types-for 'script'`), which makes those sinks reject raw strings. Here the result
   `text` snippets, `parsed_filters`, and `fields` originate from the corpus and a local LLM parser —
   treat them as untrusted. The current page interpolates them into `innerHTML` but runs every value
   through an `esc()` helper; that is safe *today* but fragile (see Details).

6. **Visible focus is non-negotiable; `outline:none` without a replacement breaks keyboard a11y.**
   Use `:focus-visible` (shows the ring for keyboard users, not on mouse click) and ensure the focus
   indicator meets the WCAG 3:1 contrast ratio. Interactive controls must be real focusable elements:
   click-only `<a>` without `href` is **not** keyboard-operable — use `<button>`.

7. **Result list: a plain semantic list with per-result headings beats `role="feed"`/`listbox` for
   this UI.** `role="feed"` is for infinite-scroll article streams (a "structure, not a widget");
   `listbox` is a single/multi-select *widget* with roving focus. A finite, read-only result set is
   best as `<ul role="list">` of `<li>` (or `<article>`) cards, each led by a heading, navigable with
   standard reading-mode/heading shortcuts. Set `aria-busy="true"` on the results container during the
   fetch and clear it when done.

## Details

### Single file vs split JS/CSS while staying build-free — recommendation
- **Trade-offs.** One file: zero requests, trivially copy/served by FastAPI's `FileResponse("/")`,
  nothing to cache-bust, guaranteed-consistent deploy — at the cost of no syntax-isolation and a
  longer file. Split (`index.html` + `app.js` + `styles.css`, linked by relative paths and, if you
  want modules, `<script type="module" src="./app.js">`): better editor ergonomics and diffs, browser
  can cache CSS/JS separately, still **no build** — at the cost of 2–3 extra same-origin requests and a
  second mount/route to serve `web/*.js`. Native ES modules work buildlessly *as long as* you import by
  real relative path (no bare specifiers); an **import map** can alias names if ever needed, still no bundler.
- **Recommendation for TabCL:** keep it a **single self-contained file** (matches the agent charter
  and the server, which serves only `web/index.html` today). It's small (~230 lines) and the offline
  guarantee is easiest to reason about with nothing external. *If* the JS grows past a few hundred lines
  or a second page appears, split to `web/index.html` + `web/app.js` (ES module, relative path) — the
  `/static` mount already exists, so this stays build-free. Do not introduce a bundler.

### Rendering result cards: provenance + per-channel score breakdown + snippets
- Keep the current visual vocabulary: rank + family/table id header, a provenance line
  (`file` / `sheet` / `row`), field chips, the free-text snippet, then a compact score row.
- For the **score breakdown**, the four channels map to `data.results[].scores`:
  `hybrid_rrf`, `tabicl_sim`, `fused_rrf`, `cross`. Render missing values as an em-dash (the page
  already does, via `fmt()`), since channels are conditional on toggles (`tabicl_sim` only when the
  TabICL channel is on; `cross` only when the reranker is on). For a11y, give the score row a group
  label (e.g. `aria-label="retrieval score breakdown"`) and pair each number with its channel name in
  text (already done) so it isn't number-soup to a screen reader. A decorative emoji (📄) should carry
  `aria-hidden="true"`.
- Each card should be a list item with a heading (e.g. the table/family or the top field) so AT users
  can jump card-to-card. Snippets and field values are untrusted → render via `textContent`.

### Loading / error / empty states without a framework
- **Loading:** disable submit OR (better) keep it enabled and set `aria-busy="true"` on the results
  region; write "Searching…" into a `role="status"` region. Note the focus-management gotcha:
  **disabling the element that currently has focus drops focus to `<body>`** — the current page sets
  `#go.disabled = true` during the fetch, which can strip a keyboard user's focus. Prefer not disabling
  the focused control, or move focus to the status/results region.
- **Error:** put the message in a `role="alert"` region (assertive). The container must already exist
  in the DOM (empty) at page load for reliable announcement.
- **Empty:** a plain "No matching rows." message in the (polite) results/status region; also announce
  the count ("0 results") so AT users learn the search completed.

### Safe DOM rendering — the `esc()` caveat
- The page's `esc()` escapes `& < > "` but **not** `'`. That is currently safe because no escaped value
  is placed inside a single-quoted HTML attribute (all land in element text or double-quoted contexts).
  It is **fragile**: any future edit that drops an escaped value into a `'...'` attribute, a `style`/URL
  attribute, an `on*` handler, or a `<script>` context would be injectable, and escaping alone never
  covers `javascript:`-style URL or script-context sinks (OWASP: HTML-encode *then* context-encode).
- The robust, framework-free fix is **build nodes with `createElement` + `textContent` + `setAttribute`
  for dynamic values** (keep static chrome as template strings). This removes the encoding burden
  entirely for the untrusted snippet/field/filter values and is the OWASP-preferred approach.

### Accessibility patterns (minimal-correct, per WAI-ARIA APG)
- **Landmark + name:** wrap the query box (and Search button) in `<search>`; add `<label for="q">`
  (visually hidden) or `aria-label`. Make Enter a real `<form>` submit (`submit` event +
  `event.preventDefault()`), so the native "type then Enter" expectation works and the button is the
  form's submit control.
- **Live regions:** one `role="status"` (`aria-live="polite"`) for stats/loading; one `role="alert"`
  for errors; both present-but-empty at load.
- **Keyboard:** every interactive thing is a real `<button>`/`<input>`/`<select>` (the example "links"
  should be buttons). Per APG "Developing a Keyboard Interface", don't reinvent focus order — native
  controls are Tab-reachable and Enter/Space-activatable for free.
- **Focus visible:** add `:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px }`;
  do not leave `outline:none` on `#q` with only a low-contrast border change as the focus cue.

## Open questions
- Does the deployment target ever need a **second page or a shared component** (e.g. a `/predict`
  demo UI)? That's the trigger to split into ES-module files (still build-free) vs staying single-file.
- Are the free-text `snippet`/`fields` values ever allowed to contain HTML the UI should *render*
  (e.g. match highlighting)? If so, switch from "escape everything" to a vetted sanitizer/Trusted
  Types default policy rather than hand-rolled escaping.
- Should rapid re-submits cancel the prior `/search` (AbortController) or be debounced — i.e. is
  live-as-you-type search ever wanted, or stays explicit submit? Affects whether debounce is needed.
- What screen-reader/browser matrix do we target offline? (Determines whether the redundant
  `aria-live` + `role` belt-and-suspenders is worth it and which announce quirks to test.)

## Sources
- MDN — ARIA live regions: https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Guides/Live_regions
- MDN — ARIA `status` role: https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Reference/Roles/status_role
- MDN — ARIA `alert` role: https://developer.mozilla.org/en-US/docs/Web/Accessibility/ARIA/Reference/Roles/alert_role
- W3C WCAG — ARIA22 (Using role=status for status messages): https://www.w3.org/WAI/WCAG21/Techniques/aria/ARIA22
- MDN — HTML `<search>` element / search landmark: https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/search
- W3C WAI-ARIA APG — Feed pattern: https://www.w3.org/WAI/ARIA/apg/patterns/feed/
- W3C WAI-ARIA APG — Listbox pattern: https://www.w3.org/WAI/ARIA/apg/patterns/listbox/
- W3C WAI-ARIA APG — Developing a Keyboard Interface: https://www.w3.org/WAI/ARIA/apg/practices/keyboard-interface/
- OWASP — DOM-based XSS Prevention Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/DOM_based_XSS_Prevention_Cheat_Sheet.html
- OWASP — Cross-Site Scripting Prevention Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html
- MDN — AbortController (fetch cancellation): https://developer.mozilla.org/en-US/docs/Web/API/AbortController
- MDN — `:focus-visible`: https://developer.mozilla.org/en-US/docs/Web/CSS/:focus-visible
- modern-web.dev — Going Buildless: ES Modules: https://modern-web.dev/guides/going-buildless/es-modules/
</content>
</invoke>
