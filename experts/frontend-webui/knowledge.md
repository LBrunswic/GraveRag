# frontend-webui-expert knowledge base

**Scope:** The localhost search web UI (`web/index.html`): dependency-free no-build static-page patterns,
vanilla-JS fetch to the FastAPI `/search` & `/predict` endpoints, result cards with provenance +
per-channel score breakdown, query box and toggle controls, loading/error states, accessibility and
keyboard navigation. Owns *the UI* — not the server or the retrieval logic.

## Summary (what this expert currently knows)

The page is a **single self-contained `web/index.html`** (inline CSS+JS, system-ui font, no CDN/no
bundler) that POSTs to FastAPI `/search` and renders result cards. Keeping it single-file + offline is
the right, durable 2026 choice; the only hard offline rule is never reference a CDN/web-font/bare ES
module specifier. Split into relative-path ES-module files (still build-free, `/static` mount already
exists) only if the JS outgrows a few hundred lines or a second page appears — never add a bundler.

**Render contract (`data.results[]`):** rank, `table_family`/`table_id`, provenance `file`/`sheet`/`row`,
`fields{}` chips, free-text `text` snippet, and a four-channel score row `hybrid_rrf` / `tabicl_sim` /
`fused_rrf` / `cross`. Channels are conditional (`tabicl_sim` only with the TabICL toggle, `cross` only
with the reranker) → render missing as em-dash (already done). Top-level `parsed_filters[]`,
`semantic_string`, `device`, `use_tabicl` drive the meta panel.

**Accessibility (minimal-correct, per WAI-ARIA APG / MDN / WCAG):** a search box needs a real
accessible name (`<label for>`/`aria-label`; a placeholder is **not** a name) inside a `<search>`
landmark with a real `<form>` submit. Announce state via **pre-existing** ARIA live regions — empty in
the DOM at load, then filled: `role="status"` (polite) for loading + "N results" (WCAG ARIA22),
`role="alert"` (assertive) for errors. A finite read-only result set is best as a semantic
`<ul role="list">` with per-card headings (not `role="feed"`, which is for infinite scroll, nor
`listbox`, a selection widget); set `aria-busy` on it during fetch. Every interactive control must be a
real `<button>`/`<input>` (click-only `<a href>`-less links aren't keyboard-operable). Use
`:focus-visible` with a ≥3:1 indicator; never `outline:none` without a replacement.

**Safe DOM:** corpus snippets + LLM-parsed filters/fields are untrusted. OWASP DOM-XSS: avoid
`innerHTML` for untrusted data; prefer `textContent`/`createElement` (the robust, framework-free fix);
Trusted Types (`require-trusted-types-for 'script'` CSP) hardens further on Chromium. The page's current
`esc()` (escapes `& < > "`, **not** `'`) is safe *today* (no value lands in a single-quoted attribute)
but fragile under future edits. **Fetch:** debounce limits firing frequency but doesn't cancel — use
`AbortController` to cancel the prior `/search` and avoid the slow-earlier-resolves-after-faster-later
race; ignore `AbortError`; one controller per request; `AbortSignal.timeout()` for client timeouts.

**Current-page status (S11 applied, 2026-06-23):** the gaps below are now **fixed in `web/index.html`**.
Query box is a `<search>` landmark > `<form id="searchform">` with a visually-hidden `<label for="q">`
and `type="search"`; Enter submits via the form's `submit` event (`preventDefault`). Live regions:
`#stats` is `role="status"` (polite, atomic) for loading + "N result(s)" counts; a new `#error` div is
`role="alert"`; `#results` carries `aria-busy` toggled around the fetch. Example queries are real
`<button type="button">`s (styled link-like, overriding the global filled-button rule). `outline:none`
removed; global `:focus-visible { outline:2px solid var(--accent); outline-offset:2px }`. The `#go`
button is **no longer disabled** during fetch (avoids the focus-drop-to-`<body>` bug) — re-submit
safety now comes from `AbortController` (one per request, prior call `.abort()`-ed, `AbortError`
ignored, `finally` cleans up only if it's still the latest controller). 📄 emoji is `aria-hidden`.
**DOM-safety:** all dynamic rendering moved off `innerHTML` to a tiny `el(tag, props, ...children)`
helper using `textContent`/`setAttribute`/`createElement` (the old `esc()` is gone); cards are an
`<ul role="list">` of `<li class="card">` with an `<h3 class="fam">` heading. **Error handling** is
non-JSON-safe: `errorMessage(resp)` checks `content-type`, parses JSON `detail`/`message` (stringifying
non-string detail, e.g. 422 arrays), else reads `text()`, caps to 500 chars, falls back to
`statusText`/`HTTP <status>`; the message lands via `textContent` so an HTML error body can't inject.

**Cross-expert finding (NOT a UI bug — for mlops-serving / tabular-rag):** a live `POST /search`
(query "USD swaps", `use_llm/use_reranker/use_tabicl=false`, index 7486 rows) returns **HTTP 500
`text/plain` "Internal Server Error"** from `ValueError: Out of range float values are not JSON
compliant`. A result carries a `NaN`/`Inf` float (a score or a `value_num`/numeric field from an empty
cell) and Starlette's `JSONResponse` serializes with `allow_nan=False`. This blocks the happy path of
the demo today. It also *motivates* this S11 work: the old `(await res.json()).detail` threw
"Unexpected token 'I'… is not valid JSON" on that body; the new handler shows a clean
"Error: Internal Server Error". Fix belongs server-side (sanitize NaN→null before serializing, or use a
NaN-tolerant encoder). The UI happy-path render was therefore verified against realistically-shaped
**sample** data + a malicious payload (node DOM shim), not live results.

## Open questions
- Will there ever be a **second page / shared component** (e.g. a `/predict` UI)? That's the trigger to
  split into build-free ES-module files vs staying single-file.
- Should `snippet`/`fields` ever render **HTML** (e.g. match highlighting)? If so, move from
  escape-everything to a vetted sanitizer / Trusted Types default policy rather than hand-rolled `esc()`.
- Is **live-as-you-type** search ever wanted (→ debounce + AbortController), or stays explicit submit
  (→ AbortController alone for re-submit races)?
- Which **screen-reader/browser matrix** do we target offline (decides redundant `aria-live`+`role`
  belt-and-suspenders and which announce quirks to test)?

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-23 | No-build, dependency-free offline search UI patterns (fetch, result cards + score breakdown, a11y live regions, safe DOM) | [entries/no-build-search-ui-patterns--2026-06-23.md](entries/no-build-search-ui-patterns--2026-06-23.md) | high |
