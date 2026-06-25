#!/usr/bin/env python
"""Fetch the CFTC Glossary (futures/derivatives jargon dictionary) and convert
it to a clean term/definition table in .csv / .xlsx.

SOURCE  : CFTC Glossary - "A Guide to the Language of the Futures Industry"
LANDING : https://www.cftc.gov/LearnAndProtect/EducationCenter/CFTCGlossary/index.htm
LICENSE : U.S. Government work -> public domain (17 U.S.C. 105). Redistribution
          safe. Courteous attribution to the CFTC is kept in the ``source``
          column and the vendored README.

The entire glossary lives on a single HTML page (no A-Z sub-pages). Each entry
is a small, very regular block::

    <div class="glossary_entry">
      <div class="title"><a id="abandon">Abandon</a></div>
      <div class="glossary_entry_content">To elect not to exercise or offset a
        long <a class="GlossaryPopupToggle" href="#option">option</a> position.</div>
    </div>

We parse it with the Python standard library only (urllib + regex + html
unescaping) because bs4/lxml are not guaranteed in the env. Cross-reference
``<a>`` links inside a definition are flattened to their visible text so the
definition stays verbatim and readable.

Output columns (in order): ``term``, ``definition``, ``source`` (constant
"CFTC Glossary"). Terms are unique; empty / trivially short (< --min-def-len)
definitions are dropped.

Usage:
    python scripts/fetch_cftc_glossary.py
    python scripts/fetch_cftc_glossary.py --out data/glossary --min-def-len 20
    python scripts/fetch_cftc_glossary.py --html-cache /tmp/cftc.html  # reuse
"""
from __future__ import annotations

import argparse
import html as htmllib
import os
import re
import time
import urllib.request

import pandas as pd

USER_AGENT = "TabCL demo leo@brunswic.fr"
URL = ("https://www.cftc.gov/LearnAndProtect/EducationCenter/"
       "CFTCGlossary/index.htm")
SOURCE_LABEL = "CFTC Glossary"
SHEET_NAME = "cftc_glossary"

# One regular block per entry: a "title" div immediately followed by a
# "glossary_entry_content" div. Non-greedy so each (term, definition) pair is
# captured independently.
PAIR_RE = re.compile(
    r'<div class="title">(.*?)</div>\s*'
    r'<div class="glossary_entry_content">(.*?)</div>',
    re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def fetch_html(url: str, retries: int = 4, backoff: float = 2.0) -> str:
    """GET ``url`` with a descriptive User-Agent and simple retry/backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT,
                              "Accept-Encoding": "identity"})
            print(f"[fetch] GET {url}  (attempt {attempt}/{retries})")
            with urllib.request.urlopen(req, timeout=60) as r:
                charset = r.headers.get_content_charset() or "utf-8"
                html = r.read().decode(charset, "replace")
            print(f"[fetch] received {len(html):,} bytes")
            return html
        except Exception as e:  # noqa: BLE001 - network failures are varied
            last_err = e
            wait = backoff * attempt
            print(f"[fetch] error: {type(e).__name__}: {e}  "
                  f"-> retrying in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url} after {retries} attempts: "
                       f"{last_err}")


def _clean(fragment: str) -> str:
    """Strip HTML tags, unescape entities, collapse whitespace."""
    text = _TAG_RE.sub("", fragment)
    text = htmllib.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def parse_glossary(html: str, min_def_len: int = 20) -> pd.DataFrame:
    """Parse term/definition pairs out of the CFTC glossary HTML.

    Keeps the first occurrence of each unique term; drops empty definitions and
    definitions shorter than ``min_def_len`` characters.
    """
    seen: dict[str, str] = {}
    dropped_empty = dropped_short = 0
    for raw_term, raw_def in PAIR_RE.findall(html):
        term = _clean(raw_term)
        definition = _clean(raw_def)
        if not term or not definition:
            dropped_empty += 1
            continue
        if len(definition) < min_def_len:
            dropped_short += 1
            continue
        if term not in seen:  # keep first occurrence -> unique terms
            seen[term] = definition

    rows = [{"term": t, "definition": d, "source": SOURCE_LABEL}
            for t, d in seen.items()]
    df = pd.DataFrame(rows, columns=["term", "definition", "source"])
    print(f"[parse] {len(df)} unique terms kept "
          f"(dropped empty={dropped_empty}, short<{min_def_len}={dropped_short})")
    if df.empty:
        raise RuntimeError("parsed 0 glossary terms - page layout may have "
                           "changed; inspect the HTML and update PAIR_RE.")
    return df


def write_outputs(df: pd.DataFrame, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, stem + ".csv")
    xlsx_path = os.path.join(out_dir, stem + ".xlsx")
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, sheet_name=SHEET_NAME)
    print(f"[write] {csv_path} / {stem}.xlsx  "
          f"({len(df)} rows, {df.shape[1]} cols, sheet={SHEET_NAME!r})")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", default="data/glossary")
    ap.add_argument("--stem", default="cftc_glossary")
    ap.add_argument("--min-def-len", type=int, default=20)
    ap.add_argument("--html-cache", default=None,
                    help="path to already-downloaded glossary HTML (skip GET)")
    args = ap.parse_args()

    if args.html_cache and os.path.exists(args.html_cache):
        print(f"[fetch] reusing cached HTML {args.html_cache}")
        with open(args.html_cache, encoding="utf-8") as fh:
            html = fh.read()
    else:
        html = fetch_html(args.url)

    df = parse_glossary(html, min_def_len=args.min_def_len)
    write_outputs(df, args.out, args.stem)


if __name__ == "__main__":
    main()
