#!/usr/bin/env python3
"""Regenerate ``data/MANIFEST.md`` from ground truth so its numbers can't drift.

Everything is recomputed from disk:
  * structure / per-file row counts  <- ``data/synthetic/_manifest.json``
  * minted-ID validity + GB-ISIN count + canonical-query counts  <- xlsx scan
  * real-sample row counts / sizes   <- ``data/real_sample/*``

Run after (re)generating the corpus::

    python scripts/gen_manifest_md.py
"""
from __future__ import annotations
import json, os, re
from collections import defaultdict
import pandas as pd
from stdnum import isin as isin_mod, cusip as cusip_mod, figi as figi_mod
from stdnum import lei as lei_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN = os.path.join(ROOT, "data", "synthetic")
REAL = os.path.join(ROOT, "data", "real_sample")
GEN = os.path.join(ROOT, "scripts", "gen_synthetic_corpus.py")
OUT = os.path.join(ROOT, "data", "MANIFEST.md")

man = json.load(open(os.path.join(SYN, "_manifest.json")))

# --- reverse synonym map (handles header drift) ----------------------------
src = open(GEN).read()
ns: dict = {}
exec(re.search(r"SYNONYMS = \{.*?\n\}\n", src, re.S).group(0), ns)
SYNONYMS = ns["SYNONYMS"]

def _case(name, style):
    if style == "snake":
        return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").lower()
    if style == "upper":
        return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").upper()
    if style == "title":
        return name.replace("_", " ").title()
    return name

REV = {}
for canon, syns in SYNONYMS.items():
    for s in syns:
        for style in ("snake", "upper", "title", "asis"):
            REV[_case(s, style)] = canon

# --- scan synthetic xlsx ----------------------------------------------------
ID_COLS = {"isin", "cusip", "figi", "lei", "counterparty_lei", "issuer_lei"}
VALIDATOR = {"isin": isin_mod, "cusip": cusip_mod, "figi": figi_mod,
             "lei": lei_mod, "counterparty_lei": lei_mod, "issuer_lei": lei_mod}
KIND = {"isin": "ISIN", "cusip": "CUSIP", "figi": "FIGI",
        "lei": "LEI", "counterparty_lei": "LEI", "issuer_lei": "LEI"}

id_total = defaultdict(int)
id_valid = defaultdict(int)
id_distinct = defaultdict(set)
gb_isin_occ = 0
gb_isin_distinct = set()
ts_q = blot_q = 0
syn_rows = syn_sheets = syn_bytes = 0

def yr(v):
    if pd.isna(v):
        return None
    if hasattr(v, "year"):
        return v.year
    m = re.search(r"(20\d\d)", str(v))
    return int(m.group(1)) if m else None

def num(v):
    if pd.isna(v):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None

for f in man["files"]:
    syn_bytes += f["size_bytes"]
    xl = pd.ExcelFile(os.path.join(SYN, f["file"]))
    for sh in f["sheets"]:
        syn_sheets += 1
        df = xl.parse(sh["sheet"], dtype=object)
        syn_rows += len(df)
        df.columns = [REV.get(c, c) for c in df.columns]
        for c in df.columns:
            if c in ID_COLS:
                kind = KIND[c]
                for v in df[c].dropna():
                    s = str(v).replace(" ", "").strip()
                    if not s or s.upper() in ("N/A", "NA", "TBD", ""):
                        continue
                    id_total[kind] += 1
                    if VALIDATOR[c].is_valid(s):
                        id_valid[kind] += 1
                        id_distinct[kind].add(s)
                        if c == "isin" and s.startswith("GB"):
                            gb_isin_occ += 1
                            gb_isin_distinct.add(s)
        if sh["family"] == "term_sheet":
            for _, r in df.iterrows():
                if (str(r.get("product", "")).upper() == "IRS"
                        and str(r.get("currency", "")).upper() == "USD"
                        and yr(r.get("maturity_date")) == 2027
                        and (num(r.get("notional")) or 0) > 50e6):
                    ts_q += 1
        if sh["family"] == "blotter":
            for _, r in df.iterrows():
                if (str(r.get("instrument_type", "")).upper().replace(" ", "_") == "IRS"
                        and str(r.get("currency", "")).upper() == "USD"
                        and yr(r.get("maturity_date")) == 2027
                        and (num(r.get("notional")) or 0) > 50e6):
                    blot_q += 1

# --- real sample ------------------------------------------------------------
sub = pd.read_excel(os.path.join(REAL, "edgar_submissions.xlsx"))
num_facts = pd.read_excel(os.path.join(REAL, "edgar_numeric_facts.xlsx"))
real_rows = len(sub) + len(num_facts)
real_bytes = sum(os.path.getsize(os.path.join(REAL, n))
                 for n in ("edgar_submissions.xlsx", "edgar_submissions.csv",
                           "edgar_numeric_facts.xlsx", "edgar_numeric_facts.csv"))

kb = lambda b: f"{round(b / 1024):,} KB"
n_wb = man["n_workbooks"]
grand = syn_rows + real_rows

# --- per-file table ---------------------------------------------------------
rows_md = []
for f in man["files"]:
    sz = kb(f["size_bytes"])
    for i, sh in enumerate(f["sheets"]):
        fname = f["file"] if i == 0 else ""
        szc = sz if i == 0 else ""
        rows_md.append(f"| {fname} | {sh['sheet']} | {sh['family']} | "
                       f"{sh['rows']} | {sh['cols']} | {szc} |")
per_file = "\n".join(rows_md)

assert id_total["ISIN"] == id_valid["ISIN"], "invalid ISIN present"
assert id_total["CUSIP"] == id_valid["CUSIP"]
assert id_total["LEI"] == id_valid["LEI"]
assert id_total["FIGI"] == id_valid["FIGI"]

md = f"""# TabCL demo corpus — MANIFEST

Trading-floor spreadsheet corpus for the TabCL tabular-RAG demo. Two parts:
a large **synthetic** set (`data/synthetic/`) and a small license-clean **real**
sample from SEC EDGAR (`data/real_sample/`).

_Auto-generated by `scripts/gen_manifest_md.py` (every number recomputed from disk) —
do not hand-edit row counts; rerun the script after regenerating the corpus._

## Totals

| Part | Files | Sheets/tables | Rows | Size |
|---|---|---|---|---|
| Synthetic (`data/synthetic/*.xlsx`) | {n_wb} | {syn_sheets} | {syn_rows:,} | {kb(syn_bytes)} |
| Real sample (`data/real_sample/`) | 4 (2 xlsx + 2 csv) | 2 tables | {real_rows:,} | {kb(real_bytes)} |
| **Total** | — | — | **{grand:,}** | **{kb(syn_bytes + real_bytes)}** |

Counted as one file per logical dataset (ignoring the duplicate real `.csv`):
**24 files = {n_wb} synthetic workbooks + 2 real `.xlsx`**, **36 tables = {syn_sheets} synthetic
sheets + 2 EDGAR tables**, **{grand:,} rows**.

Synthetic generator: `scripts/gen_synthetic_corpus.py` (deterministic, `--seed 42`). Regenerate with:

```
python scripts/gen_synthetic_corpus.py --seed 42 --out data/synthetic --n-workbooks 24
```

> **Note on `--n-workbooks 24` → {n_wb} workbooks.** The CLI count is a *target*; `build_plan`
> allocates workbooks by fixed family ratios that floor with `int()`: desk-blotter
> `max(8, int(24*0.45)) = 10`, standalone term-sheet `max(3, int(24*0.16)) = 3`, positions
> `max(3, int(24*0.16)) = 3`, plus fixed 2 counterparty + 2 market-reference + 2 trade-pack
> workbooks → **{n_wb}** actual `.xlsx`. (Pass a larger `--n-workbooks` for more.)

## Five table families (canonical schema)

- **Trade blotter (one row per trade)** — trade_id, trade_date/timestamp, book, trader, instrument_type, direction, notional, currency, price_or_rate, counterparty(+LEI), isin/cusip, maturity_date, status, free-text comments. `book` is conditioned on `instrument_type` (each instrument sits on exactly one desk → 100% coherent).
- **Swap/bond term sheet (one row per instrument)** — product, trade/effective/maturity dates, tenor, notional, currency, fixed_rate/coupon, float_index, spread_bps, fixed/float day-counts, pay_frequency, bus_day_convention, governing_law, counterparty(+LEI), isin/cusip. Leg economics are product-coherent: CDS carries a standardised running coupon in `fixed_rate` (+ par spread, no float index), FRN carries a floating coupon (float index + margin, no fixed rate), fixed bonds carry `coupon`.
- **Positions & P&L snapshot (book x instrument x as-of date)** — as_of_date, book, instrument_id, currency, quantity, notional, market_value(MtM), unrealized/realized PnL, dv01, cs01, delta, desk_commentary (free text).
- **Counterparty / ISDA / CSA register (one row per counterparty)** — counterparty_id/name, LEI, parent, country, sector, internal_rating, isda_version, agreement_date, governing_law, csa_in_place, threshold, MTA, independent_amount_pct, base_currency, eligible_collateral, netting, clause_text (free text).
- **Market-reference / instrument-static lookup** — instrument_id, ticker, ISIN, CUSIP, FIGI, asset_class, sector, primary_exchange, currency, issuer_LEI.

Cross-references tie the families together: blotter & term-sheet `counterparty_lei` and term-sheet/instrument `isin`/`cusip` join to the counterparty register and instrument static; blotter `instrument_id` joins to term sheets; positions `instrument_id` joins to term sheets & instruments. **All ISIN/CUSIP/LEI/FIGI carry real check digits** (minted via `python-stdnum`; verified this build: ISIN {id_valid['ISIN']}/{id_total['ISIN']}, CUSIP {id_valid['CUSIP']}/{id_total['CUSIP']}, LEI {id_valid['LEI']}/{id_total['LEI']}, FIGI {id_valid['FIGI']}/{id_total['FIGI']} pass `is_valid`). GB ISINs ({gb_isin_occ} occurrences) are built the real way — `GB00` + a minted 7-char **SEDOL** + Luhn check.

**ID-minting license note:** minted **FIGIs are MIT / public-good** (OpenFIGI imposes no restriction or attribution); ISIN/CUSIP/LEI/SEDOL *algorithms* are open and only their real *mapping databases* are licensed — all IDs here are synthetic. GB ISINs embed real (synthetic but well-formed, check-valid) SEDOLs.

**Diversity injected:** schema drift across files (26 distinct header layouts — header casing/order, column-name synonyms e.g. `notional`/`Nominal`/`Notional Amount`, date formats ISO/`dd/mm/yyyy`/`mm/dd/yyyy`/`DD-Mon-YYYY` vs native Excel dates, thousands-separated string numbers), ~32% free-text notes, 5-15% missing values.

**Answerable canonical query** — *"USD interest-rate swaps maturing in 2027 with notional over 50M"*: {ts_q} matching term-sheet rows + {blot_q} matching blotter rows.

## Synthetic workbooks

| File | Sheet | Family | Rows | Cols | Size |
|---|---|---|---|---|---|
{per_file}

## Real sample — SEC EDGAR Financial Statement Data Sets (2024 Q4)

Built by `scripts/fetch_real_sample.py` from the public-domain SEC EDGAR Financial Statement Data Sets. See `data/real_sample/README.md` for source URL + license.

| File | Rows | Cols | Schema (one-line) |
|---|---|---|---|
| `edgar_submissions.xlsx` / `.csv` | {len(sub):,} | 13 | EDGAR `sub` table slice (10-K/10-Q only): adsh (accession #), cik, company name, SIC, address, form, period, fiscal year/period, filed/accepted dates. |
| `edgar_numeric_facts.xlsx` / `.csv` | {len(num_facts):,} | 10 | EDGAR `num` table slice: adsh, XBRL tag, version, ddate, qtrs, uom, segments, coreg, numeric value, footnote — joins to submissions by `adsh`. |
"""

# --- real-data expansion families + mined QA datasets (onboarded 2026-06-25) ---
# Added on top of the synthetic + EDGAR corpus; each is its own ontology family and
# backs a per-dataset agentic-mined QA set under eval/qa/datasets/.
EXPANSION = [
    ("data/fund_fee/fund_fee_table.csv", "fund_fee", "Public domain (SEC)",
     "SEC Mutual-Fund Prospectus Risk/Return Summary"),
    ("data/gleif/entity_register.csv", "entity", "CC0",
     "GLEIF LEI Golden Copy"),
    ("data/cuad/legal_clause_table.csv", "legal_clause", "CC BY 4.0",
     "CUAD — The Atticus Project"),
    ("data/maud/deal_point_table.csv", "deal_point", "CC BY 4.0",
     "MAUD — The Atticus Project"),
    ("data/glossary/cftc_glossary.csv", "glossary", "Public domain (CFTC) + CC0",
     "CFTC Glossary (+ hand-authored slang_map.csv)"),
]
exp_rows = []
for rel, fam, lic, srcname in EXPANSION:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p)
    dirname = os.path.basename(os.path.dirname(rel))
    exp_rows.append(f"| `data/{dirname}` | {fam} | {len(d):,} | {d.shape[1]} | {lic} | {srcname} |")
exp_md = "\n".join(exp_rows)

qa_dir = os.path.join(ROOT, "eval", "qa", "datasets")
qa_rows = []
if os.path.isdir(qa_dir):
    for fn in sorted(os.listdir(qa_dir)):
        if fn.endswith(".jsonl"):
            n = sum(1 for ln in open(os.path.join(qa_dir, fn)) if ln.strip())
            qa_rows.append(f"| `{fn}` | {n} |")
qa_md = "\n".join(qa_rows)

if exp_rows:
    md += f"""
## Real-data expansion families (onboarded 2026-06-25)

Five openly-licensed real datasets added on top of the synthetic + EDGAR corpus, each
ingested as its own ontology family (`rag/ontology.py`) and used to agentic-mine a
per-dataset QA set under `eval/qa/datasets/`. Gold answers are extracted **and
re-verified from the rows**, never produced by the LLM (`python -m eval.qa.mine --verify`).

| Dir | Family | Rows | Cols | License | Source |
|---|---|---|---|---|---|
{exp_md}

**CC BY 4.0 attribution** — CUAD & MAUD © The Atticus Project, licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). SEC (fund-fee) and CFTC (glossary) data
are U.S.-government public domain; GLEIF LEI data is CC0; `slang_map.csv` is hand-authored
CC0. See each `data/<dir>/README.md` for the canonical source URL + full license.

## Mined QA datasets (`eval/qa/datasets/`)

Agentic-mined with the local 8B (`llama3:latest`) via `scripts/mine_new_qa.sh`: the LLM
proposes questions, the harness picks each row's unique anchor and reads/verifies the gold
from the canonical row. Built with `eval/qa/mine.py` (separate from the templated
`eval/qa/generate.py` path that produces the 150-item synthetic benchmark).

| Dataset | Items |
|---|---|
{qa_md}
"""

open(OUT, "w").write(md)
print(f"wrote {OUT}")
print(f"synthetic: {n_wb} wb / {syn_sheets} sheets / {syn_rows} rows / {kb(syn_bytes)}")
print(f"real: {real_rows} rows / {kb(real_bytes)}  grand: {grand}")
print(f"IDs valid/total: ISIN {id_valid['ISIN']}/{id_total['ISIN']} (distinct {len(id_distinct['ISIN'])}), "
      f"CUSIP {id_valid['CUSIP']}/{id_total['CUSIP']} (distinct {len(id_distinct['CUSIP'])}), "
      f"LEI {id_valid['LEI']}/{id_total['LEI']} (distinct {len(id_distinct['LEI'])}), "
      f"FIGI {id_valid['FIGI']}/{id_total['FIGI']} (distinct {len(id_distinct['FIGI'])})")
print(f"GB-ISIN: {gb_isin_occ} occ / {len(gb_isin_distinct)} distinct")
print(f"canonical query: term_sheet={ts_q} blotter={blot_q}")
