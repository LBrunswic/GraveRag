"""Load every .xlsx/.csv under a folder into normalized, typed, provenanced rows.

Robust to the corpus's injected schema drift:
  * header casing/order + column-name synonyms  -> canonicalized via ``rag.ontology``
  * date formats (native Excel / ISO / dd-mm / mm-dd / DD-Mon-YYYY) -> parsed to ISO
  * thousands-separated string numbers + 'N/A'/'TBD' sentinels -> floats / None
  * multi-sheet workbooks, missing values, an unknown leading header row

Each emitted ``record`` is::

    {
      "row_uid":      "<relfile>::<sheet>::<row_index>",
      "file":         "<relfile>",         # relative to the scanned root
      "sheet":        "<sheet name>",
      "row_index":    <int>,               # 0-based position among data rows
      "table_family": "blotter|term_sheet|positions|counterparty|instrument|edgar_*",
      "table_id":     "<relfile>::<sheet>",# stable per physical table (for TabICL)
      "schema_id":    "<family>:<sorted canonical cols>",  # schema cluster key
      "fields":       {canonical_field: typed_value, ...}, # incl. derived fields
    }

The SEC-EDGAR real sample is handled by a dedicated path (its own schema).
"""
from __future__ import annotations

import math
import os
import re
from datetime import date, datetime
from typing import Iterable, Iterator, Optional

import pandas as pd

from rag import ontology as O

_NULL_TOKENS = {"", "n/a", "na", "tbd", "nan", "none", "null", "-"}

_ISO_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$")
_MON_RE = re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{4}$")
_SLASH_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")


# --------------------------------------------------------------------------- #
# Cell value parsing
# --------------------------------------------------------------------------- #
def _is_blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip().lower() in _NULL_TOKENS:
        return True
    return False


def clean_str(v) -> Optional[str]:
    if _is_blank(v):
        return None
    return str(v).strip()


def parse_number(v) -> Optional[float]:
    if _is_blank(v):
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "").replace("%", "")
    # strip a leading currency symbol if any
    s = re.sub(r"^[^\d\-+.]+", "", s)
    try:
        return float(s)
    except ValueError:
        return None


def _to_iso(d) -> Optional[str]:
    if isinstance(d, (datetime, pd.Timestamp)):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    return None


def _infer_slash_dayfirst(date_tokens: list[str]) -> bool:
    """For dd/mm vs mm/dd ambiguity: scan components for decisive evidence."""
    dayfirst_evidence = monthfirst_evidence = 0
    for t in date_tokens:
        parts = t.split("/")
        if len(parts) != 3:
            continue
        a, b = int(parts[0]), int(parts[1])
        if a > 12:
            dayfirst_evidence += 1   # first field must be a day  -> dd/mm/yyyy
        if b > 12:
            monthfirst_evidence += 1  # second field must be a day -> mm/dd/yyyy
    if dayfirst_evidence and not monthfirst_evidence:
        return True
    if monthfirst_evidence and not dayfirst_evidence:
        return False
    return False  # undecidable -> default mm/dd/yyyy (generator 'us')


def parse_dates_column(values: list) -> list[Optional[str]]:
    """Type-infer a whole date column and return ISO 'YYYY-MM-DD' strings/None.

    Native Excel datetimes pass straight through; string columns get a single
    inferred strptime format (ISO / DD-Mon-YYYY / dd-mm / mm-dd), disambiguating
    dd/mm vs mm/dd from the whole column's evidence.
    """
    # date *token* = first whitespace-delimited piece (drops trailing time)
    str_tokens: list[str] = []
    for v in values:
        if isinstance(v, (datetime, pd.Timestamp, date)):
            continue
        if _is_blank(v):
            continue
        str_tokens.append(str(v).strip().split()[0])

    fmt = None
    if str_tokens:
        if all(_ISO_RE.match(t) for t in str_tokens):
            fmt = "%Y-%m-%d"
        elif all(_MON_RE.match(t) for t in str_tokens):
            fmt = "%d-%b-%Y"
        elif all(_SLASH_RE.match(t) for t in str_tokens):
            fmt = "%d/%m/%Y" if _infer_slash_dayfirst(str_tokens) else "%m/%d/%Y"

    out: list[Optional[str]] = []
    for v in values:
        if isinstance(v, (datetime, pd.Timestamp, date)):
            out.append(_to_iso(v))
            continue
        if _is_blank(v):
            out.append(None)
            continue
        tok = str(v).strip().split()[0]
        if fmt:
            try:
                out.append(datetime.strptime(tok, fmt).date().isoformat())
                continue
            except ValueError:
                pass
        # last-resort: let pandas try
        try:
            ts = pd.to_datetime(tok, errors="coerce")
            out.append(_to_iso(ts) if ts is not pd.NaT and pd.notna(ts) else None)
        except Exception:
            out.append(None)
    return out


# --------------------------------------------------------------------------- #
# File discovery
# --------------------------------------------------------------------------- #
def discover_files(root: str) -> list[str]:
    """All .xlsx/.csv under ``root``. When an .xlsx and .csv share a stem in the
    same directory (the EDGAR sample ships both), keep only the .xlsx to avoid
    indexing duplicate rows."""
    found: list[str] = []
    for dirpath, _dirs, files in os.walk(root):
        xlsx_stems = {os.path.splitext(f)[0] for f in files
                      if f.lower().endswith((".xlsx", ".xls"))}
        for f in sorted(files):
            low = f.lower()
            if low.startswith("~$") or low.startswith("."):
                continue
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".xlsx", ".xls"):
                found.append(os.path.join(dirpath, f))
            elif ext.lower() == ".csv":
                if stem in xlsx_stems:
                    continue  # duplicate of the .xlsx in this dir
                found.append(os.path.join(dirpath, f))
    return sorted(found)


# --------------------------------------------------------------------------- #
# Sheet reading with header-row detection
# --------------------------------------------------------------------------- #
def _read_sheet_with_header(path: str, sheet) -> tuple[pd.DataFrame, str, float]:
    """Read one .xlsx sheet, auto-detecting the header row (scan first 6 rows)."""
    raw = pd.read_excel(path, sheet_name=sheet, engine="calamine",
                        header=None, dtype=object)
    if raw.empty:
        return raw, "unknown", 0.0
    best_r, best_score, best_fam = 0, -1.0, "unknown"
    for r in range(min(6, len(raw))):
        row = raw.iloc[r].tolist()
        hdr = [str(x) for x in row]
        nonnull = sum(1 for x in row if pd.notna(x))
        if nonnull == 0:
            continue
        fam, score = O.detect_family(hdr, str(sheet))
        score_adj = score * (nonnull / len(hdr))
        if score_adj > best_score:
            best_r, best_score, best_fam = r, score_adj, fam
    header = [str(x).strip() for x in raw.iloc[best_r].tolist()]
    data = raw.iloc[best_r + 1:].reset_index(drop=True)
    data.columns = header
    return data, best_fam, best_score


# --------------------------------------------------------------------------- #
# Record construction
# --------------------------------------------------------------------------- #
def _typed_columns(df: pd.DataFrame, canon_map: dict[str, str]) -> dict[str, list]:
    """Return {canonical_field: parsed-value-list} for the sheet."""
    cols: dict[str, list] = {}
    for raw_col, canon in canon_map.items():
        series = df[raw_col].tolist()
        if canon in O.DATE_FIELDS:
            cols[canon] = parse_dates_column(series)
        elif canon in O.NUMERIC_FIELDS:
            cols[canon] = [parse_number(v) for v in series]
        elif canon in O.CURRENCY_FIELDS:
            cols[canon] = [O.normalize_currency(v) or clean_str(v) for v in series]
        else:
            cols[canon] = [clean_str(v) for v in series]
    return cols


def _build_family_records(df: pd.DataFrame, family: str, relfile: str,
                          sheet: str) -> list[dict]:
    canon_map = O.canonicalize_headers(list(df.columns), family)
    typed = _typed_columns(df, canon_map)
    present = sorted(c for c in typed if not c.startswith("x_"))
    schema_id = f"{family}:{'|'.join(present)}"
    table_id = f"{relfile}::{sheet}"
    n = len(df)
    records = []
    for i in range(n):
        fields: dict = {}
        for canon, vals in typed.items():
            v = vals[i]
            if v is not None:
                fields[canon] = v
        # derived fields
        inst = fields.get("instrument_type") or fields.get("product")
        if inst is not None:
            fields["instrument"] = O.normalize_instrument_kind(inst)
        mat = fields.get("maturity_date")
        if isinstance(mat, str) and len(mat) >= 4 and mat[:4].isdigit():
            fields["maturity_year"] = int(mat[:4])
        if not fields:
            continue  # skip fully-empty rows
        records.append({
            "row_uid": f"{relfile}::{sheet}::{i}",
            "file": relfile,
            "sheet": sheet,
            "row_index": i,
            "table_family": family,
            "table_id": table_id,
            "schema_id": schema_id,
            "fields": fields,
        })
    return records


def _edgar_iso(v) -> Optional[str]:
    """EDGAR dates are YYYYMMDD ints/strings (period, ddate, filed)."""
    if _is_blank(v):
        return None
    s = re.sub(r"\D", "", str(v))[:8]
    if len(s) == 8:
        try:
            return datetime.strptime(s, "%Y%m%d").date().isoformat()
        except ValueError:
            return None
    iso = _to_iso(v)
    return iso


def _build_edgar_records(df: pd.DataFrame, family: str, relfile: str,
                         sheet: str) -> list[dict]:
    table_id = f"{relfile}::{sheet}"
    cols = {c.lower(): c for c in df.columns}
    records = []
    for i in range(len(df)):
        row = df.iloc[i]
        f: dict = {}

        def g(name):
            c = cols.get(name)
            return row[c] if c is not None else None

        if family == "edgar_submissions":
            f["company_name"] = clean_str(g("name"))
            f["form"] = clean_str(g("form"))
            f["fp"] = clean_str(g("fp"))
            f["country"] = clean_str(g("countryba"))
            f["sector"] = clean_str(g("sic"))
            fy = parse_number(g("fy"))
            if fy is not None:
                f["fy"] = int(fy)
            for canon, raw in (("period", "period"), ("filed", "filed")):
                iso = _edgar_iso(g(raw))
                if iso:
                    f[{"period": "as_of_date", "filed": "trade_date"}[canon]] = iso
            adsh = clean_str(g("adsh"))
            cik = clean_str(g("cik"))
            if adsh:
                f["instrument_id"] = adsh
            if cik:
                f["x_cik"] = cik
        else:  # edgar_facts
            f["tag"] = clean_str(g("tag"))
            uom = clean_str(g("uom"))
            if uom:
                f["uom"] = uom
                cur = O.normalize_currency(uom)
                if cur:
                    f["currency"] = cur
            val = parse_number(g("value"))
            if val is not None:
                f["value_num"] = val
            iso = _edgar_iso(g("ddate"))
            if iso:
                f["as_of_date"] = iso
            adsh = clean_str(g("adsh"))
            if adsh:
                f["instrument_id"] = adsh
            seg = clean_str(g("segments"))
            if seg:
                f["x_segments"] = seg

        f = {k: v for k, v in f.items() if v is not None}
        if not f:
            continue
        present = sorted(c for c in f if not c.startswith("x_"))
        records.append({
            "row_uid": f"{relfile}::{sheet}::{i}",
            "file": relfile,
            "sheet": sheet,
            "row_index": i,
            "table_family": family,
            "table_id": table_id,
            "schema_id": f"{family}:{'|'.join(present)}",
            "fields": f,
        })
    return records


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_file(path: str, root: Optional[str] = None) -> Iterator[dict]:
    """Yield normalized records for every sheet/table in one file."""
    relfile = os.path.relpath(path, root) if root else os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(path, dtype=object)
        sheet = os.path.splitext(os.path.basename(path))[0]
        edgar = O.detect_edgar_family(list(df.columns), path)
        if edgar:
            yield from _build_edgar_records(df, edgar, relfile, sheet)
        else:
            fam, _ = O.detect_family(list(df.columns), sheet)
            yield from _build_family_records(df, fam, relfile, sheet)
        return

    xl = pd.ExcelFile(path, engine="calamine")
    for sheet in xl.sheet_names:
        df, fam, _score = _read_sheet_with_header(path, sheet)
        if df.empty:
            continue
        edgar = O.detect_edgar_family(list(df.columns), os.path.basename(path))
        if edgar:
            yield from _build_edgar_records(df, edgar, relfile, str(sheet))
        else:
            yield from _build_family_records(df, fam, relfile, str(sheet))


def load_folder(root: str, files: Optional[Iterable[str]] = None) -> Iterator[dict]:
    """Yield normalized records for every file under ``root``."""
    paths = list(files) if files is not None else discover_files(root)
    for p in paths:
        try:
            yield from load_file(p, root=root)
        except Exception as e:  # one bad file shouldn't kill the whole ingest
            print(f"[ingest] WARN failed to load {p}: {e}")
