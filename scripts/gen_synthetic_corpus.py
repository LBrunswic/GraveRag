#!/usr/bin/env python
"""Generate a diverse synthetic *trading-floor* spreadsheet corpus.

Produces ~20-30 multi-sheet ``.xlsx`` workbooks covering the five trading-floor
table families documented in the finance-data-expert KB:

    1. Trade Blotter
    2. Swap / Bond Term Sheet
    3. Positions & P&L
    4. Counterparty / ISDA / CSA register
    5. Market-reference / instrument-static lookup

Design goals (see experts/finance-data/entries/trading-floor-schemas-and-synthetic-data--2026-06-22.md):
  * **Well-formed identifiers** -- ISIN / CUSIP / LEI / FIGI are *minted* (real
    check-digit math via ``python-stdnum``), so they pass ``is_valid``.
  * **Realistic conventions** -- day-counts (30/360, ACT/360, ACT/365F,
    ACT/ACT), float indices (SOFR/EURIBOR/SONIA/TONA/SARON), currencies,
    governing law (English/New York), ISDA 2002/1992, CSA Threshold/MTA/IA.
  * **Diversity** -- schema drift across files (header casing/order, column-name
    synonyms, date formats, number formatting), 20-40% free-text notes,
    5-15% missing values, and cross-references (shared trade_id / LEI / ISIN /
    instrument_id) so join-style queries work.
  * **Answerability** -- rows matching e.g. "USD interest-rate swaps maturing in
    2027 with notional over 50M" are guaranteed to exist.

Deterministic given ``--seed``. Fully offline.

Usage:
    python scripts/gen_synthetic_corpus.py --seed 42 --out data/synthetic --n-workbooks 24
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from stdnum import cusip as cusip_mod
from stdnum import figi as figi_mod
from stdnum import isin as isin_mod
from stdnum.gb import sedol as sedol_mod
from stdnum.iso7064 import mod_97_10

# --------------------------------------------------------------------------- #
# Domain vocabularies (the "realism cues")
# --------------------------------------------------------------------------- #
CCY_WEIGHTS = {
    "USD": 0.34, "EUR": 0.26, "GBP": 0.14, "JPY": 0.10,
    "CHF": 0.06, "CAD": 0.05, "AUD": 0.05,
}
# Relative notional scaling so magnitudes stay currency-consistent (JPY ~150x).
CCY_SCALE = {"USD": 1.0, "EUR": 1.0, "GBP": 1.0, "JPY": 150.0,
             "CHF": 1.0, "CAD": 1.0, "AUD": 1.0}
FLOAT_INDEX = {"USD": "SOFR", "EUR": "EURIBOR", "GBP": "SONIA",
               "JPY": "TONA", "CHF": "SARON", "CAD": "CORRA", "AUD": "BBSW"}
ISO_COUNTRY = {"USD": "US", "EUR": "DE", "GBP": "GB", "JPY": "JP",
               "CHF": "CH", "CAD": "CA", "AUD": "AU"}

BOOKS = ["RATES", "CREDIT", "FX", "EQ", "GOVT", "COMMOD"]
INSTRUMENT_TYPES = ["IRS", "BASIS_SWAP", "CDS", "FX_SPOT", "FX_FWD",
                    "BOND", "EQUITY", "OPTION", "COMMOD_SWAP", "COMMOD_FWD"]
# Each instrument type sits on exactly one desk -- this is how a real trading
# floor books trades (a RATES desk holds rates products, CREDIT holds credit,
# COMMOD holds commodities, ...). Used to condition ``book`` on the instrument
# so the blotter is internally coherent (was sampled independently before).
DESK_FOR_ITYPE = {
    "IRS": "RATES", "BASIS_SWAP": "RATES",
    "CDS": "CREDIT",
    "FX_SPOT": "FX", "FX_FWD": "FX",
    "BOND": "GOVT",
    "EQUITY": "EQ", "OPTION": "EQ",
    "COMMOD_SWAP": "COMMOD", "COMMOD_FWD": "COMMOD",
}
TRADE_STATUS = ["NEW", "CONFIRMED", "SETTLED", "AMENDED", "CANCELLED"]
PRODUCTS = ["IRS", "BASIS_SWAP", "CDS", "FIXED_BOND", "FRN"]
DAYCOUNT_FIXED = ["30/360", "ACT/365F", "ACT/ACT"]
DAYCOUNT_FLOAT = ["ACT/360", "ACT/365F", "ACT/ACT"]
PAY_FREQ = ["Annual", "SemiAnnual", "Quarterly"]
GOV_LAW = ["English law", "New York law", "English law", "New York law",
           "Japanese law", "French law"]
ISDA_VERSION = ["ISDA 2002", "ISDA 1992"]
RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB",
           "BBB-", "BB+", "BB", "B+", "CCC"]
SECTORS = ["Bank", "Hedge Fund", "Asset Manager", "Insurer", "Pension Fund",
           "Sovereign", "Corporate", "Broker-Dealer", "CCP"]
EXCHANGES = ["XNYS", "XNAS", "XLON", "XETR", "XTKS", "XSWX", "XTSE", "XASX"]
ASSET_CLASS = ["RATES", "CREDIT", "EQUITY", "GOVT", "FX", "COMMOD"]
# Commodity root symbols (energy / metals / ags) for COMMOD-asset-class statics.
COMMOD_SYMBOLS = ["CL", "BRN", "NG", "HO", "RB", "GC", "SI", "HG",
                  "PL", "PA", "ZW", "ZC", "ZS", "XAU", "XAG"]
COLLATERAL = ["Cash (USD)", "Cash (EUR)", "US Treasuries",
              "G7 government bonds", "Cash and G7 govvies",
              "Cash (USD), US Treasuries (haircut 2%)"]

BANK_STEMS = ["Meridian", "Northgate", "Sterling", "Cavendish", "Helvetia",
              "Aurora", "Pinnacle", "Concord", "Westbridge", "Halcyon",
              "Brunswick", "Lyonnaise", "Tanaka", "Drachen", "Kestrel",
              "Albion", "Granite", "Solstice", "Marigold", "Onyx",
              "Vanguard Peak", "Cromwell", "Belvedere", "Castellan"]
BANK_SUFFIX = ["Capital", "Securities", "Bank", "Partners LP", "Asset Mgmt",
               "Global Markets", "Investment Bank", "Trading Ltd",
               "Financial Group", "Holdings", "Advisors", "Funds plc"]

# Free-text fragments ------------------------------------------------------- #
MACRO_EVENTS = ["FOMC", "ECB meeting", "BoE decision", "NFP print",
                "CPI release", "quarter-end", "the Treasury auction",
                "BoJ YCC review", "month-end fixing"]
BLOTTER_NOTES = [
    "partial unwind ahead of {event}",
    "novation to {cpty}",
    "rolled from prior quarter",
    "client risk-reduction flow",
    "fat-finger amended, corrected notional",
    "back-to-back hedge for {book} desk",
    "compression / netting trade",
    "off-market rate agreed with {cpty}",
    "block trade, give-up to {cpty}",
    "delta hedge vs option book",
    "curve steepener leg",
    "see term sheet {iid} for full economics",
]
DESK_NOTES = [
    "DV01 within desk limits",
    "added duration into {event}",
    "{ccy} curve steepened, marked the book up",
    "reduced credit exposure to {cpty}",
    "vega trimmed post {event}",
    "carry positive, holding through {event}",
    "marked to mid; broker quotes wide",
    "stop reviewed by risk",
]
CSA_CLAUSES = [
    "Threshold zero for {cpty}; full daily margining.",
    "MTA {mta} {ccy}; eligible collateral: {coll}.",
    "Independent Amount {ia}% of notional posted to a segregated account.",
    "Variation Margin only; no IA under this CSA.",
    "Para 13 elections per {law}; calculation agent is the non-defaulting party.",
    "Disputed amounts resolved per the dispute resolution provisions.",
]

# --------------------------------------------------------------------------- #
# Identifier minting (real check digits via python-stdnum)
# --------------------------------------------------------------------------- #
_CUSIP_ALPHABET = string.digits + string.ascii_uppercase  # 0-9 A-Z
_LEI_ALPHABET = string.digits + string.ascii_uppercase
# FIGI: 3rd char must be 'G'; no vowels allowed in the consonant body.
_FIGI_CONS = "".join(c for c in string.ascii_uppercase if c not in "AEIOU")
_FIGI_BODY = string.digits + _FIGI_CONS
# SEDOL: 6-char body (no vowels) + check digit; modern SEDOLs start with a letter.
_SEDOL_CONS = "".join(c for c in string.ascii_uppercase if c not in "AEIOU")
_SEDOL_BODY = string.digits + _SEDOL_CONS


def mint_cusip(rng: np.random.Generator) -> str:
    base = "".join(rng.choice(list(_CUSIP_ALPHABET), size=8))
    return base + cusip_mod.calc_check_digit(base)


def mint_isin_from_cusip(cusip_str: str, country: str = "US") -> str:
    """US/CA ISINs embed the 9-char CUSIP."""
    body = country + cusip_str
    return body + isin_mod.calc_check_digit(body)


def mint_sedol(rng: np.random.Generator) -> str:
    """Modern UK/Ireland SEDOL: leading consonant + 5 no-vowel chars + check."""
    body = (str(rng.choice(list(_SEDOL_CONS)))
            + "".join(rng.choice(list(_SEDOL_BODY), size=5)))
    return body + sedol_mod.calc_check_digit(body)


def mint_gb_isin(rng: np.random.Generator) -> str:
    """GB ISIN built the real way: GB00 + 7-char SEDOL + Luhn check digit."""
    return sedol_mod.to_isin(mint_sedol(rng))


def mint_isin(rng: np.random.Generator, country: str) -> str:
    if country in ("US", "CA"):
        return mint_isin_from_cusip(mint_cusip(rng), country)
    if country == "GB":
        return mint_gb_isin(rng)
    nsin = "".join(rng.choice(list(_CUSIP_ALPHABET), size=9))
    body = country + nsin
    return body + isin_mod.calc_check_digit(body)


def mint_lei(rng: np.random.Generator) -> str:
    lou = "".join(rng.choice(list(_LEI_ALPHABET), size=4))
    entity = "".join(rng.choice(list(_LEI_ALPHABET), size=12))
    body = lou + "00" + entity  # 18 chars
    return body + mod_97_10.calc_check_digits(body)


def mint_figi(rng: np.random.Generator) -> str:
    # BBG + 8 consonant/digit body + 1 check digit  -> 12 chars.
    base = "BBG" + "".join(rng.choice(list(_FIGI_BODY), size=8))
    return base + figi_mod.calc_check_digit(base)


# --------------------------------------------------------------------------- #
# Small numeric / date helpers
# --------------------------------------------------------------------------- #
def weighted_ccy(rng: np.random.Generator) -> str:
    keys = list(CCY_WEIGHTS)
    return str(rng.choice(keys, p=[CCY_WEIGHTS[k] for k in keys]))


def biz_day(d: date) -> date:
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def rand_date(rng: np.random.Generator, start: date, end: date) -> date:
    span = (end - start).days
    return biz_day(start + timedelta(days=int(rng.integers(0, span + 1))))


def round_notional(x: float) -> float:
    if x >= 1e8:
        return float(round(x / 1e7) * 1e7)
    if x >= 1e7:
        return float(round(x / 1e6) * 1e6)
    if x >= 1e6:
        return float(round(x / 1e5) * 1e5)
    return float(round(x / 1e4) * 1e4)


def notional_for(rng: np.random.Generator, itype: str, ccy: str) -> float:
    medians = {
        "IRS": 45e6, "BASIS_SWAP": 60e6, "CDS": 12e6,
        "FX_SPOT": 18e6, "FX_FWD": 22e6, "FIXED_BOND": 6e6,
        "BOND": 6e6, "FRN": 8e6, "EQUITY": 3e6, "OPTION": 5e6,
        "COMMOD_SWAP": 15e6, "COMMOD_FWD": 12e6, "COMMOD": 14e6,
    }
    med = medians.get(itype, 20e6)
    val = float(rng.lognormal(mean=np.log(med), sigma=0.85))
    val *= CCY_SCALE.get(ccy, 1.0)
    return round_notional(val)


# --------------------------------------------------------------------------- #
# Universe builders -- one coherent, cross-referenced world
# --------------------------------------------------------------------------- #
def build_counterparties(rng, fake, n=42):
    rows = []
    used = set()
    for i in range(n):
        stem = BANK_STEMS[i % len(BANK_STEMS)]
        suffix = str(rng.choice(BANK_SUFFIX))
        name = f"{stem} {suffix}"
        if name in used:
            name = f"{stem} {suffix} {i}"
        used.add(name)
        ccy = weighted_ccy(rng)
        rating = str(rng.choice(RATINGS, p=_rating_weights()))
        csa = rng.random() < 0.82
        # Higher-rated names get lower (often zero) thresholds.
        rank = RATINGS.index(rating)
        thr = 0.0 if rng.random() < 0.4 else round_notional(
            float(rng.uniform(1e6, 50e6)) * (1 + rank / 10))
        mta = float(rng.choice([100_000, 250_000, 500_000]))
        ia = round(float(rng.choice([0, 0, 0, 1, 2, 3, 5])), 0)
        law = str(rng.choice(GOV_LAW))
        agree = rand_date(rng, date(2008, 1, 1), date(2024, 12, 31))
        coll = str(rng.choice(COLLATERAL))
        clause = ""
        if rng.random() < 0.55:
            tmpl = str(rng.choice(CSA_CLAUSES))
            clause = tmpl.format(cpty=name, mta=f"{mta:,.0f}", ccy=ccy,
                                 coll=coll, ia=int(ia), law=law)
        rows.append(dict(
            counterparty_id=f"CPTY-{i+1:03d}",
            counterparty_name=name,
            lei=mint_lei(rng),
            parent=name if rng.random() < 0.7 else f"{stem} Group Holdings",
            country=ISO_COUNTRY.get(ccy, "US"),
            sector=str(rng.choice(SECTORS)),
            internal_rating=rating,
            isda_version=str(rng.choice(ISDA_VERSION, p=[0.7, 0.3])),
            agreement_date=agree,
            governing_law=law,
            csa_in_place="Y" if csa else "N",
            threshold=thr if csa else 0.0,
            minimum_transfer_amount=mta if csa else 0.0,
            independent_amount_pct=ia if csa else 0.0,
            base_currency=ccy,
            eligible_collateral=coll if csa else "",
            netting="Y" if rng.random() < 0.9 else "N",
            clause_text=clause,
        ))
    return pd.DataFrame(rows)


def _rating_weights():
    w = np.array([3, 4, 6, 7, 9, 11, 10, 9, 8, 6, 4, 3, 2, 1], dtype=float)
    return (w / w.sum()).tolist()


def build_instruments(rng, fake, cptys, n=130):
    rows = []
    lei_pool = cptys["lei"].tolist()
    for i in range(n):
        ccy = weighted_ccy(rng)
        ac = str(rng.choice(ASSET_CLASS, p=[0.20, 0.16, 0.28, 0.18, 0.10, 0.08]))
        cusip = mint_cusip(rng)
        country = ISO_COUNTRY.get(ccy, "US")
        isin = (mint_isin_from_cusip(cusip, country)
                if country in ("US", "CA") else mint_isin(rng, country))
        if ac == "EQUITY":
            ticker = "".join(rng.choice(list(string.ascii_uppercase), size=int(rng.integers(2, 5))))
        elif ac == "COMMOD":
            ticker = f"{str(rng.choice(COMMOD_SYMBOLS))}{int(rng.integers(1, 13)):02d}"
        else:
            ticker = f"{str(rng.choice(BANK_STEMS))[:4].upper()}{int(rng.integers(20, 55))}"
        rows.append(dict(
            instrument_id=f"INS-{i+1:04d}",
            ticker=ticker,
            isin=isin,
            cusip=cusip,
            figi=mint_figi(rng),
            asset_class=ac,
            sector=str(rng.choice(SECTORS)),
            primary_exchange=str(rng.choice(EXCHANGES)),
            currency=ccy,
            issuer_lei=str(rng.choice(lei_pool)),
        ))
    return pd.DataFrame(rows)


def build_term_sheets(rng, fake, cptys, n=220):
    rows = []
    for i in range(n):
        ccy = weighted_ccy(rng)
        # IRS-heavy so the canonical sample query is well populated.
        product = str(rng.choice(PRODUCTS, p=[0.42, 0.10, 0.13, 0.20, 0.15]))
        trade_dt = rand_date(rng, date(2022, 1, 3), date(2026, 5, 29))
        eff = biz_day(trade_dt + timedelta(days=2))
        tenor_y = int(rng.choice([1, 2, 3, 4, 5, 7, 10, 15, 20, 30],
                                 p=[.06, .12, .16, .12, .16, .12, .12, .06, .04, .04]))
        mat = biz_day(eff + timedelta(days=int(tenor_y * 365.25)))
        itype = "IRS" if product in ("IRS", "BASIS_SWAP") else (
            "CDS" if product == "CDS" else "BOND")
        notion = notional_for(rng, "IRS" if itype == "IRS" else product, ccy)
        is_bond = product in ("FIXED_BOND", "FRN")
        cpty = cptys.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0]
        cusip = mint_cusip(rng)
        country = ISO_COUNTRY.get(ccy, "US")
        isin = (mint_isin_from_cusip(cusip, country)
                if country in ("US", "CA") else mint_isin(rng, country))
        rate_draw = round(float(rng.uniform(0.5, 6.0)), 3)
        # --- product-coherent leg economics ------------------------------- #
        if product == "CDS":
            # CDS: standardised *running coupon* (100 or 500 bps, expressed as a
            # %), a positive *par spread*, and NO floating index (the premium leg
            # is the fixed running coupon, not an index + margin).
            ts_fixed_rate = float(rng.choice([1.0, 5.0]))     # 100/500 bps -> %
            ts_coupon = np.nan
            ts_float_index = ""
            ts_spread = int(rng.integers(20, 601))            # par spread (bps)
        elif product == "FRN":
            # FRN: a *floating* coupon = float index + quoted margin; no fixed
            # coupon and no fixed rate.
            ts_fixed_rate = np.nan
            ts_coupon = np.nan
            ts_float_index = FLOAT_INDEX.get(ccy, "SOFR")
            ts_spread = int(rng.integers(5, 251))             # discount margin (bps)
        elif product == "FIXED_BOND":
            # Fixed-rate bond: a fixed coupon, no float index, no spread.
            ts_fixed_rate = rate_draw
            ts_coupon = rate_draw
            ts_float_index = ""
            ts_spread = np.nan
        else:  # IRS / BASIS_SWAP -- fixed leg vs a floating index leg
            ts_fixed_rate = rate_draw
            ts_coupon = np.nan
            ts_float_index = FLOAT_INDEX.get(ccy, "SOFR")
            ts_spread = int(rng.integers(-20, 151))
        rows.append(dict(
            instrument_id=f"TS-{i+1:04d}",
            isin=isin if is_bond or rng.random() < 0.4 else "",
            cusip=cusip if is_bond else "",
            product=product,
            trade_date=trade_dt,
            effective_date=eff,
            maturity_date=mat,
            tenor=f"{tenor_y}Y",
            notional=notion,
            currency=ccy,
            fixed_rate=ts_fixed_rate,
            coupon=ts_coupon,
            float_index=ts_float_index,
            spread_bps=ts_spread,
            fixed_daycount=str(rng.choice(DAYCOUNT_FIXED)),
            float_daycount=str(rng.choice(DAYCOUNT_FLOAT)),
            pay_frequency=str(rng.choice(PAY_FREQ, p=[0.4, 0.4, 0.2])),
            bus_day_convention="ModifiedFollowing",
            governing_law=str(rng.choice(GOV_LAW)),
            counterparty_name=cpty["counterparty_name"],
            counterparty_lei=cpty["lei"],
        ))

    # --- guaranteed cohort: USD IRS maturing in 2027 with notional > 50M ---
    # (makes the canonical sample query robustly answerable; realistic for a
    # rates book to hold a cluster of such swaps).
    base = len(rows)
    for j in range(14):
        notion = round_notional(float(rng.uniform(55e6, 400e6)))
        mat = biz_day(date(2027, 1, 15) + timedelta(days=int(rng.integers(0, 350))))
        trade_dt = biz_day(date(2024, 1, 2) + timedelta(days=int(rng.integers(0, 500))))
        eff = biz_day(trade_dt + timedelta(days=2))
        cpty = cptys.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0]
        rows.append(dict(
            instrument_id=f"TS-{base + j + 1:04d}",
            isin="", cusip="", product="IRS",
            trade_date=trade_dt, effective_date=eff, maturity_date=mat,
            tenor="3Y", notional=notion, currency="USD",
            fixed_rate=round(float(rng.uniform(2.5, 5.0)), 3), coupon=np.nan,
            float_index="SOFR", spread_bps=int(rng.integers(-10, 40)),
            fixed_daycount="30/360", float_daycount="ACT/360",
            pay_frequency=str(rng.choice(["Annual", "SemiAnnual"])),
            bus_day_convention="ModifiedFollowing",
            governing_law=str(rng.choice(["English law", "New York law"])),
            counterparty_name=cpty["counterparty_name"],
            counterparty_lei=cpty["lei"],
        ))

    # --- guaranteed cohort: EUR fixed-rate bonds with notional > 10M ---
    # (a EUR credit/govt book realistically holds a handful of benchmark-size
    # lines; keeps the "EUR fixed bonds over 10M" query robustly answerable
    # without inflating the global bond-notional distribution).
    base = len(rows)
    for j in range(6):
        notion = round_notional(float(rng.uniform(12e6, 80e6)))
        trade_dt = rand_date(rng, date(2022, 6, 1), date(2025, 12, 15))
        eff = biz_day(trade_dt + timedelta(days=2))
        tenor_y = int(rng.choice([3, 5, 7, 10]))
        mat = biz_day(eff + timedelta(days=int(tenor_y * 365.25)))
        cpty = cptys.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0]
        cpn = round(float(rng.uniform(1.5, 5.5)), 3)
        rows.append(dict(
            instrument_id=f"TS-{base + j + 1:04d}",
            isin=mint_isin(rng, "DE"), cusip=mint_cusip(rng), product="FIXED_BOND",
            trade_date=trade_dt, effective_date=eff, maturity_date=mat,
            tenor=f"{tenor_y}Y", notional=notion, currency="EUR",
            fixed_rate=cpn, coupon=cpn, float_index="", spread_bps=np.nan,
            fixed_daycount=str(rng.choice(DAYCOUNT_FIXED)),
            float_daycount=str(rng.choice(DAYCOUNT_FLOAT)),
            pay_frequency=str(rng.choice(["Annual", "SemiAnnual"])),
            bus_day_convention="ModifiedFollowing",
            governing_law=str(rng.choice(GOV_LAW)),
            counterparty_name=cpty["counterparty_name"],
            counterparty_lei=cpty["lei"],
        ))
    df = pd.DataFrame(rows)
    return df


def build_blotter(rng, fake, cptys, term_sheets, instruments, n=2100):
    rows = []
    swap_ts = term_sheets[term_sheets["product"].isin(["IRS", "BASIS_SWAP"])]
    bond_ts = term_sheets[term_sheets["product"].isin(["FIXED_BOND", "FRN"])]
    for i in range(n):
        itype = str(rng.choice(
            INSTRUMENT_TYPES,
            #   IRS  BASIS  CDS  FXspt FXfwd BOND  EQ   OPT  CmSwp CmFwd
            p=[0.27, 0.05, 0.10, 0.09, 0.09, 0.13, 0.11, 0.06, 0.055, 0.045]))
        trade_dt = rand_date(rng, date(2023, 1, 2), date(2026, 6, 19))
        ts_link = ""
        isin = cusip = ""
        maturity = None
        cpty = cptys.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0]
        if itype in ("IRS", "BASIS_SWAP") and len(swap_ts):
            ts = swap_ts.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0]
            ts_link, ccy, notion = ts["instrument_id"], ts["currency"], ts["notional"]
            maturity = ts["maturity_date"]
            rate = round(float(rng.uniform(0.5, 6.0)), 3)
        elif itype == "BOND" and len(bond_ts):
            ts = bond_ts.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0]
            ts_link, ccy, notion = ts["instrument_id"], ts["currency"], ts["notional"]
            isin, cusip, maturity = ts["isin"], ts["cusip"], ts["maturity_date"]
            rate = round(float(rng.uniform(80, 120)), 3)  # clean price
        elif itype in ("EQUITY", "OPTION"):
            inst = instruments[instruments["asset_class"] == "EQUITY"]
            inst = inst.sample(1, random_state=int(rng.integers(0, 1 << 31))).iloc[0] \
                if len(inst) else instruments.sample(1).iloc[0]
            ccy = inst["currency"]
            isin, cusip = inst["isin"], inst["cusip"]
            notion = notional_for(rng, itype, ccy)
            rate = round(float(rng.uniform(5, 850)), 2)
            if itype == "OPTION":
                maturity = biz_day(trade_dt + timedelta(days=int(rng.integers(30, 730))))
        elif itype == "CDS":
            ccy = weighted_ccy(rng)
            notion = notional_for(rng, "CDS", ccy)
            rate = int(rng.integers(25, 600))  # spread bps
            maturity = biz_day(trade_dt + timedelta(days=int(rng.choice([1, 3, 5, 7, 10]) * 365)))
        elif itype in ("FX_SPOT", "FX_FWD"):
            ccy = weighted_ccy(rng)
            notion = notional_for(rng, itype, ccy)
            rate = round(float(rng.uniform(0.6, 165.0)), 4)
            if itype == "FX_FWD":
                maturity = biz_day(trade_dt + timedelta(days=int(rng.integers(7, 365))))
        else:  # COMMOD_SWAP / COMMOD_FWD -- self-contained commodity trade
            ccy = weighted_ccy(rng)
            notion = notional_for(rng, itype, ccy)
            rate = round(float(rng.uniform(15.0, 2200.0)), 2)  # commodity price level
            if itype == "COMMOD_FWD":
                maturity = biz_day(trade_dt + timedelta(days=int(rng.integers(30, 540))))

        if itype in ("IRS", "BASIS_SWAP", "CDS"):
            direction = str(rng.choice(["PAY", "RECEIVE"]))
        else:
            direction = str(rng.choice(["BUY", "SELL"]))

        comment = ""
        if rng.random() < 0.32:  # ~32% populated free text
            tmpl = str(rng.choice(BLOTTER_NOTES))
            comment = tmpl.format(event=str(rng.choice(MACRO_EVENTS)),
                                  cpty=cpty["counterparty_name"],
                                  book=str(rng.choice(BOOKS)), iid=ts_link or "n/a")
            if rng.random() < 0.25:
                comment += " " + fake.sentence(nb_words=6)

        rows.append(dict(
            trade_id=f"TRD-{trade_dt.year}-{i+1:06d}",
            trade_timestamp=datetime(trade_dt.year, trade_dt.month, trade_dt.day,
                                     int(rng.integers(7, 18)), int(rng.integers(0, 60))),
            trade_date=trade_dt,
            book=DESK_FOR_ITYPE[itype],  # desk conditioned on the instrument
            trader=fake.last_name().upper()[:6] + str(rng.integers(1, 99)),
            instrument_type=itype,
            instrument_id=ts_link,
            direction=direction,
            notional=notion,
            currency=ccy,
            price_or_rate=rate,
            counterparty_name=cpty["counterparty_name"],
            counterparty_lei=cpty["lei"],
            isin=isin,
            cusip=cusip,
            maturity_date=maturity,
            status=str(rng.choice(TRADE_STATUS, p=[0.12, 0.4, 0.35, 0.08, 0.05])),
            comments=comment,
        ))
    return pd.DataFrame(rows)


def build_positions(rng, fake, term_sheets, instruments, n=1300):
    rows = []
    as_of_dates = [biz_day(date(2026, 3, 31)), biz_day(date(2026, 5, 29)),
                   biz_day(date(2026, 6, 19))]
    # Build a pool of (book, instrument_id, currency, notional, kind)
    pool = []
    for _, r in term_sheets.iterrows():
        kind = "RATES" if r["product"] in ("IRS", "BASIS_SWAP") else (
            "CREDIT" if r["product"] == "CDS" else "GOVT")
        pool.append((kind, r["instrument_id"], r["currency"], r["notional"],
                     r["product"], r.get("tenor", "5Y")))
    for _, r in instruments[instruments["asset_class"] == "EQUITY"].iterrows():
        pool.append(("EQ", r["instrument_id"], r["currency"],
                     notional_for(rng, "EQUITY", r["currency"]), "EQUITY", "0Y"))
    for _, r in instruments[instruments["asset_class"] == "COMMOD"].iterrows():
        pool.append(("COMMOD", r["instrument_id"], r["currency"],
                     notional_for(rng, "COMMOD", r["currency"]), "COMMOD", "1Y"))
    idx = rng.integers(0, len(pool), size=n)
    for k, j in enumerate(idx):
        book, iid, ccy, notion, product, tenor = pool[int(j)]
        as_of = as_of_dates[int(rng.integers(0, len(as_of_dates)))]
        mark = float(rng.uniform(0.92, 1.08))
        mv = round_notional(notion * mark) if product != "EQUITY" else round(notion * mark, 2)
        upnl = float(rng.normal(0, abs(notion) * 0.012))
        rpnl = float(rng.normal(0, abs(notion) * 0.004))
        tenor_y = float(str(tenor).rstrip("Yy") or 5)
        dv01 = (round(abs(notion) * tenor_y / 1e4 * float(rng.uniform(0.8, 1.2)), 2)
                if book in ("RATES", "GOVT") else np.nan)
        cs01 = (round(abs(notion) / 1e4 * float(rng.uniform(0.8, 1.2)), 2)
                if book == "CREDIT" else np.nan)
        delta = (round(float(rng.uniform(-1, 1)) * abs(notion), 0)
                 if book in ("EQ", "COMMOD") else np.nan)
        commentary = ""
        if rng.random() < 0.25:
            commentary = str(rng.choice(DESK_NOTES)).format(
                event=str(rng.choice(MACRO_EVENTS)), ccy=ccy,
                cpty=str(rng.choice(BANK_STEMS)))
        rows.append(dict(
            as_of_date=as_of,
            book=book,
            instrument_id=iid,
            currency=ccy,
            quantity=round(notion / mark, 0),
            notional=notion,
            market_value=mv,
            unrealized_pnl=round(upnl, 2),
            realized_pnl=round(rpnl, 2),
            dv01=dv01,
            cs01=cs01,
            delta=delta,
            desk_commentary=commentary,
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Schema-drift rendering
# --------------------------------------------------------------------------- #
# canonical -> list of synonym display names (raw); a casing transform is then
# applied to whichever synonym the variant selects.
SYNONYMS = {
    "trade_id": ["trade_id", "Trade ID", "deal_ref", "TradeReference"],
    "trade_timestamp": ["trade_timestamp", "Timestamp", "exec_time"],
    "trade_date": ["trade_date", "Trade Date", "dealt_date", "TradeDt"],
    "book": ["book", "Desk", "Book", "trading_book"],
    "trader": ["trader", "Trader", "dealer", "trader_id"],
    "instrument_type": ["instrument_type", "Product Type", "asset_type", "instr_type"],
    "instrument_id": ["instrument_id", "Instrument ID", "instr_ref", "term_sheet_ref"],
    "direction": ["direction", "Side", "buy_sell", "pay_receive"],
    "notional": ["notional", "Notional", "Nominal", "Notional Amount", "face_amount"],
    "currency": ["currency", "Ccy", "CCY", "Currency"],
    "price_or_rate": ["price_or_rate", "Price/Rate", "rate", "level"],
    "counterparty_name": ["counterparty_name", "Counterparty", "cpty", "Counterparty Name"],
    "counterparty_lei": ["counterparty_lei", "Cpty LEI", "lei", "Counterparty LEI"],
    "lei": ["lei", "LEI", "legal_entity_id"],
    "isin": ["isin", "ISIN", "ISIN Code", "isin_code"],
    "cusip": ["cusip", "CUSIP", "Cusip"],
    "figi": ["figi", "FIGI", "bbg_figi"],
    "maturity_date": ["maturity_date", "Maturity", "Maturity Date", "mat_dt", "expiry"],
    "status": ["status", "Status", "trade_status"],
    "comments": ["comments", "Comments", "notes", "remark"],
    # term sheet
    "product": ["product", "Product", "instrument", "prod_type"],
    "effective_date": ["effective_date", "Effective Date", "start_date"],
    "tenor": ["tenor", "Tenor", "term"],
    "fixed_rate": ["fixed_rate", "Fixed Rate", "fixed_leg_rate"],
    "coupon": ["coupon", "Coupon", "coupon_rate"],
    "float_index": ["float_index", "Float Index", "floating_index", "ref_rate"],
    "spread_bps": ["spread_bps", "Spread (bps)", "spread", "margin_bps"],
    "fixed_daycount": ["fixed_daycount", "Fixed Day Count", "fixed_dcc"],
    "float_daycount": ["float_daycount", "Float Day Count", "float_dcc"],
    "pay_frequency": ["pay_frequency", "Payment Frequency", "freq", "pay_freq"],
    "bus_day_convention": ["bus_day_convention", "Business Day Convention", "bdc"],
    "governing_law": ["governing_law", "Governing Law", "law"],
    # positions
    "as_of_date": ["as_of_date", "As Of Date", "cob_date", "valuation_date"],
    "quantity": ["quantity", "Quantity", "qty"],
    "market_value": ["market_value", "Market Value", "MtM", "mtm_value"],
    "unrealized_pnl": ["unrealized_pnl", "Unrealized PnL", "uPnL", "unreal_pl"],
    "realized_pnl": ["realized_pnl", "Realized PnL", "rPnL"],
    "dv01": ["dv01", "DV01", "pv01"],
    "cs01": ["cs01", "CS01"],
    "delta": ["delta", "Delta"],
    "desk_commentary": ["desk_commentary", "Desk Commentary", "comment"],
    # counterparty register
    "counterparty_id": ["counterparty_id", "Cpty ID", "cp_id"],
    "parent": ["parent", "Parent", "parent_entity"],
    "country": ["country", "Country", "domicile"],
    "sector": ["sector", "Sector", "industry"],
    "internal_rating": ["internal_rating", "Internal Rating", "rating"],
    "isda_version": ["isda_version", "ISDA Version", "isda"],
    "agreement_date": ["agreement_date", "Agreement Date", "isda_date"],
    "csa_in_place": ["csa_in_place", "CSA In Place", "csa_flag"],
    "threshold": ["threshold", "Threshold", "csa_threshold"],
    "minimum_transfer_amount": ["minimum_transfer_amount", "MTA", "min_transfer_amt"],
    "independent_amount_pct": ["independent_amount_pct", "Independent Amount (%)", "ia_pct"],
    "base_currency": ["base_currency", "Base Currency", "base_ccy"],
    "eligible_collateral": ["eligible_collateral", "Eligible Collateral", "collateral"],
    "netting": ["netting", "Netting", "close_out_netting"],
    "clause_text": ["clause_text", "Clause Text", "csa_terms", "para13"],
    # instrument static
    "ticker": ["ticker", "Ticker", "symbol"],
    "asset_class": ["asset_class", "Asset Class", "assetclass"],
    "primary_exchange": ["primary_exchange", "Primary Exchange", "mic", "exchange"],
    "issuer_lei": ["issuer_lei", "Issuer LEI", "issuer"],
}

DATE_FORMATS = {
    "iso": "%Y-%m-%d",
    "eu": "%d/%m/%Y",
    "us": "%m/%d/%Y",
    "mon": "%d-%b-%Y",
}
DATE_COLS = {"trade_date", "trade_timestamp", "maturity_date", "effective_date",
             "agreement_date", "as_of_date"}
NUMERIC_TEXT_COLS = {"notional", "market_value", "threshold",
                     "minimum_transfer_amount"}
# Columns we are willing to blank out (5-15%), per family-agnostic policy.
OPTIONAL_COLS = {"comments", "desk_commentary", "clause_text", "spread_bps",
                 "internal_rating", "figi", "isin", "cusip", "coupon",
                 "fixed_rate", "eligible_collateral", "parent", "tenor",
                 "counterparty_lei", "delta", "cs01", "dv01", "trader"}


def _case(name: str, style: str) -> str:
    if style == "snake":
        return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").lower()
    if style == "upper":
        return name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").upper()
    if style == "title":
        return name.replace("_", " ").title()
    return name  # as-is


def make_variant(rng) -> dict:
    return dict(
        case=str(rng.choice(["snake", "title", "upper", "asis"], p=[0.4, 0.25, 0.15, 0.2])),
        date_fmt=str(rng.choice(["native", "iso", "eu", "us", "mon"],
                                p=[0.34, 0.26, 0.16, 0.12, 0.12])),
        shuffle=bool(rng.random() < 0.5),
        comma_numbers=bool(rng.random() < 0.35),
        miss_rate=float(rng.uniform(0.05, 0.15)),
        syn_idx=int(rng.integers(0, 4)),
    )


def render_sheet(df: pd.DataFrame, variant: dict, rng) -> pd.DataFrame:
    out = df.copy()
    cols = list(out.columns)

    # 1) missing values on optional columns
    for c in cols:
        if c in OPTIONAL_COLS:
            mask = rng.random(len(out)) < variant["miss_rate"]
            if mask.any():
                sentinel = np.nan
                if out[c].dtype == object and rng.random() < 0.4:
                    sentinel = str(rng.choice(["N/A", "", "n/a", "TBD"]))
                out.loc[mask, c] = sentinel

    # 2) date formatting
    if variant["date_fmt"] != "native":
        fmt = DATE_FORMATS[variant["date_fmt"]]
        for c in cols:
            if c in DATE_COLS:
                def _f(v):
                    if pd.isna(v):
                        return v
                    if isinstance(v, datetime) and c == "trade_timestamp":
                        return v.strftime(fmt + " %H:%M")
                    return pd.Timestamp(v).strftime(fmt)
                out[c] = out[c].map(_f)

    # 3) thousands-separated string numbers (exercise text parsing)
    if variant["comma_numbers"]:
        for c in cols:
            if c in NUMERIC_TEXT_COLS:
                out[c] = out[c].map(lambda v: f"{v:,.0f}" if pd.notna(v) and v != "" else v)

    # 4) rename via synonyms + casing
    rename = {}
    for c in cols:
        syns = SYNONYMS.get(c, [c])
        chosen = syns[variant["syn_idx"] % len(syns)]
        rename[c] = _case(chosen, variant["case"])
    out = out.rename(columns=rename)

    # 5) column order
    if variant["shuffle"]:
        order = list(out.columns)
        rng.shuffle(order)
        out = out[order]
    return out


# --------------------------------------------------------------------------- #
# Workbook assembly plan
# --------------------------------------------------------------------------- #
def chunk_indices(n_rows: int, n_chunks: int):
    bounds = np.linspace(0, n_rows, n_chunks + 1, dtype=int)
    return [(bounds[i], bounds[i + 1]) for i in range(n_chunks)]


def build_plan(n_workbooks, blotter, term_sheets, positions, cptys, instruments):
    """Return a list of (filename, [(sheet_name, family, dataframe)])."""
    plan = []

    # --- desk daily-blotter workbooks (the bulk) ---
    n_blot = max(8, int(n_workbooks * 0.45))
    for k, (a, b) in enumerate(chunk_indices(len(blotter), n_blot)):
        sheets = [("Blotter", "blotter", blotter.iloc[a:b].reset_index(drop=True))]
        # sometimes add a positions snapshot and/or a term-sheet excerpt
        if k % 3 == 0:
            ps, pe = chunk_indices(len(positions), n_blot)[k % n_blot]
            sheets.append(("Positions", "positions",
                           positions.iloc[ps:pe].reset_index(drop=True)))
        if k % 4 == 1:
            sheets.append(("TermSheets", "term_sheet",
                           term_sheets.sample(28, random_state=100 + k).reset_index(drop=True)))
        book = BOOKS[k % len(BOOKS)]
        plan.append((f"blotter_{book.lower()}_{k+1:02d}.xlsx", sheets))

    # --- standalone term-sheet workbooks ---
    n_ts = max(3, int(n_workbooks * 0.16))
    for k, (a, b) in enumerate(chunk_indices(len(term_sheets), n_ts)):
        sheets = [("TermSheet", "term_sheet", term_sheets.iloc[a:b].reset_index(drop=True))]
        plan.append((f"term_sheets_{k+1:02d}.xlsx", sheets))

    # --- positions / P&L workbooks ---
    n_pos = max(3, int(n_workbooks * 0.16))
    for k, (a, b) in enumerate(chunk_indices(len(positions), n_pos)):
        sheets = [("PositionsPnL", "positions", positions.iloc[a:b].reset_index(drop=True))]
        plan.append((f"positions_pnl_{k+1:02d}.xlsx", sheets))

    # --- counterparty / ISDA / CSA register workbooks ---
    half = len(cptys) // 2
    plan.append(("counterparty_isda_register_01.xlsx",
                 [("Counterparties", "counterparty", cptys.iloc[:half].reset_index(drop=True))]))
    plan.append(("counterparty_isda_register_02.xlsx",
                 [("ISDA_CSA", "counterparty", cptys.iloc[half:].reset_index(drop=True))]))

    # --- market reference / instrument static ---
    half_i = len(instruments) // 2
    plan.append(("market_reference_static_01.xlsx",
                 [("Instruments", "instrument", instruments.iloc[:half_i].reset_index(drop=True))]))
    plan.append(("market_reference_static_02.xlsx",
                 [("Instruments", "instrument", instruments.iloc[half_i:].reset_index(drop=True))]))

    # --- a couple of combined multi-sheet "trade pack" workbooks ---
    plan.append(("trade_pack_alpha.xlsx", [
        ("Blotter", "blotter", blotter.sample(120, random_state=7).reset_index(drop=True)),
        ("TermSheets", "term_sheet", term_sheets.sample(40, random_state=8).reset_index(drop=True)),
        ("Positions", "positions", positions.sample(80, random_state=9).reset_index(drop=True)),
        ("Counterparties", "counterparty", cptys.sample(20, random_state=10).reset_index(drop=True)),
    ]))
    plan.append(("trade_pack_beta.xlsx", [
        ("Blotter", "blotter", blotter.sample(120, random_state=11).reset_index(drop=True)),
        ("Static", "instrument", instruments.sample(40, random_state=12).reset_index(drop=True)),
        ("Positions", "positions", positions.sample(80, random_state=13).reset_index(drop=True)),
    ]))
    return plan


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def one_line_desc(family):
    return {
        "blotter": "Trade blotter: one row per trade (trade_id, book, instrument_type, notional, ccy, counterparty+LEI, status, free-text comments).",
        "term_sheet": "Swap/bond term sheet: product, effective/maturity dates, fixed/float legs, day-counts, spread, ISIN/CUSIP, governing law.",
        "positions": "Positions & P&L: as-of snapshot per book x instrument (notional, MtM, uPnL/rPnL, DV01/CS01/delta, desk commentary).",
        "counterparty": "Counterparty/ISDA/CSA register: name, LEI, rating, ISDA version, governing law, CSA threshold/MTA/IA, clause text.",
        "instrument": "Market-reference/instrument-static lookup: ticker, ISIN, CUSIP, FIGI, asset class, exchange, currency, issuer LEI.",
    }[family]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n-workbooks", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fake = Faker()
    Faker.seed(args.seed)
    fake.seed_instance(args.seed)
    random.seed(args.seed)

    print(f"[gen] seed={args.seed} out={args.out} n_workbooks={args.n_workbooks}")
    cptys = build_counterparties(rng, fake)
    instruments = build_instruments(rng, fake, cptys)
    term_sheets = build_term_sheets(rng, fake, cptys)
    blotter = build_blotter(rng, fake, cptys, term_sheets, instruments)
    positions = build_positions(rng, fake, term_sheets, instruments)
    print(f"[gen] universe: cptys={len(cptys)} instruments={len(instruments)} "
          f"term_sheets={len(term_sheets)} blotter={len(blotter)} positions={len(positions)}")

    plan = build_plan(args.n_workbooks, blotter, term_sheets, positions, cptys, instruments)

    manifest = []
    total_rows = 0
    for fname, sheets in plan:
        variant = make_variant(rng)  # one schema variant per workbook
        path = os.path.join(args.out, fname)
        sheet_meta = []
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet_name, family, df in sheets:
                rendered = render_sheet(df, variant, rng)
                rendered.to_excel(writer, sheet_name=sheet_name, index=False)
                total_rows += len(rendered)
                sheet_meta.append(dict(sheet=sheet_name, family=family,
                                       rows=int(len(rendered)),
                                       cols=int(rendered.shape[1]),
                                       desc=one_line_desc(family)))
        size = os.path.getsize(path)
        manifest.append(dict(file=fname, size_bytes=size, variant=variant,
                             sheets=sheet_meta))
        print(f"[gen] wrote {fname}  ({len(sheets)} sheet(s), "
              f"{sum(s['rows'] for s in sheet_meta)} rows, {size/1024:.0f} KB)")

    # dump a machine-readable manifest for the MANIFEST.md builder + verifier
    with open(os.path.join(args.out, "_manifest.json"), "w") as f:
        json.dump(dict(seed=args.seed, n_workbooks=len(plan),
                       total_rows=total_rows, files=manifest), f, indent=2, default=str)

    # answerability check for the canonical sample query
    qt = term_sheets[(term_sheets["product"] == "IRS")
                     & (term_sheets["currency"] == "USD")
                     & (term_sheets["maturity_date"].map(lambda d: d.year) == 2027)
                     & (term_sheets["notional"] > 50e6)]
    qb = blotter[(blotter["instrument_type"] == "IRS")
                 & (blotter["currency"] == "USD")
                 & (blotter["notional"] > 50e6)
                 & (blotter["maturity_date"].map(
                     lambda d: getattr(d, "year", None) == 2027))]
    print(f"[gen] sample-query (USD IRS maturing 2027, notional>50M): "
          f"term_sheets={len(qt)}, blotter={len(qb)}")
    print(f"[gen] DONE: {len(plan)} workbooks, {total_rows} total rows.")


if __name__ == "__main__":
    main()
