---
topic: RIC and SEDOL identifiers (formats, check digits, mint advisability) + corpus license-attribution finalization
expert: finance-data-expert
date: 2026-06-23
sources:
  - https://en.wikipedia.org/wiki/SEDOL
  - https://github.com/arthurdejong/python-stdnum/blob/master/stdnum/gb/sedol.py
  - https://en.wikipedia.org/wiki/Refinitiv_Identification_Code
  - https://thesource.lseg.com/thesource/getfile/index/7ae4edba-32c4-4a04-a6c2-c94324d02f29?pmf=145m427f0
  - https://www.atticusprojectai.org/cuad/
  - https://huggingface.co/datasets/theatticusproject/cuad-qa/blob/main/README.md
  - https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets
  - https://www.openfigi.com/about/overview
  - https://www.omg.org/intro/OpenFIGI_and_OMG.pdf
  - https://www.openfigi.com/assets/local/figi-allocation-rules.pdf
confidence: high
---

# RIC and SEDOL identifiers + corpus license-attribution finalization

## Key takeaways
- **SEDOL is mintable and advisable.** 7 chars = 6-char alphanumeric body + 1 check digit. Check digit is
  a weighted mod-10: weights **(1,3,1,7,3,9,1)** over all 7 chars must make the weighted sum a multiple of
  10; equivalently `check = (10 - sum(w*v for w,v in zip((1,3,1,7,3,9), body6))) % 10`. **Vowels (A,E,I,O,U)
  are never used** in the body; letter value = ISIN-style (A=10 … Z=35), vowels simply excluded. **`python-stdnum`
  supports it as `stdnum.gb.sedol`** (`calc_check_digit`, `is_valid`, `validate`, `to_isin`) — installed and
  verified in `tabcl`. **Verified in-env: minted 2,000 synthetic SEDOLs, 2,000/2,000 pass `is_valid`**, and
  each embeds cleanly into a GB ISIN via `sedol.to_isin` (`GB00` + SEDOL + Luhn → valid ISIN). This is the
  natural way to add UK/Ireland realism alongside the US/CA ISIN-from-CUSIP path already in the generator.
- **RIC is NOT advisable to mint as "RIC".** The Refinitiv (formerly Reuters) Instrument Code is a
  **proprietary, vendor-controlled symbology owned by LSEG** with **no public check-digit standard and no
  `stdnum` module**. A RIC is just an exchange-qualified ticker string (e.g. `IBM.N`, `VOD.L`, `AAPL.OQ`),
  using **proprietary exchange suffixes** (NOT the ISO 10383 MIC standard). There is nothing to "validate,"
  and the RIC namespace + mappings are licensed (unlicensed redistribution of RIC mappings is prohibited;
  LSEG faced EU antitrust scrutiny historically over RIC lock-in). **Recommendation: do not label any
  synthetic column "RIC."** If exchange-venue granularity is wanted, use a neutral `ticker` + `exchange`
  (or an ISO-10383 MIC) pair — which the market-reference sheet already has via `ticker`/`primary_exchange`.
- **License-attribution finalization (corpus is redistribution-clean):**
  - **CUAD = CC BY 4.0** (attribution required if redistributed) — NOT CC0. We currently do **not** vendor
    CUAD, so no obligation today; only triggers if we later add a CUAD clause-schedule sample.
  - **SEC EDGAR Financial Statement Data Sets = public domain** (U.S. Government work, 17 U.S.C. §105; the
    datahub repackaging tags it ODC-PDDL-1.0). Already our vendored real sample — redistribution-safe;
    a courtesy source/attribution line is good practice but not legally required.
  - **FIGI / OpenFIGI = MIT / public-good, no restriction** on use OR redistribution, no attribution, no
    registration. Our **minted synthetic FIGIs carry zero license obligation.** (Minor cosmetic note: the
    `BBG` prefix our generator uses is Bloomberg's certified-provider namespace, so synthetic `BBG…` codes
    could nominally collide with real allocations; harmless for a synthetic demo.)
  - **ISIN / CUSIP / LEI** as *formats/algorithms* are open standards (free to compute check digits). The
    *commercial databases* of real ISIN/CUSIP→issuer mappings are licensed, but we mint synthetic IDs that
    reference nothing real, so no license attaches. (CUSIP's commercial DB is CGS/S&P-licensed — relevant
    only if one redistributes the real CUSIP master, which we do not.)

## Details

### SEDOL — exact format and check-digit rule (verified)
- **Length 7**: 6 alphanumeric body chars + 1 trailing check digit. Assigned by the London Stock Exchange
  (UK/Ireland securities).
- **Alphabet**: digits `0-9` and consonants only. `stdnum`'s alphabet string is
  `'0123456789 BCD FGH JKLMN PQRST VWXYZ'` — the spaces are placeholders so that letter value = position
  (B=11, C=12, D=13, F=15, …, Z=35), i.e. ISIN-style A=10…Z=35 **with vowels A,E,I,O,U disallowed** (never
  appear, but still counted positionally — H=17, J=19 even though I is skipped).
- **Check digit**: weights `(1,3,1,7,3,9)` over the 6 body chars; `s = Σ wᵢ·valueᵢ`;
  `check = (10 − (s mod 10)) mod 10`. Including the check digit's own weight of `1`, the full 7-char
  weighted sum `(1,3,1,7,3,9,1)` is ≡ 0 mod 10 — both framings are equivalent.
- **Old vs new style**: old SEDOLs were fully numeric (7 digits); modern SEDOLs **start with a letter**.
  `stdnum` rejects a mixed string whose first char is a digit but body isn't fully numeric — so mint
  modern-style with a **leading consonant**.
- **GB ISIN embedding**: a SEDOL nests in a GB ISIN as `GB00` + 7-char SEDOL + Luhn check digit (12 total),
  e.g. `sedol.to_isin('B15KXQ8') → 'GB00B15KXQ89'`. Gives a second realistic ISIN-construction path
  (vs. the US/CA `US`+CUSIP+Luhn path already used).
- **Mint recipe (verified, ready to drop into `scripts/gen_synthetic_corpus.py` if/when desired):**
  body = one leading consonant + 5 chars from `[0-9 + consonants]`, then
  `body + stdnum.gb.sedol.calc_check_digit(body)`; optionally `sedol.to_isin(s)` for a GB ISIN.

### RIC — why it stays out of the corpus
- Format: `<symbol>.<exchange_suffix>` (e.g. `.N` NYSE, `.O`/`.OQ` Nasdaq, `.L` LSE, `.PA` Euronext Paris).
  Chain/continuation RICs use `0#`, futures expiry codes, etc. — all **proprietary conventions**.
- **No check digit, no public spec, no `stdnum` module** → nothing to "mint" with validation; a fabricated
  RIC is just a ticker.suffix string and adds no verifiable realism.
- **Licensing**: RIC symbology and ISIN/CUSIP/SEDOL↔RIC mappings are LSEG-proprietary; access needs an LSEG
  subscription and redistribution of RIC mappings is contractually restricted. Labeling synthetic data "RIC"
  invites a false impression of vendor-sourced data. **Skip it; prefer `ticker` + ISO-10383 MIC.**

### Identifier coverage comparison (what the corpus mints vs. SEDOL/RIC)
| ID | In corpus now | Check digit | stdnum support | Mint advisable? | License to redistribute synthetic |
|---|---|---|---|---|---|
| ISIN | yes | Luhn mod-10 | `stdnum.isin` (`calc_check_digit`) | yes (already) | none (synthetic) |
| CUSIP | yes | mod-10 double-add-double | `stdnum.cusip` (`calc_check_digit`) | yes (already) | none (synthetic) |
| LEI | yes | ISO 7064 MOD 97-10 | `stdnum.lei` (no `calc_*`; use `iso7064.mod_97_10.calc_check_digits`) | yes (already) | none (synthetic) |
| FIGI | yes | mod-10 variant | `stdnum.figi` (`calc_check_digit`) | yes (already) | none — FIGI is MIT/public-good |
| **SEDOL** | **no** | **(1,3,1,7,3,9) mod-10** | **`stdnum.gb.sedol` (`calc_check_digit`, `to_isin`)** | **yes — easy, verified 2000/2000** | **none (synthetic)** |
| **RIC** | **no** | **none (proprietary)** | **none** | **no — proprietary, no checksum** | **restricted (LSEG) — avoid the label** |

## Open questions
- Whether to actually add a SEDOL column (and GB-ISIN variant) to the market-reference / term-sheet families
  in a future corpus rev — purely optional realism; the corpus already passes its diversity/answerability
  bar without it. (Code change owned by this expert; coordinate header-synonym with tabular-rag-expert.)
- If a CUAD legal/clause sample is ever added, `data/MANIFEST.md` + `data/real_sample/README.md` must carry a
  CC BY 4.0 attribution line crediting The Atticus Project (and note the underlying contracts are EDGAR-public).

## Sources
- [SEDOL — Wikipedia](https://en.wikipedia.org/wiki/SEDOL) — 7-char structure, (1,3,1,7,3,9,1) weights, vowel exclusion, ISIN embedding.
- [python-stdnum gb/sedol.py](https://github.com/arthurdejong/python-stdnum/blob/master/stdnum/gb/sedol.py) — reference impl: alphabet, `calc_check_digit`, `validate`, `to_isin` (verified in `tabcl`, stdnum 2.2).
- [Refinitiv Identification Code — Wikipedia](https://en.wikipedia.org/wiki/Refinitiv_Identification_Code) — proprietary; exchange suffixes are non-ISO-10383; LSEG ownership; mapping/licensing constraints.
- [RIC Symbology Quick Reference Card (LSEG/thesource)](https://thesource.lseg.com/thesource/getfile/index/7ae4edba-32c4-4a04-a6c2-c94324d02f29?pmf=145m427f0) — RIC format conventions (vendor doc).
- [Atticus Project — CUAD](https://www.atticusprojectai.org/cuad/) — CUAD released under CC BY 4.0 (attribution; commercial OK); contracts are EDGAR-public.
- [CUAD-QA dataset card (Hugging Face)](https://huggingface.co/datasets/theatticusproject/cuad-qa/blob/main/README.md) — license field confirms CC BY 4.0.
- [SEC — Financial Statement Data Sets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) — sub/num/tag/pre quarterly zips; U.S.-government public data.
- [OpenFIGI — Overview](https://www.openfigi.com/about/overview) — FIGI free to use, issue, and redistribute; no fees/restrictions/registration.
- [OMG — Financial Instrument Global Identifier](https://www.omg.org/intro/OpenFIGI_and_OMG.pdf) — FIGI provided under the MIT Open Source license as a public good.
- [OpenFIGI — FIGI Allocation Rules](https://www.openfigi.com/assets/local/figi-allocation-rules.pdf) — FIGI structure/prefix allocation (BBG provider namespace; check-digit position).
