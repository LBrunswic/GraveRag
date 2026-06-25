# Real sample — SEC EDGAR Financial Statement Data Sets

A small, license-clean slice of **real** financial-filing data, paired with the
synthetic trading-floor corpus in `data/synthetic/`.

## Source

- **Dataset:** SEC EDGAR Financial Statement Data Sets
- **Landing page:** https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets
- **Quarter downloaded:** 2024 Q4
- **Data ZIP (fetched):** https://www.sec.gov/files/dera/data/financial-statement-data-sets/2024q4.zip
- **Fetched:** 2026-06-22 with the SEC-required descriptive `User-Agent`:
  `TabCL demo leo@brunswic.fr`

Each quarterly ZIP holds four tab-delimited tables — `sub.txt` (submissions,
PK `adsh` = 20-char accession number), `num.txt` (numeric XBRL facts),
`tag.txt` (tag dictionary), `pre.txt` (statement presentation). We extracted
the full `sub.txt` and a head-slice of the (500 MB+) `num.txt`, then kept only
150 `10-K`/`10-Q` submissions and 2,426 of their numeric facts.

## License

**U.S. Government work → public domain** (17 U.S.C. §105). SEC EDGAR data is not
subject to copyright and is free to use and redistribute. The datahub.io
repackaging of these sets labels them **ODC-PDDL-1.0** (Public Domain Dedication
and License). Redistribution-safe; no attribution required (attribution to the
SEC is courteous).

SEC access policy: automated requests must send a descriptive `User-Agent`
identifying the requester (name + contact), and the service is rate-limited.

## Files

| File | Rows | Cols | Description |
|---|---|---|---|
| `edgar_submissions.xlsx` / `.csv` | 150 | 13 | `sub` slice (10-K/10-Q): adsh, cik, company name, SIC, address, form, period, fy, fp, filed/accepted dates. |
| `edgar_numeric_facts.xlsx` / `.csv` | 2,426 | 10 | `num` slice: adsh, tag, version, ddate, qtrs, uom, segments, coreg, value, footnote. Joins to submissions on `adsh`. |

## Reproduce

```
python scripts/fetch_real_sample.py --quarter 2024q4 --out data/real_sample
# or reuse an already-downloaded zip to skip the ~123 MB download:
python scripts/fetch_real_sample.py --zip-cache /tmp/sec_2024q4.zip --out data/real_sample
```
