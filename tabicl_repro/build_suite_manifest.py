#!/usr/bin/env python
"""Build the Sprint-8 *real, test-only* classification suite manifest.

Curates 36 non-artificial **OpenML-CC18** (study 99) classification datasets that
deliberately SPAN the target distribution along two axes so the accuracy spread is
meaningful:
  * #classes        : binary -> low-multiclass(3-7) -> mid(8-11) -> many-class(26)
  * class balance   : near-uniform (imbalance ~1.0) -> heavily imbalanced (~18:1)

Pool = OpenML-CC18 (Bischl et al. 2019): 72 classification datasets curated to be
non-artificial, 500-100k rows, <5000 one-hot features, >=2 classes with each class
>=20 obs and minority/majority ratio > 5%, and not trivially predictable. We pick a
stratified 36-subset. The suite is **openly licensed** (see the LICENSING note below)
but NOT uniformly public-domain: OpenML's per-dataset `licence` field is coarse
("Public"), while the verified upstream licensing is mostly **UCI -> CC BY 4.0**
(attribution; redistribution OK), with a few genuinely public-domain sources and a
few whose formal license is not stated (flagged).

EXCLUSIONS from CC18's 72 (honest accounting -- see `exclusions` in the manifest):
  * `madelon` (id 1485) -- excluded as ARTIFICIAL (synthetic NIPS-2003 challenge set).
  * Raw-pixel IMAGE sets, out of scope for low-dim tabular: MNIST(554),
    Fashion-MNIST(40996), CIFAR-10(40927), Devnagari-Script(40923), mfeat-pixel(40979),
    Bioresponse(4134), Internet-Advertisements(40978).
  * High-feature NON-image sets dropped on the harness FEATURE_CAP=200 (>200 cols):
    isolet(618, *audio* spoken-letter features -- NOT an image set), cnae-9(857, *text*
    bag-of-words company descriptions), har(562, sensor), semeion(257), mfeat-factors(217).
  * KEPT conventional low-dimensional pixel/derived CC18 tasks: optdigits(64),
    satimage(36), pendigits(16), mfeat-fourier(76), texture(40). These are pixel/feature
    -derived but small-`p` standard tabular tasks, so they stay in.
  * The remaining CC18 members (breast-w, credit-approval, sick, tic-tac-toe, banknote,
    ilpd, nomao, dna, ...) were simply NOT selected for this spread subset -- they are an
    expansion pool, not excluded for cause.

Metadata (license, #rows, #features, #classes, class balance, upstream source URL) is
pulled from OpenML with `download_data=False` (light, no full download). The builder
**asserts CC18 study-99 membership** for every id and writes a provenance header.

Writes:
  tabicl_repro/real_suite_manifest.json
  tabicl_repro/real_suite_manifest.md

Usage:  python tabicl_repro/build_suite_manifest.py --fetch-date 2026-06-23
        (the env has no reliable wallclock -> pass the online fetch date explicitly)
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

# Curated selection: (openml_data_id, group). Order = increasing #classes within group.
# group in {"binary", "multi_low" (3-7), "multi_mid" (8-11), "many_class" (>=11)}.
CURATED: list[tuple[int, str]] = [
    # ---- binary (17): imbalance spans 1.09 (kr-vs-kp) .. 17.55 (wilt) ----
    (3,     "binary"),     # kr-vs-kp        balanced, all-categorical
    (31,    "binary"),     # credit-g        categorical, imb 2.33  [overlaps S1]
    (37,    "binary"),     # diabetes        imb 1.87
    (44,    "binary"),     # spambase        imb 1.54
    (151,   "binary"),     # electricity     large -> subsampled, imb 1.36
    (1053,  "binary"),     # jm1             software-defect, imb 4.17
    (1067,  "binary"),     # kc1             imb 5.47
    (1068,  "binary"),     # pc1             imb 13.41
    (1461,  "binary"),     # bank-marketing  categorical, large, imb 7.55
    (1464,  "binary"),     # blood-transfusion imb 3.2
    (1489,  "binary"),     # phoneme         imb 2.41  [overlaps S1]
    (1494,  "binary"),     # qsar-biodeg     imb 1.96  [overlaps S1]
    (1510,  "binary"),     # wdbc            imb 1.68
    (1590,  "binary"),     # adult           categorical+missing, large, imb 3.18
    (40701, "binary"),     # churn           imb 6.07
    (40983, "binary"),     # wilt            extreme imbalance 17.55
    (40994, "binary"),     # climate-model-simulation imb 10.74
    # ---- multiclass low, 3-7 classes (12) ----
    (11,    "multi_low"),  # balance-scale   C3, imb 5.88
    (23,    "multi_low"),  # cmc             C3, imb 1.89
    (46,    "multi_low"),  # splice          C3, categorical, imb 2.16
    (40668, "multi_low"),  # connect-4       C3, large categorical, imb 6.89
    (54,    "multi_low"),  # vehicle         C4, balanced
    (1497,  "multi_low"),  # wall-robot-navigation C4, imb 6.72
    (40975, "multi_low"),  # car             C4, categorical, extreme imb 18.62
    (188,   "multi_low"),  # eucalyptus      C5, missing, imb 2.04
    (182,   "multi_low"),  # satimage        C6, imb 2.45 (kept: 36 pixel feats, low-p)
    (469,   "multi_low"),  # analcatdata_dmft C6, imb 1.26
    (40982, "multi_low"),  # steel-plates-fault C7, imb 12.25
    (40984, "multi_low"),  # segment         C7, balanced
    # ---- multiclass mid, 8-11 classes (5) ----
    (40966, "multi_mid"),  # MiceProtein     C8, missing
    (28,    "multi_mid"),  # optdigits       C10, balanced (kept: 64 pixel feats, low-p)
    (32,    "multi_mid"),  # pendigits       C10, balanced
    (14,    "multi_mid"),  # mfeat-fourier   C10, balanced
    (307,   "multi_mid"),  # vowel           C11 (>max_classes=10 -> many-class path)
    # ---- many-class stress (2): exercises support_many_classes ----
    (40499, "many_class"), # texture         C11, balanced
    (6,     "many_class"), # letter          C26, balanced, the degradation stress test
]

# ---- Upstream-license mapping (VERIFIED 2026-06-23 from OpenML original_data_url +
#      dataset identity). OpenML's per-dataset `licence` field is the coarse "Public";
#      this records the real upstream license. Categories:
#        "UCI CC BY 4.0"            -> hosted on archive.ics.uci.edu; UCI now licenses
#                                      its datasets CC BY 4.0 (attribution; redistrib OK).
#        "public domain"            -> NASA MDP (U.S. Gov work, 17 USC 105) via PROMISE,
#                                      or StatLib/Simonoff book-companion data.
#        "open; license not stated" -> openly redistributed for research (KEEL/ELENA,
#                                      WEKA, INESC) but no FORMAL license -> FLAG before
#                                      vendoring raw rows (manifest-only redistribution
#                                      is safe regardless; we fetch rows at runtime).
UPSTREAM: dict[int, str] = {
    # --- UCI -> CC BY 4.0 (27) ---
    3: "UCI CC BY 4.0", 31: "UCI CC BY 4.0", 37: "UCI CC BY 4.0",
    44: "UCI CC BY 4.0", 1461: "UCI CC BY 4.0", 1464: "UCI CC BY 4.0",
    1590: "UCI CC BY 4.0", 11: "UCI CC BY 4.0", 23: "UCI CC BY 4.0",
    46: "UCI CC BY 4.0", 40668: "UCI CC BY 4.0", 54: "UCI CC BY 4.0",
    40975: "UCI CC BY 4.0", 40984: "UCI CC BY 4.0", 28: "UCI CC BY 4.0",
    32: "UCI CC BY 4.0", 14: "UCI CC BY 4.0", 307: "UCI CC BY 4.0",
    6: "UCI CC BY 4.0",
    # UCI by dataset identity (OpenML original_data_url empty, but unambiguously UCI):
    1494: "UCI CC BY 4.0", 1510: "UCI CC BY 4.0", 40983: "UCI CC BY 4.0",
    40994: "UCI CC BY 4.0", 1497: "UCI CC BY 4.0", 182: "UCI CC BY 4.0",
    40982: "UCI CC BY 4.0", 40966: "UCI CC BY 4.0",
    # --- genuinely public domain (4) ---
    1053: "public domain",  # NASA MDP / PROMISE (U.S. Gov work)
    1067: "public domain",  # NASA MDP / PROMISE
    1068: "public domain",  # NASA MDP / PROMISE
    469:  "public domain",  # StatLib / Simonoff "Analyzing Categorical Data"
    # --- open, formal license not stated -> FLAG (5) ---
    151:   "open; license not stated",  # elec2 / INESC Porto (J. Gama)
    1489:  "open; license not stated",  # KEEL / ELENA project
    40499: "open; license not stated",  # KEEL / ELENA (Brodatz textures)
    188:   "open; license not stated",  # WEKA collection (NZ forestry)
    40701: "open; license not stated",  # churn -- provenance/license not stated
}

# Tight per-dataset subsample cap (total rows BEFORE the support/query split).
# Kept small because Sprint-8 (this) x Sprint-9 (size sweep) multiply the GPU load.
# CAP DECISION (S10.4): keep cap=2000 so this suite stays comparable to the recorded
# Sprint-8 run; the per-dataset support size (`n_support_approx`) is SURFACED below so
# spread can be read conditioned on it. The flat cap makes support-N vary ~3.7x across
# datasets (small sets use all rows). Only RAISE the cap if ALL models are re-run
# together for an apples-to-apples comparison (out of scope for this metadata pass).
SUBSAMPLE_CAP = 2000
TEST_SIZE = 0.5  # -> support <= ~1000, query <= ~1000 (stratified)

# Documented exclusions from CC18's 72 (for the provenance header).
EXCLUSIONS = {
    "artificial": {1485: "madelon (synthetic NIPS-2003 feature-selection challenge)"},
    "raw_pixel_image_out_of_scope": {
        554: "mnist_784 (785)", 40996: "Fashion-MNIST (785)", 40927: "CIFAR-10 (3073)",
        40923: "Devnagari-Script (1025)", 40979: "mfeat-pixel (241)",
        4134: "Bioresponse (1777)", 40978: "Internet-Advertisements (1559)",
    },
    "high_feature_gt200_FEATURE_CAP": {
        300: "isolet (618 AUDIO spoken-letter feats -- not an image set)",
        1468: "cnae-9 (857 TEXT bag-of-words feats)", 1478: "har (562 sensor feats)",
        1501: "semeion (257)", 12: "mfeat-factors (217)",
    },
    "kept_low_p_pixel_or_derived": {
        28: "optdigits (64)", 182: "satimage (36)", 32: "pendigits (16)",
        14: "mfeat-fourier (76)", 40499: "texture (40)",
    },
    "not_selected_expansion_pool": (
        "remaining CC18 members (breast-w, credit-approval, sick, tic-tac-toe, banknote, "
        "ilpd, nomao, dna, ...) are an available expansion pool, NOT excluded for cause."
    ),
}

# Sprint-1 reproduction subset (tabicl_repro/run_benchmark.py DATASETS) for the
# S1<->S8 overlap reconciliation.
S1_IDS = {31, 1489, 1494, 41168, 197, 537, 287, 44956}  # 4 clf + 4 reg

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fetch-date", default="2026-06-23",
        help="online fetch date YYYY-MM-DD (the env has no reliable wallclock).",
    )
    args = ap.parse_args()

    import openml

    warnings.simplefilter("ignore")

    # --- Provenance assertions BEFORE building -------------------------------
    ids = [did for did, _ in CURATED]
    assert len(ids) == len(set(ids)), "duplicate data_id in CURATED"

    suite = openml.study.get_suite("OpenML-CC18")  # study 99
    cc18 = set(suite.data)
    not_in_cc18 = [d for d in ids if d not in cc18]
    assert not not_in_cc18, f"ids not in CC18 study-99: {not_in_cc18}"
    # non-artificial guard: madelon and the raw-pixel image sets must NOT be curated.
    artificial_or_image = set(EXCLUSIONS["artificial"]) | set(
        EXCLUSIONS["raw_pixel_image_out_of_scope"]
    )
    leaked = sorted(set(ids) & artificial_or_image)
    assert not leaked, f"artificial/image ids leaked into the suite: {leaked}"
    missing_upstream = [d for d in ids if d not in UPSTREAM]
    assert not missing_upstream, f"no upstream_license mapping for: {missing_upstream}"
    print(f"[assert] all {len(ids)} ids are CC18 study-{suite.study_id} members; "
          f"no artificial/image leakage; upstream license mapped for all.")

    records = []
    print(f"Probing {len(CURATED)} OpenML datasets (metadata only)...")
    for did, group in CURATED:
        d = openml.datasets.get_dataset(
            did, download_data=False, download_qualities=True,
            download_features_meta_data=False,
        )
        q = d.qualities or {}
        n = int(q.get("NumberOfInstances") or 0)
        feats = int(q.get("NumberOfFeatures") or 0)
        nsym = int(q.get("NumberOfSymbolicFeatures") or 0)
        classes = int(q.get("NumberOfClasses") or 0)
        maj = round(float(q.get("MajorityClassPercentage") or 0), 3)
        mino = round(float(q.get("MinorityClassPercentage") or 0), 3)
        miss = int(q.get("NumberOfInstancesWithMissingValues") or 0)
        imbalance = round(maj / mino, 2) if mino else None
        n_used = min(n, SUBSAMPLE_CAP)
        n_support = int(round(n_used * (1 - TEST_SIZE)))
        records.append({
            "openml_data_id": did,
            "name": d.name,
            "group": group,
            # Licensing: raw OpenML field + verified upstream + source URLs.
            "openml_licence": (d.licence or "").strip() or "unknown",
            "upstream_license": UPSTREAM[did],
            "source_url": f"https://www.openml.org/d/{did}",
            "upstream_url": (d.original_data_url or "").strip() or None,
            "n_rows": n,
            "n_features": feats,            # excludes the target
            "n_symbolic_features": nsym,    # includes the target -> categoricals = nsym-1
            "n_classes": classes,
            "majority_pct": maj,
            "minority_pct": mino,
            "imbalance_ratio": imbalance,   # majority% / minority% (1.0 = balanced)
            "n_rows_with_missing": miss,
            "subsample_cap": SUBSAMPLE_CAP,
            "test_size": TEST_SIZE,
            "n_used": n_used,               # rows after the cap
            "n_support_approx": n_support,  # stratified support size (in-context "train")
            "n_query_approx": n_used - n_support,
            "overlaps_s1": did in S1_IDS,
        })
        print(f"  {did:>6} {d.name[:26]:26} C={classes:>2} n={n:>6} "
              f"imb={imbalance} sup~{n_support} {UPSTREAM[did]}")

    # --- Summary / provenance ------------------------------------------------
    cls = [r["n_classes"] for r in records]
    imb = [r["imbalance_ratio"] for r in records if r["imbalance_ratio"]]
    sup = [r["n_support_approx"] for r in records]
    n_binary = sum(1 for r in records if r["n_classes"] == 2)
    openml_licences = sorted({r["openml_licence"] for r in records})
    # upstream breakdown
    upstream_breakdown: dict[str, int] = {}
    for r in records:
        upstream_breakdown[r["upstream_license"]] = (
            upstream_breakdown.get(r["upstream_license"], 0) + 1
        )
    s1_overlap = sorted(r["openml_data_id"] for r in records if r["overlaps_s1"])

    summary = {
        "n_datasets": len(records),
        "pool": "OpenML-CC18 (study 99; curated 36-subset spanning #classes x imbalance)",
        "n_binary": n_binary,
        "n_multiclass": len(records) - n_binary,
        "n_classes_min": min(cls),
        "n_classes_max": max(cls),
        "imbalance_ratio_min": min(imb),
        "imbalance_ratio_max": max(imb),
        "support_size_min": min(sup),
        "support_size_max": max(sup),
        "support_size_spread_x": round(max(sup) / min(sup), 1),
        "openml_licences_raw": openml_licences,
        "upstream_license_breakdown": upstream_breakdown,
        "subsample_cap": SUBSAMPLE_CAP,
        "test_size": TEST_SIZE,
        "max_classes_model": 10,
        "many_class_note": (
            "datasets with >10 classes require support_many_classes=True "
            "(vowel 11, texture 11, letter 26)."
        ),
    }
    provenance = {
        "openml_package_version": openml.__version__,
        "suite": "OpenML-CC18",
        "study_id": suite.study_id,
        "n_cc18_total": len(cc18),
        "fetch_date": args.fetch_date,
        "study99_membership_asserted": True,
        "non_artificial_asserted": True,
        "duplicate_ids_asserted_none": True,
        "licensing_note": (
            "OPENLY LICENSED, not uniformly public-domain. OpenML's per-dataset `licence` "
            "field is coarse (all 'Public'/'public'); the verified UPSTREAM licensing is "
            "mostly UCI -> CC BY 4.0 (attribution; redistribution OK), with a few "
            "genuinely public-domain (NASA MDP/PROMISE defect sets, StatLib/Simonoff) and "
            "a few whose formal license is not stated (flagged 'open; license not stated'). "
            "We redistribute only ids + derived metadata (facts) in-repo and FETCH RAW ROWS "
            "FROM OPENML AT RUNTIME -- not vendored -- so redistribution risk is minimal."
        ),
        "cap_decision": (
            f"cap={SUBSAMPLE_CAP} kept (comparable to the recorded Sprint-8 run); "
            f"per-dataset support size surfaced (n_support_approx, range "
            f"{min(sup)}-{max(sup)} = {round(max(sup)/min(sup),1)}x). Read spread "
            f"conditioned on it. Raise the cap only if ALL models are re-run together."
        ),
        "s1_overlap": (
            f"S1 (run_benchmark.py) used 8 OpenML datasets (4 clf: credit-g 31, "
            f"phoneme 1489, qsar-biodeg 1494, jannis 41168; 4 reg). Of these, "
            f"{len(s1_overlap)} reappear here: {s1_overlap} (credit-g, phoneme, "
            f"qsar-biodeg). jannis(41168) and the 4 regression sets do NOT. No leakage "
            f"(TabICL is zero-shot/test-only on both), but the suites are NOT disjoint "
            f"-- this is recorded, not hidden."
        ),
        "exclusions": EXCLUSIONS,
        "curation_criteria": (
            "OpenML-CC18 (Bischl et al. 2019): non-artificial real-world tabular; >=2 "
            "classes, each >=20 obs, minority/majority ratio >5%; 500-100k rows; <5000 "
            "one-hot features; not trivially predictable."
        ),
    }

    payload = {"provenance": provenance, "summary": summary, "datasets": records}
    (HERE / "real_suite_manifest.json").write_text(json.dumps(payload, indent=2))

    # --- Markdown ------------------------------------------------------------
    up = upstream_breakdown
    up_str = ", ".join(f"{v}x {k}" for k, v in sorted(up.items(), key=lambda kv: -kv[1]))
    lines = ["# Sprint-8 real test-only classification suite (manifest)\n"]
    lines.append(
        f"**{summary['n_datasets']} OpenML-CC18 datasets** "
        f"({summary['n_binary']} binary + {summary['n_multiclass']} multiclass), "
        f"#classes **{summary['n_classes_min']}-{summary['n_classes_max']}**, "
        f"imbalance ratio (majority%/minority%) **{summary['imbalance_ratio_min']}-"
        f"{summary['imbalance_ratio_max']}**.\n"
    )
    lines.append("## Provenance\n")
    lines.append(
        f"- **Pool:** OpenML-CC18 (Bischl et al. 2019), suite **study {provenance['study_id']}**, "
        f"{provenance['n_cc18_total']} datasets total; this is a curated **36-subset**. "
        f"All 36 are **asserted CC18 study-99 members** by the builder.\n"
        f"- **Built with:** openml **{provenance['openml_package_version']}**, "
        f"fetch date **{provenance['fetch_date']}** (metadata only, `download_data=False`).\n"
        f"- **Non-artificial:** asserted -- the artificial `madelon` and the raw-pixel image "
        f"sets are excluded and guarded against (see Exclusions).\n"
    )
    lines.append("## Licensing (openly licensed -- NOT uniformly public-domain)\n")
    lines.append(
        f"OpenML's per-dataset `licence` field is **coarse** (all `Public`/`public`). The "
        f"**verified upstream** licensing: **{up_str}**. Most are **UCI -> CC BY 4.0** "
        f"(attribution; redistribution OK); a few are genuinely **public domain** "
        f"(NASA-MDP/PROMISE defect sets, StatLib/Simonoff); a few are **open but with no "
        f"formal license stated** (flagged). We store only **ids + derived metadata** "
        f"in-repo and **fetch raw rows from OpenML at runtime** (not vendored), so "
        f"redistribution risk is minimal regardless.\n"
    )
    lines.append("## Subsampling & support size\n")
    lines.append(
        f"- **Subsample cap:** {SUBSAMPLE_CAP} rows/dataset before a stratified "
        f"{int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)} support/query split (tight for the "
        f"S8xS9 budget). **Cap kept at {SUBSAMPLE_CAP}** for comparability with the recorded "
        f"Sprint-8 run.\n"
        f"- **Support size varies** with the flat cap: `n_support_approx` ranges "
        f"**{summary['support_size_min']}-{summary['support_size_max']}** "
        f"(~{summary['support_size_spread_x']}x). Read the accuracy spread **conditioned on "
        f"`n_support`**; raise the cap only if all models are re-run together.\n"
        f"- **Many-class:** model max_classes=10 -> vowel/texture/letter need "
        f"`support_many_classes=True`.\n"
    )
    lines.append("## Exclusions from CC18's 72\n")
    lines.append(
        "- **Artificial:** `madelon` (synthetic).\n"
        "- **Raw-pixel image sets (out of scope for low-dim tabular):** MNIST, "
        "Fashion-MNIST, CIFAR-10, Devnagari-Script, mfeat-pixel, Bioresponse, "
        "Internet-Advertisements.\n"
        "- **High-feature non-image sets (>200 cols, harness FEATURE_CAP=200):** "
        "`isolet` (618 **audio** spoken-letter features -- NOT an image set), `cnae-9` "
        "(857 **text** bag-of-words features), `har` (562 sensor), `semeion` (257), "
        "`mfeat-factors` (217).\n"
        "- **Kept** conventional low-`p` pixel/derived tasks: `optdigits` (64), "
        "`satimage` (36), `pendigits` (16), `mfeat-fourier` (76), `texture` (40).\n"
        "- **Not selected** (expansion pool, not excluded for cause): remaining CC18 "
        "members (breast-w, credit-approval, sick, tic-tac-toe, banknote, ilpd, nomao, "
        "dna, ...).\n"
    )
    lines.append("## S1<->S8 overlap\n")
    lines.append(
        f"S1 (`run_benchmark.py`) used 8 OpenML datasets (4 clf + 4 reg). **{len(s1_overlap)} "
        f"reappear here:** {', '.join(map(str, s1_overlap))} (credit-g, phoneme, qsar-biodeg). "
        f"jannis(41168) and the 4 regression sets do not. No leakage (zero-shot/test-only on "
        f"both), but the suites are **not disjoint** -- recorded here honestly.\n"
    )
    lines.append("## Datasets\n")
    lines.append(
        "| id | name | group | classes | n_rows | n_feat | maj% | min% | imbalance | "
        "missing | n_support~ | openml_licence | upstream_license | source_url | S1 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in records:
        lines.append(
            f"| {r['openml_data_id']} | {r['name']} | {r['group']} | {r['n_classes']} | "
            f"{r['n_rows']} | {r['n_features']} | {r['majority_pct']} | {r['minority_pct']} | "
            f"{r['imbalance_ratio']} | {r['n_rows_with_missing']} | {r['n_support_approx']} | "
            f"{r['openml_licence']} | {r['upstream_license']} | {r['source_url']} | "
            f"{'yes' if r['overlaps_s1'] else ''} |"
        )
    lines.append("")
    (HERE / "real_suite_manifest.md").write_text("\n".join(lines))

    print(f"\nWrote real_suite_manifest.json + .md ({len(records)} datasets)")
    print(f"  classes {summary['n_classes_min']}-{summary['n_classes_max']}, "
          f"imbalance {summary['imbalance_ratio_min']}-{summary['imbalance_ratio_max']}, "
          f"support {summary['support_size_min']}-{summary['support_size_max']}")
    print(f"  upstream licenses: {upstream_breakdown}")
    print(f"  S1 overlap: {s1_overlap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
