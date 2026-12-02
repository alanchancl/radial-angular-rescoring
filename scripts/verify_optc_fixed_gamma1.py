"""Verify fixed-gamma OpTC alert budgets against snapshots and archived hourly counts."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from evaluate_diagnostic_budgets import hash_keys

ROOT = Path(__file__).resolve().parents[1] / "outputs"
CACHE = ROOT / "geometry_followup_v1"
DATA = ROOT / "optc_author_data"
DEST = ROOT / "optc_fixed_gamma1_paired"
SEEDS = (211, 212, 213)
FAMILIES = ("argus_optc", "sage_gru", "evolvegcn_o")
BUDGETS = (1, 3, 5)
METHODS = ("ip", "radial", "g1")


def save(dest, name, rows):
    with (dest / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify_checkpoint(family, seed, snapshots, archive, cache_root=CACHE):
    folder = cache_root / "cache" / "optc" / f"{family}_{seed}"
    meta = json.loads((folder / "complete.json").read_text())
    ck = Path(meta["checkpoint"])
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    assert (family, seed, digest) == (meta["family"], meta["seed"], meta["checkpoint_sha256"])
    training = [json.loads(line) for line in (ck.parent / "training.jsonl").read_text().splitlines()]
    best = max(training, key=lambda r: r["validation"]["auc"] + r["validation"]["ap"])
    assert best["epoch"] == meta["epoch"]
    totals = {k: dict(hours=0, candidates=0, positive_events=0, oracle_hits=0,
                      ip_hits=0, radial_hits=0, g1_hits=0) for k in BUDGETS}
    seen = set()
    parquet = pq.ParquetFile(folder / "edges.parquet")
    for j in range(parquet.num_row_groups):
        table = parquet.read_row_group(j, columns=["hour", "src", "dst", "positive_count",
                                                   "tie", "dot", "P", "c"])
        e = {name: table[name].to_numpy() for name in table.column_names}
        hour = int(e["hour"][0])
        assert hour not in seen and np.all(e["hour"] == hour)
        seen.add(hour)
        endpoints, labels = snapshots[hour]
        assert np.array_equal(endpoints, [e["src"], e["dst"]])
        assert np.array_equal(labels, e["positive_count"])
        assert np.array_equal(e["tie"], hash_keys(e["hour"], e["src"], e["dst"]))
        scores = (e["dot"], e["P"], e["P"] * ((1 + e["c"]) / 2))
        assert all(np.isfinite(v).all() for v in scores)
        orders = [np.lexsort((e["dst"], e["src"], e["tie"], v)) for v in scores]
        for k, row in totals.items():
            if len(labels) <= k:
                continue
            row["hours"] += 1
            row["candidates"] += len(labels)
            row["positive_events"] += int(labels.sum())
            row["oracle_hits"] += int(np.sort(labels)[-k:].sum())
            for method, order in zip(METHODS, orders):
                hits = int(labels[order[:k]].sum())
                key = (family, seed, meta["epoch"], k, method, hour)
                if archive is not None:
                    assert archive.pop(key) == (hits, int(labels.sum())), key
                row[f"{method}_hits"] += hits
    assert seen == {h for h, (_, labels) in snapshots.items() if len(labels)}
    rows = []
    for k, total in totals.items():
        den = total["positive_events"]
        row = dict(family=family, seed=seed, epoch=meta["epoch"], K=k, **total)
        for method in METHODS:
            row[f"{method}_pct"] = 100 * total[f"{method}_hits"] / den
        for ref in ("ip", "radial"):
            row[f"g1_minus_{ref}_pp"] = 100 * (row["g1_hits"] - row[f"{ref}_hits"]) / den
        rows.append(dict(**row, checkpoint_sha256=digest))
    return rows


def main():
    parser = argparse.ArgumentParser()
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--five-seeds", action="store_true",
                        help="Replay selected checkpoints 214/215 and include them with 211–213.")
    sizes.add_argument("--eight-seeds", action="store_true",
                       help="Include checkpoints 211–218 and verify the original five paired results.")
    args = parser.parse_args()
    n = 8 if args.eight_seeds else 5 if args.five_seeds else 3
    five_dir = ROOT / "optc_fixed_gamma1_five_seeds"
    dest = {3: DEST, 5: five_dir, 8: ROOT / "optc_fixed_gamma1_eight_seeds"}[n]
    manifest = json.loads((DATA / "manifest.json").read_text())
    snapshots = {}
    for w in manifest["snapshots"]:
        if w["partition"] == "test":
            with np.load(DATA / w["file"]) as a:
                snapshots[w["start"]] = a["ei"], a["positive_count"]
    archive = {}
    with (CACHE / "optc_evaluation/windows.csv").open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["family"] in FAMILIES and r["method"] in METHODS and int(r["seed"]) in SEEDS:
                key = (r["family"], int(r["seed"]), int(r["epoch"]), int(r["K"]),
                       r["method"], int(r["hour"]))
                assert key not in archive
                archive[key] = int(r["detected_events"]), int(r["positive_events"])
    n_checks = len(archive)
    seeds = [r for family in FAMILIES for seed in SEEDS
             for r in verify_checkpoint(family, seed, snapshots, archive)]
    assert not archive
    if n > 3:
        import torch
        from geometry_followup_train import cache_optc
        torch.set_num_threads(1)
        for family in FAMILIES:
            for seed in range(214, 211 + n):
                cache_root = five_dir if seed <= 215 else dest
                cache_optc(family, seed, cache_root)
                seeds.extend(verify_checkpoint(family, seed, snapshots, None, cache_root))
    if n == 8:
        with (five_dir / "paired_by_seed.csv").open(newline="", encoding="utf-8-sig") as f:
            earlier = {(r["family"], int(r["seed"]), int(r["K"])): r for r in csv.DictReader(f)}
        assert len(earlier) == len(FAMILIES)*5*len(BUDGETS)
        for r in seeds:
            if r["seed"] <= 215:
                old = earlier.pop((r["family"], r["seed"], r["K"]))
                assert all(old[key] == str(value) for key, value in r.items())
        assert not earlier
    summary = []
    for family in FAMILIES:
        for k in BUDGETS:
            group = [r for r in seeds if (r["family"], r["K"]) == (family, k)]
            assert sorted(r["seed"] for r in group) == list(range(211, 211 + n))
            row = dict(family=family, K=k, n=len(group))
            for col in ("hours", "candidates", "positive_events", "oracle_hits"):
                row[col], = {r[col] for r in group}
            row["oracle_pct"] = 100 * row["oracle_hits"] / row["positive_events"]
            for col in ("ip_pct", "radial_pct", "g1_pct", "g1_minus_ip_pp", "g1_minus_radial_pp"):
                values = [r[col] for r in group]
                row[col + "_mean"] = np.mean(values)
                row[col + "_sd"] = np.std(values, ddof=1)
            for ref in ("ip", "radial"):
                diff = np.array([r["g1_hits"] - r[f"{ref}_hits"] for r in group])
                deltas = 100 * diff / row["positive_events"]
                if n == 8:
                    exact = Fraction(100 * int(diff.sum()), n * row["positive_events"])
                    row[f"g1_minus_{ref}_mean_exact_pp"] = str(exact)
                row[f"g1_minus_{ref}_median_pp"] = np.median(deltas)
                row[f"g1_minus_{ref}_min_pp"] = deltas.min()
                row[f"g1_minus_{ref}_max_pp"] = deltas.max()
                for label, mask in zip(("wins", "ties", "losses"), (diff > 0, diff == 0, diff < 0)):
                    row[f"vs_{ref}_{label}"] = int(mask.sum())
            summary.append(row)
    dest.mkdir(exist_ok=True)
    save(dest, "paired_by_seed.csv", seeds)
    save(dest, "paired_summary.csv", summary)
    print(f"Matched {n_checks} archived hourly results for seeds 211–213. "
          f"Evaluated {len(seeds)} checkpoint-budget pairs in total.")


if __name__ == "__main__":
    main()
