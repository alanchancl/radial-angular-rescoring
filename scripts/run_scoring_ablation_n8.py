from pathlib import Path
import csv, json
import numpy as np
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(str(Path(__file__).resolve().parents[1] / r"outputs"))
OUT = ROOT / "scoring_ablation_eight_seeds"
OUT.mkdir(parents=True, exist_ok=True)

with (ROOT / "fixed_gamma1_eight_seeds_v1/all_seed_paired.csv").open(encoding="utf-8-sig") as f:
    refs = list(csv.DictReader(f))

names = ['argus_ip', 'euler_gcn', 'euler_gru', 'sage_gru', 'evolvegcn_o', 'gat_gru']
methods = ['ip', 'angular', 'radial', 'neg_l2', 'relu', 'sigmoid', 'exp', 'g1']

def eval_topk50(s, tie, src, dst, y):
    cutoff = np.partition(s, 49)[49]
    ix = np.flatnonzero(s < cutoff)
    ties = np.flatnonzero(s == cutoff)
    order = np.lexsort((dst[ties], src[ties], tie[ties]))
    return int(y[ix].sum() + y[ties[order[:50 - len(ix)]]].sum())

def compute_one(ref):
    fam, seed = ref['family'], ref['seed']
    # Prefer fixed_gamma1_eight_seeds_v1 or euler_gru_eight_seeds_v1 or geometry_followup_v1 matching epoch & sha256
    paths = list(ROOT.glob(f"*/cache/development/{fam}_{seed}/edges.parquet"))
    chosen = None
    for p in paths:
        meta = json.loads(p.with_name("complete.json").read_text(encoding="utf-8"))
        if str(meta['epoch']) == str(ref['epoch']) and int(meta['positive_events']) == 316:
            chosen = p
            break
    assert chosen is not None, (fam, seed, paths)

    f = pq.ParquetFile(chosen)
    hits = dict.fromkeys(methods, 0)
    total = 0
    hours = set()
    for j in range(f.num_row_groups):
        col = f.metadata.row_group(j).column(f.schema.names.index('positive_count'))
        if col.statistics and col.statistics.max == 0:
            continue
        t = f.read_row_group(j, columns=['hour', 'P', 'c', 'dot', 'source_norm', 'destination_norm', 'tie', 'src', 'dst', 'positive_count'])
        h, p, c, d, sn, dn, tie, src, dst, y = [v.to_numpy() for v in t.columns]
        assert h.min() == h.max() and int(h[0]) not in hours
        hours.add(int(h[0]))
        total += int(y.sum())
        a = (1.0 + c) / 2.0
        scores = {
            'ip': d,
            'angular': a,
            'radial': p,
            'neg_l2': -(sn * sn + dn * dn - 2.0 * d),
            'relu': p * np.maximum(0.0, c),
            'sigmoid': p / (1.0 + np.exp(-c)),
            'exp': p * np.exp(c),
            'g1': p * a,
        }
        for m, s in scores.items():
            hits[m] += eval_topk50(s, tie, src, dst, y)

    assert total == 316, (fam, seed, total)
    assert (hits['ip'], hits['g1']) == (int(ref['ip_events']), int(ref['g1_events'])), (fam, seed, hits, ref)
    return dict(family=fam, seed=seed, epoch=ref['epoch'], attack_events=316, **hits, source=str(chosen.relative_to(ROOT)))

target_refs = [r for r in refs if r['family'] in names]
with ThreadPoolExecutor(max_workers=4) as pool:
    per_seed = list(pool.map(compute_one, target_refs))

with (OUT / "per_seed_scoring_ablation.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
    w.writeheader()
    w.writerows(per_seed)

summary_rows = []
print("=== PER-ARCHITECTURE EVENT RECALL@50/h (Mean ± SD, n=8) ===")
header = f"{'Family':14s} | " + " | ".join(f"{m:13s}" for m in methods)
print(header)
for fam in names:
    grp = [r for r in per_seed if r['family'] == fam]
    assert len(grp) == 8
    cells = []
    for m in methods:
        vals = np.array([r[m] for r in grp], dtype=float) * 100.0 / 316.0
        ip_vals = np.array([r['ip'] for r in grp], dtype=float) * 100.0 / 316.0
        g1_vals = np.array([r['g1'] for r in grp], dtype=float) * 100.0 / 316.0
        summary_rows.append(dict(
            family=fam, n=8, method=m,
            mean_pct=vals.mean(), sd_pct=vals.std(ddof=1),
            delta_vs_ip_pp=(vals - ip_vals).mean(),
            delta_vs_g1_pp=(vals - g1_vals).mean(),
        ))
        cells.append(f"{vals.mean():5.2f}±{vals.std(ddof=1):5.2f}")
    print(f"{fam:14s} | " + " | ".join(cells))

print("\n=== OVERALL 48-CHECKPOINT MEAN ACROSS 6 ENCODERS ===")
for m in methods:
    all_vals = np.array([r[m] for r in per_seed], dtype=float) * 100.0 / 316.0
    ip_all = np.array([r['ip'] for r in per_seed], dtype=float) * 100.0 / 316.0
    w_cnt = sum(1 for r in per_seed if r[m] > r['ip'])
    t_cnt = sum(1 for r in per_seed if r[m] == r['ip'])
    l_cnt = sum(1 for r in per_seed if r[m] < r['ip'])
    print(f"  {m:10s}: mean={all_vals.mean():6.2f}% | delta_vs_ip={ (all_vals - ip_all).mean():+6.2f} pp | vs_IP W/T/L = {w_cnt}/{t_cnt}/{l_cnt}")

with (OUT / "scoring_ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    w.writeheader()
    w.writerows(summary_rows)

# Inspect calibration.npz keys for sage_gru 101..108
sample_cal = list(ROOT.glob("*/cache/development/sage_gru_101/calibration.npz"))[0]
npz = np.load(sample_cal)
print("\ncalibration.npz keys:", list(npz.keys()))
for k in npz.keys():
    print(" ", k, npz[k].shape, npz[k].dtype)
