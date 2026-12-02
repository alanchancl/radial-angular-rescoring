from pathlib import Path
import csv, json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(str(Path(__file__).resolve().parents[1] / r"outputs"))
OUT = ROOT / "scoring_ablation_eight_seeds"

with (ROOT / "fixed_gamma1_eight_seeds_v1/all_seed_paired.csv").open(encoding="utf-8-sig") as f:
    refs = list(csv.DictReader(f))

with (ROOT / "figure3_gamma_spectrum_n8/per_seed_counts.csv").open(encoding="utf-8-sig") as f:
    counts = {(r['family'], r['seed']): r for r in csv.DictReader(f)}

with (ROOT / "section4_evidence_20261123/ap_obs_calibration_grid.csv").open(encoding="utf-8-sig") as f:
    old_ap = {(r['family'], r['seed'], float(r['gamma'])): float(r['ap_obs']) for r in csv.DictReader(f) if r['dataset']=='development'}

gammas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
g_keys = ['radial', 'g0.25', 'g0.5', 'g1', 'g2', 'g4', 'g8']
names = ['argus_ip', 'euler_gcn', 'euler_gru', 'sage_gru', 'evolvegcn_o', 'gat_gru']

calib_rows = []
for r in refs:
    fam, seed = r['family'], r['seed']
    if fam not in names:
        continue
    cpaths = list(ROOT.glob(f"*/cache/development/{fam}_{seed}/calibration.npz"))
    chosen = None
    for p in cpaths:
        meta = json.loads(p.with_name("complete.json").read_text(encoding="utf-8"))
        if str(meta['epoch']) == str(ref_epoch := r['epoch']):
            chosen = p
            break
    assert chosen is not None, (fam, seed, cpaths)
    npz = np.load(chosen)
    pos_p, pos_c = npz['P'], npz['c']
    neg_p, neg_c = npz['negative_P'], npz['negative_c']
    p_all = np.concatenate([pos_p, neg_p])
    x_all = (1.0 + np.concatenate([pos_c, neg_c])) / 2.0
    y_obs = np.concatenate([np.ones(len(pos_p), dtype=int), np.zeros(len(neg_p), dtype=int)])
    y_nonedge = 1 - y_obs

    best_auc_g, best_auc = None, -1.0
    best_ap_non_g, best_ap_non = None, -1.0
    best_ap_obs_g, best_ap_obs = None, -1.0

    for g in gammas:
        s = p_all if g == 0.0 else p_all * (x_all ** g)
        auc = roc_auc_score(y_obs, s)
        ap_obs = average_precision_score(y_obs, s)
        ap_non = average_precision_score(y_nonedge, -s)
        if (fam, seed, g) in old_ap:
            assert abs(ap_obs - old_ap[(fam, seed, g)]) < 1e-12, (fam, seed, g, ap_obs, old_ap[(fam, seed, g)])
        if auc > best_auc:
            best_auc, best_auc_g = auc, g
        if ap_non > best_ap_non:
            best_ap_non, best_ap_non_g = ap_non, g
        if ap_obs > best_ap_obs:
            best_ap_obs, best_ap_obs_g = ap_obs, g

    cnt = counts[(fam, seed)]
    def recall_at_g(g):
        k = 'radial' if g == 0.0 else f"g{int(g) if g.is_integer() else g}"
        return int(cnt[k]) * 100.0 / 316.0

    calib_rows.append(dict(
        family=fam, seed=seed,
        ip_pct=int(cnt['ip']) * 100.0 / 316.0,
        g0_pct=int(cnt['radial']) * 100.0 / 316.0,
        g1_pct=int(cnt['g1']) * 100.0 / 316.0,
        oracle_pct=int(cnt['oracle']) * 100.0 / 316.0,
        sel_auc_g=best_auc_g, sel_auc_pct=recall_at_g(best_auc_g),
        sel_ap_non_g=best_ap_non_g, sel_ap_non_pct=recall_at_g(best_ap_non_g),
        sel_ap_obs_g=best_ap_obs_g, sel_ap_obs_pct=recall_at_g(best_ap_obs_g),
    ))

with (OUT / "eight_seed_proxy_calibration.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(calib_rows[0].keys()))
    w.writeheader()
    w.writerows(calib_rows)

print("=== SAGE_GRU 8-SEED CALIBRATION DETAILS ===")
sg = [x for x in calib_rows if x['family'] == 'sage_gru']
for x in sg:
    print(x)
print("SAGE_GRU n=8 selected gammas:")
print("  AUC       :", [x['sel_auc_g'] for x in sg], f"mean recall={np.mean([x['sel_auc_pct'] for x in sg]):.2f}%")
print("  AP_nonedge:", [x['sel_ap_non_g'] for x in sg], f"mean recall={np.mean([x['sel_ap_non_pct'] for x in sg]):.2f}%")
print("  AP_obs    :", [x['sel_ap_obs_g'] for x in sg], f"mean recall={np.mean([x['sel_ap_obs_pct'] for x in sg]):.2f}%")
print(f"  IP={np.mean([x['ip_pct'] for x in sg]):.2f}%, g0={np.mean([x['g0_pct'] for x in sg]):.2f}%, g1={np.mean([x['g1_pct'] for x in sg]):.2f}%, Oracle={np.mean([x['oracle_pct'] for x in sg]):.2f}%")

print("\n=== ALL 6 ENCODERS (n=8 each, 48 checkpoints) CALIBRATION SUMMARY ===")
for fam in names:
    sub = [x for x in calib_rows if x['family'] == fam]
    print(f"{fam:14s} | IP={np.mean([x['ip_pct'] for x in sub]):5.2f} | AUC_proxy={np.mean([x['sel_auc_pct'] for x in sub]):5.2f} | APnon_proxy={np.mean([x['sel_ap_non_pct'] for x in sub]):5.2f} | APobs_proxy={np.mean([x['sel_ap_obs_pct'] for x in sub]):5.2f} | g1={np.mean([x['g1_pct'] for x in sub]):5.2f} | Oracle={np.mean([x['oracle_pct'] for x in sub]):5.2f}")
print(f"{'OVERALL 48':14s} | IP={np.mean([x['ip_pct'] for x in calib_rows]):5.2f} | AUC_proxy={np.mean([x['sel_auc_pct'] for x in calib_rows]):5.2f} | APnon_proxy={np.mean([x['sel_ap_non_pct'] for x in calib_rows]):5.2f} | APobs_proxy={np.mean([x['sel_ap_obs_pct'] for x in calib_rows]):5.2f} | g1={np.mean([x['g1_pct'] for x in calib_rows]):5.2f} | Oracle={np.mean([x['oracle_pct'] for x in calib_rows]):5.2f}")
