# Beyond Inner-Product Decoding: Improving Budgeted Lateral Movement Detection through Radial–Angular Rescoring

Official reproduction scripts, evaluation protocols, and unified eight-seed result tables for the manuscript:

> **Beyond Inner-Product Decoding: Improving Budgeted Lateral Movement Detection through Radial–Angular Rescoring**  
> Lun Chen and Man Li (*China Telecom Research Institute, Guangzhou, China*)

---

## Overview

Unsupervised dynamic graph link-prediction detectors predominantly rely on standard inner-product decoding $`s_{\mathrm{IP}}(e) = \mathbf{z}_u^\top \mathbf{z}_v = P_e c_e`$ to rank anomalous host authentications. Under a strict hourly SOC investigation budget (`Top-K/h`), signed cosine similarity causes **radial sign reversal** across $`c_e = 0`$ ($`\partial A_{\mathrm{IP}} / \partial P_e = -c_e`$), allowing active cross-cluster benign hub edges ($`c_e < 0`$, large $`P_e = \lVert \mathbf{z}_u \rVert_2 \lVert \mathbf{z}_v \rVert_2`$) to crowd out genuine lateral movement from scarce alert slots.

Without modifying or retraining upstream spatiotemporal encoders, we evaluate the **Generalized Non-Negative Rescoring Spectrum** on frozen causal replay representations:

$$
s_\gamma(e) = P_e \left(\frac{1 + c_e}{2}\right)^\gamma, \quad \gamma \ge 0,
$$

and adopt the parameter-free, equal-log-elasticity setting ($`\gamma = 1`$):

$$
s_1(e) = P_e \frac{1 + c_e}{2} = \frac{1}{2}\left(\lVert \mathbf{z}_u \rVert_2 \lVert \mathbf{z}_v \rVert_2 + \mathbf{z}_u^\top \mathbf{z}_v\right)
$$

as a label-free drop-in replacement.

---

## Repository Structure

```text
radial-angular-rescoring/
├── scripts/                         # Training, causal replay, and post-hoc rescoring scripts
│   ├── complete_eight_seed_matrix.py     # Unified 8-seed LANL main evaluation (Table I)
│   ├── extend_euler_gru_eight_seeds.py   # 8-seed EULER Static GCN / GCN+GRU evaluation
│   ├── run_scoring_ablation_n8.py        # 48-checkpoint metric & non-negative kernel ablation (Table II)
│   ├── run_proxy_calibration_n8.py       # 48-checkpoint unsupervised proxy calibration (Section V-D)
│   ├── replay_lanl_mechanism_n8.py       # Seed divergence & Period 2 deployment protocols (Fig. 4)
│   ├── verify_optc_fixed_gamma1.py       # 8-seed DARPA OpTC non-saturated budget evaluation (Table III)
│   └── ...                               # Shared encoder, graph snapshot, and deterministic Top-K utilities
├── protocols/                       # Chronological split & deterministic evaluation protocol JSONs
├── results/                         # Verified 8-seed summary and per-seed CSV tables
│   ├── lanl_main_n8/                     # Table I: 48-ckpt (+8 Argus-MLP) paired Recall@50/h & Median Rank
│   ├── lanl_ablation_and_proxy_n8/       # Table II & Section V-D: 8-decoder ablation & proxy tuning
│   ├── lanl_gamma_spectrum_n8/           # Fig. 3: Full 7-point gamma spectra across 6 encoders
│   ├── lanl_seed_and_period2_n8/         # Fig. 4: Per-seed trajectories & Period 2 state continuation
│   └── optc_n8/                          # Table III: 24-ckpt DARPA OpTC evaluation (K in {1, 3, 5})
├── figures/                         # Publication figures (PDF & PNG)
└── requirements.txt                 # Python dependencies
```

---

## Public Benchmark Datasets

Both enterprise benchmarks evaluated in this study are publicly available from their original maintainers:

1. **LANL Unified Host and Network / Comprehensive Cyber-Security Events Dataset:**  
   A. D. Kent, Los Alamos National Laboratory (`LA-UR-15-23841`), https://csr.lanl.gov/data/cyber1/
2. **DARPA Operationally Transparent Cyber (OpTC) Dataset:**  
   Five Directions Inc. / DARPA, https://github.com/FiveDirections/OpTC-data

Upstream reference implementations for `EULER` (https://github.com/iHeartGraph/Euler) and `ARGUS` (https://github.com/C0ldstudy/Argus) should be placed under `third_party/Euler` and `third_party/Argus` when training encoders from raw logs.

---

## Reproducing Paper Tables & Figures

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **LANL 8-Seed Drop-In Evaluation (`Table I`):**
   ```bash
   python scripts/complete_eight_seed_matrix.py
   python scripts/audit_fixed_gamma1.py
   ```
3. **Controlled Metric & Non-Negative Kernel Ablation (`Table II`) and Unsupervised Proxy Calibration (`Section V-D`):**
   ```bash
   python scripts/run_scoring_ablation_n8.py
   python scripts/run_proxy_calibration_n8.py
   ```
4. **Seed Divergence & Forward-Time Period 2 Deployment (`Fig. 4`):**
   ```bash
   python scripts/replay_lanl_mechanism_n8.py
   python scripts/figure4_seed_deployment.py
   ```
5. **DARPA OpTC 8-Seed Evaluation (`Table III`):**
   ```bash
   python scripts/run_optc_strict.py
   python scripts/verify_optc_fixed_gamma1.py
   ```

All pre-computed 8-seed summary and per-checkpoint CSV outputs corresponding directly to Tables I–III and Figs. 3–4 are provided under `results/`.

---

## License

Released under the [MIT License](LICENSE).
