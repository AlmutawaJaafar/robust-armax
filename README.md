# Robust ARMAX Identification with Propagation-Aware Reweighting

Python implementation and reproduction scripts for:

> **Two-Stage Robust ARMAX Identification with Propagation-Aware Reweighting
> under Adversarial Output Outliers**
> Jaafar Almutawa, Bahrain Polytechnic.
> Submitted to *International Journal of Adaptive Control and Signal
> Processing*, 2026. Manuscript 1703139.

## Method

The estimator identifies ARMAX(p,q,r) models from data corrupted by
adversarial output outliers. A single corrupted output propagates through
both the AR lags and the MA residual lags, contaminating `p+r+1` rows of the
extended regressor rather than the `p+1` of the ARX case. The algorithm
reweights that closure:

- **Stage 1** — propagation-aware reweighted Huber ARX regression, with an
  adaptive detection threshold, row-norm thresholding and echo pruning.
- **Stage 2** — damped robust moving-average fit on cleaned residuals, with
  an invertibility projection at root radius 0.90.

## Requirements

Python 3.10, NumPy, SciPy. Matplotlib for the two figure scripts only.
No other dependencies.

## Core modules

| File | Description |
|------|-------------|
| `robust_armax.py` | The two-stage estimator (Algorithm 1 in the paper) |
| `data_generation.py` | ARMAX simulation, outlier injection, regressor construction |
| `baseline_methods.py` | Baselines: OLS, LAD, Huber-IRLS, Huber-PEM, BIP-ARMA, Student-*t* EM, ARX-only |
| `dryer.dat` | DaISy hair dryer benchmark, 1000 samples |
| `results_all.json` | Archived raw output of `rebuild_all.py` |

## One driver per reported result

| Script | Reproduces |
|--------|------------|
| `rebuild_all.py` | Tables 3, 4, 5, 8, 9, 11 |
| `order_select.py` | Table 1 |
| `exp_certified_v2.py` | Table 6 |
| `sweep_ma_radius.py` | Table 7 |
| `sweep_ball_radius.py` | Contraction, invariance and fixed-point measurements of Section 5.1 |
| `daisy_rebuild.py` | Table 10 |
| `check_closure_ratio.py` | Detection and scale figures of Remark 5, Proposition 3 and eq. (23) |
| `breakdown_sweep.py` | Section 8.1 |
| `v5_pruning_rules.py` | Remark 10 |
| `make_fig_ratesA.py` | Figure 1 |
| `make_figures.py` | Figure 2 |
| `measure_pi0.py` | Curvature fraction pi_0 of Lemma S3 |
| `huber_scale_rerun.py`, `huber_scale_daisy2.py` | MAD-scaled baseline check reported below Table 2 |

Baseline tuning constants, stopping rules and initialisations are listed in
Table 2 of the paper.

## Usage

```bash
# Full accuracy tables, 30 replications (~50 min)
python3.10 rebuild_all.py 30

# Any single driver
python3.10 order_select.py
python3.10 daisy_rebuild.py
python3.10 sweep_ball_radius.py 10

# Figures
python3.10 make_fig_ratesA.py      # writes fig_ratesA.pdf
```

`rebuild_all.py` skips any key already present in `results_all.json`. To
force a regeneration, move the file aside first:

```bash
mv results_all.json results_all_OLD.json
python3.10 rebuild_all.py 30
```

## Seeds

All reported results use base seed **20,260,826**, with one seed per
replication reused across contamination levels, so that contamination is the
only varying factor within a table. Each driver archives its raw output
alongside it as JSON.

## Headline accuracy (Table 3 of the paper)

Parameter error, ARMAX(2,2,2), n = 500, 30 replications.

| Method | clean | 2% | 5% | 10% |
|--------|-------|-----|-----|------|
| OLS | 0.316 | 1.351 | 2.065 | 2.730 |
| LAD | 0.577 | 0.946 | 0.936 | 0.953 |
| Huber-IRLS | 0.319 | 0.904 | 0.908 | 0.913 |
| Huber-PEM | 0.193 | 1.081 | 1.086 | 1.067 |
| BIP-ARMA | 0.206 | 0.995 | 1.070 | 0.928 |
| Student-*t* EM | 0.320 | 0.905 | 0.908 | 0.910 |
| ARX-only | 0.545 | 0.542 | 0.543 | 0.544 |
| **Two-stage** | **0.318** | **0.315** | **0.317** | **0.332** |

The two-stage error changes by 4.4% from clean to 10% contamination, and is
the lowest of the eight methods at every contaminated level. On clean data
Huber-PEM (0.193) and BIP-ARMA (0.206) are more accurate — the estimator
pays for its robustness there, which the paper reports and explains through
the endogeneity bias floor.

## Scope of the guarantees

The paper's Stage-1 bound is non-asymptotic and rests on its stated
assumptions plus one calibration hypothesis. The Stage-2 results are
**conditional** on a contraction hypothesis that is verified numerically
rather than proved: it holds on the reported ball at n = 2000, fails in one
replication of thirty at n = 500, and is unverified at fitted
moving-average order r = 3. The 10% contamination column lies outside the
certified regime and is reported as empirical evidence. See the dependency
table in the paper for which result rests on which assumption.

## Data

The DaISy hair dryer dataset (`dryer.dat`) is redistributed here for
convenience and is available from
<https://homes.esat.kuleuven.be/~smc/daisy/>. No other external data is
used; everything else is simulated by the seeded generator in
`data_generation.py`.

## License

MIT License.
