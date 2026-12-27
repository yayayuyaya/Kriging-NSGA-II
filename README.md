[README.md](https://github.com/user-attachments/files/36887340/README.md)
# Reproducibility package

**Manuscript:** *Optimization of anti-hepatocellular carcinoma alkaloid combinations via orthogonal design and Kriging–NSGA-II surrogate model*  
**Manuscript ID:** molecules-4697686

This repository contains the executable code, the experimental design data, the fitted-model settings, all random seeds, and the raw optimization outputs used to produce the results reported in the manuscript and its Supplementary Tables S1–S4. Its purpose is to permit independent verification of the computational workflow.

---

## 1. Contents

```
.
├── README.md                       this file
├── requirements.txt                Python dependencies
├── data/
│   └── table1_design.csv           the published L16(4^5) design and responses (16 runs)
├── src/
│   ├── 01_surrogate_loo.py         Kriging fitting + leave-one-out cross-validation
│   ├── 02_nsga2_optimization.py    dual-response Kriging + NSGA-II, 10 seeds, pooled front
│   ├── 03_shap_and_posterior.py    SHAP attribution + GP posterior uncertainty
│   └── 04_preference_menu.py       LO2-ceiling preference menu from the pooled front
└── outputs/                        raw outputs produced by the scripts
    ├── loo_predictions.csv         observed / LOO-predicted / residual for 16 runs  -> Table S3
    ├── seed_stability.csv          ten-seed optimization stability                 -> Table S2
    ├── pareto_pooled.csv           566 pooled non-dominated solutions             -> Table S1 / Figure 3
    ├── shap_importance.csv         mean |SHAP| for each feature and response      -> Figure 4 / Sections 2.5, 3.1–3.2
    ├── posterior_uncertainty.csv   GP posterior SD at the reported compromise      -> Section 2.4 / Table S3
    └── preference_menu.csv         max HepG2 under each LO2 ceiling + references  -> Table S4
```

---

## 2. Installation

Python 3.9 or newer is required. Install the dependencies with:

```bash
pip install -r requirements.txt
```

Tested with numpy 2.3, pandas 3.0, scikit-learn 1.8, pymoo 0.6.2, shap 0.50. Smaller versions within the ranges in `requirements.txt` reproduce the same results.

---

## 3. Running the analysis

From the `src/` directory:

```bash
python 01_surrogate_loo.py
python 02_nsga2_optimization.py
python 03_shap_and_posterior.py
python 04_preference_menu.py
```

Each script is self-contained, writes its results into `../outputs/`, and prints a short summary of the key numbers to the console. Run `04_preference_menu.py` after `02_nsga2_optimization.py`, because it reads `../outputs/pareto_pooled.csv`. Runtime is a few seconds per script. All random seeds are fixed, so repeated runs give identical output (**exact reproducibility**).

---

## 4. Data and model specification

- **Design.** `data/table1_design.csv` is the published Table 1 L16(4^5) orthogonal array: five alkaloids (PRO, ALLO, SAN, BER, CHE) at four concentration levels, plus the measured HepG2 and LO2 inhibition percentages. The design is the standard one used throughout the manuscript: run 6 has BER = 4.0 µM and run 15 has BER = 2.0 µM. *Note on the run-6 coding error:* an early working draft erroneously used BER = 2.0 µM for run 6. That draft was never used for surrogate fitting, optimization, SHAP analysis, or any reported result; all files in this repository use the published Table 1 values.
- **Surrogate (Kriging / Gaussian process).** Fitted on the **raw** concentration inputs with an isotropic RBF kernel, `1.0 * RBF(length_scale=1.0, bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-3, bounds=(1e-5, 1e1))`, `alpha = 1e-6`, `normalize_y = True`, `n_restarts_optimizer = 10`, `random_state = 42`. Script 02 prints the fitted kernels (HepG2: `1.34^2 * RBF(6.62) + WhiteKernel(1e-5)`; LO2: `2.25^2 * RBF(9.93) + WhiteKernel(1e-5)`). The same fitted model is used for cross-validation and for deployment; no separate standardized-input procedure is used for the deployed surrogate.
- **Leave-one-out cross-validation.** Each of the 16 runs is held out in turn and a fresh GP (including its kernel hyperparameters) is refitted on the remaining 15 runs. Inputs are standardized with `StandardScaler`; kernel `RBF(1.0) + WhiteKernel(1.0)`, `alpha = 0`, `normalize_y = True`, `n_restarts_optimizer = 25`, `random_state = 0`. This reproduces Q² = 0.7247 (HepG2) and 0.6683 (LO2), RMSE = 13.78 % and 12.74 % (Table S3).
- **NSGA-II.** pymoo implementation: `pop_size = 100`, `n_gen = 200`, SBX crossover (`p = 0.9`, `eta = 15`), polynomial mutation (`p = 0.2`, `eta = 20`), `eliminate_duplicates = True`. Ten independent seeds, 42–51. Decision space: A, B ∈ [5, 20] µM, C, D, E ∈ [1, 4] µM (taken from the orthogonal design levels). Predicted responses are clipped to [0, 100] % **inside the NSGA-II objective evaluation** and penalized (10 × exceedance) outside that interval; this constraint does not modify the raw LOO-CV predictions in Table S3, some of which exceed 100 %.
- **Selection criteria.** Both preference criteria are evaluated directly on the predicted percentage scales; **no objective normalization** is applied. The Euclidean-distance ideal-point method (z* = (100 %, 0 %)) alone selects 77.17 % HepG2 / 23.96 % LO2 (SI 3.22). The recommended candidate is instead the low-toxicity compromise — the maximum predicted HepG2 among pooled solutions with predicted LO2 ≤ 10 % — namely 60.02 % HepG2 / 9.93 % LO2 (SI 6.04; PRO 8.72, ALLO 15.66, SAN 1.00, BER 4.00, CHE 4.00 µM), a member of the pooled front. It is a hypothesis-generating ratio candidate to be prioritized for subsequent in vitro evaluation, not an experimentally validated optimum.
- **SHAP.** `shap.KernelExplainer` on each fitted surrogate, with the 16 orthogonal runs as the background dataset; global importance is the mean absolute SHAP value across the 16 samples. Because the summary is unsigned, it does not convey the sign of a contribution and does not establish concentration dependence; the rankings are exploratory and conditional on the sampled domain.

---

## 5. Mapping outputs to the manuscript

| Output file                 | Manuscript location             | Key numbers reproduced                                                           |
| --------------------------- | ------------------------------- | -------------------------------------------------------------------------------- |
| `loo_predictions.csv`       | Table S3; Section 2.3           | Q² = 0.7247 / 0.6683; RMSE = 13.78 / 12.74 %; per-run residuals                  |
| `seed_stability.csv`        | Table S2; Section 2.4           | ten seeds, front sizes, ideal-point H/L/SI (e.g. seed 42: 77.17 / 23.96 / 3.221) |
| `pareto_pooled.csv`         | Table S1; Figure 3; Section 4.8 | 566 pooled non-dominated solutions (565 unique coordinate vectors)               |
| `shap_importance.csv`       | Figure 4; Sections 2.5, 3.1–3.2 | SAN is the leading contributor to the LO2 response; PRO/ALLO lead for HepG2      |
| `posterior_uncertainty.csv` | Section 2.4; Table S3 caption   | posterior SD 11.7 / 6.7 pp at the reported compromise (60.02 / 9.93)             |
| `preference_menu.csv`       | Table S4; Section 2.4           | max HepG2 at each LO2 ceiling (≤5/8/10/12/15/20%) and two unconstrained references |

### Note on the reported compromise solution

The recommended candidate formulation in the manuscript is PRO 8.72, ALLO 15.66, SAN 1.00, BER 4.00, CHE 4.00 µM (full-precision optimized coordinates 8.7199, 15.6617, 1.0025, 3.9973, 3.9978 µM), with Kriging-predicted HepG2 60.02 %, LO2 9.93 % and SI 6.04. It is **itself a member** of the regenerated pooled front in `pareto_pooled.csv` (row corresponding to 60.0168 % HepG2, 9.9316 % LO2), so no closest-front approximation is used. It is selected as the maximum predicted HepG2 among pooled solutions with predicted LO2 ≤ 10 %, because the lowest experimentally observed LO2 inhibition was 10.00 %; this ceiling is an illustrative, data-anchored preference scenario rather than a toxicological threshold or a claim of optimality, and the complete menu across ceilings is given in `preference_menu.csv` (Table S4). Applied alone, the Euclidean-distance ideal point z* = (100 %, 0 %) selects 77.17 % HepG2 / 23.96 % LO2 (SI 3.22); the reported candidate is one illustrative low-toxicity scenario on the same front, not the ideal-point selection or a uniquely optimal solution. It has not been experimentally measured and is reported as a hypothesis-generating ratio to prioritize subsequent in vitro testing.

### Note on posterior uncertainty

`posterior_uncertainty.csv` reports the GP posterior standard deviation at the **reported compromise solution** (PRO 8.72, ALLO 15.66, SAN 1.00, BER 4.00, CHE 4.00 µM; full-precision coordinates 8.7199, 15.6617, 1.0025, 3.9973, 3.9978 µM; predicted 60.02 % HepG2, 9.93 % LO2). At this point the posterior SDs are 11.7 and 6.7 percentage points for HepG2 and LO2 (approximate 95 % intervals ±22.9 and ±13.2), which are the values quoted in Section 2.4 and the Table S3 caption. Posterior SD is point-specific; these values are distinct from the aggregate LOO-CV RMSE and are not predictive intervals for new experiments. Because the recommended candidate has not been experimentally measured, no predicted-versus-measured agreement is claimed for it.

---

## 6. Scope of the computational results

The surrogate and SHAP attributions describe the response surface only within the sampled L16 concentration domain and should not be extrapolated beyond it. Agreement across optimizer seeds demonstrates the stability of the search, not the predictive accuracy of the surrogate; accuracy is qualified by the LOO-CV RMSE and the point-specific posterior uncertainty. The reported candidate formulation has not been measured directly; no predicted-versus-measured agreement or experimental validation is claimed for it.
