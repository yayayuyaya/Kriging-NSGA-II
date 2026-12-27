"""
03_shap_and_posterior.py
========================
(a) Global feature attribution with SHAP KernelExplainer on the two fitted
    Kriging surrogates (Section 4.8 / Methods), and
(b) point-specific Gaussian-process posterior uncertainty at the reported
    compromise formulation (Section 2.4).

SHAP configuration (identical to the manuscript):
    - shap.KernelExplainer, 16 orthogonal runs as the background dataset
    - global importance = mean(|SHAP value|) across all 16 samples
    - the mean-absolute summary does NOT encode the sign of a contribution and
      does NOT establish concentration dependence; rankings are exploratory
      and conditional on the sampled domain.

Run:  python 03_shap_and_posterior.py
Output: ../outputs/shap_importance.csv, ../outputs/posterior_uncertainty.csv
"""
import os
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
import shap

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "table1_design.csv")
OUTDIR = os.path.join(HERE, "..", "outputs")

df = pd.read_csv(DATA)
X = df[["PRO_A_uM", "ALLO_B_uM", "SAN_C_uM", "BER_D_uM", "CHE_E_uM"]].values.astype(float)
yH = df["HepG2_inhibition_pct"].values.astype(float)
yL = df["LO2_inhibition_pct"].values.astype(float)
FEATURES = ["PRO (A)", "ALLO (B)", "SAN (C)", "BER (D)", "CHE (E)"]

np.random.seed(42)
kernel = (1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
          + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e1)))
gpH = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True,
                               n_restarts_optimizer=10, random_state=42).fit(X, yH)
gpL = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True,
                               n_restarts_optimizer=10, random_state=42).fit(X, yL)

# ---- (a) SHAP global importance (mean |SHAP|) ----
rows = []
for name, model in [("HepG2", gpH), ("LO2", gpL)]:
    explainer = shap.KernelExplainer(model.predict, X)
    sv = np.asarray(explainer.shap_values(X))
    if sv.ndim == 3:            # newer shap returns (n_outputs, n_samples, n_features)
        sv = sv[-1]
    mean_abs = np.abs(sv).mean(axis=0)
    for f, v in zip(FEATURES, mean_abs):
        rows.append({"Response": name, "Feature": f, "Mean_abs_SHAP": round(float(v), 4)})
pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "shap_importance.csv"), index=False)

# ---- (b) GP posterior uncertainty ------------------------------------------
# One point is reported, matching Section 2.4 / the Table S3 caption: the
# reported compromise formulation (recommended candidate) cited throughout the
# manuscript.  Full-precision optimized coordinates give predicted means of
# 60.02 % HepG2 / 9.93 % LO2 and posterior SDs of 11.7 / 6.7 pp (the values
# quoted in the manuscript); the two-decimal displayed coordinates give
# 59.98 / 9.88 %. Posterior SD is point-specific and is distinct from the
# aggregate LOO-CV RMSE; it is not a predictive interval for a new experiment.
points = {
    "reported_compromise": np.array([[8.7199, 15.6617, 1.0025, 3.9973, 3.9978]]),
}
post = []
for label, xpt in points.items():
    for name, model in [("HepG2", gpH), ("LO2", gpL)]:
        mu, sd = model.predict(xpt, return_std=True)
        post.append({
            "Point": label, "Response": name,
            "Predicted_mean_pct": round(float(mu[0]), 2),
            "Posterior_SD_pp": round(float(sd[0]), 2),
            "CI95_low_pct": round(float(mu[0] - 1.96 * sd[0]), 2),
            "CI95_high_pct": round(float(mu[0] + 1.96 * sd[0]), 2),
        })
pd.DataFrame(post).to_csv(os.path.join(OUTDIR, "posterior_uncertainty.csv"), index=False)

print("Fitted kernels:")
print("  HepG2:", gpH.kernel_)
print("  LO2:  ", gpL.kernel_)
print("\nMean |SHAP| importance:")
print(pd.DataFrame(rows).to_string(index=False))
print("\nPosterior at reported compromise formulation:")
print(pd.DataFrame(post).to_string(index=False))
print("\nWrote shap_importance.csv and posterior_uncertainty.csv")
