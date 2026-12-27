"""
01_surrogate_loo.py
===================
Kriging (Gaussian-process) surrogate fitting and leave-one-out cross-validation
for the two inhibition responses (HepG2 and LO2).

This script reproduces the LOO-CV statistics and the observed-vs-predicted
values reported in Table S3 of the manuscript:
    HepG2: Q2 = 0.7247, RMSE = 13.78 %
    LO2:   Q2 = 0.6683, RMSE = 12.74 %

Configuration (identical to the manuscript, Section 4.8 / Methods):
    - inputs: standardized with sklearn StandardScaler
    - kernel: RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    - alpha = 0, normalize_y = True, n_restarts_optimizer = 25, random_state = 0
    - 16-fold leave-one-out, with a fresh GP (and kernel hyperparameters)
      refitted on the 15 retained runs at every fold

Run:  python 01_surrogate_loo.py
Output: ../outputs/loo_predictions.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "table1_design.csv")
OUT = os.path.join(HERE, "..", "outputs", "loo_predictions.csv")

df = pd.read_csv(DATA)
X = df[["PRO_A_uM", "ALLO_B_uM", "SAN_C_uM", "BER_D_uM", "CHE_E_uM"]].values.astype(float)
yH = df["HepG2_inhibition_pct"].values.astype(float)
yL = df["LO2_inhibition_pct"].values.astype(float)
Xs = StandardScaler().fit_transform(X)


def loocv(y):
    pred = np.zeros_like(y, dtype=float)
    for tr, te in LeaveOneOut().split(Xs):
        kernel = RBF(1.0) + WhiteKernel(1.0)
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=0.0, normalize_y=True,
            n_restarts_optimizer=25, random_state=0,
        ).fit(Xs[tr], y[tr])
        pred[te] = gp.predict(Xs[te])
    ss_tot = np.sum((y - y.mean()) ** 2)
    q2 = 1.0 - np.sum((y - pred) ** 2) / ss_tot
    rmse = np.sqrt(np.mean((y - pred) ** 2))
    return pred, q2, rmse


pH, qH, rH = loocv(yH)
pL, qL, rL = loocv(yL)

res = pd.DataFrame({
    "Run": df["Run"],
    "HepG2_obs": yH, "HepG2_LOO": np.round(pH, 2), "HepG2_resid": np.round(yH - pH, 2),
    "LO2_obs": yL,   "LO2_LOO": np.round(pL, 2),   "LO2_resid": np.round(yL - pL, 2),
})
res.to_csv(OUT, index=False)

print("Leave-one-out cross-validation")
print(f"  HepG2: Q2 = {qH:.4f}   RMSE = {rH:.2f} %")
print(f"  LO2:   Q2 = {qL:.4f}   RMSE = {rL:.2f} %")
print(f"  Wrote {OUT}")
