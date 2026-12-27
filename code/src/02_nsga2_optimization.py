"""
02_nsga2_optimization.py
========================
Dual-response Kriging surrogate + NSGA-II multi-objective optimization, with
ten independent random seeds. Reproduces the stability statistics of Table S2
and the pooled Pareto front of Table S1.

Configuration (identical to the manuscript, Section 4.8 / Methods):
    - surrogate fitted on RAW concentration inputs
    - kernel: 1.0 * RBF(length_scale=1.0, bounds=(1e-2, 1e2))
                    + WhiteKernel(noise_level=1e-3, bounds=(1e-5, 1e1))
    - alpha = 1e-6, normalize_y = True, n_restarts_optimizer = 10, random_state = 42
    - NSGA-II (pymoo): pop_size = 100, n_gen = 200, SBX (p=0.9, eta=15),
                       polynomial mutation (p=0.2, eta=20), eliminate_duplicates
    - seeds 42..51
    - biological constraint [0, 100] % applied by clipping inside the objective
      evaluation plus a penalty of 10 x exceedance; this does NOT alter the raw
      LOO-CV predictions in Table S3
    - compromise solution: Euclidean-distance ideal point z* = (100 %, 0 %),
      computed on the predicted percentage scales with NO objective normalization

NOTE ON THE DESIGN MATRIX
-------------------------
The L16 design below is the published Table 1 design (standard column D):
run 6 has BER = 4.0 uM and run 15 has BER = 2.0 uM. A coding error in an early
working draft had used BER = 2.0 for run 6; that draft was never used for model
fitting, SHAP analysis, or any reported result. All results here use the
published Table 1 values.

Run:  python 02_nsga2_optimization.py
Output: ../outputs/seed_stability.csv, ../outputs/pareto_pooled.csv
"""
import os
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "table1_design.csv")
OUTDIR = os.path.join(HERE, "..", "outputs")

df = pd.read_csv(DATA)
X = df[["PRO_A_uM", "ALLO_B_uM", "SAN_C_uM", "BER_D_uM", "CHE_E_uM"]].values.astype(float)
yH = df["HepG2_inhibition_pct"].values.astype(float)
yL = df["LO2_inhibition_pct"].values.astype(float)

np.random.seed(42)
kernel = (1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
          + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e1)))
gpH = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True,
                               n_restarts_optimizer=10, random_state=42).fit(X, yH)
gpL = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True,
                               n_restarts_optimizer=10, random_state=42).fit(X, yL)

print("Fitted kernels:")
print("  HepG2:", gpH.kernel_)
print("  LO2:  ", gpL.kernel_)


class Problem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=5, n_obj=2,
                         xl=np.array([5., 5., 1., 1., 1.]),
                         xu=np.array([20., 20., 4., 4., 4.]))

    def _evaluate(self, x, out, *args, **kwargs):
        z = x.reshape(1, -1)
        h = gpH.predict(z)[0]
        l = gpL.predict(z)[0]
        pen = 0.0
        for v in (h, l):
            if v > 100:
                pen += (v - 100) * 10
            if v < 0:
                pen += (0 - v) * 10
        out["F"] = [-np.clip(h, 0, 100) + pen, np.clip(l, 0, 100) + pen]


records = []
all_front = []
for seed in range(42, 52):
    alg = NSGA2(pop_size=100, sampling=FloatRandomSampling(),
                crossover=SBX(prob=0.9, eta=15),
                mutation=PM(prob=0.2, eta=20),
                eliminate_duplicates=True)
    res = minimize(Problem(), alg, ("n_gen", 200), seed=seed, verbose=False)
    H = -res.F[:, 0]
    L = res.F[:, 1]
    d = np.linalg.norm(np.column_stack([H, L]) - np.array([100., 0.]), axis=1)
    i = int(np.argmin(d))
    records.append({
        "Seed": seed, "Front_size": len(res.X),
        "H_min": H.min(), "H_max": H.max(), "L_min": L.min(), "L_max": L.max(),
        "IdealPoint_H": H[i], "IdealPoint_L": L[i],
        "IdealPoint_SI": H[i] / L[i] if L[i] > 1e-6 else np.inf,
    })
    all_front.append(np.column_stack([res.X, H, L]))
    print(f"  seed {seed}: ideal point H={H[i]:.2f}  L={L[i]:.2f}  SI={H[i]/L[i]:.3f}")

pd.DataFrame(records).round(4).to_csv(
    os.path.join(OUTDIR, "seed_stability.csv"), index=False)

# Pooled non-dominated front across seeds (maximize H, minimize L)
AX = np.vstack([f[:, :5] for f in all_front])
AH = np.concatenate([f[:, 5] for f in all_front])
AL = np.concatenate([f[:, 6] for f in all_front])
nd = []
for i in range(len(AH)):
    if not np.any((AH >= AH[i]) & (AL <= AL[i]) &
                  ((AH > AH[i]) | (AL < AL[i]))):
        nd.append(i)
nd = np.array(nd)
pool = pd.DataFrame(AX[nd], columns=["PRO_uM", "ALLO_uM", "SAN_C_uM", "BER_D_uM", "CHE_E_uM"])
pool["HepG2_pred"] = AH[nd]
pool["LO2_pred"] = AL[nd]
pool = pool.drop_duplicates().reset_index(drop=True)
pool.insert(0, "No", range(1, len(pool) + 1))
pool.round(4).to_csv(os.path.join(OUTDIR, "pareto_pooled.csv"), index=False)

print(f"  Pooled front: {len(pool)} non-dominated solutions")
print("  Wrote seed_stability.csv and pareto_pooled.csv")
