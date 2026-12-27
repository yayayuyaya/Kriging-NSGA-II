"""
04_preference_menu.py
=====================
Preference menu across LO2 ceilings on the pooled Pareto front (Supplementary Table S4).

Reads the archived pooled non-dominated front produced by 02_nsga2_optimization.py
and reports, for each candidate LO2 ceiling, the maximum predicted HepG2 inhibition
attainable under that ceiling, together with the two unconstrained reference points
(ideal point and maximum-inhibition endpoint).

Run after 02_nsga2_optimization.py:
    python 04_preference_menu.py

Output: ../outputs/preference_menu.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "..", "outputs")
POOL = os.path.join(OUTDIR, "pareto_pooled.csv")
OUT = os.path.join(OUTDIR, "preference_menu.csv")

pool = pd.read_csv(POOL)
FACTORS = ["PRO_uM", "ALLO_uM", "SAN_C_uM", "BER_D_uM", "CHE_E_uM"]
CEILINGS = [5, 8, 10, 12, 15, 20]


def make_row(scenario, ceiling, r):
    h, l = float(r["HepG2_pred"]), float(r["LO2_pred"])
    row = {
        "Scenario": scenario,
        "LO2_ceiling_pct": ceiling,
        "Max_HepG2_pred_pct": round(h, 2),
        "LO2_at_that_point_pct": round(l, 2),
        "SI": round(h / max(l, 1e-6), 2),
    }
    row.update({f: round(float(r[f]), 2) for f in FACTORS})
    return row


rows = []
for cap in CEILINGS:
    sub = pool[pool["LO2_pred"] <= cap]
    if len(sub) == 0:
        continue
    r = sub.loc[int(sub["HepG2_pred"].idxmax())]
    label = f"LO2 <= {cap}%"
    if cap == 10:
        label = "LO2 <= 10% (reported illustrative scenario)"
    rows.append(make_row(label, cap, r))

# Unconstrained references on the same pooled front
d = np.hypot(pool["HepG2_pred"].to_numpy() - 100.0, pool["LO2_pred"].to_numpy())
rows.append(make_row("Ideal point (unconstrained, z* = (100, 0))", "none",
                     pool.loc[int(np.argmin(d))]))
rows.append(make_row("Max inhibition (unconstrained)", "none",
                     pool.loc[int(pool["HepG2_pred"].idxmax())]))

menu = pd.DataFrame(rows)
menu.to_csv(OUT, index=False)
print(menu[["Scenario", "Max_HepG2_pred_pct", "LO2_at_that_point_pct", "SI"]].to_string(index=False))
print(f"Wrote {OUT}")
