import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter

X = np.array([
    [5.0, 5.0, 1.0, 1.0, 1.0],
    [5.0, 10.0, 2.0, 2.0, 2.0],
    [5.0, 15.0, 3.0, 3.0, 3.0],
    [5.0, 20.0, 4.0, 4.0, 4.0],
    [10.0, 5.0, 2.0, 3.0, 4.0],
    [10.0, 10.0, 1.0, 4.0, 3.0],
    [10.0, 15.0, 4.0, 1.0, 2.0],
    [10.0, 20.0, 3.0, 2.0, 1.0],
    [15.0, 5.0, 3.0, 4.0, 2.0],
    [15.0, 10.0, 4.0, 3.0, 1.0],
    [15.0, 15.0, 1.0, 2.0, 4.0],
    [15.0, 20.0, 2.0, 1.0, 3.0],
    [20.0, 5.0, 4.0, 2.0, 3.0],
    [20.0, 10.0, 3.0, 1.0, 4.0],
    [20.0, 15.0, 2.0, 2.0, 1.0],
    [20.0, 20.0, 1.0, 3.0, 2.0]
])

y_HepG2 = np.array([12.28, 37.84, 90.23, 99.72, 48.14, 39.80, 99.40, 59.67,
                    86.37, 97.50, 48.77, 52.63, 98.92, 84.77, 57.64, 56.49])
y_LO2 = np.array([12.75, 24.33, 49.90, 75.78, 41.12, 10.00, 65.78, 49.80,
                  55.67, 55.99, 13.01, 23.06, 70.69, 67.16, 24.66, 20.23])

kernel = 1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e1))
gpr_H = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
gpr_L = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, n_restarts_optimizer=10)
gpr_H.fit(X, y_HepG2)
gpr_L.fit(X, y_LO2)

class KrigingProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=5, n_obj=2, xl=np.array([5.0, 5.0, 1.0, 1.0, 1.0]), xu=np.array([20.0, 20.0, 4.0, 4.0, 4.0]))
    def _evaluate(self, x, out, *args, **kwargs):
        x_reshaped = x.reshape(1, -1)
        f1_pred = -gpr_H.predict(x_reshaped)[0]
        f2_pred = gpr_L.predict(x_reshaped)[0]
        out["F"] = [f1_pred, f2_pred]

algorithm = NSGA2(
    pop_size=100,
    sampling=FloatRandomSampling(),
    crossover=SBX(prob=0.9, eta=15),
    mutation=PM(prob=0.2, eta=20),
    eliminate_duplicates=True
)

res = minimize(KrigingProblem(),
               algorithm,
               ('n_gen', 200),
               seed=42,
               verbose=False)

pareto_F = res.F
pareto_X = res.X

# --- 1. 先计算折衷最优解（务必放在绘图之前） ---
ideal_point = np.array([-100.0, 0.0])
distances = np.linalg.norm(pareto_F - ideal_point, axis=1)
best_idx = np.argmin(distances)
best_x = pareto_X[best_idx]
best_f = -pareto_F[best_idx, 0]   # 转为正数（HepG2抑制率）
best_f2 = pareto_F[best_idx, 1]   # LO2抑制率
best_si = best_f / best_f2 if best_f2 > 0 else np.inf

# --- 2. 再绘制帕累托图（此时best_f和best_f2均已定义） ---
fig, ax = plt.subplots(figsize=(8, 6))

# 绘制帕累托前沿散点
ax.scatter(-pareto_F[:, 0], pareto_F[:, 1], s=30, c='royalblue', alpha=0.7, edgecolors='k', label='Pareto Front')

# 用红色五角星高亮标记折衷最优解（现在可以正常调用best_f和best_f2了）
ax.scatter(best_f, best_f2, s=150, c='red', marker='*', label='Compromise solution', zorder=5)

ax.set_xlabel('HepG2 Inhibition Rate (%)', fontsize=12)
ax.set_ylabel('LO2 Inhibition Rate (%)', fontsize=12)
ax.set_title('NSGA-II Pareto Front', fontsize=14)
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig('Pareto_Front.png', dpi=300)
plt.show()

ideal_point = np.array([-100.0, 0.0])
distances = np.linalg.norm(pareto_F - ideal_point, axis=1)
best_idx = np.argmin(distances)
best_x = pareto_X[best_idx]
best_f = -pareto_F[best_idx, 0]
best_f2 = pareto_F[best_idx, 1]
best_si = best_f / best_f2 if best_f2 > 0 else np.inf

print("========== NSGA-II Optimization Results ==========")
print(f"Optimal combination (A, B, C, D, E) in uM:")
print(f"A = {best_x[0]:.2f}, B = {best_x[1]:.2f}, C = {best_x[2]:.2f}, D = {best_x[3]:.2f}, E = {best_x[4]:.2f}")
print(f"Predicted HepG2 inhibition: {best_f:.2f} %")
print(f"Predicted LO2 inhibition: {best_f2:.2f} %")
print(f"Selectivity Index (HepG2/LO2): {best_si:.3f}")
print("=================================================")

ortho_best_x = np.array([10.0, 10.0, 1.0, 4.0, 3.0])
ortho_best_f = gpr_H.predict(ortho_best_x.reshape(1, -1))[0]
ortho_best_f2 = gpr_L.predict(ortho_best_x.reshape(1, -1))[0]
ortho_best_si = ortho_best_f / ortho_best_f2

ranged_best_x = np.array([15.0, 15.0, 1.0, 2.0, 3.0])
ranged_best_f = gpr_H.predict(ranged_best_x.reshape(1, -1))[0]
ranged_best_f2 = gpr_L.predict(ranged_best_x.reshape(1, -1))[0]
ranged_best_si = ranged_best_f / ranged_best_f2

print("\n========== Comparison with Orthogonal Design ==========")
print(f"Orthogonal Exp. #6 (10,10,1,4,3) -> Pred H: {ortho_best_f:.2f}%, L: {ortho_best_f2:.2f}%, SI: {ortho_best_si:.3f}")
print(f"Range Analysis Optimal (15,15,1,2,3) -> Pred H: {ranged_best_f:.2f}%, L: {ranged_best_f2:.2f}%, SI: {ranged_best_si:.3f}")
print(f"NSGA-II Optimal -> Pred H: {best_f:.2f}%, L: {best_f2:.2f}%, SI: {best_si:.3f}")
print(f"Improvement in SI vs Exp. #6: {(best_si/ortho_best_si - 1)*100:.1f}%")
print("=================================================")