"""Extra checks: (1) third-run ratio R3 -> nu3/nu2; (2) one-directional ratio unbiased when flaws found at run 1
and measured above an acceptance depth are repaired before run 2; (3) max never-found share = F+ weight at zero (r = 3);
(4) the same for M ~ Beta(3, 0.8) with r = 2 and 3 (Table 3)."""
import json, numpy as np
from scipy.stats import norm
from scipy.optimize import linprog
pb = lambda x: norm.cdf((np.log(x) - np.log(1.91)) / 0.4)
AT, WT = np.array([1.0, 0.3]), np.array([0.7, 0.3]); mu = [WT @ AT ** k for k in (1, 2, 3)]
nu2, nu3 = mu[1] / mu[0] ** 2, mu[2] / mu[0] ** 3
r = np.random.default_rng(5); n = 4_000_000; g = 1.25
a = np.exp(np.log(2.0) + 0.5 * r.standard_normal(n)); M = r.choice(AT, n, p=WT)
x = np.stack([a, g * a, g * g * a], 1); H = r.uniform(size=x.shape) < M[:, None] * pb(x)
pbar = lambda s: mu[0] * pb(s)
s11 = H[:, 0] & H[:, 1]
R3 = np.sum(s11 & H[:, 2]) / np.sum(pbar(x[s11, 2]))
print(f"R3 {R3:.4f} vs nu3/nu2 {nu3 / nu2:.4f}")
acc = 3.0; keep = H[:, 0] & (x[:, 0] < acc)          # found at run 1 and left in service
R1 = np.sum(keep & H[:, 1]) / np.sum(pbar(x[keep, 1]))
print(f"one-directional R with repair above {acc} mm: {R1:.4f} vs nu2 {nu2:.4f}")
grid = np.unique(np.r_[np.linspace(0, 1, 4001)])
Aeq = np.vstack([grid ** k for k in range(4)]); beq = np.r_[1.0, mu]
c = -(grid == 0).astype(float)
P0 = -linprog(c, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs").fun
xi = (mu[1] - mu[2]) / (mu[0] - mu[1]); wxi = (mu[0] - mu[1]) / (xi * (1 - xi)); w1 = mu[0] - wxi * xi
print(f"max share never found (3 moments): LP {P0:.5f}, F+ weight at 0 {1 - wxi - w1:.5f}; two moments 1-1/nu2 {1 - 1/nu2:.5f}")
# (4) the same check for detectability M ~ Beta(3, 0.8), as in Fig. 2 and Table 3: r = 2 and r = 3 runs
mb = [np.prod([(3 + j) / (3.8 + j) for j in range(k)]) for k in (1, 2, 3)]
P0b2 = -linprog(c, A_eq=Aeq[:3], b_eq=np.r_[1.0, mb[:2]], bounds=(0, None), method="highs").fun
P0b3 = -linprog(c, A_eq=Aeq, b_eq=np.r_[1.0, mb], bounds=(0, None), method="highs").fun
xb = (mb[1] - mb[2]) / (mb[0] - mb[1]); wxb = (mb[0] - mb[1]) / (xb * (1 - xb)); w1b = mb[0] - wxb * xb
rep2, rep3 = 1 - mb[0] ** 2 / mb[1], 1 - wxb - w1b
print(f"Beta(3, 0.8) never-found share: r = 2 LP {P0b2:.5f}, Eq. (never) {rep2:.5f}; r = 3 LP {P0b3:.5f}, F+ atom {rep3:.5f}")
json.dump(dict(R3=R3, nu3_over_nu2=nu3 / nu2, R_repair=R1, P0_lp=P0, P0_rep=1 - wxi - w1,
               P0_beta2_lp=P0b2, P0_beta2_rep=rep2, P0_beta3_lp=P0b3, P0_beta3_rep=rep3),
          open("check_extra.json", "w"), indent=1)
