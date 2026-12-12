"""Precision and robustness of the re-detection ratio R = observed re-finds / expected re-finds.
Population: depth lognormal (median 2 mm, log-sd 0.5), growth factor g between runs, base POD lognormal
(a50 = 1.91 mm, s = 0.4, gas-line EMAT spec), detectability M from population A (70% at 1.0, 30% at 0.3).
Only flaws found at least once are observed. Writes estimator_study.json."""
import json
import numpy as np
from scipy.stats import norm

A50, SP = 1.91, 0.40
AT, WT = np.array([1.0, 0.3]), np.array([0.7, 0.3])
MU1, MU2 = WT @ AT, WT @ AT ** 2
NU2 = MU2 / MU1 ** 2

def pbase(x):
    return norm.cdf((np.log(np.maximum(x, 1e-6)) - np.log(A50)) / SP)

def run(n_present, g=1.25, se=0.0, seed=0, at=AT, wt=WT):
    r = np.random.default_rng(seed)
    a = np.exp(np.log(2.0) + 0.5 * r.standard_normal(n_present))
    M = r.choice(at, size=n_present, p=wt)
    x = np.stack([a, a * g], 1)
    H = r.uniform(size=x.shape) < M[:, None] * pbase(x)
    meas = np.maximum(x + se * r.standard_normal(x.shape), 0.1)          # additive sizing error (mm)
    seen = H.any(1)
    return H[seen], meas[seen]

def ratio(H, meas, g=1.25, mu1=MU1, se_model=0.0):
    """Expected re-finds use the average POD mu1*pbase at the predicted size. With se_model > 0 the POD is
    averaged over the sizing error (pbar_e(m) = E[pbar(m - e)]), a simple correction."""
    if se_model > 0:
        e = np.linspace(-3, 3, 41) * se_model; we = norm.pdf(e / se_model); we /= we.sum()
        pb = lambda m: mu1 * (pbase(np.maximum(m[:, None] - e[None, :], 0.05)) @ we)
    else:
        pb = lambda m: mu1 * pbase(m)
    f1, f2 = H[:, 0], H[:, 1]
    return 2 * np.sum(f1 & f2) / (np.sum(pb(meas[f1, 0] * g)) + np.sum(pb(meas[f2, 1] / g)))

out = {"nu2": NU2}
# 1. precision against the number of flaws found at least once
prec = []
for n_seen_target in (50, 100, 200, 500, 1000):
    n_present = int(n_seen_target / 0.62)
    Rs = np.array([ratio(*run(n_present, seed=s)) for s in range(2000)])
    prec.append((n_seen_target, float(Rs.mean()), float(Rs.std()), float(np.mean(Rs > 1.0))))
    print(f"~{n_seen_target:5d} flaws found: mean R {Rs.mean():.4f}, sd {Rs.std():.4f}, P(R > 1) {np.mean(Rs > 1):.3f}")
out["precision"] = prec
# same for independent runs (M = 1): how often would heterogeneity be falsely indicated
Rs0 = np.array([ratio(*run(int(200 / 0.62), seed=s, at=np.array([1.0]), wt=np.array([1.0])), mu1=1.0) for s in range(2000)])
print(f"independent runs, ~200 flaws: mean R {Rs0.mean():.4f}, sd {Rs0.std():.4f}")
out["independent_200"] = [float(Rs0.mean()), float(Rs0.std())]

# 2. robustness (large samples, so only bias shows)
big = 3_000_000
rob = {}
for se in (0.0, 0.5, 1.0, 1.86):
    H, m = run(big, se=se, seed=11)
    rob[f"sizing {se}"] = (float(ratio(H, m)), float(ratio(H, m, se_model=se)) if se > 0 else float(ratio(H, m)))
    print(f"sizing error sd {se:4.2f} mm: R naive {rob[f'sizing {se}'][0]:.4f}, R corrected {rob[f'sizing {se}'][1]:.4f}  (nu2 {NU2:.4f})")
H, m = run(big, g=1.25, seed=12)
for gm in (1.0, 1.15, 1.25, 1.4):
    rob[f"growth assumed {gm}"] = float(ratio(H, m, g=gm))
    print(f"growth factor assumed {gm:.2f} (true 1.25): R {rob[f'growth assumed {gm}']:.4f}")
for f in (0.9, 1.0, 1.1):
    rob[f"average POD scale {f}"] = float(ratio(H, m, mu1=MU1 * f))
    print(f"average POD taken {f:.1f} x the true value: R {rob[f'average POD scale {f}']:.4f} (= nu2 / {f:.1f} = {NU2 / f:.4f})")
out["robustness"] = rob
json.dump(out, open("estimator_study.json", "w"), indent=1)
