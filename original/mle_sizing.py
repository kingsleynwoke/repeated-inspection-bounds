"""Conditional maximum likelihood for nu2 = E[M^2]/E[M]^2 with sizing error.
Only flaws found at least once are observed (pattern 10, 01 or 11, with the measured depth at each run where found).
True depth a at run 1 ~ lognormal(log-median eta, log-sd tau) (fitted); depth at run 2 = g a (growth model);
measured depth = true + N(0, se^2); found with probability M p(x), mu1 = E[M] known (field-verified average POD).
The likelihood conditions on being found at least once, so the number of flaws present is not needed:
  L_i = int g(a) phi(m - a) P(pattern | a) da / int g(a) P(seen | a) da,
  P(10|a) = mu1 p1 - mu2 p1 p2,  P(01|a) = mu1 p2 - mu2 p1 p2,  P(11|a) = mu2 p1 p2,  mu2 = nu2 mu1^2."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import norm as _n
A50, SP = 1.91, 0.40
AT, WT = np.array([1.0, 0.3]), np.array([0.7, 0.3])
MU1 = WT @ AT; NU2 = (WT @ AT ** 2) / MU1 ** 2
pbase = lambda x: _n.cdf((np.log(np.maximum(x, 1e-6)) - np.log(A50)) / SP)

LA = np.linspace(np.log(0.15), np.log(15.0), 400); A = np.exp(LA); DLA = LA[1] - LA[0]

def prepare(H, meas, se, g):
    """Measurement-likelihood matrices (flaw x grid); they do not depend on the parameters."""
    f1, f2 = H[:, 0], H[:, 1]; out = []
    for sel, kind in ((f1 & ~f2, "10"), (~f1 & f2, "01"), (f1 & f2, "11")):
        lik = np.ones((sel.sum(), A.size))
        if kind != "01":
            lik *= norm.pdf((meas[sel, 0][:, None] - A[None, :]) / se) / se
        if kind != "10":
            lik *= norm.pdf((meas[sel, 1][:, None] - g * A[None, :]) / se) / se
        out.append((kind, lik))
    return out

def negloglik(theta, pre, n, g, mu1):
    nu2, eta, tau = np.exp(theta[0]), theta[1], np.exp(theta[2])
    mu2 = nu2 * mu1 ** 2
    if mu2 > mu1:                       # M <= 1 requires E[M^2] <= E[M]
        return 1e12
    dens = norm.pdf((LA - eta) / tau) / tau * DLA          # density of log a on the grid
    p1, p2 = pbase(A), pbase(g * A)
    P = {"10": mu1 * p1 - mu2 * p1 * p2, "01": mu1 * p2 - mu2 * p1 * p2, "11": mu2 * p1 * p2}
    seen = np.sum(dens * (P["10"] + P["01"] + P["11"]))
    ll = sum(np.sum(np.log(lik @ (dens * P[k]) + 1e-300)) for k, lik in pre if lik.shape[0])
    return -(ll - n * np.log(seen))

def fit(H, meas, se, g=1.25, mu1=MU1):
    best = None; pre = prepare(H, meas, se, g)
    for start in (1.0, 1.1, 1.3):
        r = minimize(negloglik, [np.log(start), np.log(2.0), np.log(0.5)], args=(pre, len(H), g, mu1),
                     method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x[0]), best

if __name__ == "__main__":
    import json
    res = {}
    for se in (0.5, 1.0, 1.86):
        def unclipped(n, seed):
            r = np.random.default_rng(seed)
            a = np.exp(np.log(2.0) + 0.5 * r.standard_normal(n))
            M = r.choice([1.0, 0.3], size=n, p=[0.7, 0.3]); x = np.stack([a, 1.25 * a], 1)
            Hh = r.uniform(size=x.shape) < M[:, None] * pbase(x)
            mm = x + se * r.standard_normal(x.shape); s = Hh.any(1)
            return Hh[s], mm[s]
        H, m = unclipped(60_000, 21)
        nu, _ = fit(H, m, se)
        reps = [fit(*unclipped(int(300 / 0.62), 100 + k), se)[0] for k in range(60)]
        res[se] = (float(nu), float(np.mean(reps)), float(np.std(reps)))
        print(f"sizing sd {se:4.2f} mm: MLE nu2 {nu:.4f} with ~37k flaws (true {NU2:.4f}); "
              f"~300 flaws: mean {np.mean(reps):.4f}, sd {np.std(reps):.4f}")
    json.dump({str(k): v for k, v in res.items()}, open("mle_sizing.json", "w"), indent=1)
