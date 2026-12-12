"""Annual failure probability curves for the hydrogen pipeline under the extreme populations of Theorem 2
(principal representations), the truth and independence. Also checks the curves' peaks against the LP results
in app_intervals.json. Usage: python app_curves.py [Nsamp]"""
import sys, json, numpy as np
src = open("app_intervals.py").read().split("MU1 = 0.9")[0]          # model, base_pod, phi_matrix, bounds
g = {"__name__": "appc"}; exec(src, g)
base_pod, YEARS, tf, L = g["base_pod"], g["YEARS"], g["tf"], g["L"]
MU1 = 0.9
TRUE_AT, TRUE_W = np.array([1.0, 0.9, 0.05]), np.array([0.68, 0.24, 0.08])
mu = [TRUE_W @ TRUE_AT ** k for k in (1, 2, 3)]

def reps(mu, r):
    m1, m2, m3 = mu
    if r == 1:
        return (np.array([0, 1.0]), np.array([1 - m1, m1])), (np.array([m1]), np.array([1.0]))
    if r == 2:
        y = (m1 - m2) / (1 - m1); wb = (m1 - y) / (1 - y)
        return (np.array([0, m2 / m1]), np.array([1 - m1 ** 2 / m2, m1 ** 2 / m2])), (np.array([y, 1.0]), np.array([1 - wb, wb]))
    xi = (m2 - m3) / (m1 - m2); wxi = (m1 - m2) / (xi * (1 - xi)); w1 = m1 - wxi * xi
    c = np.linalg.solve([[1, m1], [m1, m2]], [-m2, -m3]); t = np.sort(np.roots([1, c[1], c[0]]).real)
    w = np.linalg.solve([[1, 1], [t[0], t[1]]], [1, m1])
    return (np.array([0, xi, 1.0]), np.array([1 - wxi - w1, wxi, w1])), (t, w)

def curve(p, atoms, wts):
    yr = np.floor(tf).astype(int); fail = tf < 40; out = np.zeros(40)
    for m, w in zip(atoms, wts):
        esc = np.prod(1 - m * p, axis=1) * L
        out += w * np.bincount(yr[fail], weights=esc[fail], minlength=40)[:40] / tf.size
    return out

deltas = [0.5, 1, 1.5, 2, 3, 4, 5]
res = {"mu": mu, "years": YEARS.tolist(), "reps": {}, "curves": {}}
for r in (1, 2, 3):
    (ua, uw), (la, lw) = reps(mu, r)
    res["reps"][r] = dict(upper=[ua.tolist(), uw.tolist()], lower=[la.tolist(), lw.tolist()])
    print(f"r = {r}: F+ atoms {np.round(ua, 4)} weights {np.round(uw, 4)}; F- atoms {np.round(la, 4)} weights {np.round(lw, 4)}")
for d in deltas:
    p = base_pod(d); c = {}
    c["independent"] = curve(p, [MU1], [1.0]); c["truth"] = curve(p, TRUE_AT, TRUE_W)
    for r in (1, 2, 3):
        (ua, uw), (la, lw) = reps(mu, r); c[f"up{r}"] = curve(p, ua, uw); c[f"lo{r}"] = curve(p, la, lw)
    res["curves"][str(d)] = {k: v.tolist() for k, v in c.items()}
    late = YEARS > d + 1
    print(f"Delta {d}: peak all years ind {c['independent'].max():.2e} truth {c['truth'].max():.2e} up1 {c['up1'].max():.2e} "
          f"up2 {c['up2'].max():.2e} up3 {c['up3'].max():.2e} | 40-y Pf ind {c['independent'].sum():.2e} truth {c['truth'].sum():.2e} "
          f"[{c['lo2'].sum():.2e},{c['up2'].sum():.2e}] | late peak ind {c['independent'][late].max():.2e} truth {c['truth'][late].max():.2e} "
          f"r2 [{c['lo2'][late].max():.2e},{c['up2'][late].max():.2e}] r3 [{c['lo3'][late].max():.2e},{c['up3'][late].max():.2e}] r1up {c['up1'][late].max():.2e}", flush=True)
json.dump(res, open("app_curves.json", "w"), indent=1)
