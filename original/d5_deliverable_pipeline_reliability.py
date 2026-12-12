"""
D5 deliverable: reliability of a flawed X65 pipeline section in hydrogen service.
Returns the probability of failure and the reliability index as functions of service time, by FORM, SORM,
importance sampling and crude Monte Carlo.

Pipe (C3): X65, D = 610 mm, t = 15.9 mm, MAOP p_max = 10 MPa, 100 % H2 at 10 MPa, 4 pressure cycles per day.
Flaw: external axial semi-elliptical surface flaw, depth a0, half-length c0.
Growth: ASME master curve for ferritic steels in H2 (C3.1), rate = X_C * min(low-dK branch, high-dK branch),
        deepest point (a) and surface point (c); K from Newman-Raju x Folias bulging factor M_s (C3.3), with the modified B31G
        two-part form of M_T (square-root form for z = L^2/(Dt) <= 50, 0.032 z + 3.3 above) so long flaws stay defined.
Failure: the first of (i) the BS 7910 Option 1 FAD point at MAOP leaving the curve (fracture or collapse,
         L_r cut-off at the flow stress), (ii) depth reaching 80 % of the wall.
Limit state at service time T:  g = ln N_fail(x) - ln N_T,  N_T = 4 x 365 x T.
Random variables (ILLUSTRATIVE distributions, chosen to represent typical uncertainty; not calibrated):
   u1  a0      = 2 mm exp(0.40 u1)            (sizing uncertainty after inspection)
   u2  c0/a0   = 5 exp(0.30 u2)               (flaw aspect; median 2c0 = 10 a0)
   u3  p_min   = 5 + 0.5 u3 MPa               (pressure cycle, clipped to [1, 9.5])
   u4  X_C     = exp(0.35 u4)                 (scatter about the master curve)
   u5  K_mat   = 100 exp(0.15 u5) MPa sqrt(m) (toughness in H2; ASME B31.12 minimum 55 lies at u5 = -4.0)
   u6  sigma_y = 490 exp(0.05 u6) MPa         (X65 SMYS 448; sigma_u = sigma_y x 531/448)
"""
import time
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

E, D, t, p_max = 207e3, 610.0, 15.9, 10.0
Rm = D / 2 - t / 2; hoop = p_max * D / (2 * t)
fug = 10.0 * np.exp(15.84e-6 * 10e6 / (8.314 * 293.15))
NSTEP = 400; Phi = stats.norm.cdf


def transform(U):
    a0 = 2e-3 * np.exp(0.40 * U[:, 0]); c0 = a0 * 5 * np.exp(0.30 * U[:, 1])
    pmin = np.clip(5 + 0.5 * U[:, 2], 1.0, 9.5); XC = np.exp(0.35 * U[:, 3])
    Kmat = 100 * np.exp(0.15 * U[:, 4]); sy = 490 * np.exp(0.05 * U[:, 5]); return a0, c0, pmin, XC, Kmat, sy


def Kfac(a, c, phi):                     # Newman-Raju (a/c <= 1) x bulging; a, c in m; returns K / sigma in sqrt(m)
    ac, at = np.minimum(a / c, 1.0), a / (t * 1e-3)
    Q = 1 + 1.464 * ac**1.65; M1 = 1.13 - 0.09 * ac; M2 = -0.54 + 0.89 / (0.2 + ac); M3 = 0.5 - 1 / (0.65 + ac) + 14 * (1 - ac) ** 24
    g = 1 + (0.1 + 0.35 * at**2) * (1 - np.sin(phi)) ** 2; fphi = (ac**2 * np.cos(phi) ** 2 + np.sin(phi) ** 2) ** 0.25
    x = (c * 1e3) ** 2 / (Rm * t)                        # Folias factor in the modified B31G form, z = L^2/(D t) = 2x
    MT = np.where(x <= 25.0, np.sqrt(np.clip(1 + 1.255 * x - 0.0135 * x**2, 1.0, None)), 0.064 * x + 3.3)
    Ms = (1 - at / MT) / (1 - at)
    return np.sqrt(np.pi * a / Q) * (M1 + M2 * at**2 + M3 * at**4) * g * fphi * Ms, Ms


def rate(dK, R, XC):
    lo = 3.5e-14 * (1 + 0.4286 * R) / (1 - R) * dK**6.5 * np.sqrt(fug / 211.0)
    hi = 1.5e-11 * (1 + 2.0 * R) / (1 - R) * dK**3.66
    return XC * np.minimum(lo, hi)


def margin(a, c, Kmat, sy):              # > 0 safe; FAD Option 1 with collapse cut-off, at MAOP
    fa, Ms = Kfac(a, c, np.pi / 2); Lr = hoop * Ms / sy; Kr = hoop * fa / Kmat
    su = sy * 531 / 448; mu = np.minimum(0.001 * E / sy, 0.6); Lmax = (sy + su) / (2 * sy)
    curve = (1 + 0.5 * Lr**2) ** -0.5 * (0.3 + 0.7 * np.exp(-mu * Lr**6))
    return np.minimum(curve - Kr, (Lmax - Lr) / Lmax)


def n_fail(U):
    """Cycles to failure for each row of U (vectorised over samples; integration in ln a, RK2)."""
    a0, c0, pmin, XC, Kmat, sy = transform(U); R = pmin / p_max; ds = hoop * (1 - R)
    a_end = 0.8 * t * 1e-3; deep = a0 >= a_end                 # flaw already at the failure depth: fails at once
    a0 = np.where(deep, 0.5 * a_end, a0); c0 = np.where(deep, 0.5 * a_end * c0 / np.maximum(a0, 1e-12), c0)
    h = np.log(a_end / a0) / NSTEP
    a, c, N = a0.copy(), c0.copy(), np.zeros_like(a0)
    m_old = margin(a, c, Kmat, sy); Nf = np.where(m_old <= 0, 1.0, np.nan)
    def deriv(a, c):
        ra = rate(ds * Kfac(a, c, np.pi / 2)[0], R, XC); rc = rate(ds * Kfac(a, c, 0.0)[0], R, XC)
        return a / ra, a * rc / ra                       # dN/dln a, dc/dln a
    for _ in range(NSTEP):
        n1, c1 = deriv(a, c); n2, c2 = deriv(a * np.exp(h), c + h * c1)
        a_new, c_new, N_new = a * np.exp(h), c + 0.5 * h * (c1 + c2), N + 0.5 * h * (n1 + n2)
        m_new = margin(a_new, c_new, Kmat, sy)
        cross = np.isnan(Nf) & (m_new <= 0)
        w = m_old[cross] / (m_old[cross] - m_new[cross]); Nf[cross] = N[cross] + w * (N_new[cross] - N[cross])
        a, c, N, m_old = a_new, c_new, N_new, m_new
    Nf = np.where(np.isnan(Nf), N, Nf)                   # no FAD failure -> life ends at 80 % wall
    return np.where(deep, 1.0, Nf)


def g_of(u, NT):
    return np.log(np.maximum(n_fail(np.atleast_2d(u)), 1.0)) - np.log(NT)


def form(NT, h=1e-3):
    u = np.zeros(6)
    for it in range(60):
        P = np.vstack([u, u + h * np.eye(6), u - h * np.eye(6)]); gv = g_of(P, NT)
        grad = (gv[1:7] - gv[7:]) / (2 * h); un = (grad @ u - gv[0]) * grad / (grad @ grad)
        if np.linalg.norm(un - u) < 1e-5:
            u = un; break
        u = un
    return u, np.linalg.norm(u) * np.sign(g_of(np.zeros(6), NT)[0]), it + 1


def sorm(u, NT, h=2e-2):
    """Breitung with the principal curvatures from the finite-difference Hessian at the design point."""
    n = 6; I = np.eye(n); g0 = g_of(u, NT)[0]
    grad = np.array([(g_of(u + h * I[i], NT)[0] - g_of(u - h * I[i], NT)[0]) / (2 * h) for i in range(n)])
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (g_of(u + h * I[i] + h * I[j], NT)[0] - g_of(u + h * I[i] - h * I[j], NT)[0]
                                 - g_of(u - h * I[i] + h * I[j], NT)[0] + g_of(u - h * I[i] - h * I[j], NT)[0]) / (4 * h * h)
    a = -grad / np.linalg.norm(grad)                     # unit vector towards failure
    Qm = np.linalg.qr(np.column_stack([a, np.eye(n)[:, 1:]]))[0][:, 1:]   # basis of the tangent plane
    kap = np.linalg.eigvalsh(Qm.T @ (-H / np.linalg.norm(grad)) @ Qm)
    return kap


def importance(u, NT, N, rng):
    U = u + rng.standard_normal((N, 6)); w = np.exp(-0.5 * np.sum(U**2, 1) + 0.5 * np.sum((U - u) ** 2, 1))
    I = (g_of(U, NT) < 0) * w; return I.mean(), I.std() / np.sqrt(N)


t0 = time.perf_counter(); n_fail(np.zeros((1, 6))); tc = time.perf_counter() - t0
U0 = np.zeros((1, 6)); print(f"median flaw: life {n_fail(U0)[0]:.0f} cycles = {n_fail(U0)[0] / 1460:.1f} years at 4 cycles/day")
rng = np.random.default_rng(21)
print("\nMonte Carlo reference: 10^6 samples (in chunks)")
t0 = time.perf_counter(); Nmc = np.concatenate([n_fail(rng.standard_normal((100_000, 6))) for _ in range(10)])
print(f"   {time.perf_counter() - t0:.0f} s; median life {np.median(Nmc) / 1460:.1f} years")
names = ["a0", "c0/a0", "p_min", "X_C", "K_mat", "sigma_y"]
print("\n  T (yr)   FORM beta   FORM Pf     SORM Pf     importance sampling      crude MC (10^6)          alpha (FORM sensitivity factors)")
out = []
for T in (2, 5, 10, 20):
    NT = 1460 * T; u, beta, it = form(NT); kap = sorm(u, NT)
    pf_form = Phi(-beta); pf_sorm = pf_form * np.prod((1 + beta * kap) ** -0.5)
    pis, sis = importance(u, NT, 20000, rng); pmc = np.mean(Nmc < NT); smc = np.sqrt(pmc * (1 - pmc) / Nmc.size)
    alpha = -u / np.linalg.norm(u)
    out.append((T, beta, pf_form, pf_sorm, pis, sis, pmc, smc))
    print(f"  {T:5d}    {beta:7.3f}   {pf_form:9.2e}   {pf_sorm:9.2e}   {pis:9.2e} ± {sis:7.1e}   {pmc:9.2e} ± {smc:7.1e}   "
          + " ".join(f"{n} {a:+.2f}" for n, a in zip(names, alpha)))
    print(f"           design point: a0 = {2 * np.exp(0.4 * u[0]):.2f} mm, 2c0 = {2 * 2 * np.exp(0.4 * u[0]) * 5 * np.exp(0.3 * u[1]):.1f} mm,"
          f" p_min = {5 + 0.5 * u[2]:.2f} MPa, X_C = {np.exp(0.35 * u[3]):.2f}, K_mat = {100 * np.exp(0.15 * u[4]):.0f}, sigma_y = {490 * np.exp(0.05 * u[5]):.0f};"
          f" curvatures {np.round(kap, 3)}; {it} FORM iterations")
out = np.array(out)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); T = out[:, 0]
ax[0].semilogy(T, out[:, 2], "o-", color="#eb6834", label="FORM"); ax[0].semilogy(T, out[:, 3], "s--", color="#1baf7a", label="SORM")
ax[0].errorbar(T, out[:, 4], yerr=2 * out[:, 5], fmt="d", color="#2a78d6", ms=5, capsize=3, label="importance sampling (±2 se)")
ax[0].errorbar(T * 1.02, out[:, 6], yerr=2 * out[:, 7], fmt="x", color="#222", ms=7, capsize=3, label="crude MC, 10$^6$ (±2 se)")
ax[0].set_xlabel("service time T (years)"); ax[0].set_ylabel("probability of failure"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("(a) probability of failure, four methods", fontsize=10)
ax[1].plot(T, out[:, 1], "o-", color="#2a78d6"); ax[1].axhline(3.8, color="#777", ls=":"); ax[1].text(2.2, 3.85, "β = 3.8", fontsize=8, color="#555")
ax[1].set_xlabel("service time T (years)"); ax[1].set_ylabel("reliability index β (FORM)"); ax[1].set_title("(b) reliability falls as the crack grows", fontsize=10)
fig.tight_layout(); fig.savefig("d5_deliverable_figure.png", dpi=200); print("saved d5_deliverable_figure.png")
