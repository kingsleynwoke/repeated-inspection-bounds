"""Conditional Poisson-binomial test for retained first-run hits in a two-stratum design."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom
import pandas as pd

ROOT = Path(__file__).resolve().parent
ALT = 0.8746 / 0.81


def get_cross():
    rep = json.loads((ROOT / "results/x52_replication.json").read_text())
    return float(rep["nu2_cross"])


def upper_tail(n, nu):
    assert n % 2 == 0 and 1.0 <= nu <= 1.0 / 0.9
    x = np.arange(n // 2 + 1)
    a = binom.pmf(x, n // 2, 0.6 * nu)
    b = binom.pmf(x, n // 2, 0.8 * nu)
    p = np.convolve(a, b)
    assert abs(p.sum() - 1.0) < 1e-10
    assert abs(p @ np.arange(n + 1) - n * 0.7 * nu) < 1e-8
    return np.r_[np.cumsum(p[::-1])[::-1], 0.0]


def compute(cross=None):
    if cross is None:
        cross = get_cross()
    records = []
    for n in (200, 2000, 10000):
        for null in (1.0, cross):
            tail = upper_tail(n, null)
            k = int(np.flatnonzero(tail <= 0.05)[0])
            assert tail[k - 1] > 0.05 >= tail[k]
            power = upper_tail(n, ALT)[k]
            for nu, prob in [(null, tail[k]), (ALT, power)]:
                x = np.arange(n // 2 + 1)
                check = binom.pmf(x, n // 2, 0.6 * nu) @ binom.sf(k - x - 1, n // 2, 0.8 * nu)
                assert abs(prob - check) < 1e-10
            records.append([n, null, k, tail[k], power])
    return pd.DataFrame(records, columns=["retained", "null", "critical_count", "size", "power"])


if __name__ == "__main__":
    d = compute(json.loads((ROOT / "results/asme_curves.json").read_text())["nu2_cross_5y"])
    print(d.to_string(index=False))
    d.to_csv(ROOT / "source/test_design.csv", index=False, float_format="%.12g")
