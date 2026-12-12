"""Annual failure probability without inspection (M = 0) for the hydrogen case of app_intervals.py."""
import json, numpy as np
src = open("app_intervals.py").read().split("MU1 = 0.9")[0]
g = {"__name__": "appn"}; exec(src, g)
tf, L = g["tf"], g["L"]
yr = np.floor(tf).astype(int); fail = tf < 40
c = np.bincount(yr[fail], weights=(np.ones(tf.size) * L)[fail], minlength=40)[:40] / tf.size
print("uninspected annual Pf: peak", c.max(), "at year", c.argmax() + 1, "; year 1-5:", np.round(c[:5], 5), "; 40-y", c.sum())
json.dump(dict(curve=c.tolist()), open("app_noinsp.json", "w"))
