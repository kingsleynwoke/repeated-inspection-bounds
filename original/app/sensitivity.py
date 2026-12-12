"""One-at-a-time sensitivity at fixed random draws. Run in this directory."""
from pathlib import Path
import csv
from scipy.special import ndtr, ndtri
from pipeline_check import lib, np, ProcessPoolExecutor


def trial(variant):
    # Every process receives the original trusted equations, in a private namespace.
    if variant == "unscaled":
        lib['ns']['fug'] = 211.
    if variant == "depth70":
        src = Path('d6_deliverable_inspection_interval.py').read_text()
        code = 'def paths('+src.split('def paths(')[1].split('def weights(')[0]
        assert code.count('a_end = 0.8 * t') == 1
        exec(code.replace('a_end = 0.8 * t', 'a_end = 0.7 * t'),lib)
    spec=lib['TOOLS']['EMAT (gas line)']
    u=np.random.default_rng(61).standard_normal((150000,6))
    runs=[lib['paths'](x,'H2',np.array([0.,lib['CPY']])) for x in np.split(u,10)]
    t,a,c=map(np.concatenate,zip(*runs))
    rows=[]
    for q in ([.85,.9,.95] if variant=='default' else [.9]):
        z=1.2816 if q==.9 else ndtri(q)
        p=ndtr(np.log(a.astype(float)/spec['a90'])/.4+z)*ndtr(np.log(2*c.astype(float)/spec['l90'])/.4+z)
        p0,p1=np.nan_to_num(p).T
        first=(t<1)*(1-.9*p0)
        second=((t>=1)&(t<2))*(1-.9*p0)*(1-.9*p1)
        slope=((t>=1)&(t<2))*p0*p1
        dependent=second+.0646*slope
        row=[variant,q,.9*q*q]
        for x in (first,second,dependent):
            row.extend([x.mean()*1000,x.std(ddof=1)*1000/np.sqrt(len(x))])
        rows.append(row)
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(trial,["default","depth70","unscaled"]))
    with open('sensitivity.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['setting','marginal_at_nominal','joint_at_nominal','year1','se1','year2_ind','se_ind','year2_scenario','se_scenario'])
        for rows in result:
            out.writerows(rows)
    print(Path('sensitivity.csv').read_text())
