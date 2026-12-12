"""Fresh Monte Carlo, independent of the archive seed. Run from code/app.
Shares growth equations with the manuscript. Only the first two years are evaluated.
The first two annual failure probabilities can be computed without choosing any
mixing law beyond the first two moments, since there are at most two inspections.
"""
from pipeline_check import lib,np,ProcessPoolExecutor
def trial(seed):
    out=[]
    rng=np.random.default_rng(seed)
    spec=lib['TOOLS']['EMAT (gas line)']
    for _ in range(10):
        t,a,c=lib['paths'](rng.standard_normal((15000,6)),'H2',np.array([0.,lib['CPY']]))
        p=lib['Phi'](np.log(a.astype(float)/spec['a90'])/.4+1.2816)*lib['Phi'](np.log(2*c.astype(float)/spec['l90'])/.4+1.2816)
        p0,p1=np.nan_to_num(p).T
        y1=(t<1)*(1-.9*p0)
        y2=((t>=1)&(t<2))*(1-.9*p0)*(1-.9*p1)
        slope=((t>=1)&(t<2))*p0*p1
        out.append(np.stack([y1,y2,y2+(.8746-.81)*slope,slope],axis=-1))
    return np.concatenate(out)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        x=np.concatenate(list(pool.map(trial,range(607,625))))
    print('Independent paths',len(x),'seeds 607 to 624. Units per thousand.')
    for j,key in enumerate(['year 1 both','year 2 independent','year 2 specified moments','year 2 coefficient of mu2']):
        mean=x[:,j].mean();se=x[:,j].std(ddof=1)/np.sqrt(len(x))
        print(key,'mean, MC SE, normal 95% pointwise range',np.round(np.array([mean,se,mean-1.96*se,mean+1.96*se])*1000,7))
    print('Year 2 critical nu2 at target, keeping mu1 fixed',1+(.001-x[:,1].mean())/(.81*x[:,3].mean()))
