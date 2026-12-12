"""Generate the revised empirical and decision figures from check.py and replication.py outputs."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re
root=Path(__file__).resolve().parent
mpl.rcParams.update({'font.size':8.7,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#71808a','pdf.fonttype':42,'axes.labelcolor':'#162936',
                     'xtick.color':'#344555','ytick.color':'#344555'})
blue,red,ink='#156481','#b04b1c','#1a2636'
fig,axs=plt.subplots(1,2,figsize=(6.76,2.95),gridspec_kw={'width_ratios':[1.4,1]})
d=pd.read_csv(root/'source/panel_predictions.csv')
z=d.groupby(['group','method_sequence'])[['independent','lower','upper','all_missed']].sum()
idx=[('stiffened',c) for c in ('P1','P2','P3','U1','U2','E1','E2')]+[(g,c) for g in ('crown','flush') for c in ('P1','P2','P3')]
a=axs[0]
for j,(g,c) in enumerate(idx):
    y=12-j
    i,l,u,v=z.loc[(g,c)]
    a.plot([l,u],[y,y],lw=3.5,c=blue,solid_capstyle='round',label='Pair bounds' if not j else None)
    a.plot(i,y,marker='x',color=red,ms=5,label='Independent' if not j else None)
    a.plot(v,y,marker='o',ms=4.8,mec=ink,mew=1,mfc='white',label='Observed' if not j else None)
for y in [5.5,2.5]: a.axhline(y,color='#d1dae0',lw=.7)
a.set_yticks(range(12,-1,-1),[('Panel' if g=='stiffened' else g.title())+' '+c for g,c in idx],fontsize=7.6)
a.tick_params(axis='y',length=0)
a.set_xlabel('All-three misses (count)')
a.set_title('(a)  Whole panels held out',loc='left',fontsize=9.4,fontweight='bold')
a.legend(frameon=False,loc='lower right',fontsize=7.4,handlelength=1.05)
a=axs[1]
r=(root/'original/app/replication.txt').read_text()
def mean(key):
    return float([l for l in r.splitlines() if l.startswith(key)][0].split('[')[1].split()[0])
intercept=mean('year 2 independent')
slope=.81*mean('year 2 coefficient')
cross=1+(1-intercept)/slope
nu=.8746/.81
x=np.linspace(1,1/.9,200)
a.axhline(1,lw=1,color=red,ls='--')
a.plot(x,intercept+(x-1)*slope,color=blue,lw=1.7)
a.plot([cross,cross],[.2,1],color='#677884',ls=':',lw=1)
a.plot([1,cross,nu],[intercept,1,intercept+slope*(nu-1)],'o',ms=4,c=ink)
a.set_xlim(.995,1.116);a.set_ylim(.2,1.58)
a.set_xticks([1,1.05,1.10])
a.text(1.002,1.04,'Target',color=red)
a.text(1.005,.3,'Independent',fontsize=7.8)
a.text(1.052,1.35,'Scenario',fontsize=7.8)
a.annotate('',(nu,1.18),(1.074,1.33),arrowprops={'arrowstyle':'-','color':ink,'lw':.7})
a.text(cross+.003,.56,f'{cross:.4f}',fontsize=8)
a.set_ylabel('Year 2 failures per 1,000 initial flaws')
a.set_xlabel(r'Normalised second moment  $\nu_2$')
a.set_title('(b)  Annual inspection',loc='left',fontsize=9.4,fontweight='bold')
fig.subplots_adjust(left=.1,bottom=.18,right=.986,top=.89,wspace=.36)
fig.savefig(root/'evidence.pdf',metadata={'CreationDate':None})
print(z.loc[idx])
