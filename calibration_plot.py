"""Plot the two independent evaluation samples. Keep threshold estimation separate."""
from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm, ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
from original.app.calibration import simulate
cut=np.quantile(simulate(711,False),.95)
x=simulate(712,False)
y=simulate(713,True)
assert [sum(x>1),sum(y>1),sum(x>cut),sum(y>cut)]==[5053,9997,538,9556]
assert abs(cut-1.0846121130774495)<1e-10
plt.rcParams.update({'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#71808a','pdf.fonttype':42,'axes.labelcolor':'#162936',
                     'xtick.color':'#344555','ytick.color':'#344555'})
blue,red,ink='#156481','#b04b1c','#1a2636'
fig,(left,right)=plt.subplots(1,2,figsize=(6.76,2.52))
edges=np.linspace(.78,1.34,57)
for data,color,name in [(x,red,'Independent'),(y,blue,'Population A')]:
    left.hist(data,bins=edges,weights=np.ones(len(data))/100,histtype='step',color=color,lw=1.45,label=name)
left.axvline(cut,ls='--',c=ink,lw=.85)
left.set_xticks([.8,.9,1,1.1,1.2,1.3])
left.set_xlabel(r'Symmetric ratio  $R_S$')
left.set_ylabel('Samples per bin (%)')
left.set_title('(a)  Calibrating the test',loc='left',fontsize=9.6,fontweight='bold')
left.legend(frameon=False,fontsize=7.6,ncol=2,loc='upper center',handlelength=1.2)
left.set_ylim(0,11.8)
left.annotate('1.0846',(cut,7.7),(1.095,8.85),arrowprops={'arrowstyle':'-','color':ink,'lw':.7},fontsize=7.5)
z,w=roots_hermitenorm(100)
w/=w.sum()
a=2*np.exp(.5*z)
b=1.25*a
def p(x):
    return ndtr(np.log(x/1.91)/.4)
pair=.727*w.dot(p(a)*p(b))
g=np.linspace(1.,1.4,81)
f=.79**2*((p(a)*p(g[:,None]*a))@w)
r=.79**2*((p(b)*p(b/g[:,None]))@w)
np.savetxt(root/'growth.csv',np.c_[g,pair/f,2*pair/(f+r)],delimiter=',',header='factor,forward,symmetric',comments='')
right.plot((g-1)*100,pair/f,c=red,lw=1.5,label='Forward')
right.plot((g-1)*100,2*pair/(f+r),c=blue,lw=1.5,ls='--',label='Symmetric')
right.axvline(25,ls=':',lw=.9,c=ink)
right.plot(25,.727/.79**2,'o',c=ink,ms=4)
right.set_xlabel('Assumed depth increase (%)')
right.set_ylabel('Population ratio')
right.set_title('(b)  Error in assumed growth',loc='left',fontsize=9.6,fontweight='bold')
right.legend(frameon=False,fontsize=7.6,loc='upper right',handlelength=1.2)
right.set_xlim(0,40)
right.set_ylim(1.075,1.38)
fig.subplots_adjust(left=.077,right=.975,bottom=.2,top=.86,wspace=.34)
fig.savefig(root/'calibration.pdf',metadata={'CreationDate':None})
