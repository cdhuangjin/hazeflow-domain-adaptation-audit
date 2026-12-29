"""Regenerate vector figures from the accompanying numerical files."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
home=Path(__file__).resolve().parent
inp=home/'results'
out=home/'plots'
out.mkdir(exist_ok=True)
def read(name):return json.loads((inp/name).read_text())
blue,red,gray='#075d80','#af461c','#425668'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7e8a93','axes.labelcolor':'#142b39','xtick.color':gray,'ytick.color':'#142b39','pdf.fonttype':42,'axes.linewidth':.65,'lines.linewidth':1.35,'xtick.major.size':3,'ytick.major.size':0})
def finish(f,n):
 f.savefig(out/(n+'.pdf'),bbox_inches='tight',pad_inches=.055,metadata={'CreationDate':None})
 plt.close(f)
f,ax=plt.subplots(figsize=(6.45,3.2))
f.subplots_adjust(left=.25,right=.78,bottom=.2,top=.86)
ax.axvline(0,color='#545e64',lw=1)
ax.grid(axis='x',alpha=.19)
ys=[4.1,3,1.2,.1]
for i,(db,rule) in enumerate([('fixed_hold','primary'),('ivc','primary'),('fixed_hold','selected'),('ivc','selected')]):
 d=read(db+'_results.json')[rule]; y=ys[i]; col=blue if i<2 else red
 v=d['macro']['diff']*100
 a,b=np.array(d['diff_ci'])*100
 ax.errorbar(v,y,xerr=[[v-a],[b-v]],fmt='o' if i<2 else 's',color=col,capsize=3,elinewidth=1.55,ms=6)
 ax.text(20.8,y,f'{v:+.1f}  [{a:.1f}, {b:.1f}]'.replace('-','−'),va='center',ha='left',fontsize=8.8)
ax.set_yticks(ys,['exBeDDE','Waterloo IVC']*2)
for y,txt,col in [(4.87,'Any FADE decrease',blue),(1.97,'FADE decrease > 0.05',red)]:
 ax.text(-39,y,txt,color=col,fontweight='bold',va='center')
ax.text(20.8,4.87,'Difference [95% interval]',va='center',fontweight='bold',fontsize=8.2)
ax.set(xlim=(-20,20),ylim=(-.42,5.25),xticks=range(-20,21,10),xlabel='Difference (percentage points)')
ax.spines['left'].set_visible(False)
finish(f,'human')
rows=list(map(json.loads,(inp/'grad.jsonl').read_text().splitlines()))
f,axs=plt.subplots(1,3,figsize=(6.65,3.05),sharey=True)
f.subplots_adjust(wspace=.18,bottom=.25,top=.78)
for ax,s in zip(axs,(17,42,2026)):
 def vs(k):return np.array([z['cos'] for z in sorted(rows,key=lambda t:t['id']) if z['arm']==k])
 a,b=vs('pure_s'+str(s)),vs('distill_s'+str(s))
 assert len(a)==len(b)==40
 ax.axhline(0,c=gray,ls='--',lw=.8)
 for u,v in zip(a,b):ax.plot([0,1],[u,v],color='#657989',alpha=.35,lw=.65)
 for j,h,c in [(0,a,blue),(1,b,red)]:
  ax.scatter(np.zeros_like(h)+j,h,s=10,alpha=.7,c=c,edgecolors='none',zorder=3)
  ax.plot([j-.135,j+.135],[np.median(h)]*2,color='k',lw=2,zorder=4)
 ax.set(xlim=(-.3,1.3),ylim=(-1.05,1.05),xticks=[0,1],xticklabels=['Pure-GT','Distilled'],yticks=[-1,-.5,0,.5,1])
 ax.set_title('Seed '+str(s),fontweight='bold',fontsize=10)
axs[0].set_ylabel('Gradient cosine')
finish(f,'alignment')
g=read('grid_results.json')
f,axs=plt.subplots(1,2,figsize=(6.65,4.25),sharey=True)
f.subplots_adjust(wspace=.15,bottom=.2,top=.84)
for ax,k,ttl in zip(axs,('pure','distill'),('Pure-GT','Distilled')):
 ax.axvline(0,c=gray,ls='--',lw=.9)
 for j,(path,c,sym,tag) in enumerate([('square',blue,'o','Direct square'),('native',red,'s','Native'),('resized','#306648','^','Rescored')]):
  vals=g[k][path]['deltas']
  for i,v in enumerate(vals):
   ax.scatter(v['fade'],9-i+.205*(1-j),marker=sym,s=26,edgecolor=c,facecolor=c if v['brisque']>0 else 'white',lw=.9,label=tag if i==0 else None)
 for i in range(9):ax.axhline(i+.5,color='#d6dee3',lw=.5,zorder=-2)
 ax.set(ylim=(-.55,9.55),xlim=(-.27,.085),xticks=[-.2,-.1,0,.05],yticks=range(10),yticklabels=[f'{i:03d}' for i in range(9,-1,-1)],xlabel='FADE change')
 ax.set_title(ttl,fontweight='bold',fontsize=10)
axs[0].set_ylabel('RTTS scene')
f.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
finish(f,'scale')

