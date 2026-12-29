"""Report the pre-specified endpoints. Reads JSON scores only."""
import json,statistics as st
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
R=root/'results'
def read(p):return json.loads(p.read_text())
def available(n):return root/n if (root/n).exists() else R/n
def lines(name):return [json.loads(l) for l in available(name+'.jsonl').read_text().splitlines()]
def grad():
    rows=lines('grad');assert len(rows)==280
    out={};c={}
    for arm in ['baseline_n1']+[f'{k}_s{s}' for k in ('pure','distill') for s in (17,42,2026)]:
        t=sorted([x for x in rows if x['arm']==arm],key=lambda x:x['id'])
        assert [x['id'] for x in t]==list(range(1,41))
        assert all(x['unused_gt']==x['unused_t']==0 and x['norm_t']>0 and x['norm_gt']>0 and abs(x['cos']-x['dot']/x['norm_gt']/x['norm_t'])<1e-7 for x in t)
        c[arm]=np.array([x['cos'] for x in t])
        d=c[arm]-c['baseline_n1']
        v=out[arm]=dict(n=40,negative=int((c[arm]<0).sum()),median_ratio=st.median(x['ratio'] for x in t),median_cos=st.median(c[arm]),mean_cos=st.mean(c[arm]),negative_delta_vs_init=int((d<0).sum()),median_delta_vs_init=st.median(d),iqr=np.percentile(c[arm],[25,75]).tolist())
        print(arm,v['negative'],round(v['median_cos'],4),round(v['median_ratio'],4),round(v['median_delta_vs_init'],4))
    for s in (17,42,2026):
        d=c['distill_s'+str(s)]-c['pure_s'+str(s)]
        out[str(s)]=dict(median_distill_minus_pure=st.median(d),negative=int((d<0).sum()))
        print(s,out[str(s)])
    return out
def grid():
    square={(k.split('/')[0].removeprefix('rtts512_'),r['id']):r['scores'] for k,r in read(R/'rtts512_per_image.json').items()}
    native={(r['arm'],r['id']):r['scores'] for r in read(R/'rtts_native_summary.json')['rows']}
    resized={(r['name'].split('/')[0],int(Path(r['name']).stem)):r for r in lines('grid')}
    assert len(resized)==70 and len(square)==len(native)==80
    cut=read(available('fixed_selection.json'))['chosen']
    out={}
    for model in ['pure','distill']:
        res=out[model]={}
        for scale,t in [('square',square),('native',native),('resized',resized)]:
            fields=['fade','brisque']+(['saturation'] if scale!='square' else [])
            raw=[{k:st.mean(t[model+'_s'+str(s),i][k]-t['baseline_n1',i][k] for s in (17,42,2026)) for k in fields} for i in range(10)]
            indiv=[[t[model+'_s'+str(s),i]['fade']<t['baseline_n1',i]['fade'] and t[model+'_s'+str(s),i]['brisque']>t['baseline_n1',i]['brisque'] for s in (17,42,2026)] for i in range(10)]
            flags=lambda f,b:[i for i,r in enumerate(raw) if r['fade']<-f and r['brisque']>b]
            joint=flags(0,0)
            scores=[sum(r['fade']<0 for r in raw),sum(r['brisque']>0 for r in raw),len(joint),sum(all(z) for z in indiv)]
            if scale!='resized':assert scores=={'pure':{'square':[10,8,8,7],'native':[8,8,6,6]},'distill':{'square':[7,8,6,5],'native':[5,8,4,4]}}[model][scale]
            res[scale]=dict(mean_delta={k:st.mean(r[k] for r in raw) for k in fields},table1=scores,joint=joint,selected=flags(*cut),deltas=raw,seed_flags=indiv)
            print(model,scale,scores,joint,flags(*cut),res[scale]['mean_delta'])
    return out
if __name__=='__main__':
    for k,f in [('grad',grad),('grid',grid)]:
        obj=f()
        with (root/(k+'_results.json')).open('x') as h:json.dump(obj,h,indent=2,allow_nan=False)
