"""Pre-specified city-blocked evaluation. Run dev once, then hold once. No model selection on holdout."""
from pathlib import Path
from score import D,dev,hold,here
import numpy as np,json,sys,itertools,hashlib,datetime,math
from scipy.io import loadmat
def wr(name,obj):
    with (here/name).open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def avg(v):
    a=[x for x in v if x is not None]
    return sum(a)/len(a) if a else None
def ratio(a,b):
    return a/b if b else None
def summarize(cm):
    tp,fp,fn,tn=map(int,cm)
    ppv=ratio(tp,tp+fp);other=ratio(fn,fn+tn)
    tpr=ratio(tp,tp+fn);fpr=ratio(fp,fp+tn)
    return dict(precision=ppv,other=other,diff=ppv-other if ppv!=None and other!=None else None,
        accuracy=ratio(tp+tn,sum(cm)),sensitivity=tpr,fpr=fpr,coverage=ratio(tp+fp,sum(cm)),
        ba=(1+tpr-fpr)/2 if tpr!=None and fpr!=None else None,prevalence=ratio(tp+fn,sum(cm)))
def measure(blocks,f=0,b=0,rule='joint',ci=False):
    cities={};tot=np.zeros(4,dtype=int)
    for city,scenes in blocks.items():
        result={}
        for g,pairs in scenes.items():
            x,y,z=pairs.T
            if rule!='joint':
                x=np.r_[x,-x];y=np.r_[y,-y];z=np.r_[z,-z]
            trg={'joint':(x>f)&(y>b),'both':(x>0)&(y>0),'fade':x>0,'brisque':y>0}[rule]
            truth=z>0
            cm=[int(np.sum(a&c)) for a,c in [(trg,truth),(trg,~truth),(~trg,truth),(~trg,~truth)]]
            tot+=cm
            result[g]=dict(cm=cm,**summarize(cm))
        means={k:avg([r[k] for r in result.values()]) for k in summarize(tot)}
        counts={k:sum(r[k] is not None for r in result.values()) for k in means}
        cities[city]=dict(means=means,n=counts,scenes=result)
    macro={k:avg([r['means'][k] for r in cities.values()]) for k in means}
    out=dict(cm=tot.tolist(),pooled=summarize(tot),macro=macro,cities=cities)
    if ci:
        rng=np.random.default_rng(267386528)
        idx=rng.integers(0,len(cities),size=(20000,len(cities)))
        for k in ['diff','precision','sensitivity','fpr','coverage','ba']:
            v=np.array([c['means'][k] for c in cities.values()],dtype=float)
            if np.isfinite(v).all():
                out[k+'_ci']=np.percentile(v[idx].mean(axis=1),[2.5,97.5]).tolist()
        out['positive_cities']=sum((c['means']['diff'] or 0)>0 for c in cities.values())
        out['support']=out['positive_cities']>=5 and out.get('diff_ci',[-1])[0]>0
    return out
def load(cities):
    rows=[json.loads(l) for l in (here/'external.jsonl').read_text().splitlines()]
    scores={r['name']:r for r in rows}
    assert len(scores)==len(rows)==1670
    blocks={};meta={};files={}
    for c in cities:
        scenes=blocks[c]={}
        for p in sorted((D/c).glob(c+'_*/*_scores.mat')):
            g=p.parent.name
            m=loadmat(p,simplify_cells=True)['imageScores']
            a=dict(zip(m['image_names'],(1.0001-float(v) for v in m['scores']),strict=True))
            assert len(a)==10 and set(a)=={x.name for x in p.parent.glob('*.png')} and np.isfinite(list(a.values())).all()
            files[g]=dict(labels=a,sha=hashlib.sha256(p.read_bytes()).hexdigest())
            pairs=[];ft=mt=0
            for u,v in itertools.combinations(sorted(a),2):
                if scores[u]['fade']>scores[v]['fade']:u,v=v,u
                x=scores[v]['fade']-scores[u]['fade'];y=scores[u]['brisque']-scores[v]['brisque'];z=a[v]-a[u]
                if x==0:ft+=1
                elif z==0:mt+=1
                else:pairs.append([x,y,z])
            assert len(pairs)+ft+mt==45
            scenes[g]=np.asarray(pairs)
            meta[g]=dict(n=len(pairs),fade_tie=ft,mos_tie=mt)
    return blocks,meta,files
def main(mode):
    assert mode in ['dev','hold']
    if mode=='hold':
        frozen=json.loads((here/'fixed_selection.json').read_text())
        assert frozen['input']==hashlib.sha256((here/'external.jsonl').read_bytes()).hexdigest()
        assert frozen['analysis']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        chosen=frozen['chosen']
    blocks,meta,files=load(dev if mode=='dev' else hold)
    if mode=='dev':
        grid=[]
        for f,b in itertools.product([0,.01,.03,.05],[0,2,5,10]):
            r=measure(blocks,f,b)
            grid.append(dict(f=f,b=b,macro=r['macro'],eligible=bool(r['pooled']['coverage']>=.10 and all(z['means']['ba']!=None for z in r['cities'].values()))))
        top=max((q for q in grid if q['eligible']),key=lambda q:q['macro']['ba'],default=grid[0])
        chosen=[top['f'],top['b']]
        wr('fixed_selection.json',dict(time=datetime.datetime.now().isoformat(),chosen=chosen,grid=grid,input=hashlib.sha256((here/'external.jsonl').read_bytes()).hexdigest(),analysis=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    results=dict(primary=measure(blocks,ci=True),selected=measure(blocks,*chosen,ci=True))
    results["old_cut_sensitivity"]=measure(blocks,0,10,ci=True)
    for r in ('both','brisque','fade'):results[r]=measure(blocks,rule=r)
    wr('fixed_'+mode+'_labels_local.json',files)
    wr('fixed_'+mode+'_results.json',dict(meta=meta,threshold=chosen,**results))
    print(mode,len(meta),sum(r['mos_tie'] for r in meta.values()),chosen)
    for k,v in results.items():print(k,v['cm'],v['macro'],v.get('diff_ci'))
    print({k:(v['means']['diff'],v['n']['diff']) for k,v in results['primary']['cities'].items()})
if __name__=='__main__':
    from pathlib import Path
    main(sys.argv[1])
