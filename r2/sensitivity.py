"""Post-hoc floating-tie, direction and anomalous IVC vote audits. Never re-optimize on holdout."""
import numpy as np, itertools
from scipy.io import loadmat
from scipy.stats import spearmanr
from fixed_external_eval import measure,wr
from score import D,here,dev,hold,read
from waterloo import W,ratings
import json
def groups(labels,scores,by_city=True):
    blocks={}
    for g,d in labels.items():
        items=[]
        for u,v in itertools.combinations(d,2):
            if scores[u]['fade']>scores[v]['fade']:u,v=v,u
            f=scores[v]['fade']-scores[u]['fade']
            if f and d[u]!=d[v]:
                items.append([f,scores[u]['brisque']-scores[v]['brisque'],d[v]-d[u]])
        blocks.setdefault(g.split('_')[0] if by_city else g,{})[g]=np.array(items)
    return blocks
def readsc(name):
    rows=[json.loads(l) for l in (here/(name+'.jsonl')).read_text().splitlines()]
    return {r['name']:r for r in rows}
def test(labels,sc,cut,cities=True):
    out={}
    for tag,lim in [('primary',[0,0]),('selected',cut)]:
        a=measure(groups(labels,sc,cities),*lim,ci=cities)
        blocks=a['cities']
        del a['cities']
        matched=np.array([[b['means'][k] for k in ['precision','other','diff']] for b in blocks.values() if b['means']['diff'] is not None])
        a['matched']=matched.mean(0).tolist();a['groups']=len(matched)
        if not cities:a['diff_ci']=np.percentile(np.random.default_rng(267386528).choice(matched[:,2],(20000,len(matched))).mean(axis=1),[2.5,97.5]).tolist()
        out[tag]=a
    return out
def main():
    sc=readsc('external');cut=read(here/'fixed_selection.json')['chosen'];result={};orig={}
    for tag in ['dev','hold']:
        labs=read(here/('fixed_'+tag+'_labels_local.json'))
        cities=dev if tag=='dev' else hold
        raw={g:dict(zip(t['image_names'],t['scores'])) for c in cities for p in (D/c).glob(c+'_*/*_scores.mat') for g,t in [(p.parent.name,loadmat(p,simplify_cells=True)['imageScores'])]}
        assert all(1.0001-z==labs[g]['labels'][n] for g,d in raw.items() for n,z in d.items())
        err=max(abs(round(z*40)/40-z) for d in raw.values() for z in d.values())
        assert err<1e-12
        orig.update({g:d['labels'] for g,d in labs.items()})
        clean={g:{k:-round(z*40) for k,z in d.items()} for g,d in raw.items()}
        a=result[tag]=test(clean,sc,cut)
        a['maxerr']=err;a['ties']=45*len(clean)-sum(a['primary']['cm'])
        print(tag,a['ties'],a['primary']['matched'],a['primary']['diff_ci'],a['selected']['matched'],a['selected']['diff_ci'])
    result['direction_check']={}
    for metric in ['RI','FADE','PSNR','SSIM']:
        scores={}
        for p in (D/'statistics').glob('*_'+metric+'_eval.mat'):
            t=loadmat(p,simplify_cells=True)['eval_result']
            scores.update(zip(t['files'],t['scores']))
        corr={}
        for g,d in orig.items():corr.setdefault(g.split('_')[0],[]).append(spearmanr(list(d.values()),[scores[n] for n in d]).statistic)
        res=result['direction_check'][metric]=float(np.mean([np.mean(v) for v in corr.values()]))
        print(metric,res)
    iv=readsc('ivc')
    assert not {s['sha'] for s in sc.values()}&{s['sha'] for s in iv.values()}
    labs=ratings()
    for flag in ['published','drop_zero']:
        if flag=='drop_zero':labs['human2-dzwww_Tarel09.png']*=24/23
        il={col[0]:{nm:labs[nm] for nm in col[1:]} for col in loadmat(W/'allimages.mat',simplify_cells=True)['filenames'].T}
        a=result[flag]=test(il,iv,cut,False)
        print(flag,a['primary']['matched'],a['primary']['diff_ci'],a['selected']['matched'],a['selected']['diff_ci'])
    wr('sensitivity.json',result)
if __name__=='__main__':main()
