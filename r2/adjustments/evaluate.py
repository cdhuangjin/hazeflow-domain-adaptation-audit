"""Apply the frozen rules to the paired deltas. No calls to image scorers."""
from fit import *
from collections import Counter
from sklearn.metrics import confusion_matrix
import csv

def writecsv(name,rr):
    with (root/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)
def ci(a):return np.quantile(a,[.025,.975]).tolist()
def divide(x,y):return float(x/y) if y else None
def evaluate(rr,classes,method,scenes,bs):
    c=np.stack([confusion_matrix([r['category'] for r in rr if r['scene']==s],
            [r['pred_'+method] for r in rr if r['scene']==s],labels=classes) for s in scenes])
    ct=c.sum(axis=0)
    assert (c.sum(axis=2)==c[0].sum(axis=1)).all()
    rec=c.diagonal(axis1=1,axis2=2)/c.sum(axis=2)
    ba=rec.mean(axis=1)
    bootstrap=ba[bs].mean(axis=1)
    detail={}
    for i,key in enumerate(classes):
        tp=ct[i,i];p=ct[:,i].sum();n=ct[i].sum()
        detail[key]=dict(precision=divide(tp,p),recall=divide(tp,n),F1=divide(2*tp,p+n),
                 FPR=divide(p-tp,ct.sum()-n),support=int(n),called=int(p))
    return dict(labels=classes,confusion=ct.tolist(),BA=float(ba.mean()),BA_ci=ci(bootstrap),
             macro_F1=float(np.mean([e['F1'] for e in detail.values()])),detail=detail,
             per_scene_BA=dict(zip(scenes,ba.tolist()))),bootstrap

def main():
    bases=verify()
    for fn,h in load(root/'fit_lock.json')['sha256'].items(): assert digest(root/fn)==h
    models=load(root/'rules.json')
    result,allrows,summary,perf,bylabel={},[],[],[],[]
    classes=['up','hue','other']
    assert len({b['scene'] for b in bases})==len(bases)==47
    for split,n in [('dev',12),('waterloo',25),('rtts',10)]:
        rr=rows(root/(split+'.jsonl'))
        assert len(rr)==20*n==len({(r['scene'],r['variant']) for r in rr})
        scenes=sorted(set(r['scene'] for r in rr))
        assert len(scenes)==n
        for s in scenes:
            v=[r for r in rr if r['scene']==s]
            assert Counter(r['category'] for r in v)=={'up':4,'hue':8,'other':8}
            assert all(r['split']==split for r in v)
        for method in models:
            y=predict(models[method],rr)
            for r,p in zip(rr,y):r['pred_'+method]=str(p) if method!='binary' or r['category']!='other' else ''
        for r in rr:
            r['sign']=int(r['df']<0 and r['db']>0)
            r['strict']=int(r['df']<-.05 and r['db']>0)
        allrows.extend(rr)
        result[split]={}
        bs=np.random.default_rng(267386528).integers(0,n,size=(20000,n))
        samples={}
        for method in models:
            labels=classes[:2] if method=='binary' else classes
            val,samples[method]=evaluate([r for r in rr if r['category'] in labels],labels,method,scenes,bs)
            result[split][method]=val
            perf.append(dict(split=split,method=method,scenes=n,BA=val['BA'],lo=val['BA_ci'][0],hi=val['BA_ci'][1],macro_F1=val['macro_F1']))
            for k,t in val['detail'].items():
                bylabel.append(dict(split=split,method=method,category=k,**t))
        for single in ['FADE','BRISQUE']:
            diff=samples['both']-samples[single]
            a=result[split]['both']['BA'];b=result[split][single]['BA']
            result[split]['both-minus-'+single]=dict(difference=a-b,ci=ci(diff),relative=(a-b)/b if b else None)
        for group in ['up','hue','down','contrast','jpeg']:
            v=[r for r in rr if (r['category'] if r['category']!='other' else r['op'])==group]
            def avg(k):return float(np.mean([r[k] for r in v if r[k] is not None])) if any(r[k] is not None for r in v) else None
            summary.append(dict(split=split,op=group,n=len(v),**{k:avg(k) for k in ('df','db','ds','dc','dh','dE00')},
                        chromatic_rows=sum(r['dh'] is not None for r in v),sign_n=sum(r['sign'] for r in v),
                        strict_n=sum(r['strict'] for r in v),
                        **{'pred_'+k:sum(r['pred_both']==k for r in v) for k in classes}))
    w=result['waterloo']['both']; t=result['rtts']['both']
    checks={'external_BA':w['BA']>=.65,'external_LCL':w['BA_ci'][0]>1/3,
            'rtts_BA':t['BA']>=.55}
    for k in ['up','hue']:
        for stat in ['precision','recall']:
            checks['external_'+k+'_'+stat]=(w['detail'][k][stat] or 0)>=.60
        checks['rtts_'+k+'_recall']=(t['detail'][k]['recall'] or 0)>=.50
    result.update(criteria=checks,gate='PASS' if all(checks.values()) else 'STOP',
                  zero_diagnostic=str(predict(models['both'],[{'df':0.,'db':0.}])[0]),
                  unique_changed_images=len({r['output_sha'] for r in allrows}),time=now())
    writecsv('trials',allrows)
    writecsv('operations',summary)
    writecsv('performance',perf)
    writecsv('classes',bylabel)
    save(root/'results.json',result)
    print(result['gate'],checks)
    for s in ('dev','waterloo','rtts'):
        x=result[s]['both']
        print(s,x['BA'],x['BA_ci'],x['confusion'],x['detail'])
if __name__=='__main__': main()
