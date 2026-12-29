"""Rebuild the main statistical contrasts from the supplied scalar records only."""
from pathlib import Path
import json,hashlib,math,re,statistics as st
D=Path(__file__).resolve().parent
R=D/'results'
def read(name):return json.loads((R/name).read_bytes())
def lines(name):return list(map(json.loads,(R/name).read_bytes().splitlines()))
def check(a,b):assert math.isclose(a,b,abs_tol=2e-12),(a,b)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run():
    assert __debug__, "Run Python without optimisation"
    if (D/'SHA256SUMS').exists():
        for row in (D/'SHA256SUMS').read_text().splitlines():
            sig,name=row.split('  ',1)
            assert sha(D/name)==sig,name
    for file in D.glob('*.lock'):
        pins=re.findall(r'(?m)^[\w.-]+==\S+ \\\s+--hash=sha256:[\da-f]{64}',file.read_text())
        assert len(pins)==46,(file,len(pins))
    sel=read('fixed_selection.json')
    assert sha(R/'external.jsonl')==sel['input'] and sha(D/'fixed_external_eval.py')==sel['analysis']
    winner=max((x for x in sel['grid'] if x['eligible']),key=lambda x:x['macro']['ba'])
    assert [winner['f'],winner['b']]==sel['chosen']==[.05,0]
    for file,n in [('external',1670),('ivc',200),('grid',70)]:
        rows=lines(file+'.jsonl')
        assert len(rows)==len({row['name'] for row in rows})==n
    for db,n in [('fixed_dev',3597),('fixed_hold',3810),('ivc',694)]:
        result=read(db+'_results.json')
        for key in ['primary','selected']:
            r=result[key]
            counted=[0]*4
            cities=[]
            for city in r['cities'].values():
                obs=[]
                for scene in city['scenes'].values():
                    a,b,c,d=scene['cm']
                    counted=[u+v for u,v in zip(counted,[a,b,c,d])]
                    if a+b and c+d:obs.append((a/(a+b),c/(c+d)))
                if obs:cities.append([st.mean(v) for v in zip(*obs)])
            assert counted==r['cm'] and sum(counted)==n
            assert len(cities)==(24 if db=='ivc' else 6)
            x,y=[st.mean(v) for v in zip(*cities)]
            check(x-y,r['macro']['diff'])
            if db=='fixed_hold':
                assert sum(a>b for a,b in cities)==(2 if key=='primary' else 4) and not r['support']
            print(db,key,'rates, difference (pp)',*[round(q*100,2) for q in [x,y,x-y]],'stored interval',*[round(q*100,2) for q in r['diff_ci']])
        print('Two-way controls',*[round(result[k]['macro']['ba']*100,2) for k in ['fade','brisque','both']])
    grad=lines('grad.jsonl')
    states=read('grad_results.json')
    cos={}
    for r in grad:
        assert r['norm_gt']>0 and r['norm_t']>0 and r['unused_t']==r['unused_gt']==0
        check(r['dot']/(r['norm_gt']*r['norm_t']),r['cos'])
        check(r['norm_t']/r['norm_gt'],r['ratio'])
        cos.setdefault(r['arm'],{})[r['id']]=r['cos']
    assert len(cos)==7 and len(grad)==280
    for k,v in cos.items():
        assert set(v)==set(range(1,41))
        t=states[k]
        check(st.median(v.values()),t['median_cos'])
        check(st.median(r['ratio'] for r in grad if r['arm']==k),t['median_ratio'])
        assert sum(i<0 for i in v.values())==t['negative']
        print(k,round(t['median_cos'],4),t['negative'],round(t['median_ratio'],3))
    for s in ['17','42','2026']:
        delta=[cos['distill_s'+s][i]-cos['pure_s'+s][i] for i in range(1,41)]
        assert max(delta)<0
        check(st.median(delta),states[s]['median_distill_minus_pure'])
    truth=read('grid_results.json')
    square={(k.split('/')[0].removeprefix('rtts512_'),v['id']):v['scores'] for k,v in read('rtts512_per_image.json').items()}
    native={(z['arm'],z['id']):z['scores'] for z in read('rtts_native_summary.json')['rows']}
    resized={(z['name'].split('/')[0],int(Path(z['name']).stem)):z for z in lines('grid.jsonl')}
    for model in ['pure','distill']:
        for label,scores in [('square',square),('native',native),('resized',resized)]:
            u=truth[model][label]
            delta=[]
            for i in range(10):
                x=scores['baseline_n1',i]
                v=[[scores[model+'_s'+s,i][k]-x[k] for k in ['fade','brisque']] for s in ['17','42','2026']]
                a,b=map(st.mean,zip(*v))
                check(a,u['deltas'][i]['fade'])
                check(b,u['deltas'][i]['brisque'])
                delta.append((a,b,all(p<0<q for p,q in v)))
            counts=[sum(v) for v in zip(*[(a<0,b>0,a<0<b,c) for a,b,c in delta])]
            assert u['table1']==counts and u['selected']==[i for i,(a,b,c) in enumerate(delta) if a<-.05 and b>0]
            for j,k in enumerate(['fade','brisque']):check(st.mean(r[j] for r in delta),u['mean_delta'][k])
            print(model,label,counts,'stricter',len(u['selected']))
    print("PASS. Numerical checks only. No training, image processing or fresh observer data.")
if __name__=='__main__':run()
