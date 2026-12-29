"""Equal-weight scene summaries, then crossed scene/observer percentile intervals."""
from panel import *
from collections import Counter
outcomes=['lower','tied','higher','score_delta']
cats=['lower','unresolved','higher']
def numeric(a):return {k:float(v) for k,v in zip(outcomes,a)}
def intervals(v):return {k:q.tolist() for k,q in zip(outcomes,np.percentile(v,[2.5,97.5],axis=0).T)}
def grouped(names,flag,valid):
    arms=[];omitted=[]
    for s in sorted(set(names)):
        a,b=[np.flatnonzero((names==s)&valid&(flag==val)) for val in [True,False]]
        if len(a)>0 and len(b)>0: arms.append((s,a,b))
        else:omitted.append(s)
    return arms,omitted
def by_scene(arms,d):
    return np.array([[d[a].mean(axis=0),d[b].mean(axis=0)] for s,a,b in arms])
def stress(name,kind,omitted,va):
    return dict(rule=name,analysis=kind,omitted=omitted,scenes=len(va),**numeric(np.mean(va[:,0]-va[:,1],axis=0)))
def main():
    locked();check_panel()
    if (R/'results_lock.json').exists():
        for f,h in js(R/'results_lock.json')['hashes'].items():assert sha(R/f)==h
        print('Using locked results');return
    _,ratings,_,_=data()
    trial=readcsv(R/'pair_directions.csv')
    raw=np.stack([ratings[t['L']]-ratings[t['H']] for t in trial])
    codes=np.stack([raw<0,raw==0,raw>0,raw],axis=-1).astype(float)
    names=np.array([t['scene'] for t in trial])
    methods=sorted({Path(t[k]).stem.rsplit('_',1)[1] for t in trial for k in ('L','H')})
    assert len(methods)==8
    allok=np.ones(len(trial),dtype=bool)
    zero=np.array([int(t['M72']) for t in trial],bool)
    nozero=codes.mean(axis=1)
    nozero[zero]=np.delete(codes[zero],11,axis=1).mean(axis=1)
    assert np.all([ratings[n][11]==0 for n in ratings if n=='human2-dzwww_Tarel09.png'])
    result={};scrows=[];obsrows=[];sensitivity=[];arms_out=[];rsumm=[]
    for key in ('original','strict'):
        fl=np.array([int(t[key]) for t in trial],bool)
        groups,omitted=grouped(names,fl,allok)
        S=len(groups)
        m=by_scene(groups,codes) # S,arm,rater,outcome
        diff=m[:,0]-m[:,1]
        r=result[key]=dict(n_scenes=S,omitted=omitted,n_flagged_all=int(fl.sum()),
                triggered=numeric(m[:,0].mean(axis=(0,1))),other=numeric(m[:,1].mean(axis=(0,1))),
                diff=numeric(diff.mean(axis=(0,1))))
        r['matched_pairs']=[sum(len(g[i]) for g in groups) for i in [1,2]]
        r['relative_lower_change']=r['diff']['lower']/r['other']['lower']
        r['positive_scenes']=int((diff[:,:,0].mean(axis=1)>1e-12).sum())
        r['positive_observers']=int((diff[:,:,0].mean(axis=0)>1e-12).sum())
        for i,(s,a,b) in enumerate(groups):
            scrows.append(dict(rule=key,scene=s,n_flag=len(a),n_other=len(b),**{'flag_'+k:v for k,v in numeric(m[i,0].mean(0)).items()},
               **{'other_'+k:v for k,v in numeric(m[i,1].mean(0)).items()},**{'diff_'+k:v for k,v in numeric(diff[i].mean(0)).items()}))
        for j,nm in enumerate(string.ascii_uppercase[:24]):
            obsrows.append(dict(rule=key,observer=nm,**{'flag_'+k:v for k,v in numeric(m[:,0,j].mean(0)).items()},
                   **{'other_'+k:v for k,v in numeric(m[:,1,j].mean(0)).items()},**{'diff_'+k:v for k,v in numeric(diff[:,j].mean(0)).items()}))
        gen=np.random.default_rng(267386528)
        si=gen.integers(S,size=(20000,S));oi=gen.integers(24,size=(20000,24))
        # Equivalent to selecting every sampled scene with every sampled observer.
        def weight(indices,n):
            return np.stack([(indices==j).sum(axis=1) for j in range(n)],1)/n
        sw,ow=weight(si,S),weight(oi,24)
        def boot(t):
            return np.column_stack([((sw@t[:,:,k])*ow).sum(1) for k in range(4)])
        bd=boot(diff)
        r.update(crossed_ci=intervals(bd),lower_bonferroni_975=np.percentile(bd[:,0],[1.25,98.75]).tolist(),
            scene_only_ci=intervals(sw@diff.mean(1)),viewer_only_ci=intervals(ow@diff.mean(0)),
            triggered_ci=intervals(boot(m[:,0])),other_ci=intervals(boot(m[:,1])))
        for idx,k in enumerate(outcomes):
            rsumm.append(dict(rule=key,outcome=k,n_scenes=S,flag=r['triggered'][k],other=r['other'][k],diff=r['diff'][k],
               lo95=r['crossed_ci'][k][0],hi95=r['crossed_ci'][k][1],
               lo975=r['lower_bonferroni_975'][0] if idx==0 else '',hi975=r['lower_bonferroni_975'][1] if idx==0 else ''))
        r['panel']={}
        for kind in ['consensus','holm_direction']:
            a=np.array([[t[kind]==k for k in cats] for t in trial]).astype(float)
            z=by_scene(groups,a)
            r['panel'][kind]={}
            for j,arm in enumerate(['triggered','other']):
                rows=np.concatenate([g[j+1] for g in groups])
                ct=a[rows].sum(axis=0).astype(int)
                rec=dict(n=len(rows),**{k:int(count) for k,count in zip(cats,ct)},
                         **{'scene_'+k:float(rate) for k,rate in zip(cats,z[:,j].mean(axis=0))})
                arms_out.append(dict(rule=key,classification=kind,arm=arm,**rec))
                r['panel'][kind][arm]=rec
        levels=[]
        sub,_=grouped(names,fl,np.array([t['mos_tie']=='0' for t in trial]))
        levels.append(stress(key,'omit_MOS_ties','6 pairs',by_scene(sub,codes.mean(axis=1))))
        levels.append(stress(key,'omit_zero','M72 only',by_scene(groups,nozero)))
        for i,(s,a,b) in enumerate(groups):
            levels.append(stress(key,'one_scene',s,np.delete(m.mean(axis=2),i,axis=0)))
        for j,nm in enumerate(string.ascii_uppercase[:24]):
            levels.append(stress(key,'one_viewer',nm,np.delete(m,j,axis=2).mean(axis=2)))
        for method in methods:
            ok=np.array([not (t['L'].endswith('_'+method+'.png') or t['H'].endswith('_'+method+'.png')) for t in trial])
            g,_=grouped(names,fl,ok)
            levels.append(stress(key,'one_method',method,by_scene(g,codes.mean(1))))
        r['sensitivity']={}
        for kind in sorted(set(t['analysis'] for t in levels)):
            subset=[e for e in levels if e['analysis']==kind]
            r['sensitivity'][kind]={q:[min(e[q] for e in subset),max(e[q] for e in subset)] for q in ['scenes','lower','score_delta']}
        sensitivity.extend(levels)
        print(key,'support',S,r['matched_pairs'],omitted,'\n',r['triggered'],r['other'],r['diff'],r['crossed_ci'],r['lower_bonferroni_975'])
        print(r['panel'],r['sensitivity'])
    for file,rr in [('contrasts.csv',rsumm),('panel_by_arm.csv',arms_out),('scene_effects.csv',scrows),('viewer_effects.csv',obsrows),('sensitivity.csv',sensitivity)]:
        table(file,rr)
    save(R/'comparisons.json',result)
    files=['comparisons.py','panel_lock.json','comparisons.json','contrasts.csv','panel_by_arm.csv','scene_effects.csv','viewer_effects.csv','sensitivity.csv']
    save(R/'results_lock.json',dict(time=stamp(),hashes={k:sha(R/k) for k in files}))
if __name__=='__main__':main()
