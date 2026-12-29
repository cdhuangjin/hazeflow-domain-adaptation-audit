"""Scheme C. Rows are repeated, matched comparisons. Analyses use the fixed 8 methods."""
from freeze import *
from scipy.stats import rankdata
from itertools import combinations
from math import comb
def adj_holm(p):
    i=np.argsort(p,kind='stable')
    q=np.empty(len(i));q[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(i),0,-1)))
    return q
def main():
    locked()
    if (R/'panel_lock.json').exists():
        check_panel();print('Reusing panel tables');return
    f,rat,mos,sc=data()
    scene_rows=[];trials=[];excluded=[]
    for col in f.T:
        name=col[0];ids=col[1:]
        ratings=np.array([rat[k] for k in ids]).T
        ranks=rankdata(ratings,axis=1)
        centered=ranks-ranks.mean(axis=1,keepdims=True)
        den=24*(centered**2).sum()
        assert den>0
        w=(centered.sum(axis=0)**2).sum()/den
        agreement=[]
        for i,j in combinations(ids,2):
            if sc[i]['fade']>sc[j]['fade']:i,j=j,i
            drop=sc[j]['fade']-sc[i]['fade'];rise=sc[i]['brisque']-sc[j]['brisque']
            if drop==0:excluded.append([name,i,j]);continue
            d=rat[i]-rat[j]
            loss=int((d<0).sum());win=int((d>0).sum());tie=24-loss-win
            n=loss+win
            p=min(1.,2*sum(comb(n,k) for k in range(min(loss,win)+1))/(2**n))
            agree=sum(comb(k,2) for k in (loss,tie,win))/comb(24,2)
            agreement.append(agree)
            trials.append(dict(scene=name,L=i,H=j,fade_drop=drop,brisque_rise=rise,
               original=int(rise>0),strict=int(rise>0 and drop>.05),mos_tie=int(mos[i]==mos[j]),
               M72=int('human2-dzwww_Tarel09.png' in (i,j)),L_MOS=mos[i],H_MOS=mos[j],
               n_lower=loss,n_tied=tie,n_higher=win,mean_delta=float(d.mean()),
               agreement=agree,consensus='lower' if loss>=16 else 'higher' if win>=16 else 'unresolved',
               sign_p=p))
        scene_rows.append(dict(scene=name,n_pairs=len(agreement),kendall_W=float(w),direction_agreement=float(np.mean(agreement))))
    assert len(trials)+len(excluded)==700
    for r,q in zip(trials,adj_holm(np.array([r['sign_p'] for r in trials]))):
        r['sign_p_holm']=float(q)
        r['holm_direction']=('lower' if r['n_lower']>r['n_higher'] else 'higher') if q<=.05 else 'unresolved'
    for k,tag in [('original','primary'),('strict','selected')]:
        # Integrity check against previously published pair support, not a new MOS analysis.
        prev=js(O/'ivc_results.json')[tag]
        for s in scene_rows:
            z=[t for t in trials if t['scene']==s['scene'] and not t['mos_tie']]
            cm=prev['cities'][s['scene']]['scenes'][s['scene']]['cm']
            assert sum(t[k] for t in z)==sum(cm[:2]) and len(z)==sum(cm)
    stats={'time':stamp(),'n_pairs':len(trials),'excluded_F_ties':excluded,'n_MOS_ties':sum(r['mos_tie'] for r in trials),
           'affected_zero_pairs':sum(r['M72'] for r in trials),'agreement':{}}
    for k in ('kendall_W','direction_agreement'):
        v=np.array([r[k] for r in scene_rows])
        stats['agreement'][k]=dict(mean=float(v.mean()),min_q1_median_q3_max=np.percentile(v,[0,25,50,75,100]).tolist())
    for k in ('consensus','holm_direction'):
        stats[k]={t:sum(r[k]==t for r in trials) for t in ('lower','unresolved','higher')}
    stats['vote_counts']=[sum(r[k] for r in trials) for k in ('n_lower','n_tied','n_higher')]
    table('pair_directions.csv',trials)
    table('agreement_by_scene.csv',scene_rows)
    save(R/'panel.json',stats)
    save(R/'panel_lock.json',dict(time=stamp(),hashes={f:sha(R/f) for f in ['input_hashes.json','freeze.py','panel.py','panel.json','agreement_by_scene.csv','pair_directions.csv']}))
    print(json.dumps(stats,indent=2))
def check_panel():
    for f,h in js(R/'panel_lock.json')['hashes'].items():assert sha(R/f)==h,f
if __name__=='__main__':main()
