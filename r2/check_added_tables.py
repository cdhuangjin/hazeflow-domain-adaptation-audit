"""Cross-check the saved summaries for Tables S16-S20. Standard library only."""
from pathlib import Path
import json,csv,math
p=Path(__file__).resolve().parent/'summaries'
def read(k):return json.loads((p/k).read_text(encoding='utf8'))
def table(k):
    with (p/k).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
v=read('comparisons.json')
for a in table('contrasts.csv'):
    z=v[a['rule']];k=a['outcome']
    assert abs(float(a['flag'])-float(a['other'])-float(a['diff']))<1e-12
    assert z['crossed_ci'][k]==[float(a['lo95']),float(a['hi95'])]
    assert abs(z['diff'][k]-float(a['diff']))<1e-12
for r in table('panel_by_arm.csv'):
    assert sum(int(r[k]) for k in ('lower','higher','unresolved'))==int(r['n'])
    assert int(r['n'])==v[r['rule']]['panel'][r['classification']][r['arm']]['n']
assert len(table('sensitivity.csv'))==116 and len(table('example.csv'))==4
assert read('panel.json')['n_pairs']==700
for split in ['dev','waterloo','rtts']:
    t=[r for r in table('operations.csv') if r['split']==split]
    x=read('results.json')[split]['both']
    m=x['confusion']
    for j,field in enumerate(['pred_up','pred_hue','pred_other']):
        assert [int(t[0][field]),int(t[1][field]),sum(int(r[field]) for r in t[2:])]==[r[j] for r in m]
    a=next(r for r in table('performance.csv') if r['split']==split and r['method']=='both')
    assert math.isclose(float(a['BA']),sum(row[j]/sum(row) for j,row in enumerate(m))/3)
    assert sum(int(r['n']) for r in t)==len((p/(split+'.jsonl')).read_text().splitlines())
    # Panel B was fit separately, with no "other" images. Only read saved summaries.
    b=read('results.json')[split]['binary']
    m=b['confusion']
    n={'dev':144,'waterloo':300,'rtts':120}[split]
    assert len(m)==2 and sum(map(sum,m))==n
    v=next(r for r in table('performance.csv') if r['split']==split and r['method']=='binary')
    assert [float(v['lo']),float(v['hi'])]==b['BA_ci']
    k=[m[j][j]/sum(m[j]) for j in range(2)]
    assert math.isclose(sum(k)/2,float(v['BA']))
    for j,name in enumerate(('up','hue')):
        rr=next(r for r in table('classes.csv') if r['split']==split and r['method']=='binary' and r['category']==name)
        assert math.isclose(float(rr['recall']),k[j])
    print('S19B',split,n,'BA %.2f%%'%(float(v['BA'])*100),'matrix',m)
for rule in ['original','strict']:
    arm=[r for r in table('scene_effects.csv') if r['rule']==rule]
    assert len(arm)==24 and sum(int(r['n_flag'])+int(r['n_other']) for r in arm)==672
    for group in ['flag','other']:
        rate=sum(float(r[group+'_lower']) for r in arm)/len(arm)
        a=next(r for r in table('contrasts.csv') if r['rule']==rule and r['outcome']=='lower')
        assert math.isclose(float(a[group]),rate)
        print('S16',rule,group,'scene-weighted lower %.2f%%'%(100*rate))
lock=(p.parent/'adjustments/env/win-adjustments.lock').read_text(encoding='utf8')
import re
packages=re.findall(r'(?m)^([\w.-]+)==([^ ]+) \\\s+--hash=sha256:[\da-f]{64}',lock)
assert len(dict(packages))==len(packages)==26
assert dict(packages)==dict(l.split('==') for l in (p.parent/'adjustments/env/requirements.in').read_text().splitlines())
assert dict(packages)['scikit-learn']=='1.6.0'
print('Tables S16-S20: archived counts, estimates and intervals checked. No scoring or fitting.')
