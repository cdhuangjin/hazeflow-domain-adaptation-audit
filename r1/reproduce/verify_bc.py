"""Verify B/C output dimensions, identities, score means and saved image hashes."""
import hashlib,json,os,statistics as st
from pathlib import Path
from PIL import Image
R=Path(os.getenv('HAZEFLOW_R1_EXPERIMENTS',Path(__file__).resolve().parents[1])).resolve()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks={}
for experiment,summary_json,total in [('native','rtts_native_summary.json',80),('teacher_n5','teacher_n5_summary.json',30)]:
 s=read(R/summary_json);rows=s['rows']
 assert len(rows)==total==len({(r['arm'],r['split'],r['id']) for r in rows})
 files={}
 for r in rows:
  stem=R/experiment/r['arm']/r['split']/f"{r['id']:03}"
  png=stem.with_suffix('.png')
  assert read(stem.with_suffix('.json'))==r and r['seconds']>0 and r['peak_allocated_bytes']>0
  size=Image.open(png).size
  if experiment=='native':
   assert size==(r['width'],r['height'])
   assert (size[0]+r['pad_right'])%64==0 and (size[1]+r['pad_bottom'])%64==0
  else:assert size==((512,512) if r['split']=='rtts' else (256,256))
  files[png.relative_to(R).as_posix()]=digest(png)
 checks[experiment]=dict(outputs=total,files=files,summary_hash=digest(R/summary_json))
 if experiment=='native':
  for arm in ('baseline_n1','baseline_n3','pure','distill'):
   selected=[r for r in rows if r['arm']==arm or r['arm'].startswith(arm+'_s')]
   for k,reported in s['results']['native'][arm]['mean'].items():
    assert abs(st.mean(r['scores'][k] for r in selected)-reported)<1e-9
 else:
  for split,d in s['results'].items():
   selected=[r for r in rows if r['split']==split]
   for k,v in d['n5'].items(): assert abs(st.mean(r['scores'][k] for r in selected)-v)<1e-9
out=R/'native'/'BC_verification.json';out.write_text(json.dumps(checks,indent=2));print('Verified 80 native outputs and 30 N=5 outputs.')
