"""Load archived bases and check identities before optional scoring."""
import os, sys, hashlib, json, datetime, platform
from pathlib import Path
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[v]='1'
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import score
import cv2,numpy as np
cv2.setNumThreads(1)
def now(): return datetime.datetime.now().astimezone().isoformat()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,obj):
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def rows(p):
    return [json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def getim(b):
    rgb,sha=score.loadrgb(Path(b['path']))
    assert sha==b['sha'] and rgb.shape==(b['height'],b['width'],3)
    x=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_AREA)
    sat=float(cv2.cvtColor(x.astype(np.float32)/255.,cv2.COLOR_RGB2HSV)[:,:,1].mean())
    assert abs(sat-b['saturation'])<1.e-5,(b['name'],sat,b['saturation'])
    return x

def verify():
    rec=load(root/'bases.json')
    for b in rec:
        n=b['name']
        if b['split']=='dev':
            path=score.D/b['scene']/(b['scene']+'_1')/n
        elif b['split']=='waterloo':
            path=Path(os.environ.get('IVC_DIR',root.parent/'inputs'/'IVCDehazingDataset'))/'test images'/n
        else:path=score.r1/n
        b['path']=str(path)
    assert len(rec)==47
    return rec
