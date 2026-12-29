"""Independent scoring of external dehazing groups and regridded RTTS outputs. No MOS read here."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import hashlib,json,time,sys,tempfile,shutil
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
cv2.setNumThreads(1)
here=Path(__file__).resolve().parent
base=here.parent
r1=Path(os.getenv('NATIVE_OUTPUTS',here/'inputs/native'))
D=Path(os.getenv('EXBEDDE',here/'inputs/exBeDDE'))
dev='beijing chengdu hefei lanzhou shanghai tianjing'.split()
hold='changsha hangzhou hongkong nanchang shenyang wuhan'.split()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def source():
    groups={p.parent.name:p.parent for c in dev+hold for p in (D/c).glob(c+'_*/*_scores.mat')}
    assert len(groups)==167,len(groups)
    for g,p in groups.items():
        images=sorted(p.glob('*.png'))
        assert len(images)==10 and all(i.name.startswith(g+'_') for i in images)
        for f in images:yield 'external',f,None
def native():
    for row in read(here/'results/model_output_hashes.json')['r1_native']:
        if not row['path'].startswith('baseline_n3/'):yield 'grid',r1/row['path'],row['sha256']
def loadrgb(path):
    raw=path.read_bytes()
    x=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB),hashlib.sha256(raw).hexdigest()
def init():
    global br,fade_array
    import brisque as bp
    from pyfade import fade_array
    tmp=Path(tempfile.mkdtemp(prefix='isj_brisque_'))
    for f in ('svm.txt','normalize.pickle'):
        shutil.copyfile(Path(bp.__file__).parent/'models'/f,tmp/f)
    br=bp.BRISQUE(model_path={'svm':str(tmp/'svm.txt'),'normalize':str(tmp/'normalize.pickle')})
    flat=lambda x:np.array([np.asarray(v).item() for v in x],dtype=float)
    br.scale_features=lambda f:-1+2*(flat(f)-flat(br.scale_params['min_']))/(flat(br.scale_params['max_'])-flat(br.scale_params['min_']))
def metric(v):
    sc=dict(fade=float(fade_array(v)),brisque=float(br.score(v)),saturation=float(cv2.cvtColor(v.astype(np.float32)/255.,cv2.COLOR_RGB2HSV)[:,:,1].mean()))
    assert np.isfinite(list(sc.values())).all()
    return sc
def identity(job):
    mode,p,expected=job
    return p.name if mode=='external' else p.relative_to(r1).as_posix()
def score(job):
    mode,p,expected=job
    x,sha=loadrgb(p)
    if expected:assert sha==expected
    u=cv2.resize(x,(512,512),interpolation=cv2.INTER_AREA)
    return dict(name=identity(job),sha=sha,width=x.shape[1],height=x.shape[0],**metric(u))
def parity():
    p=r1/'baseline_n1/rtts/000.png'
    x,sha=loadrgb(p)
    expected=read(p.with_suffix('.json'))['scores']
    actual=metric(x)
    print('parity',actual,expected,flush=True)
    assert max(abs(expected[k]-actual[k]) for k in expected)<1e-4
    return dict(expected=expected,actual=actual,sha=sha)
def run(mode,workers):
    jobs=list(source() if mode=='external' else native())
    assert len(jobs)==len(set(map(identity,jobs)))==dict(external=1670,grid=70)[mode]
    path=here/(mode+'.jsonl')
    rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    seen={r['name'] for r in rows}
    assert len(seen)==len(rows)
    left=[j for j in jobs if identity(j) not in seen]
    print(mode,'pending',len(left),time.ctime(),flush=True)
    if not left:return
    with path.open('a',encoding='utf8') as f:
        if not rows:
            first=score(left.pop(0))
            print(first,flush=True)
            f.write(json.dumps(first)+'\n');f.flush()
        with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
            for i,row in enumerate(pool.map(score,left),len(jobs)-len(left)+1):
                f.write(json.dumps(row)+'\n');f.flush()
                if i%20==0 or i==len(jobs):print(mode,i,time.ctime(),flush=True)
if __name__=='__main__':
    init()
    p=here/'parity.json'
    if 'grid' in sys.argv[2:] and not p.exists():p.write_text(json.dumps(parity(),indent=2))
    for mode in sys.argv[2:]:run(mode,int(sys.argv[1]))
