"""Only new paired interventions are scored. Database originals are not rescored."""
from prepare import *
from concurrent.futures import ProcessPoolExecutor
import math
from skimage.color import deltaE_ciede2000

def matrix():
    for lev,d in enumerate((.25,.50),1):
        for space in ('HSV','Lab'):
            for op in ('up','down','hue_pos','hue_neg'):
                yield f'{space}_{op}_{lev}',space,op,lev,d
        yield f'contrast_{lev}','RGB','contrast',lev,d
        yield f'jpeg_{lev}','JPEG','jpeg',lev,d
def fields(x):
    v=x.astype(np.float32)/255
    return v,cv2.cvtColor(v,cv2.COLOR_RGB2HSV),cv2.cvtColor(v,cv2.COLOR_RGB2Lab)
def change(x,v,hsv,lab,space,op,lev,d):
    sign=-1 if op in ('down','hue_neg') else 1
    angle=sign*2*math.asin(d/2)
    if space=='HSV':
        z=hsv.copy()
        if op.startswith('hue'):z[:,:,0]=(z[:,:,0]+math.degrees(angle))%360
        else:z[:,:,1]=np.clip(z[:,:,1]*(1+sign*d),0,1)
        y=cv2.cvtColor(z,cv2.COLOR_HSV2RGB)
    elif space=='Lab':
        z=lab.copy()
        if op.startswith('hue'):
            a,b=lab[:,:,1],lab[:,:,2]
            z[:,:,1]=a*math.cos(angle)-b*math.sin(angle)
            z[:,:,2]=a*math.sin(angle)+b*math.cos(angle)
        else:z[:,:,1:]*=1+sign*d
        y=cv2.cvtColor(z,cv2.COLOR_Lab2RGB)
    elif space=='RGB':
        y=(v-.5)*(1+.15*lev)+.5
    else:
        ok,buf=cv2.imencode('.jpg',cv2.cvtColor(x,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,70 if lev==1 else 35])
        assert ok
        return cv2.cvtColor(cv2.imdecode(buf,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return np.rint(np.clip(y,0,1)*255).astype(np.uint8)
def job(args):
    b,todo=args
    x=getim(b)
    assert hashlib.sha256(x.tobytes()).hexdigest()==b['grid_sha256']
    v,h,lab=fields(x)
    c0=np.hypot(lab[:,:,1],lab[:,:,2])
    out=[]
    for uid,space,op,lev,d in matrix():
        if uid not in todo:continue
        cat='hue' if op.startswith('hue') else ('up' if op=='up' else 'other')
        y=change(x,v,h,lab,space,op,lev,d)
        sha=hashlib.sha256(y.tobytes()).hexdigest()
        if sha==b['grid_sha256']:
            m={k:b[k] for k in ['fade','brisque','saturation']}
        else:
            m=score.metric(y)
        lab2=fields(y)[2]
        a1,b1=lab[:,:,1],lab[:,:,2]
        a2,b2=lab2[:,:,1],lab2[:,:,2]
        c=np.hypot(a2,b2)
        mask=(c>=5)&(c0>=5)
        arc=np.degrees(np.abs(np.arctan2(a1*b2-b1*a2,a1*a2+b1*b2)))
        out.append(dict(split=b['split'],scene=b['scene'],name=b['name'],variant=uid,space=space,
             op=op,level=lev,category=cat,output_sha=sha,**m,
             df=m['fade']-b['fade'],db=m['brisque']-b['brisque'],ds=m['saturation']-b['saturation'],
             dc=float(np.mean(c-c0)),dh=float(arc[mask].mean()) if mask.any() else None,
             dE00=float(np.mean(deltaE_ciede2000(lab,lab2))),chrom_pixels=int(mask.sum())))
    return out

def run(split,workers):
    assert split in ['dev','waterloo','rtts']
    bases=[b for b in verify() if b['split']==split]
    if split!='dev':
        lock=load(root/'fit_lock.json')
        for f,h in lock['sha256'].items():assert digest(root/f)==h
    file=root/(split+'.jsonl')
    prior=rows(file) if file.exists() else []
    expected={(b['scene'],x[0]) for b in bases for x in matrix()}
    seen={(r['scene'],r['variant']) for r in prior}
    assert len(prior)==len(seen) and seen<=expected and len(expected)==20*len(bases)
    if seen==expected:print('All cached',split,len(seen));return
    jobs=[(b,[x[0] for x in matrix() if (b['scene'],x[0]) not in seen]) for b in bases]
    jobs=[j for j in jobs if j[1]]
    print(now(),split,'new',len(expected-seen),'cached',len(seen),flush=True)
    with file.open('a',encoding='utf-8') as f, ProcessPoolExecutor(max_workers=workers,initializer=score.init) as pool:
        for rr in pool.map(job,jobs):
            for r in rr:
                key=r['scene'],r['variant']
                assert key not in seen and key in expected
                f.write(json.dumps(r,allow_nan=False)+'\n')
                seen.add(key)
            f.flush()
            print(now(),split,len(seen),len(expected),flush=True)
    assert seen==expected
if __name__=='__main__':
    for s in sys.argv[2:]:run(s,int(sys.argv[1]))
