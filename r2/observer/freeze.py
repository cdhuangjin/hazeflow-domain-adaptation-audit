"""Guard existing inputs and the internal protocol. No inference or scoring imports."""
from pathlib import Path
import os, sys, hashlib, json, datetime, platform, csv, zipfile, string
import xml.etree.ElementTree as ET
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import numpy as np,scipy
from scipy.io import loadmat
R=Path(__file__).resolve().parent
O=R.parent/'results'
W=Path(os.environ.get('IVC_DIR',R.parent/'inputs'/'IVCDehazingDataset'))
def stamp():return datetime.datetime.now().astimezone().isoformat()
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def js(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,o):
    with Path(f).open('x',encoding='utf-8') as file:json.dump(o,file,ensure_ascii=False,allow_nan=False,indent=2)
def readcsv(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def table(f,rr):
    with (R/f).open('x',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def data():
    with zipfile.ZipFile(W/'SubjectiveScores.xlsx') as z:
        ss=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rows=ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')
        assert len(rows)==226
        def values(row):
            v=row.findall('{*}c')
            assert len(v)==27
            return [ss[int(c.findtext('{*}v'))] if c.get('t')=='s' else c.findtext('{*}v') for c in v]
        assert values(rows[0])[1:]==list(string.ascii_uppercase[:24])+['MOS','Std']
        rat={};mos={};err=[]
        for r in rows[1:]:
            t=values(r);nm=t[0];a=np.array(t[1:25],float)
            assert nm not in rat and np.all(np.isfinite(a)) and np.all((a>=0)&(a<=10))
            for k in np.flatnonzero(a<1):err.append((r.findall('{*}c')[1+k].get('r'),nm,float(a[k])))
            rat[nm]=a;mos[nm]=float(t[25])
            assert abs(a.mean()-mos[nm])<1e-9
        assert err==[('M72','human2-dzwww_Tarel09.png',0.)],err
    f=loadmat(W/'allimages.mat',simplify_cells=True)['filenames']
    assert f.shape==(9,25) and len(set(f.flat))==225 and set(f.flat)==set(rat)
    cached=[json.loads(l) for l in (O/'ivc.jsonl').read_text(encoding='utf-8').splitlines()]
    sc={r['name']:r for r in cached}
    assert len(cached)==len(sc)==200 and set(sc)==set(f[1:].flat)
    assert all(np.isfinite([r['fade'],r['brisque']]).all() for r in cached)
    assert js(O/'fixed_selection.json')['chosen']==js(O/'ivc_results.json')['threshold']==[.05,0]
    return f,rat,mos,sc

def locked():
    for f,h in js(R/'input_hashes.json').items():
        p=(W/f) if f.endswith(('.mat','.xlsx')) else (O/f)
        assert sha(p)==h,f
