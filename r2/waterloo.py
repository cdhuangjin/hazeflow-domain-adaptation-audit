"""Waterloo transport test; use first row for grouping only, do not score hazy sources."""
from score import read,here,score,init
from fixed_external_eval import measure,wr
import numpy as np
import zipfile,json,xml.etree.ElementTree as ET,itertools,os
from scipy.io import loadmat
from pathlib import Path
W=Path(os.getenv('IVC_DIR',here/'inputs/IVCDehazingDataset'))
def ratings():
    with zipfile.ZipFile(W/'SubjectiveScores.xlsx') as f:
        ss=[''.join(e.itertext()) for e in ET.fromstring(f.read('xl/sharedStrings.xml'))]
        tab=ET.fromstring(f.read('xl/worksheets/sheet1.xml'))
        v={}
        for row in tab.findall('.//{*}row')[1:]:
            cells=row.findall('{*}c')
            data=[c.findtext('{*}v') for c in cells]
            assert len(data)==27
            nm=ss[int(data[0])];a=list(map(float,data[1:25]))
            assert len(a)==24 and 0<=min(a)<=max(a)<=10
            if min(a)<1:
                assert nm=='human2-dzwww_Tarel09.png'
                print('Official MOS preserved including exceptional zero',nm,a.count(0))
            assert abs(sum(a)/24-float(data[25]))<1e-9
            v[nm]=sum(a)/24
        assert len(v)==225
        return v
def main():
    labels=ratings()
    files=loadmat(W/'allimages.mat',simplify_cells=True)['filenames']
    assert files.shape==(9,25) and set(files.flat)==set(labels)
    path=here/'ivc.jsonl'
    sc={r['name']:r for r in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    if len(sc)<200:
        init()
        with path.open('a') as f:
            for i,nm in enumerate(files[1:,:].flat):
                if nm in sc:continue
                a=score(('external',W/'test images'/nm,None))
                sc[nm]=a;f.write(json.dumps(a)+'\n');f.flush()
                if i%25==0:print(i+1,flush=True)
    assert len(sc)==200
    blocks={};ties=0
    for col in files.T:
        pairs=[]
        for u,v in itertools.combinations(col[1:],2):
            if sc[u]['fade']>sc[v]['fade']:u,v=v,u
            x=sc[v]['fade']-sc[u]['fade'];y=sc[u]['brisque']-sc[v]['brisque'];z=labels[v]-labels[u]
            if not x or not z:ties+=1
            else:pairs.append([x,y,z])
        blocks[col[0]]={col[0]:np.array(pairs)}
    cut=read(here/'fixed_selection.json')['chosen']
    res={'ties':ties,'threshold':cut}
    for tag,lim,rule in [('primary',[0,0],'joint'),('selected',cut,'joint'),('both',[0,0],'both'),('brisque',[0,0],'brisque'),('fade',[0,0],'fade')]:
        a=measure(blocks,*lim,rule=rule)
        rng=np.random.default_rng(267386528)
        for k in a['macro']:
            vec=np.array([v['means'][k] for v in a['cities'].values() if v['means'][k]!=None])
            a[k+'_n']=len(vec)
            if len(vec):
                a[k+'_ci']=np.percentile(rng.choice(vec,(20000,len(vec))).mean(axis=1),[2.5,97.5]).tolist()
        res[tag]=a
        print(tag,a['cm'],a['macro'],a['diff_n'],a.get('diff_ci'))
    wr('ivc_results.json',res)
if __name__=='__main__':main()

