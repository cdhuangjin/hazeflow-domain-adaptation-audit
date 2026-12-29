"""Replay the stored contrasts and percentile intervals using only scene confusion counts."""
from pathlib import Path
from statistics import mean
import json
import numpy as np
D=Path(__file__).resolve().parent/'results'
for db in ['fixed_dev','fixed_hold','ivc']:
    data=json.loads((D/(db+'_results.json')).read_bytes())
    for key in ['primary','selected']:
        r=data[key]
        city=[]
        for c in r['cities'].values():
            v=[]
            for scene in c['scenes'].values():
                a,b,u,w=scene['cm']
                if a+b and u+w:v.append(a/(a+b)-u/(u+w))
            if v:city.append(sum(v)/len(v))
        delta=np.asarray(city)
        rng=np.random.default_rng(267386528)
        if db=='ivc':
            # The original script consumes two draws before the difference.
            for measure in ('precision','other'):
                q=np.array([c['means'][measure] for c in r['cities'].values() if c['means'][measure] is not None])
                rng.choice(q,(20000,len(q)))
            boot=rng.choice(delta,(20000,len(delta))).mean(axis=1)
        else:
            indices=rng.integers(0,len(delta),size=(20000,len(delta)))
            boot=delta[indices].mean(axis=1)
        bounds=np.percentile(boot,[2.5,97.5])
        np.testing.assert_allclose(bounds,r['diff_ci'],atol=1.e-12,rtol=0)
        print(db,key,len(delta),'units, gap and interval in pp',np.round(100*np.r_[mean(delta),bounds],2))
