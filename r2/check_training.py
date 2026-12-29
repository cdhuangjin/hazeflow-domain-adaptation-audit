"""Verify supplementary Section 5.1 with the Python standard library. No network, images or model."""
from pathlib import Path
from collections import defaultdict
from statistics import median
from math import sqrt,isfinite
import csv
root=Path(__file__).resolve().parent/'training'
def data(n):
    with (root/n).open('r',encoding='ascii',newline='') as f:return list(csv.DictReader(f))
def main():
    if not __debug__:raise RuntimeError('Run without -O')
    targets=data('targets.csv')
    C={int(r['pair_id']):float(r['reference_teacher_mse']) for r in targets}
    assert len(C)==len(targets)==40 and sorted(C)==list(range(1,41))
    records=defaultdict(list)
    for r in data('steps.csv'):
        s=int(r['seed'])
        i=int(r['pair_id'])
        assert int(r['step'])==len(records[s])+1
        a,b,c=float(r['reference_mse']),float(r['teacher_mse']),C[i]
        assert min(a,b)>0 and isfinite(c) and c>=0
        v=(a+b-c)/(2*sqrt(a*b))
        assert isfinite(v) and abs(v)<=1.00001
        records[s].append((i,v))
    expected={17:(365,0.131,-0.530),42:(371,0.090,-0.544),2026:(373,0.105,-0.544)}
    assert set(records)==set(expected)
    for s in expected:
        pairs,y=zip(*records[s])
        assert len(y)==400 and all(sorted(pairs[j:j+40])==sorted(C) for j in range(0,400,40))
        v=sum(t<0 for t in y),round(median(y[:40]),3),round(median(y[-40:]),3)
        assert v==expected[s],(s,v)
        print(f'Seed {s}: {v[0]}/400 negative. First and last medians {v[1]:.3f}, {v[2]:.3f}.')
if __name__=='__main__':main()
