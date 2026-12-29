"""Development only. Store the exact nodes as JSON, including all cutoffs."""
from prepare import *
from sklearn.tree import DecisionTreeClassifier, export_text

def arrays(rr,keys):
    return np.asarray([[r[k] for k in keys] for r in rr],dtype=np.float32)
def predict(m,rr):
    x=arrays(rr,m['features'])
    y=[]
    for row in x:
        i=0
        while m['left'][i]!=-1:
            i=(m['left'] if float(row[m['feature'][i]])<=m['threshold'][i] else m['right'])[i]
        y.append(m['label'][i])
    return np.array(y)
def main():
    verify()
    if (root/'fit_lock.json').exists():
        for k,v in load(root/'fit_lock.json')['sha256'].items():assert digest(root/k)==v
        print('Model already frozen');return
    assert not any((root/(s+'.jsonl')).exists() for s in ['waterloo','rtts'])
    dev=rows(root/'dev.jsonl')
    assert len(set((r['scene'],r['variant']) for r in dev))==len(dev)==240
    rules,txt={},[]
    for form,keys in [('both',['df','db']),('FADE',['df']),('BRISQUE',['db']),('binary',['df','db'])]:
        rr=[r for r in dev if form!='binary' or r['category']!='other']
        y=np.array([r['category'] for r in rr])
        x=arrays(rr,keys)
        clf=DecisionTreeClassifier(criterion='gini',class_weight='balanced',max_depth=4,min_samples_leaf=.05,random_state=267386528)
        clf.fit(x,y)
        t=clf.tree_
        pred=clf.classes_[np.argmax(t.value[:,0,:],axis=1)]
        m=dict(features=keys,feature=t.feature.tolist(),left=t.children_left.tolist(),
               right=t.children_right.tolist(),threshold=t.threshold.tolist(),label=pred.tolist(),
               n=t.n_node_samples.tolist())
        assert np.array_equal(clf.predict(x),predict(m,rr))
        rules[form]=m
        txt.append(form+' | development split only | full precision in rules.json\n'+export_text(clf,feature_names=keys,decimals=9))
    save(root/'rules.json',rules)
    with (root/'thresholds.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(txt))
    inputs=['dev.jsonl','rules.json','thresholds.txt','fit.py','measure.py','bases.json']
    save(root/'fit_lock.json',dict(time=now(),sha256={k:digest(root/k) for k in inputs}))
    print('Froze development rules',now())
if __name__=='__main__':main()
