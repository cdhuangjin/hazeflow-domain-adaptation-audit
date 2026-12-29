"""Optional external-asset CPU replay of Table S5. See README first."""
from pathlib import Path
import argparse, hashlib, json, statistics, importlib.util

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--images", required=True, type=Path, help="Root containing the original NH20 and NH21 images")
parser.add_argument("--weights", required=True, type=Path, help="Original OTS file")
parser.add_argument("--model-source", required=True, type=Path, help="Pinned FFA.py file")
parser.add_argument("--output", required=True, type=Path, help="A new directory outside this archive")
parser.add_argument("--validate-only", action="store_true", help="Only check external assets, then exit")
args = parser.parse_args()
if not __debug__:
    raise SystemExit("Run without -O.")
P = Path(__file__).resolve().parent
W, S, OUT = args.weights, args.model_source, args.output
meta = json.loads((P/'frozen_inputs.json').read_bytes())
expected = json.loads((P/'original.json').read_bytes())
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
for path, key in [(W,'expected_sha256'),(S,'model_code')]:
    if not path.is_file() or digest(path) != meta[key]:
        raise SystemExit("Missing or mismatched "+key)
lookup = {}
needed = {case[k] for case in meta['cases'] for k in ['hazy','gt']}
for path in args.images.rglob('*'):
    if path.is_file() and path.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff'):
        h = digest(path)
        if h in needed:
            lookup[h] = path
        if len(lookup) == len(needed):
            break
if needed.difference(lookup):
    raise SystemExit("Missing image digests "+str(sorted(needed.difference(lookup))))
print("Validated model code, OTS checkpoint and 20 paired inputs.")
if args.validate_only:
    raise SystemExit(0)
if OUT.resolve().is_relative_to(P.parent) or OUT.exists():
    raise SystemExit("Choose a new output directory outside the archive.")
OUT.mkdir(parents=True,exist_ok=False)
import cv2, numpy as np, torch
from skimage.metrics import structural_similarity
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def read(p):
    x=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)
    assert x is not None
    return cv2.cvtColor(cv2.resize(x,(256,256),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB).astype(np.float32)/255

spec=importlib.util.spec_from_file_location('official_ffa',S)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.set_num_threads(4)
model=module.FFA(gps=3,blocks=19)
with torch.serialization.safe_globals([(np.core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, type(np.dtype(np.float64))]):
    ckpt=torch.load(W,map_location='cpu',weights_only=True)
model.load_state_dict({k.removeprefix('module.'):v for k,v in ckpt['model'].items()},strict=True)
model.eval()
mean=torch.tensor([.64,.6,.58])[None,:,None,None];std=torch.tensor([.14,.15,.152])[None,:,None,None]
result={}
for split in ('val','test','nh21'):
    records = [dict(id=c['id'], hazy=lookup[c['hazy']], gt=lookup[c['gt']],
                    hazy_sha256=c['hazy'], gt_sha256=c['gt']) for c in meta['cases'] if c['split']==split]
    folder=OUT/split;folder.mkdir(exist_ok=True);rows=[]
    for r in records:
        assert sha(r['hazy'])==r['hazy_sha256'] and sha(r['gt'])==r['gt_sha256']
        x=read(r['hazy']);gt=read(r['gt'])
        inp=(torch.from_numpy(x).permute(2,0,1)[None]-mean)/std
        with torch.inference_mode(): pred=model(inp).clamp(0,1)[0].permute(1,2,0).numpy()
        mse=float(np.mean((pred-gt)**2));score={'psnr':float(-10*np.log10(max(mse,1e-12))),'ssim':float(structural_similarity(pred,gt,channel_axis=2,data_range=1.))}
        ok, encoded=cv2.imencode('.png',cv2.cvtColor(np.uint8(np.clip(pred*255+.5,0,255)),cv2.COLOR_RGB2BGR));assert ok
        (folder/f"{r['id']:03}.png").write_bytes(encoded.tobytes())
        rows.append({'id':r['id'],'scores':score})
        print(split,r['id'],score,flush=True)
    result[split]={'count':len(rows),'means':{k:statistics.mean(row['scores'][k] for row in rows) for k in ('psnr','ssim')},'rows':rows}
checks=[]
for case in meta['cases']:
    split, i = case['split'], case['id']
    def scores(record):
        return next(r['scores'] for r in record[split]['rows'] if r['id']==i)
    ref=scores(expected['results'])
    now=scores(result)
    path=OUT/split/(format(i,'03')+'.png')
    checks.append(dict(split=split,id=i,psnr_delta=now['psnr']-ref['psnr'],
                       ssim_delta=now['ssim']-ref['ssim'],png_match=digest(path)==case['png_sha256']))
(OUT/'comparison.json').write_text(json.dumps(dict(results=result,checks=checks),indent=2),encoding='utf8')
print('Saved 20 comparisons. Inspect differences in', OUT/'comparison.json')
