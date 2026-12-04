"""Run the frozen R1 teacher and native-size comparisons on one GPU."""
import argparse, json, os, sys, time, statistics as stats
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np, torch
from skimage.metrics import structural_similarity
EXP=Path(os.getenv('HAZEFLOW_R1_EXPERIMENTS',Path(__file__).resolve().parents[1])).resolve()
BASE=Path(os.getenv('HAZEFLOW_STUDY_ROOT',EXP.parents[1])).resolve()
MULTI=Path(os.getenv('HAZEFLOW_MULTI',BASE/'multi_256_3seed_20261101')).resolve()
MAN=Path(os.getenv('HAZEFLOW_MANIFEST_DIR','E:/Datasets/HazeFlow_multires_256_v1')).resolve()
sys.path.insert(0,os.getenv('HAZEFLOW_STUDY_MODULE_DIR',str(MULTI)))
import study_multires as study
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,obj):
 p=Path(p); p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8'); tmp.replace(p)
def means(rows):return {k:stats.mean(r['scores'][k] for r in rows) for k in rows[0]['scores']}
def sat(u):return float(cv2.cvtColor(u.astype(np.float32)/255.,cv2.COLOR_RGB2HSV)[:,:,1].mean())
def image(p):
 b=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
 return cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
def run(mode):
 import brisque as bp
 from pyfade import fade_array
 import tempfile,shutil
 brdir=Path(tempfile.gettempdir())/'hazeflow_brisque_r1'
 brdir.mkdir(exist_ok=True)
 for f in ('svm.txt','normalize.pickle'):shutil.copyfile(Path(bp.__file__).parent/'models'/f,brdir/f)
 br=bp.BRISQUE(model_path={'svm':str(brdir/'svm.txt'),'normalize':str(brdir/'normalize.pickle')})
 flat=lambda x:np.array([np.asarray(v).item() for v in x],dtype=float)
 br.scale_features=lambda f:-1+2*(flat(f)-flat(br.scale_params['min_']))/(flat(br.scale_params['max_'])-flat(br.scale_params['min_']))
 args=SimpleNamespace(hazeflow_code=Path(os.getenv('HAZEFLOW_CODE',BASE.parents[1]/'code')),weights=Path(os.getenv('HAZEFLOW_WEIGHTS','E:/Datasets/HazeFlow_official/weights/hazeflow.pth')),seed=17,device='cuda')
 model,flow,device=study.setup(args)
 from reflow.sampling import get_flow_sampler
 sampler=get_flow_sampler(flow,'asm_N_step',device='cuda')
 hstep=2**(len(flow.cfg.model.ch_mult)-1)
 out=EXP/mode
 if mode=='native':
  arms=[('baseline_n1',1,None),('baseline_n3',3,None)]
  arms.extend((f'{a}_s{s}',1,MULTI/'models'/f'{a}_s{s}'/'model_final.pth') for a in ('pure','distill') for s in (17,42,2026))
  splits=['rtts']
 else:
  arms=[('baseline_n5',5,None)];splits=['val','test','nh21','rtts']
 records=[]
 for arm,n,weight in arms:
  whash=study.sha(weight) if weight else study.EXPECTED_SHA256
  if weight:model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True,mmap=True))
  for split in splits:
   rows=study.data_rows(Path(os.getenv('HAZEFLOW_RTTS_MANIFEST',EXP/'inputs/rtts.json')) if split=='rtts' else MAN/(split+'.json'))
   for row in rows:
    path=out/arm/split/f"{row['id']:03}.json"
    if path.exists():
     rec=read(path)
     if rec['input_hash']!=row['hazy_sha256'] or rec['weight_hash']!=whash or not path.with_suffix('.png').exists():raise ValueError(path)
     records.append(rec);continue
    u=image(row['hazy']);h,w=u.shape[:2]
    if mode=='native':
     ph,pw=(-h)%hstep,(-w)%hstep
     u=cv2.copyMakeBorder(u,0,ph,0,pw,cv2.BORDER_REFLECT_101)
    else:
     ph=pw=0
     size=512 if split=='rtts' else 256
     u=cv2.resize(u,(size,size),interpolation=cv2.INTER_AREA)
    x=study.tensor(u.astype(np.float32)/255,device)
    def forward(steps):
     flow.sample_N=steps;torch.cuda.synchronize()
     t=time.perf_counter()
     with torch.inference_mode(): y,_=sampler(model,hazy=x)
     torch.cuda.synchronize()
     return y,time.perf_counter()-t
    t1=None
    if mode=='teacher_n5':
     if row is rows[0]:
      for step in (1,n): warm,_=forward(step);del warm
     if row['id']%2==0: ref,t1=forward(1);del ref
    torch.cuda.reset_peak_memory_stats()
    free,total=torch.cuda.mem_get_info()
    y,elapsed=forward(n)
    peak=torch.cuda.max_memory_allocated()
    a=y[0].permute(1,2,0).cpu().numpy();del y
    if mode=='teacher_n5' and t1 is None: ref,t1=forward(1);del ref
    if mode=='native':a=a[:h,:w]
    v=np.uint8(np.clip(a*255+.5,0,255))
    if split=='rtts':
     scores=dict(fade=float(fade_array(v)),brisque=float(br.score(v)),saturation=sat(v))
    else:
     gt=study.read_image(row['gt'],256);mse=float(np.mean((a-gt)**2))
     scores=dict(psnr=float(-10*np.log10(max(mse,1e-12))),ssim=float(structural_similarity(a,gt,channel_axis=2,data_range=1.)))
    path.parent.mkdir(parents=True,exist_ok=True);study.png(path.with_suffix('.png'),a)
    rec=dict(arm=arm,n=n,split=split,id=row['id'],input_hash=row['hazy_sha256'],weight_hash=whash,width=w,height=h,pad_right=pw,pad_bottom=ph,seconds=elapsed,n1_seconds=t1,peak_allocated_bytes=peak,free_before_bytes=free,total_bytes=total,scores=scores)
    save(path,rec);records.append(rec);print(mode,arm,split,row['id'],scores,flush=True)
 if mode=='teacher_n5':
  results={}
  existing=read(MULTI/'summary.json')['results']
  for split in splits:
   rr=[r for r in records if r['split']==split]
   results[split]=dict(count=len(rr),n5=means(rr),n5_seconds=stats.mean(r['seconds'] for r in rr),n1_seconds=stats.mean(r['n1_seconds'] for r in rr),time_ratio=sum(r['seconds'] for r in rr)/sum(r['n1_seconds'] for r in rr))
   for n in (1,3):
    key='rtts512' if split=='rtts' else split
    m=existing[key][f'baseline_n{n}']['mean'].copy()
    if split=='rtts':m['saturation']=stats.mean(sat(image(p)) for p in (MULTI/'eval'/f'rtts512_baseline_n{n}').glob('*.png'))
    results[split][f'n{n}']=m
  save(EXP/'teacher_n5_summary.json',dict(results=results,rows=records,device=torch.cuda.get_device_name(),timing='FP32 synchronized sampler, including DCP/host transfers, excluding file IO and metric evaluation. One discarded warm-up per N and split. N=1 and N=5 timed on each image in alternating order. N=1/3 scores reused.'))
 else:
  byscale={}
  for scale in ('native','512','128'):
   grouped={}
   for arm,_,_ in arms:
    family=arm.split('_s')[0]
    if scale=='native': vals=means([r for r in records if r['arm']==arm])
    elif scale=='512':
     folder=MULTI/'eval'/f'rtts512_{arm}'
     vals=read(folder/'metrics.json')['means']
     vals['saturation']=stats.mean(sat(image(folder/f'{i:03}.png')) for i in range(10))
    else:
     if '_s' in arm and not arm.endswith('_s17'):continue
     token={'baseline_n1':'A_N1','baseline_n3':'B_N3','pure':'PureGT_N1','distill':'DistillLPIPS_N1'}[family]
     rr=[];folder=Path(os.getenv('HAZEFLOW_PILOT',BASE/'cross_dataset_20261101'))
     for i in range(10):
      p=folder/f'{i:02}_{token}.json';r=read(p);r['scores']['saturation']=sat(image(p.with_suffix('.png')));rr.append(r)
     vals=means(rr)
    grouped.setdefault(family,[]).append(vals)
   byscale[scale]={f:dict(n_runs=len(r),mean={k:stats.mean(x[k] for x in r) for k in r[0]},sd=({k:stats.stdev(x[k] for x in r) for k in r[0]} if len(r)>1 else None),runs=r) for f,r in grouped.items()}
  save(EXP/'rtts_native_summary.json',dict(results=byscale,rows=records,device=torch.cuda.get_device_name(),stride=hstep,padding='OpenCV REFLECT_101 at bottom/right then crop. 128 adapted scores use separately trained pilot models (seed 17); 512 and native share weights, three seeds.'))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['teacher_n5','native']);run(parser.parse_args().mode)
