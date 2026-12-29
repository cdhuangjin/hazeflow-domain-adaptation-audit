"""Fixed checkpoint diagnostic. No optimizer or parameter mutation during probing."""
import os,sys,time,math,json,gc
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parent
base=root.parent
data=Path(os.environ.get('HAZEFLOW_DATASETS',Path(__file__).resolve().parent/'inputs'))
os.environ['TORCH_HOME']=str(data/'pretrained_model_cache/torch')
os.environ['OMP_NUM_THREADS']='2'
multi=Path(os.environ['MODEL_DIR'])
sys.path.insert(0,os.environ['STUDY_DIR'])
import study_multires as st
import numpy as np, torch, lpips
from torch.utils.checkpoint import checkpoint
from torch.nn.functional import mse_loss
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(f,obj):
    f.write(json.dumps(obj,allow_nan=False)+'\n');f.flush()
def run():
    folder=data/'HazeFlow_multires_256_v1'
    weights=data/'HazeFlow_official/weights/hazeflow.pth'
    args=SimpleNamespace(hazeflow_code=Path(os.environ['HAZEFLOW_CODE']),weights=weights,seed=17,device='cuda')
    models={'baseline_n1':weights,**{p.parent.name:p for p in sorted((multi/'models').glob('*/model_final.pth'))}}
    assert len(models)==7
    hist=read(root/'results/rtts_native_summary.json')['rows']
    expected={r['arm']:r['weight_hash'] for r in hist}
    path=root/'grad.jsonl'
    old=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    seen={(r['arm'],r['id']) for r in old}
    assert len(seen)==len(old) and all(r['sha']==expected[r['arm']] for r in old)
    if len(seen)==280:return
    print('loading',torch.__version__,torch.cuda.get_device_name(),time.ctime(),flush=True)
    model,flow,device=st.setup(args)
    from reflow.utils import get_dcp_t
    assert st.sha(Path(os.environ['TORCH_HOME'])/'hub/checkpoints/vgg16-397923af.pth').startswith('397923af')
    lp=lpips.LPIPS(net='vgg',verbose=False).to(device).eval().requires_grad_(False)
    tman=read(folder/'teacher_256/manifest.json')
    assert tman['weights_sha256']==expected['baseline_n1'] and tman['size']==256
    teacher={r['id']:r for r in tman['records']}
    batch={}
    for row in st.data_rows(folder/'train.json'):
        i=row['id'];p=folder/f'teacher_256/{i:02}.npy'
        assert st.sha(p)==teacher[i]['sha256'] and row['hazy_sha256']==teacher[i]['hazy_sha256']
        h=st.read_image(row['hazy'],256)
        batch[i]=(st.tensor(h,'cpu'),torch.from_numpy(get_dcp_t(h,A1=False).astype(np.float32))[None,None],st.tensor(st.read_image(row['gt'],256),'cpu'),st.tensor(np.load(p,allow_pickle=False),'cpu'))
    assert sorted(batch)==list(range(1,41))
    params=[p for p in model.parameters() if p.requires_grad]
    print('parameters',sum(p.numel() for p in params),time.ctime(),flush=True)
    def probe(values):
        x,t,gt,T=[v.to(device) for v in values]
        vel,ref=checkpoint(lambda a,b:flow.model_forward_wrapper(model,a,b),x,t,use_reentrant=False)
        S=(x+vel*(1-ref)).clamp(0,1)
        Lgt=.5*mse_loss(S,gt)+.1*lp(S,gt,normalize=True).mean()
        Lt=.5*mse_loss(S,T)
        g=torch.autograd.grad(Lgt,params,retain_graph=True,allow_unused=True)
        h=torch.autograd.grad(Lt,params,allow_unused=True)
        def dot(a,b):
            return torch.stack([torch.dot(i.reshape(-1),j.reshape(-1)) for i,j in zip(a,b) if i is not None and j is not None]).double().sum().item()
        ng,nh=math.sqrt(dot(g,g)),math.sqrt(dot(h,h))
        xy=dot(g,h)
        cos=xy/(ng*nh) if ng*nh>0 else None
        assert cos is None or abs(cos)<=1.00001
        return dict(gt=Lgt.item(),teacher=Lt.item(),norm_gt=ng,norm_t=nh,dot=xy,cos=cos,ratio=nh/ng if ng>0 else None,unused_gt=sum(v is None for v in g),unused_t=sum(v is None for v in h))
    with path.open('a') as f:
        for arm,p in models.items():
            if all((arm,i) in seen for i in batch):continue
            assert st.sha(p)==expected[arm]
            if arm!='baseline_n1':
                model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True,mmap=True),strict=True)
            model.eval()
            for i in sorted(batch):
                if (arm,i) in seen:continue
                result=probe(batch[i])
                if i==1:print(arm,'pilot',result,flush=True)
                save(f,dict(arm=arm,id=i,sha=expected[arm],**result))
                if i%10==0:print(arm,i,time.ctime(),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':run()
