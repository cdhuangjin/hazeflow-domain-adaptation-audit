"""Clean CPU install check only. Do not retain any weights or generated pictures."""
from pathlib import Path
import os,sys,json,math,time,platform
from types import SimpleNamespace
import importlib.metadata as md
from score import here,base,read,init,parity
D=Path(os.environ.get('HAZEFLOW_DATASETS',Path(__file__).resolve().parent/'inputs'))
os.environ['TORCH_HOME']=str(D/'pretrained_model_cache/torch')
sys.path.insert(0,os.environ['STUDY_DIR'])
def main():
    assert sys.prefix!=sys.base_prefix and 'include-system-site-packages = false' in (Path(sys.prefix)/'pyvenv.cfg').read_text().lower()
    versions={d.metadata['Name']:d.version for d in md.distributions()}
    header={'python':platform.python_version(),'versions':versions,'platform':platform.platform()}
    print('clean',header['python'],len(versions),time.ctime(),flush=True)
    def save(k,v):
        with (here/('clean_'+k+'.json')).open('x') as f:json.dump(dict(**header,**v),f,indent=2,allow_nan=False)
    if not (here/'clean_metric.json').exists():
        init()
        save('metric',parity())
    import torch,study,lpips,numpy as np
    args=SimpleNamespace(hazeflow_code=Path(os.environ['HAZEFLOW_CODE']),weights=D/'HazeFlow_official/weights/hazeflow.pth',device='cpu')
    model,flow,device=study.setup(args)
    from reflow.sampling import get_flow_sampler
    from reflow.utils import get_dcp_t
    src=D/'HazeFlow_multires_256_v1'
    model.eval()
    if not (here/'clean_inference.json').exists():
        row=read(src/'test.json')['records'][0]
        assert row['id']==51 and all(study.sha(row[k])==row[k+'_sha256'] for k in ('gt','hazy'))
        flow.sample_N=1
        sample=get_flow_sampler(flow,use_ode_sampler='asm_N_step',device='cpu')
        with torch.inference_mode():
            pred,_=sample(model,hazy=study.tensor(study.read_image(row['hazy']),device))
        y=pred[0].permute(1,2,0).numpy()
        mse=float(np.mean((y-study.read_image(row['gt']))**2))
        psnr=float(-10*np.log10(mse))
        print('NH20 ID51',psnr,flush=True)
        assert abs(psnr-13.683)<.1
        save('inference',dict(id=51,psnr=psnr,reference=13.683,abs_tolerance=.1,weights_sha=study.sha(args.weights)))
    if (here/'clean_step.json').exists():return
    row=read(src/'train.json')['records'][2]
    assert row['id']==3 and all(study.sha(row[k])==row[k+'_sha256'] for k in ('hazy','gt'))
    p=D/'HazeFlow_distill_NH20_ema_N3_128_seed17_v1'
    manifest=read(p/'manifest.json')
    ref=next(r for r in manifest['records'] if r['id']==3)
    assert study.sha(p/'03.npy')==ref['pseudo_sha256'] and manifest['weight_sha256']==study.EXPECTED_SHA256
    x=study.read_image(row['hazy'])
    t=torch.from_numpy(get_dcp_t(x,A1=False).astype(np.float32))[None,None]
    x=study.tensor(x,device);gt=study.tensor(study.read_image(row['gt']),device)
    T=study.tensor(np.load(p/'03.npy',allow_pickle=False),device)
    perceptual=lpips.LPIPS(net='vgg',verbose=False).eval().requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=1e-5,foreach=False)
    v,r=flow.model_forward_wrapper(model,x,t)
    s=(x+v*(1-r)).clamp(0,1)
    loss=.5*(s-gt).square().mean()+.1*perceptual(s,gt,normalize=True).mean()+.5*(s-T).square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    param=next(a for a in model.parameters() if a.grad is not None and a.grad.abs().max()>0)
    before=param.detach().clone()
    opt.step()
    delta=(param.detach()-before).abs().max().item()
    assert norm.item()>0 and delta>0
    save('step',dict(id=3,loss=loss.item(),norm=norm.item(),first_active_delta=delta,saved_weights=False))
    print('one disposable step',loss.item(),norm.item(),delta,time.ctime())
if __name__=='__main__':main()
