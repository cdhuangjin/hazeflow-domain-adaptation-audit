"""Portable HazeFlow pilot: paired manifests, teacher outputs, training, evaluation.

Requires the official HazeFlow source and checkpoint separately. No dataset or
weight files are distributed with this script. See README for usage and limits.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch.utils.checkpoint import checkpoint

EXPECTED_SHA256 = 'c9cbc3cf5bff8a2fbcfcb04cc4a2e26c0f412d34b3c9161b51ff7bf711e5ca68'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_image(path, size=128):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def tensor(image, device):
    return torch.from_numpy(image).permute(2, 0, 1)[None].to(device)


def png(path, image):
    u = np.uint8(np.clip(image * 255 + 0.5, 0, 255))
    ok, encoded = cv2.imencode('.png', cv2.cvtColor(u, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError('PNG encoding failed')
    Path(path).write_bytes(encoded.tobytes())


def setup(args, trained_weights=None):
    code = Path(args.hazeflow_code).resolve()
    if not (code / 'reflow' / 'sampling.py').exists():
        raise ValueError('--hazeflow-code must point to the official repository root')
    sys.path.insert(0, str(code))
    from configs.rectified_flow.cifar10_rf_gaussian import get_config
    from models import hazeflow, utils as mutils  # registers model
    from models.ema import ExponentialMovingAverage
    from reflow import RectifiedFlow
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(3)
    device = torch.device(args.device)
    cfg = get_config()
    cfg.device = device
    cfg.training.loss_type = 'l2'
    model = mutils.create_model(cfg)
    if sha(args.weights) != EXPECTED_SHA256:
        raise ValueError('Official checkpoint hash differs from the study checkpoint')
    ema = ExponentialMovingAverage.__new__(ExponentialMovingAverage)
    if trained_weights is None:
        saved = torch.load(args.weights, map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(saved['model'], strict=True)
        ema.load_state_dict(saved['ema'])
        ema.copy_to(model.parameters())
        del saved
    else:
        # A complete trained state_dict replaces every registered parameter and
        # buffer. Loading the official state and then overwriting it is redundant.
        # RectifiedFlow stores the supplied EMA object; evaluation discards it.
        model.load_state_dict(torch.load(trained_weights, map_location='cpu', weights_only=True,
                                         mmap=True), strict=True)
    flow = RectifiedFlow(model=model, ema_model=ema, cfg=cfg)
    flow.ema_model = None
    model.eval()
    return model, flow, device


def data_rows(path):
    doc = json.loads(Path(path).read_text(encoding='utf8'))
    rows = doc['records']
    if not rows:
        raise ValueError('Empty manifest')
    for row in rows:
        if sha(row['hazy']) != row['hazy_sha256']:
            raise ValueError('Hazy image hash mismatch: ' + row['hazy'])
        if row.get('gt') and sha(row['gt']) != row['gt_sha256']:
            raise ValueError('Ground truth hash mismatch: ' + row['gt'])
    return rows


def prepare(args):
    rows = []
    for i in range(args.start, args.stop + 1):
        hazy = (Path(args.hazy_dir) / args.hazy_pattern.format(id=i)).resolve()
        gt = (Path(args.gt_dir) / args.gt_pattern.format(id=i)).resolve() if args.gt_dir else None
        row = {'id': i, 'hazy': str(hazy), 'hazy_sha256': sha(hazy)}
        if gt:
            row.update(gt=str(gt), gt_sha256=sha(gt))
        rows.append(row)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({'records': rows}, indent=2), encoding='utf8')
    print('Manifest records:', len(rows))


def prepare_rtts(args):
    files = sorted(Path(args.hazy_dir).glob(args.glob))
    if len(files) < 10:
        raise ValueError('Expected at least ten RTTS images')
    rows = [{'id': i, 'hazy': str(p.resolve()), 'hazy_sha256': sha(p)} for i, p in enumerate(files[:10])]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({'selection': 'lexicographic first 10', 'records': rows}, indent=2), encoding='utf8')
    print('Manifest records:', len(rows))


def teacher(args):
    rows = data_rows(args.manifest)
    model, flow, device = setup(args)
    from reflow.sampling import get_flow_sampler  # imported after setup
    flow.sample_N = 3
    sampler = get_flow_sampler(flow, use_ode_sampler='asm_N_step', device=str(device))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path=output/'manifest.json'
    previous=json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.exists() else None
    if previous:
        assert previous['weights_sha256']==EXPECTED_SHA256 and previous['size']==args.size
    old={r['id']:r for r in previous['records']} if previous else {}
    result = []
    for row in rows:
        path = output / f"{row['id']:02}.npy"
        prior=old.get(row['id'])
        if prior and path.exists() and prior['sha256']==sha(path) and prior['hazy_sha256']==row['hazy_sha256']:
            pass
        else:
            with torch.inference_mode():
                y, _ = sampler(model, hazy=tensor(read_image(row['hazy'],args.size), device))
            np.save(path, y[0].permute(1, 2, 0).float().cpu().numpy(), allow_pickle=False)
        result.append({'id': row['id'], 'hazy_sha256': row['hazy_sha256'], 'sha256': sha(path)})
        merged={r['id']:r for r in (previous['records'] if previous else [])}
        merged.update({r['id']:r for r in result})
        manifest_path.write_text(json.dumps({'weights_sha256':EXPECTED_SHA256,'size':args.size,'records':list(merged.values())},indent=2),encoding='utf8')
        print('Teacher:', row['id'], flush=True)
    manifest_path.write_text(json.dumps({'weights_sha256': EXPECTED_SHA256,'size':args.size,'records':result}, indent=2), encoding='utf8')


def train(args):
    rows = sorted(data_rows(args.manifest), key=lambda row: row['id'])
    if len(rows) != 40 or {r['id'] for r in rows} != set(range(1, 41)):
        raise ValueError('Study reproduction expects NH20 training IDs 1..40')
    if args.recipe == 'distill' and not args.teacher_dir:
        raise ValueError('--teacher-dir is required for distilled training')
    model, flow, device = setup(args)
    from reflow.utils import get_dcp_t
    import lpips
    perceptual = lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
    for p in perceptual.parameters():
        p.requires_grad_(False)
    teacher_dir = Path(args.teacher_dir) if args.teacher_dir else None
    manifest = json.loads((teacher_dir / 'manifest.json').read_text()) if teacher_dir else None
    if manifest and (manifest['weights_sha256'] != EXPECTED_SHA256 or manifest.get('size') != args.size):
        raise ValueError('Teacher checkpoint mismatch')
    data = []
    for row in rows:
        if not row.get('gt'):
            raise ValueError('Paired GT is required for both recipes')
        a = read_image(row['hazy'],args.size)
        t = get_dcp_t(a, A1=False).astype(np.float32)
        item = [torch.from_numpy(a).permute(2, 0, 1)[None], torch.from_numpy(t)[None, None],
                torch.from_numpy(read_image(row['gt'],args.size)).permute(2, 0, 1)[None]]
        if teacher_dir:
            target = teacher_dir / f"{row['id']:02}.npy"
            rec = next(r for r in manifest['records'] if r['id'] == row['id'])
            if rec['sha256'] != sha(target) or rec['hazy_sha256'] != row['hazy_sha256']:
                raise ValueError('Teacher output or input hash mismatch')
            teacher_image=np.load(target,allow_pickle=False)
            assert teacher_image.shape==(args.size,args.size,3) and np.isfinite(teacher_image).all()
            item.append(torch.from_numpy(teacher_image).permute(2, 0, 1)[None])
        data.append(item)
    schedule = np.concatenate([np.random.default_rng(args.seed + i).permutation(40) for i in range(10)])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, foreach=False)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config={'lpips_weight':args.lpips_weight,'size':args.size,'seed':args.seed,'recipe':args.recipe,'steps':args.limit_steps,'weight_sha256':EXPECTED_SHA256,'train_manifest_sha256':sha(args.manifest),'teacher_manifest_sha256':sha(teacher_dir/'manifest.json') if teacher_dir else None}
    config_path=out/'config.json';state_path=out/'checkpoint_latest.pth';start=0
    if config_path.exists():
        assert json.loads(config_path.read_text())==config,'Existing run configuration mismatch'
        if (out/'model_final.pth').exists():
            print('Training already complete',flush=True);return
        if state_path.exists():
            state=torch.load(state_path,map_location='cpu',weights_only=False);assert state['config']==config
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['step'];torch.set_rng_state(state['rng'])
            if device.type=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
            del state
        logfile=out/'train.jsonl'
        if logfile.exists():
            logrows=[json.loads(line) for line in logfile.read_text().splitlines()];original=out/'train_before_resume.jsonl'
            if not original.exists():original.write_text(logfile.read_text(),encoding='utf8')
            logfile.write_text(''.join(json.dumps(r)+'\n' for r in logrows if r['step']<=start),encoding='utf8')
        print('Resuming from',start,flush=True)
    else:
        config_path.write_text(json.dumps(config,indent=2),encoding='utf8')
    log = (out / 'train.jsonl').open('a', encoding='utf8')
    try:
        for step in range(start,args.limit_steps):
            index=schedule[step];step+=1
            item = [v.to(device) for v in data[int(index)]]
            x, t, gt = item[:3]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                velocity, refined = checkpoint(lambda z, q: flow.model_forward_wrapper(model, z, q), x, t, use_reentrant=False)
                y = (x + velocity * (1 - refined)).clamp(0, 1).float()
            mse = (y - gt).square().mean()
            lp = perceptual(y, gt, normalize=True).mean()
            teacher_mse = (y - item[3]).square().mean() if teacher_dir else None
            loss = 0.5 * mse + args.lpips_weight * lp + (0.5 * teacher_mse if teacher_mse is not None else 0)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = {'step': step, 'id': rows[int(index)]['id'], 'loss': float(loss.detach()),
                      'mse': float(mse.detach()), 'lpips': float(lp.detach()), 'grad_norm': float(norm)}
            if teacher_mse is not None:
                record['teacher_mse'] = float(teacher_mse.detach())
            log.write(json.dumps(record) + '\n')
            log.flush()
            if step % 50 == 0:
                temp=out/'checkpoint_temp.pth'
                torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'config':config,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},temp)
                temp.replace(state_path)
                print('Step:', step, 'loss:', record['loss'], flush=True)
    finally:
        log.close()
    final_temp=out/'model_final.tmp'
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},final_temp)
    final_temp.replace(out/'model_final.pth')


def load_eval_model(args):
    model, flow, device = setup(args, trained_weights=args.model)
    model.eval()
    return model, flow, device, sha(args.model) if args.model else None


def evaluate(args, loaded=None):
    model, flow, device, model_digest = loaded if loaded is not None else load_eval_model(args)
    from reflow.sampling import get_flow_sampler
    flow.sample_N = args.steps
    sampler = get_flow_sampler(flow, use_ode_sampler='asm_N_step', device=str(device))
    rows = data_rows(args.manifest)
    brisque = None
    if args.no_reference:
        from brisque import BRISQUE
        from pyfade import fade_array
        brisque = BRISQUE(model_path={'svm': str(Path(args.brisque_model_dir) / 'svm.txt'),
                                       'normalize': str(Path(args.brisque_model_dir) / 'normalize.pickle')})
        flat = lambda x: np.array([np.asarray(v).item() for v in x], dtype=float)
        brisque.scale_features = lambda f: -1 + 2 * (flat(f) - flat(brisque.scale_params['min_'])) / (flat(brisque.scale_params['max_']) - flat(brisque.scale_params['min_']))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config={'size':args.size,'steps':args.steps,'manifest_sha256':sha(args.manifest),'weight_sha256':EXPECTED_SHA256,'model_sha256':model_digest,'no_reference':args.no_reference}
    config_path=out/'eval_config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==config,'Existing evaluation configuration mismatch'
    else:config_path.write_text(json.dumps(config,indent=2),encoding='utf8')
    result = []
    for row in rows:
        prior=out/f"{row['id']:03}.json"
        if prior.exists() and (out/f"{row['id']:03}.png").exists():
            record=json.loads(prior.read_text());assert record['id']==row['id'];result.append(record);continue
        with torch.inference_mode():
            y, _ = sampler(model, hazy=tensor(read_image(row['hazy'],args.size), device))
        image = y[0].permute(1, 2, 0).float().cpu().numpy()
        png(out / f"{row['id']:03}.png", image)
        scores = {}
        if row.get('gt'):
            gt = read_image(row['gt'],args.size)
            mse = float(np.mean((image - gt) ** 2))
            scores['psnr'] = float(-10 * np.log10(max(mse, 1e-12)))
            scores['ssim'] = float(structural_similarity(image, gt, channel_axis=2, data_range=1.0))
        if brisque is not None:
            u = np.uint8(np.clip(image * 255 + .5, 0, 255))
            scores['fade'] = float(fade_array(u))
            scores['brisque'] = float(brisque.score(u))
        record={'id':row['id'],'scores':scores}
        assert all(np.isfinite(v) for v in scores.values())
        prior.write_text(json.dumps(record,indent=2),encoding='utf8')
        result.append(record)
        print('Evaluated:', row['id'], scores, flush=True)
    means = {k: float(np.mean([r['scores'][k] for r in result])) for k in result[0]['scores']}
    (out / 'metrics.json').write_text(json.dumps({'count': len(result), 'means': means, 'rows': result}, indent=2), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--hazy-dir', required=True); prep.add_argument('--gt-dir')
    prep.add_argument('--hazy-pattern', required=True); prep.add_argument('--gt-pattern', default='{id:02}_GT.png')
    prep.add_argument('--start', type=int, required=True); prep.add_argument('--stop', type=int, required=True)
    prep.add_argument('--output', required=True); prep.set_defaults(func=prepare)
    rtts = sub.add_parser('prepare-rtts')
    rtts.add_argument('--hazy-dir', required=True); rtts.add_argument('--glob', default='*.png')
    rtts.add_argument('--output', required=True); rtts.set_defaults(func=prepare_rtts)
    for name, func in [('teacher', teacher), ('train', train), ('eval', evaluate)]:
        p = sub.add_parser(name)
        p.add_argument('--hazeflow-code', required=True); p.add_argument('--weights', required=True)
        p.add_argument('--manifest', required=True); p.add_argument('--output', required=True)
        p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
        p.add_argument('--size', type=int, choices=[128,256,512], default=128)
        p.add_argument('--seed', type=int, choices=[17,42,2026], default=17)
        p.set_defaults(func=func)
        if name == 'train':
            p.add_argument('--lpips-weight', type=float, choices=[0.0,0.5], required=True)
            p.add_argument('--recipe', choices=['pure', 'distill'], required=True); p.add_argument('--teacher-dir')
            p.add_argument('--limit-steps', type=int, choices=range(1, 401), default=400, metavar='1..400', help='use less than 400 only for smoke testing')
        if name == 'eval':
            p.add_argument('--model'); p.add_argument('--steps', type=int, choices=[1, 3], default=1)
            p.add_argument('--no-reference', action='store_true'); p.add_argument('--brisque-model-dir')
    args = parser.parse_args()
    if getattr(args, 'no_reference', False) and not args.brisque_model_dir:
        parser.error('--no-reference requires --brisque-model-dir')
    # Optional local split manifest generated by the revision's queue. Each job
    # shares the trained model, initialization, device, seed and sampler steps.
    # Direct CLI invocations without this manifest retain single-split behavior.
    batch = Path(args.output).parent / "split_batch.json" if args.command == "eval" else None
    if batch and batch.is_file():
        import time
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        doc = json.loads(batch.read_text(encoding="utf8"))
        if Path(doc["model"]).resolve() != Path(args.model).resolve() or args.steps != 1:
            raise ValueError("Evaluation batch/model mismatch")
        loaded = load_eval_model(args)
        for spec in doc["splits"]:
            out = batch.parent / spec["name"]
            if out.parent != batch.parent:
                raise ValueError("Unexpected split path")
            if (out/"metrics.json").is_file():
                continue
            task = SimpleNamespace(**vars(args))
            task.manifest = spec["manifest"]
            task.output = str(out)
            task.size = spec["size"]
            task.no_reference = spec["no_reference"]
            task.brisque_model_dir = doc["brisque_model_dir"]
            out.mkdir(exist_ok=True, parents=True)
            started = time.time()
            with (out/"batch_eval.log").open("a", encoding="utf8") as log, redirect_stdout(log):
                evaluate(task, loaded)
            receipt = {"started_unix":started,"elapsed_seconds":time.time()-started,"model_sha256":loaded[3],
                       "argv":sys.argv,"split_config":spec,"shared_model":True}
            (out/"batch_eval_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
        return
    args.func(args)


if __name__ == '__main__':
    main()
