import copy
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import Images, Sequence, Windows, class_weights, label_statistics, to_device
from modules import System
from utils import CLASSES, Log, SurfaceIoU, autocast, cosine_schedule, lovasz_softmax, prefetch, set_seed, sigreg, update_ema, voxel_keys


def augment(x):
    n, device = len(x), x.device

    def uniform(low, high):
        return torch.empty(n, 1, 1, 1, device=device).uniform_(low, high)
    x = (((x - 0.5) * uniform(0.85, 1.15) + 0.5) * uniform(0.85, 1.15)).clamp(0, 1)
    to_yiq = x.new_tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    to_rgb = x.new_tensor([[1, 0.956, 0.621], [1, -0.272, -0.647], [1, -1.106, 1.703]])
    y, i, q = torch.einsum('ij,njhw->nihw', to_yiq, x).split(1, 1)
    angle, gain = uniform(-0.4, 0.4) * (torch.rand(n, 1, 1, 1, device=device) < 0.5), uniform(0.7, 1.3)
    i, q = gain * (i * angle.cos() - q * angle.sin()), gain * (i * angle.sin() + q * angle.cos())
    x = torch.einsum('ij,njhw->nihw', to_rgb, torch.cat((y, i, q), 1)).clamp(0, 1)
    if torch.rand(()) < 0.3:
        sigma = float(torch.empty(()).uniform_(0.4, 1.2))
        kernel = torch.exp(-torch.arange(-2., 3., device=device) ** 2 / (2 * sigma ** 2))
        kernel = (kernel / kernel.sum()).expand(3, 1, 1, 5)
        x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode='replicate'), kernel, groups=3)
        x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode='replicate'), kernel.transpose(2, 3), groups=3)
    if torch.rand(()) < 0.3:
        x = (x + 0.03 * float(torch.rand(())) * torch.randn_like(x)).clamp(0, 1)
    return x


def segmentation_loss(logits, label, weight):
    keep = label < CLASSES
    return F.cross_entropy(logits[keep], label[keep], weight=weight), lovasz_softmax(logits[keep], label[keep])


@torch.no_grad()
def evaluate_encoder(encoder, scenes, split, cfg, stride=2):
    encoder.eval()
    score = SurfaceIoU(cfg.device)
    for batch in prefetch(Sequence(scenes, scenes.frames(split)[::stride]), cfg.workers):
        b = {k: v[0] for k, v in to_device(batch, cfg.device).items()}
        with autocast(cfg.device):
            logits = encoder(b['rgb'], b['depth'], b['cam'])[1].float()
        score.update(logits[b['valid']], b['label'][b['valid']], b['xyz'][b['valid']])
    encoder.train()
    return score.result()[0]


def train_encoder(cfg, scenes, stats, path):
    from huggingface_hub import hf_hub_download
    model = System(cfg.dim).encoder
    model.load_segformer(hf_hub_download('nvidia/segformer-b0-finetuned-cityscapes-1024-1024', 'pytorch_model.bin'))
    model.to(cfg.device).train()
    weight = class_weights(stats['classes'])
    pretrained = [p for m in (model.rgb, model.depth, model.gate, model.linear, model.fuse, model.norm) for p in m.parameters()]
    fresh = [p for m in (model.geometry, model.detail, model.mid, model.top, model.decision) for p in m.parameters()]
    optimizer = torch.optim.AdamW([dict(params=pretrained, lr=cfg.lr / 10), dict(params=fresh)], lr=cfg.lr, weight_decay=1e-4)
    schedule = cosine_schedule(optimizer, cfg.encoder_steps, 300)
    log, best, total = Log(path.with_name('encoder.jsonl')), 0., torch.zeros(2, device=cfg.device)
    for step, batch in enumerate(prefetch(Images(scenes, cfg.encoder_steps, cfg.batch, cfg.seed), cfg.workers), 1):
        b = to_device(batch, cfg.device)
        with autocast(cfg.device):
            logits = model(augment(b['rgb']), b['depth'], b['cam'])[1].float()
        ce, lovasz = segmentation_loss(logits[b['valid']], b['label'][b['valid']], weight)
        optimizer.zero_grad()
        (ce + cfg.lovasz * lovasz).backward()
        torch.nn.utils.clip_grad_norm_(pretrained + fresh, 5.)
        optimizer.step()
        schedule.step()
        total += torch.stack((ce.detach(), lovasz.detach()))
        if step % 100 == 0:
            log(encoder=f'{step}/{cfg.encoder_steps}', ce=float(total[0]) / 100, lovasz=float(total[1]) / 100)
            total.zero_()
        if step % 1000 == 0 or step == cfg.encoder_steps:
            miou = evaluate_encoder(model, scenes, 'val', cfg)
            log(encoder=f'{step}/{cfg.encoder_steps}', val_miou=miou)
            if miou >= best:
                best = miou
                torch.save(model.state_dict(), path)


def run_window(model, window, cfg, weight, gen):
    name, times, warm, batch = window
    b = to_device(batch, cfg.device)
    ratio = 1. if torch.rand(()) < 0.5 else math.exp(float(torch.rand(())) * math.log(cfg.min_ratio))
    digital = bool(torch.rand(()) >= cfg.digital_drop)
    state = model.reset(torch.unique(voxel_keys(b['xyz'][b['valid']])))
    parts = [slice(0, warm)] if warm else []
    codes = []
    for part, grad in [(p, False) for p in parts] + [(slice(warm, len(times)), True)]:
        with torch.set_grad_enabled(grad), autocast(cfg.device):
            codes += list(zip(*model.encode({k: b[k][part] for k in ('rgb', 'depth', 'cam')})))
    losses = torch.zeros(4, device=cfg.device)
    for j, (t, (z, y)) in enumerate(zip(times, codes)):
        valid = b['valid'][j]
        with torch.set_grad_enabled(j >= warm):
            state, logits, nll = model(state, name, t, z, y, b['xyz'][j], valid, b['cam'][j], cfg.snr, ratio, gen, digital)
        if j >= warm:
            ce, lovasz = segmentation_loss(logits, b['label'][j][valid], weight)
            losses = losses + torch.stack((ce, lovasz, nll, sigreg(z[valid]))) / (len(times) - warm)
    return losses


@torch.no_grad()
def evaluate(model, scenes, split, snr, ratio, cfg):
    model.eval()
    gen = torch.Generator(cfg.device).manual_seed(cfg.seed + 1)
    score = SurfaceIoU(cfg.device)
    for clip in scenes.clips[split]:
        frames, keys = [(clip['name'], t) for t in range(clip['frames'])], []
        for batch in prefetch(Sequence(scenes, frames, rgb=False), cfg.workers):
            b = to_device(batch, cfg.device)
            keys.append(torch.unique(voxel_keys(b['xyz'][b['valid']])))
        state = model.reset(torch.unique(torch.cat(keys)))
        for (name, t), batch in zip(frames, prefetch(Sequence(scenes, frames), cfg.workers)):
            b = to_device(batch, cfg.device)
            with autocast(cfg.device):
                z, y = model.encode(b)
            valid = b['valid'][0]
            state, logits, _ = model(state, name, t, z[0], y[0], b['xyz'][0], valid, b['cam'][0], snr, ratio, gen)
            score.update(logits, b['label'][0][valid], b['xyz'][0][valid])
    return score.result()


def train(cfg, scenes):
    run = Path(cfg.run_dir) / cfg.dataset
    run.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    stats = label_statistics(scenes, cfg.device, cfg.workers)
    if not (run / 'encoder.pt').exists():
        train_encoder(cfg, scenes, stats, run / 'encoder.pt')

    set_seed(cfg.seed)
    model = System(cfg.dim).to(cfg.device)
    model.encoder.load_state_dict(torch.load(run / 'encoder.pt', map_location=cfg.device, weights_only=True))
    model.encoder.latent.load_state_dict(model.encoder.decision[0].state_dict())
    model.encoder.requires_grad_(False)
    model.encoder.latent.requires_grad_(True)
    model.set_statistics(stats)
    model.train()
    ema = copy.deepcopy(model).requires_grad_(False)
    weight = class_weights(stats['classes'])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    schedule = cosine_schedule(optimizer, cfg.steps, 200)
    gen = torch.Generator(cfg.device).manual_seed(cfg.seed)
    windows = Windows(scenes, cfg.steps * cfg.accumulate, cfg.window, cfg.warmup, cfg.stride, cfg.warmup_stride, cfg.seed)
    log, best, total = Log(run / 'train.jsonl'), 0., torch.zeros(4, device=cfg.device)
    scale = torch.tensor([1., cfg.lovasz, cfg.jepa, cfg.sigreg], device=cfg.device)
    for i, window in enumerate(prefetch(windows, cfg.workers), 1):
        losses = run_window(model, window, cfg, weight, gen)
        ((losses * scale).sum() / cfg.accumulate).backward()
        total += losses.detach()
        if i % cfg.accumulate:
            continue
        torch.nn.utils.clip_grad_norm_(params, 5.)
        optimizer.step()
        optimizer.zero_grad()
        schedule.step()
        step = i // cfg.accumulate
        update_ema(ema, model, step)
        if step % 50 == 0:
            mean = (total / 50 / cfg.accumulate).tolist()
            log(step=f'{step}/{cfg.steps}', **dict(zip(('ce', 'lovasz', 'jepa', 'sigreg'), mean)))
            total.zero_()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            miou, _ = evaluate(ema, scenes, 'val', cfg.snr, 1., cfg)
            log(step=f'{step}/{cfg.steps}', val_miou=miou)
            if miou >= best:
                best = miou
                torch.save(ema.state_dict(), run / 'best.pt')


def test(cfg, scenes):
    run = Path(cfg.run_dir) / cfg.dataset
    model = System(cfg.dim).to(cfg.device)
    model.load_state_dict(torch.load(run / 'best.pt', map_location=cfg.device, weights_only=True))
    points = [(snr, 1.) for snr in cfg.test_snr] + [(cfg.snr, ratio) for ratio in cfg.test_ratio if ratio != 1]
    results = []
    for snr, ratio in points:
        miou, iou = evaluate(model, scenes, 'test', snr, ratio, cfg)
        results.append(dict(snr=snr, ratio=ratio, miou=miou, iou=dict(zip(scenes.classes, iou))))
        print(f'SNR {snr:g} dB  bandwidth ratio {ratio:g}  mIoU {miou:.2f}  ' + '  '.join(f'{k} {v:.1f}' for k, v in zip(scenes.classes, iou)), flush=True)
        (run / 'test.json').write_text(json.dumps(results, indent=1))
