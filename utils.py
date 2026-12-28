import hashlib
import json
import math
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

H, W, PATCH = 384, 640, 4
GH, GW = H // PATCH, W // PATCH
VOXEL = 0.5
CLASSES = 10
EVAL_CLASSES = 9


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generator(device, *key):
    digest = hashlib.sha256('|'.join(map(str, key)).encode()).hexdigest()
    return torch.Generator(device).manual_seed(int(digest[:15], 16))


def limit_memory(device, share=0.9):
    device = torch.device(device)
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device.index or 0)
        torch.cuda.set_per_process_memory_fraction(share * free / total, device.index or 0)


def autocast(device):
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16)


def prefetch(data, workers):
    with ThreadPoolExecutor(workers) as pool:
        queue = deque()
        for i in range(len(data)):
            queue.append(pool.submit(data.__getitem__, i))
            if len(queue) > workers + 2:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


class Log:
    def __init__(self, path):
        self.path, self.start = path, time.time()
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, **row):
        row['minutes'] = round((time.time() - self.start) / 60, 1)
        print('  '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()), flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')


def split_camera(cam):
    return cam[..., :4], cam[..., 4:13].unflatten(-1, (3, 3)), cam[..., 13:]


def pixel_rays(cam, step):
    k, R, _ = split_camera(cam)
    v, u = torch.meshgrid(torch.arange(step // 2, H, step, device=cam.device), torch.arange(step // 2, W, step, device=cam.device), indexing='ij')
    x = (u.flatten() - k[..., 2:3]) / k[..., 0:1]
    y = (v.flatten() - k[..., 3:4]) / k[..., 1:2]
    return torch.stack((torch.ones_like(x), x, y), -1) @ R.transpose(-1, -2)


def token_points(depth, cam):
    return cam[..., None, 13:] + pixel_rays(cam, PATCH) * depth[..., None]


def voxel_keys(xyz, size=VOXEL):
    q = torch.floor(xyz / size).long() + (1 << 20)
    return (q[..., 0] << 42) | (q[..., 1] << 21) | q[..., 2]


def voxel_centres(keys, size=VOXEL):
    mask = (1 << 21) - 1
    q = torch.stack(((keys >> 42) & mask, (keys >> 21) & mask, keys & mask), -1) - (1 << 20)
    return (q.float() + 0.5) * size


def voxel_labels(xyz, label):
    keys, index = torch.unique(voxel_keys(xyz), return_inverse=True)
    count = torch.bincount(index * CLASSES + label, minlength=len(keys) * CLASSES).view(-1, CLASSES)
    return keys, index, count.argmax(1)


class SurfaceIoU:
    def __init__(self, device):
        self.confusion = torch.zeros(CLASSES, CLASSES, dtype=torch.long, device=device)

    def update(self, logits, label, xyz):
        keep = label < CLASSES
        keys, index, truth = voxel_labels(xyz[keep], label[keep])
        score = torch.zeros(len(keys), CLASSES, dtype=torch.double, device=xyz.device).index_add_(0, index, logits[keep].double())
        self.confusion += torch.bincount(truth * CLASSES + score.argmax(1), minlength=CLASSES ** 2).view(CLASSES, CLASSES)

    def result(self):
        c = self.confusion.double()
        hit, truth = c.diag(), c.sum(1)
        iou = 100 * hit / (truth + c.sum(0) - hit).clamp_min(1)
        return float(iou[:EVAL_CLASSES][truth[:EVAL_CLASSES] > 0].mean()), iou.tolist()


def lovasz_softmax(logits, label):
    prob, losses = logits.float().softmax(-1), []
    for c in range(EVAL_CLASSES):
        target = (label == c).float()
        if not target.any() and not (prob[:, c] > 0.5).any():
            continue
        error, order = (target - prob[:, c]).abs().sort(descending=True)
        target = target[order]
        jaccard = 1 - (target.sum() - target.cumsum(0)) / (target.sum() + (1 - target).cumsum(0)).clamp_min(1e-6)
        losses.append((error * torch.cat((jaccard[:1], jaccard.diff()))).sum())
    return torch.stack(losses).mean() if losses else logits.sum() * 0


def sigreg(z, directions=64, knots=17, samples=8192):
    if len(z) > samples:
        z = z[torch.randint(len(z), (samples,), device=z.device)]
    axis = F.normalize(torch.randn(z.shape[1], directions, device=z.device), dim=0)
    t = torch.linspace(0, 4, knots, device=z.device)
    phase = (z.float() @ axis)[..., None] * t
    window = torch.exp(-t ** 2 / 2)
    gap = (phase.cos().mean(0) - window) ** 2 + phase.sin().mean(0) ** 2
    return (gap * window).sum(-1).mean() * 2 * (t[1] - t[0]) * math.sqrt(len(z)) / 10


def cosine_schedule(optimizer, steps, warmup):
    def scale(s):
        return min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


@torch.no_grad()
def update_ema(ema, model, step, decay=0.999):
    decay = min(decay, (1 + step) / (10 + step))
    for a, b in zip(ema.parameters(), model.parameters()):
        a.lerp_(b, 1 - decay)
    for a, b in zip(ema.buffers(), model.buffers()):
        a.copy_(b)
