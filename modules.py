import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from utils import CLASSES, GH, GW, H, W, PATCH, generator, pixel_rays, voxel_centres, voxel_keys

K_MAX = 16
SYMBOLS, PILOTS = 992, 32
RATES = (0.25, 0.5, 0.75, 1., 1.5, 2., 3., 4.)
SNR_GAP = 10 ** 0.15
OUTAGE = 0.1
LEVELS, MIN_ERROR = 8, 1e-3


class Attention(nn.Module):
    def __init__(self, dim, heads, reduction):
        super().__init__()
        self.heads, self.reduction = heads, reduction
        self.q, self.k, self.v, self.proj = (nn.Linear(dim, dim) for _ in range(4))
        if reduction > 1:
            self.reduce, self.norm = nn.Conv2d(dim, dim, reduction, reduction), nn.LayerNorm(dim)

    def forward(self, x, size):
        q = self.q(x)
        if self.reduction > 1:
            x = self.norm(self.reduce(x.transpose(1, 2).unflatten(2, size)).flatten(2).transpose(1, 2))
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, self.k(x), self.v(x)))
        x = (q @ k.transpose(2, 3) * q.shape[-1] ** -0.5).softmax(-1) @ v
        return self.proj(x.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.conv = nn.Conv2d(4 * dim, 4 * dim, 3, padding=1, groups=4 * dim)

    def forward(self, x, size):
        x = self.conv(self.fc1(x).transpose(1, 2).unflatten(2, size)).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(x))


class Block(nn.Module):
    def __init__(self, dim, heads, reduction, drop):
        super().__init__()
        self.drop = drop
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads, reduction)
        self.norm2, self.ffn = nn.LayerNorm(dim), FeedForward(dim)

    def drop_path(self, x):
        if not self.training or not self.drop:
            return x
        keep = torch.rand(len(x), 1, 1, device=x.device) >= self.drop
        return x * keep / (1 - self.drop)

    def forward(self, x, size):
        x = x + self.drop_path(self.attn(self.norm1(x), size))
        return x + self.drop_path(self.ffn(self.norm2(x), size))


class MiT(nn.Module):
    def __init__(self, dims=(32, 64, 160, 256), heads=(1, 2, 5, 8), reductions=(8, 4, 2, 1), depth=2, drop=0.1):
        super().__init__()
        drops = torch.linspace(0, drop, depth * len(dims)).tolist()
        self.embed, self.embed_norm, self.blocks, self.norm = (nn.ModuleList() for _ in range(4))
        for i, dim in enumerate(dims):
            kernel, stride = (7, 4) if i == 0 else (3, 2)
            self.embed.append(nn.Conv2d(dims[i - 1] if i else 3, dim, kernel, stride, kernel // 2))
            self.embed_norm.append(nn.LayerNorm(dim))
            self.blocks.append(nn.ModuleList(Block(dim, heads[i], reductions[i], drops[depth * i + j]) for j in range(depth)))
            self.norm.append(nn.LayerNorm(dim))

    def forward(self, x):
        out = []
        for embed, embed_norm, blocks, norm in zip(self.embed, self.embed_norm, self.blocks, self.norm):
            x = embed(x)
            size = x.shape[-2:]
            x = embed_norm(x.flatten(2).transpose(1, 2))
            for block in blocks:
                x = block(x, size)
            x = norm(x).transpose(1, 2).unflatten(2, size).contiguous()
            out.append(x)
        return out


class InvertedResidual(nn.Module):
    def __init__(self, dim, dilation=1, expansion=3):
        super().__init__()
        h = dim * expansion
        self.body = nn.Sequential(
            nn.Conv2d(dim, h, 1, bias=False), nn.GroupNorm(4, h), nn.GELU(),
            nn.Conv2d(h, h, 3, padding=dilation, dilation=dilation, groups=h, bias=False), nn.GroupNorm(4, h), nn.GELU(),
            nn.Conv2d(h, dim, 1, bias=False), nn.GroupNorm(4, dim))

    def forward(self, x):
        return x + self.body(x)


class Encoder(nn.Module):
    def __init__(self, d, width=64, hidden=256):
        super().__init__()
        dims = (32, 64, 160, 256)
        self.rgb, self.depth = MiT(dims), MiT(dims)
        self.gate = nn.ModuleList(nn.Conv2d(2 * c, c, 1) for c in dims)
        self.linear = nn.ModuleList(nn.Linear(c, hidden) for c in dims)
        self.fuse, self.norm = nn.Conv2d(4 * hidden, hidden, 1, bias=False), nn.BatchNorm2d(hidden)
        self.geometry = nn.Sequential(nn.Conv2d(7, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
        self.detail = nn.Sequential(nn.Conv2d(7, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.GELU(),
                                    nn.Conv2d(16, 16, 1), nn.GELU(), nn.MaxPool2d(2))
        self.mid = nn.Sequential(nn.Conv2d(hidden + 16, width, 1), nn.GroupNorm(4, width), nn.GELU(),
                                 InvertedResidual(width), InvertedResidual(width, 2))
        self.top = nn.Sequential(nn.Conv2d(width + dims[0] + 32, width, 1), nn.GroupNorm(4, width), nn.GELU(), InvertedResidual(width))
        self.latent = nn.Conv2d(width, d, 1)
        self.decision = nn.Sequential(nn.Conv2d(width, d, 1), nn.Conv2d(d, CLASSES, 1))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)
        for g in self.gate:
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)

    def train(self, mode=True):
        super().train(mode)
        self.norm.eval()
        return self

    def load_segformer(self, path):
        names = [('patch_embeddings.', 'embed.'), (r'(embed\.\d)\.proj', r'\1'), (r'embed\.(\d)\.layer_norm', r'embed_norm.\1'),
                 (r'^block\.', 'blocks.'), ('layer_norm_1', 'norm1'), ('layer_norm_2', 'norm2'), ('attention.self.query', 'attn.q'),
                 ('attention.self.key', 'attn.k'), ('attention.self.value', 'attn.v'), ('attention.self.sr', 'attn.reduce'),
                 ('attention.self.layer_norm', 'attn.norm'), ('attention.output.dense', 'attn.proj'), ('mlp.dense', 'ffn.fc'),
                 ('mlp.dwconv.dwconv', 'ffn.conv'), (r'^layer_norm\.', 'norm.')]
        backbone, head = {}, {}
        for key, value in torch.load(path, map_location='cpu', weights_only=True).items():
            if key.startswith('segformer.encoder.'):
                key = key[len('segformer.encoder.'):]
                for old, new in names:
                    key = re.sub(old, new, key)
                backbone[key] = value
            else:
                head[key[len('decode_head.'):]] = value
        self.rgb.load_state_dict(backbone)
        self.depth.load_state_dict(backbone)
        for i, layer in enumerate(self.linear):
            layer.load_state_dict({k: head[f'linear_c.{i}.proj.{k}'] for k in ('weight', 'bias')})
        self.fuse.load_state_dict({'weight': head['linear_fuse.weight']})
        self.norm.load_state_dict({k[len('batch_norm.'):]: v for k, v in head.items() if k.startswith('batch_norm.')})

    def surface(self, depth, cam):
        valid = (depth > 0).float()[:, None]
        offset = (pixel_rays(cam, 1) * depth.flatten(1)[..., None]).transpose(1, 2).unflatten(2, (H, W))
        dx = F.pad(offset[..., 2:] - offset[..., :-2], (1, 1, 0, 0), mode='replicate')
        dy = F.pad(offset[..., 2:, :] - offset[..., :-2, :], (0, 0, 1, 1), mode='replicate')
        normal = F.normalize(torch.cross(dx, dy, dim=1), dim=1, eps=1e-6)
        normal = torch.where(normal[:, 2:] > 0, -normal, normal) * valid
        log_depth = depth.clamp_min(1).log()[:, None] * valid
        z = torch.where(valid > 0, offset[:, 2:] + cam[:, 15, None, None, None], -1e4)
        z = F.avg_pool2d(z, PATCH)
        height = [torch.asinh((F.max_pool2d(z, k, 1, k // 2) - z).clamp(0, 60) / 2) for k in (9, 31)]
        tokens = torch.cat([F.avg_pool2d(normal, PATCH), F.avg_pool2d(log_depth, PATCH) - 4.5, F.avg_pool2d(valid, PATCH), *height], 1)
        log_depth = log_depth - 4.5 * valid
        wide = F.interpolate(height[1], size=(H, W), mode='bilinear', align_corners=False)
        hha = torch.cat([wide - 1, 2 * normal[:, 2:], 2 * log_depth], 1) * valid
        return tokens, torch.cat([normal, log_depth], 1), hha

    def forward(self, rgb, depth, cam):
        rgb = (rgb - self.mean) / self.std * (depth > 0)[:, None]
        tokens, pixels, hha = self.surface(depth, cam)
        tokens = self.geometry(tokens)
        stages = [a + torch.sigmoid(gate(torch.cat((a, b), 1))) * b for a, b, gate in zip(self.rgb(rgb), self.depth(hha), self.gate)]
        size = H // 8, W // 8
        x = [layer(s.flatten(2).transpose(1, 2)).transpose(1, 2).unflatten(2, s.shape[-2:]) for layer, s in zip(self.linear, stages)]
        x = [s if s.shape[-2:] == size else F.interpolate(s, size=size, mode='bilinear', align_corners=False) for s in reversed(x)]
        x = F.relu(self.norm(self.fuse(torch.cat(x, 1))))
        x = self.mid(torch.cat((x, F.avg_pool2d(tokens, 2)), 1))
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.top(torch.cat((x, stages[0], tokens, self.detail(torch.cat((rgb, pixels), 1))), 1))
        return self.latent(x).flatten(2).transpose(1, 2), self.decision(x).flatten(2).transpose(1, 2)


def transmit(x, snr, gen):
    nodes, length = x.shape
    noise = 10 ** (-snr / 10)
    symbols = torch.view_as_complex(F.pad(x.float(), (0, length % 2)).unflatten(1, (-1, 2)).contiguous())
    power = symbols.abs().square().mean(1, keepdim=True).clamp_min(1e-8)
    blocks = math.ceil(symbols.shape[1] / SYMBOLS)
    tx = F.pad(symbols / power.sqrt(), (0, blocks * SYMBOLS - symbols.shape[1])).view(nodes, blocks, SYMBOLS)

    def normal(shape, variance):
        return torch.view_as_complex(torch.randn(*shape, 2, generator=gen, device=x.device) * math.sqrt(variance / 2))
    fading = normal((nodes, blocks, 1), 1.)
    estimate = (fading + normal((nodes, blocks, PILOTS), noise)).mean(-1, keepdim=True)
    rx = (fading * tx + normal(tx.shape, noise)) / estimate * power[..., None].sqrt()
    variance = (noise / estimate.abs().square().clamp_min(1e-12) * power[..., None] / 2).expand(-1, -1, 2 * SYMBOLS)
    return torch.view_as_real(rx).reshape(nodes, -1)[:, :length], variance.reshape(nodes, -1)[:, :length]


def outage_rate(snr):
    capacity = math.log2(1 - 10 ** (snr / 10) * math.log(1 - OUTAGE) / SNR_GAP)
    return max((r for r in RATES if r <= capacity), default=RATES[0])


def orthonormal(x):
    rows = []
    for v in x.unbind(-2):
        for r in rows:
            v = v - (v * r).sum(-1, keepdim=True) * r
        rows.append(F.normalize(v, dim=-1, eps=1e-8))
    return torch.stack(rows, -2)


def measurement_rows(centres, nodes, tokens, gen, lead=2):
    c = centres.detach()
    rank, d = CLASSES - 1, c.shape[1]
    basis = torch.linalg.svd(c - c.mean(0), full_matrices=True)[2]
    task = orthonormal(torch.randn(nodes, tokens, rank - lead, rank - lead, generator=gen, device=c.device)) @ basis[lead:rank]
    rest = orthonormal(torch.randn(nodes, tokens, d - rank, d - rank, generator=gen, device=c.device)) @ basis[rank:]
    return torch.cat((basis[:lead].expand(nodes, tokens, lead, d), task, rest), 2)


def allocate(error, valid, budget, dither, steps=40):
    error, total = error.double(), (K_MAX * valid.sum(1)).clamp(max=budget)

    def rows(log_tau):
        return torch.where(valid, (error / log_tau.exp()[:, None] + dither).floor().clamp(0, K_MAX), 0.)
    low, high = torch.full_like(total, -30., dtype=torch.double), torch.full_like(total, 30., dtype=torch.double)
    for _ in range(steps):
        mid = (low + high) / 2
        over = rows(mid).sum(1) > total
        low, high = torch.where(over, mid, low), torch.where(over, high, mid)
    return rows(high).long()


class DigitalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('bits', torch.zeros(CLASSES + 2, CLASSES + 2, CLASSES))
        self.register_buffer('length', torch.zeros(()))
        index = F.pad(torch.arange(GH * GW).view(GH, GW), (1, 0, 1, 0), value=GH * GW)
        self.register_buffer('near', torch.stack((index[1:, :-1].flatten(), index[:-1, 1:].flatten())), persistent=False)

    def reset(self, device):
        count = torch.full((LEVELS,), 2000., device=device)
        return dict(bits=count * self.length, count=count, load=None, full=None, expected=None)

    def set_context(self, count):
        count = torch.cat((count, count.sum(0, keepdim=True)))
        count = torch.cat((count, count.sum(1, keepdim=True)), 1) + 1
        self.bits.copy_(-(count / count.sum(-1, keepdim=True)).log2())
        self.length.copy_((count * self.bits)[:-1, :-1].sum() / count[:-1, :-1].sum())

    def rate(self, expected, blocks, snr):
        def share(r):
            return min(1., blocks * SYMBOLS * r / max(expected, 1e-6)) if expected is not None else r
        return max(outage_rate(snr), max(RATES, key=lambda r: share(r) * math.exp(-(2 ** r - 1) * SNR_GAP / 10 ** (snr / 10))))

    def forward(self, link, y, valid, prior, level, blocks, snr, gen):
        nodes, tokens = y.shape
        rank = torch.arange(tokens, device=y.device)
        order = torch.where(valid, (LEVELS - 1 - level) * tokens + rank, LEVELS * tokens).argsort(1)
        place = torch.empty_like(order).scatter_(1, order, rank.expand(nodes, -1))
        count = valid.sum(1)
        prior = 0.9 * prior + 0.1 / CLASSES
        length = link['bits'] / link['count']
        nominal = torch.where(valid, length[level], 0.).gather(1, order)
        if link['load'] is None:
            link['load'], link['full'] = torch.zeros(2, nodes, blocks, device=y.device)
        load, full = link['load'], link['full']

        rate = self.rate(link['expected'], blocks, snr)
        capacity = rate * SYMBOLS
        gain = -torch.rand(nodes, blocks, generator=gen, device=y.device).clamp_min(1e-12).log()
        decoded = torch.log2(1 + 10 ** (snr / 10) * gain / SNR_GAP) >= rate

        def near(x):
            return F.pad(x, (0, 1))[:, self.near]
        near_place, near_valid, near_y = near(place), near(valid), near(y)
        start, used = torch.zeros_like(count), torch.where(count > 0, blocks, 0)
        received, spent = torch.zeros_like(valid), torch.zeros(nodes, tokens, device=y.device)
        new_load, new_full = torch.zeros_like(load), torch.zeros_like(full)
        for b in range(blocks):
            active = start < count
            if not active.any():
                break
            known = near(received) | (near_place >= start[:, None, None]) & (near_place < place[:, None])
            left, up = torch.where(near_valid, torch.where(known, near_y, CLASSES + 1), CLASSES).unbind(1)
            q = prior.log2() - self.bits[left, up]
            bits = torch.logsumexp(q * math.log(2), -1) / math.log(2) - q.gather(-1, y[..., None]).squeeze(-1)
            bits = 1.1 * bits.clamp(max=20)
            rest = (rank >= start[:, None]) & (rank < count[:, None])
            size = (rest & (torch.where(rest, bits.gather(1, order), 0.).cumsum(1) <= capacity)).sum(1)

            mean = torch.where(full.sum(1) >= 0.5, load.sum(1) / full.sum(1).clamp_min(1e-6), capacity)
            mean = torch.where(full[:, b] >= 0.5, load[:, b] / full[:, b].clamp_min(1e-6), mean)
            skip = (rest & (torch.where(rest, nominal, 0.).cumsum(1) <= mean[:, None])).sum(1).clamp_min(1)

            ok = decoded[:, b] & active
            block = rest & (rank < (start + size)[:, None]) & ok[:, None]
            new_full[:, b] = ok & (start + size < count)
            new_load[:, b] = torch.where(block, nominal, 0.).sum(1) * new_full[:, b]
            block = torch.zeros_like(valid).scatter(1, order, block)
            received, spent = received | block, torch.where(block, bits, spent)
            start = torch.where(active, torch.minimum(start + torch.where(ok, size, skip), count), start)
            used = torch.where(active & (start >= count), b + 1, used)

        link['load'], link['full'] = 0.9 * load + new_load, 0.9 * full + new_full
        link['bits'] = (0.9 * link['bits']).index_add(0, level[received], spent[received])
        link['count'] = 0.9 * link['count'] + torch.bincount(level[received], minlength=LEVELS)
        length = link['bits'] / link['count']
        link['expected'] = float(torch.where(valid, torch.where(received, spent, length[level]), 0.).sum(1).max())
        return received, int(used.max())


class Grid:
    def __init__(self, keys):
        centre = voxel_centres(keys)
        flat = centre * centre.new_tensor([1., 1., 0.])
        self.keys, self.height = keys, centre[:, 2]
        self.cells = [torch.arange(len(keys), device=keys.device)]
        self.cells += [torch.unique(voxel_keys(centre, s), return_inverse=True)[1] for s in (1., 2., 8.)]
        self.columns = [torch.unique(voxel_keys(flat, s), return_inverse=True)[1] for s in (8., 2.)]

    def locate(self, xyz):
        return torch.searchsorted(self.keys, voxel_keys(xyz)).clamp(max=len(self.keys) - 1)


def mlp(*dims, dropout=0.):
    layers = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        layers += [nn.Linear(a, b), nn.GELU()] + [nn.Dropout(dropout)] * (dropout > 0)
    return nn.Sequential(*layers, nn.Linear(*dims[-2:]))


def inverse_softplus(x):
    return math.log(math.expm1(x))


def log_diagonal(x):
    return x.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6).log()


def mv(a, x):
    return (a @ x[..., None]).squeeze(-1)


def wiener(A, prior, noise):
    return A.mT @ torch.linalg.inv((A * prior[:, None]) @ A.mT + torch.diag_embed(noise))


class WorldModel(nn.Module):
    def __init__(self, d, hidden=96, dropout=0.1, memory=50.):
        super().__init__()
        self.d, self.memory = d, memory
        context, scales = 8 * d + 5, 4
        self.view = mlp(5, 32, d)
        self.shift = mlp(context + 5, 64, 64, d)
        self.spread = mlp(context, 64, d)
        for net, bias in ((self.view, inverse_softplus(0.05)), (self.shift, 0.), (self.spread, inverse_softplus(1.))):
            nn.init.zeros_(net[-1].weight)
            nn.init.constant_(net[-1].bias, bias)
        self.log_drift = nn.Parameter(torch.full((d,), -9.))
        self.within = nn.Parameter(torch.tensor([inverse_softplus(w) for w in (0.05, 0.3, 0.5, 1.)])[:, None].repeat(1, d))
        self.centres = nn.Parameter(0.7 * torch.randn(CLASSES, d))
        self.log_sigma = nn.Parameter(torch.zeros(CLASSES))
        self.log_prior = nn.Parameter(torch.zeros(CLASSES))
        self.confusion = nn.Parameter(2 * torch.eye(CLASSES))
        self.register_buffer('persistence', torch.full((CLASSES,), 0.9))
        self.readout = mlp(context + 2 * d + 4 + scales * CLASSES + 2 * CLASSES + 2, hidden, hidden, CLASSES, dropout=dropout)

    def reset(self, keys):
        grid, d, device = Grid(keys), self.d, keys.device
        n, sizes = len(keys), [int(c.max()) + 1 for c in grid.cells]
        return dict(grid=grid, mean=torch.zeros(n, d, device=device), cov=torch.eye(d, device=device).repeat(n, 1, 1),
                    count=torch.zeros(n, device=device), time=torch.zeros(n, device=device), votes=torch.zeros(n, CLASSES, device=device),
                    prob=torch.full((n, CLASSES), 1 / CLASSES, device=device),
                    info=[torch.zeros(m, d, d, device=device) for m in sizes], vector=[torch.zeros(m, d, device=device) for m in sizes])

    def context(self, state, voxel, cov):
        grid, seen = state['grid'], state['count'] > 0
        out = [state['mean'][voxel], log_diagonal(cov)]
        for cell, info, vector in list(zip(grid.cells, state['info'], state['vector']))[1:]:
            c, index = torch.unique(cell[voxel], return_inverse=True)
            C = torch.linalg.inv(info[c] + torch.eye(self.d, device=cov.device))
            out += [mv(C, vector[c])[index], log_diagonal(C)[index]]
        z, relief = grid.height, []
        for column in grid.columns:
            low = torch.full((len(z),), -1e9, device=z.device).scatter_reduce(0, column[seen], z[seen], 'amax')[column[voxel]]
            high = torch.full((len(z),), 1e9, device=z.device).scatter_reduce(0, column[seen], z[seen], 'amin')[column[voxel]]
            relief.append(torch.asinh(torch.stack((low - z[voxel], low - high), 1).clamp(0, 80) / 2))
        return torch.cat([*out, relief[0], state['count'][voxel].log1p()[:, None] / 4, relief[1]], 1)

    def evidence(self, info, vector):
        a = torch.exp(-2 * self.log_sigma)
        L = torch.linalg.cholesky(info.detach()[:, None] + a[:, None, None] * torch.eye(self.d, device=a.device))
        h = torch.linalg.solve_triangular(L, (vector[:, None] + a[:, None] * self.centres)[..., None], upper=False)
        score = (h.square().sum((-2, -1)) - a * self.centres.square().sum(-1)) / 2 - log_diagonal(L).sum(-1)
        return (score - self.d * self.log_sigma + self.log_prior).log_softmax(-1)

    def forward(self, state, t, voxel, view, A, r, noise, heard, decision, target=None):
        v, index = torch.unique(voxel, return_inverse=True)
        eye = torch.eye(self.d, device=r.device)
        seen, age = (state['count'][v] > 0).float(), t - state['time'][v]
        cov = state['cov'][v] + torch.diag_embed(self.log_drift.exp() * (age * seen)[:, None])
        mean = state['mean'][v]
        context = self.context(state, v, cov)
        cov = torch.where(seen[:, None, None] > 0, cov, torch.diag_embed(F.softplus(self.spread(context)) + 1e-3))
        local = F.softplus(self.view(view)) + 1e-4
        shift = self.shift(torch.cat((context[index], view), 1))
        z_mean, z_cov = mean[index] + shift, cov[index] + torch.diag_embed(local)
        nll = 0.
        if target is not None:
            L = torch.linalg.cholesky(z_cov)
            e = torch.linalg.solve_triangular(L, (target - z_mean)[..., None], upper=False)
            nll = (e.square().sum() / 2 + L.diagonal(dim1=1, dim2=2).log().sum()) / e.numel()

        G = wiener(A, local, noise)
        info = torch.linalg.inv(cov)
        J = info.index_add(0, index, G @ A)
        cov = torch.linalg.inv(J)
        cov = (cov + cov.mT) / 2
        mean = mv(cov, mv(info, mean).index_add(0, index, mv(G, r - mv(A, shift))))
        state = dict(state, info=list(state['info']), vector=list(state['vector']))
        state['mean'] = state['mean'].index_copy(0, v, mean)
        state['cov'] = state['cov'].index_copy(0, v, cov + 1e-4 * eye)
        state['count'] = state['count'].index_add(0, voxel, heard.float())
        for s, cell in enumerate(state['grid'].cells):
            G = wiener(A[heard], local[heard] + F.softplus(self.within[s]) + 1e-3, noise[heard])
            c, i = torch.unique(cell[voxel[heard]], return_inverse=True)
            J = state['info'][s][c].index_add(0, i, G @ A[heard])
            h = state['vector'][s][c].index_add(0, i, mv(G, r[heard]))
            keep = (self.memory / J.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-6)).clamp(max=1)
            state['info'][s] = state['info'][s].index_copy(0, c, J * keep[:, None, None])
            state['vector'][s] = state['vector'][s].index_copy(0, c, h * keep[:, None])

        S = A @ z_cov @ A.mT + torch.diag_embed(noise)
        S_inv, e = torch.linalg.inv(S), r - mv(A, z_mean)
        z = z_mean + mv(z_cov @ A.mT, mv(S_inv, e))
        back = mv(A.mT, e / S.diagonal(dim1=1, dim2=2).clamp_min(1e-6).sqrt())
        surprise = (e * mv(S_inv, e)).sum(1).clamp_min(0).log1p()
        evidence = []
        for cell, info, vector in zip(state['grid'].cells, state['info'], state['vector']):
            c, i = torch.unique(cell[v], return_inverse=True)
            evidence.append(self.evidence(info[c], vector[c])[i])
        votes = state['votes'][v] * self.persistence ** age[:, None]
        total = votes.sum(1, keepdim=True)
        features = [z, self.context(state, v, state['cov'][v])[index], back, view[:, 3:], seen[index, None], surprise[:, None]]
        features += [e[index] for e in evidence] + [decision, torch.cat((votes / (1 + total), total.log1p()), 1)[index]]
        logits = self.readout(torch.cat(features, 1)) + evidence[0][index] + decision[:, :CLASSES] @ self.confusion.T
        with torch.no_grad():
            prob = torch.zeros_like(votes).index_add_(0, index, logits.softmax(1))
            state['prob'] = state['prob'].index_copy(0, v, prob / prob.sum(1, keepdim=True))
            state['votes'] = state['votes'].index_copy(0, v, votes.index_add(0, index, decision[:, :CLASSES]))
            state['time'] = state['time'].index_fill(0, v, t)
        return state, logits, nll


class System(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.encoder, self.digital, self.world = Encoder(d), DigitalLayer(), WorldModel(d)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def set_statistics(self, stats):
        self.digital.set_context(stats['context'])
        self.world.persistence.copy_(stats['persistence'].clamp(1e-4, 1 - 1e-6))

    def reset(self, keys):
        return dict(self.world.reset(keys), link=self.digital.reset(keys.device))

    def encode(self, frames):
        shape = frames['rgb'].shape[:2]
        z, y = self.encoder(*(frames[k].flatten(0, 1) for k in ('rgb', 'depth', 'cam')))
        return z.float().unflatten(0, shape), y.float().argmax(-1).unflatten(0, shape)

    def feedback(self, state):
        cell, seen = state['grid'].cells[2], state['count'] > 0
        error = torch.full((len(cell),), -1., device=cell.device)
        error.scatter_reduce_(0, cell[seen], 1 - state['prob'][seen].amax(1), 'amax')
        error = torch.where(error < 0, 1., error.clamp_min(MIN_ERROR))
        return ((error.log10() / -math.log10(MIN_ERROR) + 1) * (LEVELS - 1)).round().long()[cell]

    def forward(self, state, name, t, z, y, xyz, valid, cam, snr, ratio, gen, digital=True):
        nodes, tokens, d = z.shape
        voxel = state['grid'].locate(xyz)
        level = self.feedback(state)[voxel]
        budget = round(2 * ratio * tokens)
        blocks = math.ceil(budget / 2 / SYMBOLS)
        received = torch.zeros_like(valid)
        if digital:
            link = dict(state['link'])
            received, used = self.digital(link, y, valid, state['prob'][voxel], level, blocks, snr, gen)
            state, budget = dict(state, link=link), min(budget, 2 * (blocks - used) * SYMBOLS)

        shared = generator(z.device, name, t)
        A = measurement_rows(self.world.centres, nodes, tokens, shared)
        rows = allocate(MIN_ERROR ** (1 - level / (LEVELS - 1)), valid, budget, torch.rand(nodes, tokens, generator=shared, device=z.device))
        sent = torch.arange(K_MAX, device=z.device) < rows[..., None]
        slot = torch.arange(budget, device=z.device) < rows.sum(1)[:, None]
        x = torch.zeros(nodes, budget, device=z.device).masked_scatter(slot, mv(A, z)[sent])
        r, noise = torch.zeros(nodes, tokens, K_MAX, device=z.device), torch.ones(nodes, tokens, K_MAX, device=z.device)
        if budget:
            rx, variance = transmit(x, snr, gen)
            r, noise = r.masked_scatter(sent, rx[slot]), noise.masked_scatter(sent, variance[slot].clamp_min(1e-6))

        heard = (sent & (noise < 1e5)).any(-1)
        ray = xyz - cam[:, None, 13:]
        far = ray.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        view = torch.cat((ray / far, far.log() - 4.5, (ray / far)[..., 2:].abs()), -1)
        decision = F.one_hot(y, CLASSES + 1) * received[..., None]
        decision[..., CLASSES] = received
        inputs = [x[valid] for x in (voxel, view, A * sent[..., None], r, noise, heard, decision.float())]
        if torch.is_grad_enabled():
            return checkpoint(self.world, state, t, *inputs, z[valid], use_reentrant=False)
        return self.world(state, t, *inputs)
