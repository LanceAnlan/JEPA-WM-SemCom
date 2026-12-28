import io
import json
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils import CLASSES, H, PATCH, W, prefetch, token_points, voxel_labels

RELEASE = 'https://github.com/LanceAnlan/JEPA-WM-SemCom/releases/download/v1.0'
ARCHIVES = dict(uav3=['uav3_train_1', 'uav3_train_2', 'uav3_val', 'uav3_test'], uav5=['uav5_train', 'uav5_val', 'uav5_test'])

V2X_REPO = 'ai4ce-drive/V2X-Sim-2.0'
V2X_ARCHIVES = ['v2.0'] + [f'{k}_front{i}' for k in ('cam', 'dep') for i in range(1, 7)] + ['cam_int', 'cam_int1', 'cam_int2', 'dep_int', 'seg']
V2X_NODES = ['CAM_id_0_0', 'CAM_FRONT_id_1', 'CAM_FRONT_id_2']
V2X_CLASSES = {
    'road': (6, 7), 'sidewalk/terrain': (8, 14, 16, 22), 'building/wall': (1, 11, 15), 'vegetation': (9,), 'vehicle': (10,),
    'pedestrian': (4,), 'fence/guardrail': (2, 17), 'pole/sign/light': (5, 12, 18), 'static/dynamic': (3, 19, 20), 'water': (21,)}
V2X_RANGE = 80.


def prepare(name, data_dir):
    root = Path(data_dir) / name
    if not complete(root):
        root.parent.mkdir(parents=True, exist_ok=True)
        build_v2x(root) if name == 'v2x' else download(name, root.parent)
    return root


def complete(root):
    info = root / 'dataset.json'
    return info.exists() and all((root / c['name'] / 'cameras.npy').exists() for c in json.loads(info.read_text())['clips'])


def download(name, folder):
    for part in ARCHIVES[name]:
        archive = folder / f'{part}.zip'
        if not archive.exists():
            print('downloading', archive.name, flush=True)
            torch.hub.download_url_to_file(f'{RELEASE}/{archive.name}', str(archive))
        print('extracting', archive.name, flush=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)


def rotation(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def v2x_camera(sensor, ego):
    K = np.array(sensor['camera_intrinsic']) * 0.4
    axes = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    flip = np.diag([1, -1, -1])
    pose = rotation(*ego['rotation'])
    R = flip @ pose @ rotation(*sensor['rotation']) @ axes
    t = flip @ (pose @ np.array(sensor['translation']) + np.array(ego['translation']))
    return np.concatenate(([K[0, 0], K[1, 1], K[0, 2], K[1, 2] + 12], R.ravel(), t)).astype(np.float32)


def v2x_images(rgb, depth, tags):
    size, rows = (W, 360), slice(12, 372)
    lut = np.full(256, 255, np.uint8)
    for c, group in enumerate(V2X_CLASSES.values()):
        lut[list(group)] = c
    rgb = np.asarray(Image.open(io.BytesIO(rgb)).convert('RGB').resize(size, Image.BILINEAR))
    depth = np.asarray(Image.fromarray(np.load(io.BytesIO(depth))['arr_0'].astype(np.float32) * 1000).resize(size, Image.NEAREST))
    tags = np.asarray(Image.fromarray(np.load(io.BytesIO(tags))['arr_0']).resize(size, Image.NEAREST))
    seen = (depth > 0.5) & (depth < V2X_RANGE) & (tags != 13)
    out = np.zeros((H, W, 3), np.uint8), np.zeros((H, W), np.uint16), np.full((H, W), 255, np.uint8)
    out[0][rows], out[1][rows], out[2][rows] = np.where(seen[..., None], rgb, 0), np.where(seen, np.round(depth * 100), 0), lut[tags]
    return out


def build_v2x(root):
    from huggingface_hub import HfFileSystem
    fs, members = HfFileSystem(), {}
    for name in V2X_ARCHIVES:
        print('indexing', name, flush=True)
        path = f'datasets/{V2X_REPO}/{name}.zip'
        with fs.open(path, block_size=2 ** 22) as f:
            members.update({m.filename: (path, m.header_offset, m.compress_size, m.compress_type) for m in zipfile.ZipFile(f).infolist()})

    def read(name):
        path, offset, size, method = members.get(name) or members[name.replace('sweeps/', 'dep_int/', 1)]
        raw = fs.cat_file(path, start=offset, end=offset + size + 1024)
        start = 30 + sum(struct.unpack('<HH', raw[26:30]))
        return zlib.decompress(raw[start:start + size], -15) if method else raw[start:start + size]

    table = {k: json.loads(read(f'v2.0/{k}.json')) for k in ('scene', 'sample', 'sample_data', 'calibrated_sensor', 'ego_pose')}
    sensors, poses = ({x['token']: x for x in table[k]} for k in ('calibrated_sensor', 'ego_pose'))
    data, scenes = {}, []
    for x in table['sample_data']:
        if x.get('is_key_frame'):
            data.setdefault(x['sample_token'], {})[x['filename'].split('/')[1]] = x
    for scene in sorted(table['scene'], key=lambda s: int(s['name'].split('_')[1])):
        number = int(scene['name'].split('_')[1])
        split = 'train' if number <= 80 else 'val' if number <= 90 else 'test'
        samples = sorted((s for s in table['sample'] if s['scene_token'] == scene['token']), key=lambda s: s['timestamp'])
        samples = [data[s['token']] for s in samples[::4 if split == 'train' else 2] if all(n in data.get(s['token'], {}) for n in V2X_NODES)]
        scenes.append((dict(name=scene['name'], split=split, frames=len(samples)), samples))

    def write(folder, t, u, sample):
        name = V2X_NODES[u]
        files = [read(sample[name]['filename'])]
        files += [read(sample[name.replace('CAM', k)]['filename'].replace('.png', '.npz')) for k in ('DEP', 'SEG')]
        for kind, ext, image in zip(('rgb', 'depth', 'label'), ('jpg', 'png', 'png'), v2x_images(*files)):
            Image.fromarray(image).save(folder / kind / f'{t:04d}_{u}.{ext}', quality=92)
        return v2x_camera(sensors[sample[name]['calibrated_sensor_token']], poses[sample[name]['ego_pose_token']])

    root.mkdir(parents=True, exist_ok=True)
    (root / 'dataset.json').write_text(json.dumps(dict(name='v2x', nodes=3, classes=list(V2X_CLASSES), clips=[s[0] for s in scenes])))
    with ThreadPoolExecutor(16) as pool:
        for clip, samples in scenes:
            folder = root / clip['name']
            if (folder / 'cameras.npy').exists():
                continue
            for kind in ('rgb', 'depth', 'label'):
                (folder / kind).mkdir(parents=True, exist_ok=True)
            jobs = [pool.submit(write, folder, t, u, s) for t, s in enumerate(samples) for u in range(3)]
            np.save(folder / 'cameras.npy', np.stack([j.result() for j in jobs]).reshape(len(samples), 3, 16))
            print(clip['name'], clip['split'], len(samples), 'frames', flush=True)


class Scenes:
    def __init__(self, root, nodes):
        info = json.loads((root / 'dataset.json').read_text())
        self.root, self.classes = root, info['classes']
        self.nodes = list(range(min(nodes, info['nodes'])))
        self.clips = {s: [c for c in info['clips'] if c['split'] == s] for s in ('train', 'val', 'test')}
        self.cameras = {c['name']: np.load(root / c['name'] / 'cameras.npy') for c in info['clips']}

    def frames(self, split):
        return [(c['name'], t) for c in self.clips[split] for t in range(c['frames'])]

    def images(self, kind, clip, t):
        ext = 'jpg' if kind == 'rgb' else 'png'
        return np.stack([np.asarray(Image.open(self.root / clip / kind / f'{t:04d}_{u}.{ext}')) for u in self.nodes])

    def load(self, frames, rgb=True):
        half = PATCH // 2
        out = dict(depth=[self.images('depth', *f).astype(np.int32) for f in frames],
                   label=[self.images('label', *f)[:, half::PATCH, half::PATCH] for f in frames],
                   cam=[self.cameras[clip][t, self.nodes] for clip, t in frames])
        if rgb:
            out['rgb'] = [self.images('rgb', *f) for f in frames]
        return {k: np.stack(v) for k, v in out.items()}


def to_device(batch, device):
    b = {k: torch.from_numpy(v).to(device) for k, v in batch.items()}
    b['depth'] = b['depth'].float() / 100
    if 'rgb' in b:
        b['rgb'] = b['rgb'].movedim(-1, -3).float() / 255
    depth = b['depth'][..., PATCH // 2::PATCH, PATCH // 2::PATCH].flatten(-2)
    b['valid'] = depth > 0
    b['xyz'] = token_points(depth, b['cam'])
    b['label'] = torch.where(b['valid'], b['label'].flatten(-2).long(), 255)
    return b


class Sequence:
    def __init__(self, scenes, frames, rgb=True):
        self.scenes, self.frames, self.rgb = scenes, frames, rgb

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        return self.scenes.load([self.frames[i]], self.rgb)


class Images:
    def __init__(self, scenes, steps, batch, seed):
        self.scenes, self.steps, self.batch, self.seed = scenes, steps, batch, seed
        self.frames = scenes.frames('train')

    def __len__(self):
        return self.steps

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        batch = self.scenes.load([self.frames[j] for j in rng.integers(len(self.frames), size=self.batch)])
        return {k: v.reshape(-1, *v.shape[2:]) for k, v in batch.items()}


class Windows:
    def __init__(self, scenes, count, length, warmup, stride, warmup_stride, seed):
        self.scenes, self.count, self.length, self.warmup = scenes, count, length, warmup
        self.stride, self.warmup_stride, self.seed = stride, warmup_stride, seed

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        clips = self.scenes.clips['train']
        size = np.array([c['frames'] for c in clips], float)
        clip = clips[rng.choice(len(clips), p=size / size.sum())]
        last = int(rng.integers((self.length - 1) * self.stride, clip['frames']))
        times = [last - self.stride * j for j in reversed(range(self.length))]
        warm = [times[0] - self.warmup_stride * j for j in range(self.warmup, 0, -1)]
        warm = [t for t in warm if t >= 0]
        return clip['name'], warm + times, len(warm), self.scenes.load([(clip['name'], t) for t in warm + times])


class Pairs:
    def __init__(self, scenes, stride):
        frames = {c['name']: c['frames'] for c in scenes.clips['train']}
        self.scenes = scenes
        self.pairs = [[(c, t), (c, t + 1)] for c, t in scenes.frames('train')[::stride] if t + 1 < frames[c]]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.scenes.load(self.pairs[i], rgb=False)


def label_statistics(scenes, device, workers, stride=4):
    path = scenes.root / f'statistics_{len(scenes.nodes)}.pt'
    if path.exists():
        return torch.load(path, map_location=device, weights_only=True)
    print('collecting label statistics', flush=True)
    classes = torch.zeros(CLASSES, device=device)
    context = torch.zeros(CLASSES + 1, CLASSES + 1, CLASSES, dtype=torch.double, device=device)
    kept, total = torch.zeros(CLASSES, device=device), torch.zeros(CLASSES, device=device)
    for batch in prefetch(Pairs(scenes, stride), workers):
        b = to_device(batch, device)
        label = b['label'].clamp(max=CLASSES)
        grid = label[0].view(len(scenes.nodes), H // PATCH, W // PATCH)
        left, up = torch.full_like(grid, CLASSES), torch.full_like(grid, CLASSES)
        left[:, :, 1:], up[:, 1:] = grid[:, :, :-1], grid[:, :-1]
        m = grid < CLASSES
        classes += torch.bincount(grid[m], minlength=CLASSES)
        context.index_put_((left[m], up[m], grid[m]), torch.ones(int(m.sum()), dtype=torch.double, device=device), accumulate=True)
        (k0, _, y0), (k1, _, y1) = (voxel_labels(b['xyz'][j][label[j] < CLASSES], label[j][label[j] < CLASSES]) for j in range(2))
        pos = torch.searchsorted(k1, k0).clamp(max=len(k1) - 1)
        both = k1[pos] == k0
        a, same = y0[both], y0[both] == y1[pos[both]]
        total += torch.bincount(a, minlength=CLASSES)
        kept += torch.bincount(a[same], minlength=CLASSES)
    persistence = torch.where(total > 0, kept / total.clamp_min(1), kept.sum() / total.sum())
    stats = dict(classes=classes, context=context, persistence=persistence)
    torch.save(stats, path)
    return stats


def class_weights(count, power=0.3):
    share = count / count.sum()
    weight = torch.where(count > 0, (share + 1e-6) ** -power, 0.)
    return (weight / (weight * share).sum()).clamp(max=20)
