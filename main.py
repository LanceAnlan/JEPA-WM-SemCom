import argparse

import torch

from dataset import Scenes, prepare
from train import test, train
from utils import limit_memory

CONFIG = dict(
    mode='train',              # train | test
    dataset='uav5',            # uav3 | uav5 | v2x
    nodes=3,                   # number of cooperating nodes
    data_dir='data',
    run_dir='runs',
    device='cuda' if torch.cuda.is_available() else 'cpu',
    workers=8,
    seed=0,

    dim=16,                    # latent dimension
    snr=10.,                   # training SNR (dB)
    min_ratio=1 / 16,          # lowest bandwidth ratio in training
    digital_drop=0.3,          # share of analog-only windows
    window=4,                  # frames with loss
    warmup=8,                  # frames before the loss
    encoder_steps=4000,
    batch=4,
    accumulate=2,
    lr=1e-3,
    lovasz=0.5,
    jepa=1.,
    sigreg=1.,
    eval_every=500,

    test_snr=[-5., 0., 5., 10., 15., 20.],
    test_ratio=[1., 1 / 2, 1 / 4, 1 / 8, 1 / 16],
)

SCHEDULE = dict(
    uav3=dict(steps=3000, stride=2, warmup_stride=8),
    uav5=dict(steps=3000, stride=2, warmup_stride=8),
    v2x=dict(steps=1500, stride=1, warmup_stride=2),
)

CHOICES = dict(mode=('train', 'test'), dataset=tuple(SCHEDULE))


def parse():
    parser = argparse.ArgumentParser()
    for key, value in CONFIG.items():
        if isinstance(value, list):
            parser.add_argument(f'--{key}', type=float, nargs='+', default=value)
        else:
            parser.add_argument(f'--{key}', type=type(value), default=value, choices=CHOICES.get(key))
    for key in ('steps', 'stride', 'warmup_stride'):
        parser.add_argument(f'--{key}', type=int)
    cfg = parser.parse_args()
    for key, value in SCHEDULE[cfg.dataset].items():
        if getattr(cfg, key) is None:
            setattr(cfg, key, value)
    return cfg


def main():
    cfg = parse()
    limit_memory(cfg.device)
    scenes = Scenes(prepare(cfg.dataset, cfg.data_dir), cfg.nodes)
    if cfg.mode == 'train':
        train(cfg, scenes)
    test(cfg, scenes)


if __name__ == '__main__':
    main()
