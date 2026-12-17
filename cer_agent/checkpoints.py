"""Frozen Dream-HCM release. Patient features and memory stay outside checkpoint/."""
from pathlib import Path

import torch

from .common import ROOT, digest, read, resolve, sha

DEFAULT_OUTPUT = Path.home() / '.local/share/Dream-HCM/frozen'


def configure(cfg, directory):
    cfg['checkpoints'] = str(resolve(directory))


def specification(cfg, fold):
    manifest = read(ROOT / 'configs/checkpoints.json')
    spec = manifest['folds'][f'fold_{fold}']
    if cfg['cohort_checks']['dataset_sha256'] != manifest['dataset']:
        raise ValueError('Released weights require the original study cohort.')
    return manifest, spec


def weight(cfg, fold):
    return Path(cfg['checkpoints']) / 'CER-agent' / f'fold_{fold}' / 'best.pt'


def sources(cfg, fold, frame, splits):
    manifest, spec = specification(cfg, fold)
    root = Path(cfg['checkpoints'])
    if frame.attrs['dataset_sha256'] != manifest['dataset']:
        raise ValueError('Unexpected checkpoint cohort')
    for name, expected in spec['sha256'].items():
        path = root / name
        if sha(path) != expected:
            raise ValueError(f'Checkpoint changed or belongs to another fold: {name}')
    bert = resolve(cfg['model']['text']['pretrained'])
    required = dict(manifest['bert'], **{'pytorch_model.bin': 'd513412d396cecec5f67936ac871b4aaf1178dfb5193776e790fd2b28bba240c'})
    for name, expected in required.items():
        if not (bert / name).is_file() or sha(bert / name) != expected:
            raise ValueError(f'Set DREAM_BERT to the matching BiomedBERT snapshot. Check {name}.')
    folder = f'fold_{fold}'
    paths = dict(table=root/'CRO-agent'/folder/'table_best.pt',
                 text=root/'report'/folder/'text_best.pt',
                 image=root/'image'/folder/'image_best.pt')
    states = {k: torch.load(p, map_location='cpu', weights_only=True) for k,p in paths.items()}
    saved = torch.load(root/'fusion'/folder/'fusion_best.pt', map_location='cpu', weights_only=True)
    source = dict(fold=fold, release=digest(manifest), dataset=manifest['dataset'],
                  ids={k:v.case_id.tolist() for k,v in splits.items()},
                  labels={k:v.label.astype(int).tolist() for k,v in splits.items()},
                  centers={k:v.center.tolist() for k,v in splits.items()},
                  preprocess=cfg['preprocess'], amp=cfg['train']['amp'])
    return splits, paths, states, saved, source


def bank_identity(cfg, policy, fold, source, features):
    return dict(fold=fold, source=digest(source), features=sha(features),
                enhancement=cfg['experiment']['enhancement'], policy=digest(policy))
