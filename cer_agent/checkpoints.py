"""Frozen Dream-HCM release. Patient features and memory stay outside checkpoint/."""
from pathlib import Path
import json
import os
import shutil
import tempfile

import numpy as np
import torch

from .common import ROOT, digest, read, resolve, sha

DEFAULT_OUTPUT = Path.home() / '.local/share/Dream-HCM/frozen'


def configure(cfg, directory):
    cfg['checkpoints'] = str(resolve(directory))


def seed_bank(output, fold):
    """Populate missing private cache files without overwriting local artifacts."""
    folder = f'fold_{fold}'
    root = ROOT / 'experience_bank' / folder
    memory = Path('seed_42') / folder / 'memory'
    files = [Path('features') / folder / 'train.npz',
             memory / 'bank.npz', memory / 'trials.json', memory / 'metrics.json']
    if not root.is_dir():
        return
    for relative in files:
        target = output / relative
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Publish only complete files, with the completion marker last.
        with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
            with (root / relative.name).open('rb') as source:
                shutil.copyfileobj(source, tmp)
            tmp.flush()
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass


def specification(cfg, fold):
    manifest = read(ROOT / 'configs/checkpoints.json')
    spec = manifest['folds'][f'fold_{fold}']
    return manifest, spec


def weight(cfg, fold):
    return Path(cfg['checkpoints']) / 'CER-agent' / f'fold_{fold}' / 'best.pt'


def load_weights(cfg, fold):
    manifest, spec = specification(cfg, fold)
    root = Path(cfg['checkpoints'])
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
    return paths, states, saved


def inference_features(cfg, fold):
    """Load the fold's cached features without reading the original cohort."""
    path = Path(cfg['experiment']['cache_dir']) / f'fold_{fold}' / 'train.npz'
    with np.load(path, allow_pickle=False) as arrays:
        source_hash = json.loads(str(arrays['metadata']))['source']
        train = {k: arrays[k] for k in arrays.files if k != 'metadata'}
    return train, source_hash


def sources(cfg, fold, frame, splits):
    manifest, _ = specification(cfg, fold)
    if frame.attrs['dataset_sha256'] != manifest['dataset'] or cfg['cohort_checks']['dataset_sha256'] != manifest['dataset']:
        raise ValueError('Unexpected checkpoint cohort')
    paths, states, saved = load_weights(cfg, fold)
    source = dict(fold=fold, release=digest(manifest), dataset=manifest['dataset'],
                  ids={k:v.case_id.tolist() for k,v in splits.items()},
                  labels={k:v.label.astype(int).tolist() for k,v in splits.items()},
                  centers={k:v.center.tolist() for k,v in splits.items()},
                  preprocess=cfg['preprocess'], amp=cfg['train']['amp'])
    return splits, paths, states, saved, source


def bank_identity(cfg, policy, fold, source, features):
    return dict(fold=fold, source=source if isinstance(source, str) else digest(source), features=sha(features),
                enhancement=cfg['experiment']['enhancement'], policy=digest(policy))
