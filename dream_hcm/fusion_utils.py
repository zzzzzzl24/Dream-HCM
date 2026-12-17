"""Shared fusion loading, training and reporting."""
import hashlib
import json


import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dream_hcm.data.cohort import select_stage, split_fold
from dream_hcm.data.dataset import HCMDataset
from dream_hcm.utils import resolve

LEGACY_COLUMNS = "21b7fcffa86f51e0903158e1bf463bff4225b19343c40a2489ed61ec0b590b5d"


def legacy_columns(names):
    return hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest() == LEGACY_COLUMNS


def source_paths(cfg, fold):
    directory = resolve(cfg['branches'])
    paths = {}
    for stage, group in [('text','report'),('image','image')]:
        name = f'fold_{fold}/{stage}_best.pt'
        path = directory / group / name
        if not path.exists():
            path = resolve(cfg['output_dir']) / name
        paths[stage] = path
    return paths


def validate_sources(cfg, frame, columns, fold, names):
    paths = source_paths(cfg, fold)
    states = {name: torch.load(paths[name], map_location='cpu', weights_only=True)
              for name in names}
    for name, state in states.items():
        original = split_fold(select_stage(frame, name), cfg, fold)
        expected = {part: data.case_id.tolist() for part, data in original.items()}
        if (state.get('stage') != name or state.get('fold') != fold or
                state.get('feature_columns') != columns or
                state.get('split_ids') != expected or state.get('smoke') or
                state.get('config', {}).get('model', {}).get(name) != cfg['model'][name]):
            raise ValueError('%s fold %d checkpoint is incompatible' % (name, fold))
        if state['config']['data'] != cfg['data']:
            raise ValueError('Encoder dataset settings changed')
    return paths, states


def pair_splits(frame, cfg, names, fold):
    mask = frame[['has_' + name for name in names]].all(axis=1)
    return split_fold(frame.loc[mask].reset_index(drop=True), cfg, fold)


def make_pair_loader(frame, cfg, processor, names, training, tokenizer):
    stage = 'image' if 'image' in names else 'table'
    dataset = HCMDataset(frame, cfg, processor if stage == 'table' else None,
                         stage, tokenizer if 'text' in names else None,
                         cfg['model']['text']['max_length'], cfg['model']['text']['max_chunks'],
                         training=training)
    if 'table' in names and stage != 'table':
        dataset.tables = processor.transform(dataset.frame)
    return DataLoader(dataset, batch_size=cfg['train']['stages']['fusion']['batch_size'],
                      shuffle=training, num_workers=cfg['train']['workers'],
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(cfg['seed'] + int(training)))


def run_epoch(model, loader, device, names, optimizer=None, amp=True, accumulation=1):
    training = optimizer is not None
    model.train(training)
    mixed = amp and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=mixed) if training else None
    if training:
        optimizer.zero_grad(set_to_none=True)
    records, total_loss, total = [], 0.0, 0
    for step, cpu_batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                 for k, v in cpu_batch.items()}
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=mixed):
                logits, weights = model(batch)
                loss = F.binary_cross_entropy_with_logits(logits, batch['label'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite fusion loss')
            if training:
                remaining = len(loader) - step // accumulation * accumulation
                divisor = min(accumulation, remaining)
                scaler.scale(loss / divisor).backward()
                if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
        probabilities = logits.detach().float().sigmoid().cpu().tolist()
        router_weights = weights.detach().float().cpu().tolist()
        for i, probability in enumerate(probabilities):
            row = {'case_id': cpu_batch['case_id'][i], 'center': cpu_batch['center'][i],
                   'label': int(cpu_batch['label'][i]), 'probability': probability}
            row.update({'weight_' + name: router_weights[i][j]
                        for j, name in enumerate(names)})
            records.append(row)
        total_loss += float(loss.detach()) * len(probabilities)
        total += len(probabilities)
    return total_loss / total, pd.DataFrame(records)
