"""Train the final Dream-HCM fusion head."""
import argparse
import gc
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch
from transformers import AutoTokenizer

from dream_hcm.data.cohort import load_case_frame
from dream_hcm.metrics import classification_metrics, select_youden_threshold
from dream_hcm.models import build_model
from dream_hcm.models.fusion import FrozenFusion
from cro_agent.plans import digest
from dream_hcm.utils import sha256, load_config, resolve, seed_all, write_json
from dream_hcm.fusion_utils import (
    legacy_columns, make_pair_loader, pair_splits,
    run_epoch, validate_sources,
)
from cro_agent.train_table import OUTPUT as TABLE_BC_OUTPUT, b_plan, fold_data, load_table

NAMES = ('table', 'text', 'image')
GROUP = 'tableC_image_report'


def group_sources(cfg, frame, columns, fold):
    paths, states = validate_sources(cfg, frame, columns, fold,
                                     ('text', 'image'))
    path = TABLE_BC_OUTPUT / 'table_C' / ('fold_%d' % fold) / 'table_best.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    table_splits = fold_data(frame, cfg, fold)
    _, plan, _ = b_plan(columns, table_splits, fold)
    if (state.get('train_case_ids') != table_splits['train'].case_id.tolist() or
            state.get('valid_case_ids') != table_splits['valid'].case_id.tolist() or
            state.get('settings', {}).get('model') != cfg['model']['table']):
        raise ValueError('Table %s fold %d differs from the internal training cohort' %
                         ('C', fold))
    if state.get('format') == 'agent1-c-additive-v2':
        if state.get('source_B_plan_hash') != digest(plan):
            raise ValueError('Table C fold %d does not start from locked B' % fold)
    elif (state.get('format') != 'agent1-table-v1' or
          state.get('plan_hash') != digest(plan)):
        raise ValueError('Table C fold %d is not C or unchanged B' % fold)
    paths['table'], states['table'] = path, state
    return paths, states


def build_fusion(cfg, paths, states, fold, device):
    table, processor, _ = load_table(paths['table'], torch.device('cpu'))
    # Old processors store display names. Translate only a verified ordered schema.
    from dream_hcm.data.cohort import feature_names
    names = [f['name'] for f in processor.fields]
    if names != list(feature_names()):
        if not legacy_columns(names):
            raise ValueError('Unknown clinical checkpoint field order')
        mapping = dict(zip(names, feature_names()))
        processor.fields = [dict(f, name=mapping[f['name']]) for f in processor.fields]
        if hasattr(processor, 'names'):
            processor.names = {f['id']: f['name'] for f in processor.fields}
            processor.columns = [processor.names[key] for key in processor.keep_raw]
            processor.prep.columns = [mapping.get(key, key) for key in processor.prep.columns]
    text = build_model('text', cfg, 61)
    image = build_model('image', cfg, 61)
    text.load_state_dict(states['text']['model'], strict=True)
    image_state = states['image']['model']
    image.load_state_dict(image_state, strict=True)
    # Match the historical three-modal fusion initialization protocol.
    seed_all(cfg['seed'] + fold)
    model = FrozenFusion(table, text, image,
                         fusion_dim=cfg['model']['fusion']['hidden_dim'],
                         temperature=cfg['model']['fusion']['temperature']).to(device)
    return model, processor


def train_one(cfg, frame, columns, fold, output):
    splits = pair_splits(frame, cfg, NAMES, fold)
    paths, states = group_sources(cfg, frame, columns, fold)
    group = GROUP
    directory = output / group / ('fold_%d' % fold)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'fusion_best.pt'
    metrics_path = directory / 'fusion_metrics.json'
    signature = {'fold': fold, 'group': group,
                 'source_sha256': {name: sha256(paths[name]) for name in NAMES},
                 'dataset_sha256': frame.attrs['dataset_sha256'],
                 'splits': {part: data.case_id.tolist() for part, data in splits.items()},
                 'fusion_settings': cfg['train']['stages']['fusion'],
                 'fusion_model': cfg['model']['fusion'],
                 'weight_decay': cfg['train']['weight_decay'], 'amp': cfg['train']['amp']}
    if checkpoint.exists() or metrics_path.exists():
        if not (checkpoint.exists() and metrics_path.exists()):
            raise ValueError('Incomplete previous run at %s; use a fresh output directory' % directory)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('signature') != signature:
            raise ValueError('Existing checkpoint differs at %s' % checkpoint)
        print('SKIP fold %d: compatible result exists' % fold, flush=True)
        return json.loads(metrics_path.read_text())
    device = torch.device(cfg['train']['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run on the GPU server')
    seed_all(cfg['seed'] + fold)
    model, processor = build_fusion(cfg, paths, states, fold, device)
    tokenizer = AutoTokenizer.from_pretrained(resolve(cfg['model']['text']['pretrained']),
                                              local_files_only=True)
    loaders = {part: make_pair_loader(data, cfg, processor, NAMES,
                                      part == 'train', tokenizer)
               for part, data in splits.items() if part != 'external'}
    settings = cfg['train']['stages']['fusion']
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=settings['lr'], weight_decay=cfg['train']['weight_decay'])
    best_auc, stale, history = -math.inf, 0, []
    print('trimodal fold %d counts %s' % (fold,
          {k: (len(v), int(v.label.sum())) for k, v in splits.items()}), flush=True)
    for epoch in range(1, settings['epochs'] + 1):
        train_loss, _ = run_epoch(model, loaders['train'], device, NAMES, optimizer,
                                  cfg['train']['amp'], settings['accumulation_steps'])
        valid_loss, valid_pred = run_epoch(model, loaders['valid'], device, NAMES,
                                           amp=cfg['train']['amp'])
        threshold = select_youden_threshold(valid_pred.label, valid_pred.probability)
        valid_metrics = classification_metrics(valid_pred.label, valid_pred.probability,
                                               threshold)
        auc = valid_metrics['auroc']
        if auc is None or not math.isfinite(auc):
            raise ValueError('Undefined validation AUROC')
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'valid_loss': valid_loss, 'valid': valid_metrics})
        print('trimodal fold %d epoch %d valid AUROC %.4f' % (fold, epoch, auc), flush=True)
        if auc > best_auc:
            best_auc, stale = auc, 0
            trainable = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                         if not k.startswith(('table.', 'text.', 'image.'))}
            torch.save({'format': 'trimodal-emoe-checkpoint-tableC-v1',
                        'signature': signature, 'trainable_model': trainable,
                        'epoch': epoch, 'threshold': threshold,
                        'best_valid_auroc': auc}, checkpoint)
        else:
            stale += 1
            if stale >= settings['patience']:
                break
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(saved['trainable_model'], strict=False)
    if unexpected or any(not k.startswith(('table.', 'text.', 'image.')) for k in missing):
        raise ValueError('Saved fusion parameters are incompatible')
    results = {'group': group, 'fold': fold, 'best_epoch': saved['epoch'],
               'base_seed': cfg['seed'], 'fold_seed': cfg['seed'] + fold,
               'best_valid_auroc': saved['best_valid_auroc'],
               'source_sha256': signature['source_sha256']}
    write_json(metrics_path, results)
    write_json(directory / 'fusion_history.json', history)
    del model, optimizer, loaders, states
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    args = parser.parse_args()
    cfg = load_config()
    frame, columns = load_case_frame(cfg)
    for fold in args.folds:
        train_one(cfg, frame, columns, fold, ROOT/'outputs/fusion')


if __name__ == '__main__':
    main()
