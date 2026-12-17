"""Fit CRO-selected B and finalize the C encoder."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch
import yaml

from cro_agent.nonlinear import AdditiveShapeProcessor
from dream_hcm.data.cohort import load_case_frame, select_stage, split_fold
from dream_hcm.metrics import classification_metrics, select_youden_threshold
from dream_hcm.models.table import TableBranch
from cro_agent.plans import dictionary, digest, validate
from cro_agent.training import fit_model, load_clinical_checkpoint, predict
from dream_hcm.utils import sha256, load_config, resolve, write_json

OUTPUT = ROOT / 'outputs/cro/encoders'
C_SEARCH = ROOT / 'outputs/cro/nonlinear'
B_SEARCH = ROOT / 'outputs/cro/selection'
CONFIG = ROOT / 'configs/config.yaml'


def data():
    cfg = load_config(CONFIG)
    frame, columns = load_case_frame(cfg)
    return cfg, frame, columns


def fold_data(frame, cfg, fold):
    return split_fold(select_stage(frame, 'table'), cfg, fold)


def b_plan(columns, splits, fold):
    source = B_SEARCH / ('fold_%d' % fold)
    fields = dictionary(columns)
    plan = validate(json.loads((source / 'search/plans/B.json').read_text()),
                    fields, minimum=30)
    locked = json.loads((source / 'search/plans/locked.json').read_text())
    split_info = json.loads((source / 'search_split.json').read_text())
    if (locked['protocol'] != 'outer-fold-B-direct-valid-v1' or
            locked['plan_hashes']['B'] != digest(plan) or plan['phenotypes'] or
            split_info['train_ids'] != splits['train'].case_id.tolist() or
            split_info['valid_ids'] != splits['valid'].case_id.tolist()):
        raise ValueError('B plan is not the locked direct-validation fold %d plan' % fold)
    return fields, plan, sha256(source / 'search/plans/B.json')


def load_table(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') == 'agent1-table-v1':
        return load_clinical_checkpoint(path, device=str(device))
    if state.get('format') != 'agent1-c-additive-v2':
        raise ValueError('Unknown table checkpoint format at %s' % path)
    processor = AdditiveShapeProcessor.from_state_dict(state['processor'])
    model = TableBranch(len(processor.prep.columns), **state['settings']['model'])
    model.load_state_dict(state['model'], strict=True)
    model.to(device).eval()
    return model, processor, state


def validate_table(path, splits, device):
    model, processor, state = load_table(path, device)
    valid = splits['valid']
    scores = predict(model, processor.transform(valid), device, state['settings']['amp'])
    threshold = select_youden_threshold(valid.label, scores)
    return state, classification_metrics(valid.label, scores, threshold)


def train_b(cfg, frame, columns, fold, device):
    splits = fold_data(frame, cfg, fold)
    fields, plan, plan_sha = b_plan(columns, splits, fold)
    search = yaml.safe_load(resolve('configs/cro_selection.yaml').read_text())
    a_path = resolve(search['baseline_dir']) / f'fold_{fold}/table_best.pt'
    a_state = torch.load(a_path, map_location='cpu', weights_only=True)
    from dream_hcm.train_encoders import validate_checkpoint
    validate_checkpoint(a_state, cfg, 'table', fold, columns, splits, False)
    if a_state['model_seed'] != 42 + fold:
        raise ValueError('Unexpected clinical encoder seed')
    settings = dict(search['training'], model=search['model'],
                    max_phenotype_missing=search['max_phenotype_missing'])
    folder = OUTPUT / 'table_B' / ('fold_%d' % fold)
    checkpoint, metrics_path = folder / 'table_best.pt', folder / 'table_metrics.json'
    if checkpoint.exists() or metrics_path.exists():
        if not (checkpoint.exists() and metrics_path.exists()):
            raise ValueError('Incomplete B fold %d; choose a new output directory' % fold)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (state.get('group') != 'B' or state.get('plan_hash') != digest(plan) or
                state.get('source_plan_sha256') != plan_sha or
                state.get('settings') != settings):
            raise ValueError('Existing B fold %d is incompatible' % fold)
        print('SKIP B fold %d: compatible checkpoint exists' % fold, flush=True)
        return
    model, processor, epoch, history = fit_model(
        splits['train'], splits['valid'], fields, plan, settings,
        42 + fold, str(device))
    valid_scores = predict(model, processor.transform(splits['valid']), device,
                           settings['amp'])
    best = max(row['valid']['auroc'] for row in history)
    if abs(classification_metrics(splits['valid'].label, valid_scores, .5)['auroc'] - best) > 1e-12:
        raise ValueError('B selected weight does not reproduce best valid AUROC')
    threshold = select_youden_threshold(splits['valid'].label, valid_scores)
    state = {'format': 'agent1-table-v1', 'stage': 'table', 'group': 'B',
             'fold': fold, 'selection_protocol': 'outer-valid-best-auroc-v1',
             'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
             'processor': processor.state_dict(), 'settings': settings,
             'seed': 42 + fold, 'epoch': epoch, 'threshold': threshold,
             'plan_hash': digest(plan), 'source_plan_sha256': plan_sha,
             'train_case_ids': splits['train'].case_id.tolist(),
             'valid_case_ids': splits['valid'].case_id.tolist()}
    folder.mkdir(parents=True)
    temporary = checkpoint.with_suffix('.pt.tmp')
    torch.save(state, temporary)
    temporary.replace(checkpoint)
    write_json(metrics_path, dict(fold=fold, selected_epoch=epoch, valid_auroc=best))
    write_json(folder / 'table_history.json', history)


def finalize_c(cfg, frame, columns, fold, device):
    splits = fold_data(frame, cfg, fold)
    _, plan, _ = b_plan(columns, splits, fold)
    b_path = OUTPUT / 'table_B' / ('fold_%d' % fold) / 'table_best.pt'
    _, b_metrics = validate_table(b_path, splits, device)
    c_dir = C_SEARCH / ('fold_%d' % fold)
    final = json.loads((c_dir / 'C_final.json').read_text())
    progress = json.loads((c_dir / 'progress.json').read_text())
    if (final['rounds_completed'] != 30 or progress['rounds_completed'] != 30 or
            final['source_B_plan_hash'] != digest(plan) or
            progress['signature']['source_B_plan_hash'] != digest(plan) or
            abs(final['valid_B_auroc'] - b_metrics['auroc']) > 1e-12 or
            abs(final['valid_C_auroc'] - progress['best_auroc']) > 1e-12):
        raise ValueError('C fold %d is unfinished or differs from new B' % fold)
    accepted = [row for row in progress['records'] if row.get('accepted')]
    if any(row['delta_auroc'] <= 0 for row in accepted):
        raise ValueError('C fold %d accepted a nonpositive AUROC gain' % fold)
    selected = c_dir / final['best_checkpoint_path'] if accepted else b_path
    if accepted and final['best_checkpoint_path'] != accepted[-1]['best_checkpoint_path']:
        raise ValueError('C final checkpoint differs from accepted trajectory')
    if not accepted and (final['best_checkpoint_path'] is not None or final['features']):
        raise ValueError('C no-gain fallback must use unchanged B')
    if accepted and final['features'] != progress['features']:
        raise ValueError('C features differ from search progress')
    state, metrics = validate_table(selected, splits, device)
    if abs(metrics['auroc'] - final['valid_C_auroc']) > 1e-12:
        raise ValueError('C fold %d selected checkpoint does not replay valid AUROC' % fold)
    if accepted and (state.get('format') != 'agent1-c-additive-v2' or
                     state.get('source_B_plan_hash') != digest(plan) or
                     state.get('features') != final['features']):
        raise ValueError('C fold %d checkpoint metadata differs' % fold)
    folder = OUTPUT / 'table_C' / ('fold_%d' % fold)
    checkpoint = folder / 'table_best.pt'
    if checkpoint.exists() or (folder / 'table_metrics.json').exists():
        if (checkpoint.exists() and (folder / 'table_metrics.json').exists()
                and sha256(checkpoint) == sha256(selected)):
            print('SKIP C fold %d: compatible checkpoint exists' % fold, flush=True)
            return
        raise ValueError('Existing C fold %d is incompatible' % fold)
    folder.mkdir(parents=True)
    shutil.copy2(selected, checkpoint)
    write_json(folder / 'table_metrics.json',
               {'group': 'C', 'fold': fold, 'selected_epoch': state['epoch'],
                'source_B_sha256': sha256(b_path),
                'features': final['features'], 'accepted_rounds': len(accepted),
                'valid': metrics})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True,
                        choices=('train-b', 'finalize-c'))
    parser.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not args.folds or any(f not in range(5) for f in args.folds):
        parser.error('folds must be 0..4')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    cfg, frame, columns = data()
    for fold in args.folds:
        if args.phase == 'train-b':
            train_b(cfg, frame, columns, fold, device)
        elif args.phase == 'finalize-c':
            finalize_c(cfg, frame, columns, fold, device)
if __name__ == '__main__':
    main()
