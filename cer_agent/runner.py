"""Five original folds: fit on TRAIN/VALID, lock, then evaluate EXTERNAL."""
import argparse
import fcntl
import time
import pandas as pd
import torch
from cer_agent.enhancement import EnhancedEnvironment, NeighborIndex
from cer_agent import experience, pipeline, qwen
from dream_hcm.metrics import select_youden_threshold
from .memory import make_bank
from . import data, training, checkpoints
from .common import ROOT, resolve, read, write_json, sha, digest, scores, code_identity


def configuration(output):
    from dream_hcm.utils import load_config
    cfg = load_config()
    from .common import config
    settings = config()
    cfg['experiment'] = settings['experiment']
    cfg['table_dir'] = 'outputs/cro/encoders'
    cfg['fusion_dir'] = str(ROOT/'outputs/fusion'/'tableC_image_report')
    cfg['experiment']['cache_dir'] = str(output / 'features')
    cfg['experiment']['output_dir'] = str(output)
    cfg['code_identity'] = code_identity()
    policy = settings['policy']
    policy.update({k: cfg['experiment'][k] for k in ('feature_k', 'steps', 'similarity_quantile')})
    wire = settings['qwen']
    from dream_hcm.qwen_service import snapshot
    wire["tokenizer_path"] = str(snapshot(wire["tokenizer_path"]))
    return cfg, policy, wire


def restore(cfg, output, fold):
    _, _, _, saved, source = data.sources(cfg, fold)
    train = data.read_cache(cfg, fold, 'train', source)
    model, selected = training.restored(cfg, output, fold, train, saved, source)
    return train, model, saved, source


def memory(cfg, policy, output, fold, train, model, source):
    directory = output / 'seed_42' / f'fold_{fold}'
    if cfg.get('checkpoints'):
        identity = checkpoints.bank_identity(cfg, policy, fold, source, data.cache_path(cfg, fold, 'train'))
        weight = checkpoints.weight(cfg, fold)
    else:
        identity = dict(study=digest(cfg), fold=fold, seed=42 + fold, source=digest(source))
        weight = training.model_path(output, fold)
    return make_bank(policy, directory, train, model, identity, weight)


def evaluate(cfg, policy, wire, output, fold, part):
    train, model, saved, source = restore(cfg, output, fold)
    query = data.read_cache(cfg, fold, part, source)
    directory = output / 'seed_42' / f'fold_{fold}'
    identity = dict(study=digest(cfg), fold=fold, seed=42 + fold, source=digest(source))
    if set(train['case_id']) & set(query['case_id']):
        raise ValueError('TRAIN/query overlap')
    dest = directory / 'evaluation'
    dest.mkdir(parents=True, exist_ok=True)
    marker_path = dest / f'{part}_complete.json'
    if marker_path.exists():
        marker = read(marker_path)
        if marker['identity'] != identity or any(sha(p) != h for p, h in marker['artifacts'].items()):
            raise ValueError('Completed evaluation changed')
        print('REUSE evaluation', fold, part, flush=True)
        return
    # make_bank validates the selected enhancer hash under this isolated fold.
    bank, marker, raw = memory(cfg, policy, output, fold, train, model, source)
    env = EnhancedEnvironment(model, train, query, NeighborIndex(train).lookup(query, policy['feature_k']))
    client_cfg = dict(qwen=wire, qwen_cache_dir=str(directory / 'qwen_cache'))
    prediction = pipeline.predict(client_cfg, policy, query, env, bank, experience.Index(train), marker['calibration'],
                                  {r['case_id']: r for r in raw['records']}, directory / 'episodes' / part,
                                  digest(dict(identity, part=part, bank=marker['bank_sha256'])))
    if prediction.candidate.tolist() != prediction.auto_candidate.tolist():
        raise ValueError('Qwen decisions differ from fixed Auto rule')
    p = prediction.probability.to_numpy()
    thresholds_path = directory / 'thresholds.json'
    if part == 'valid':
        threshold = float(select_youden_threshold(query['label'], p))
        write_json(thresholds_path, dict(identity=identity, threshold=threshold))
    else:
        selected = read(thresholds_path)
        if selected['identity'] != identity:
            raise ValueError('Threshold provenance differs')
        threshold = selected['threshold']
    frame = pd.DataFrame({k: query[k] for k in ('case_id', 'label', 'center')})
    frame['probability'] = p
    frame['threshold'] = threshold
    frame['prediction'] = (p >= threshold).astype(int)
    path = dest / f'{part}.csv'
    frame.to_csv(path, index=False)
    artifacts = {str(path): sha(path)}
    metrics = scores(query['label'], p, threshold)
    prediction.to_csv(directory / f'{part}_agent_audit.csv', index=False)
    artifacts[str(directory / f'{part}_agent_audit.csv')] = sha(directory / f'{part}_agent_audit.csv')
    artifacts.update({p: sha(p) for p in prediction.audit_file})
    write_json(marker_path, dict(identity=identity, metrics=metrics, artifacts=artifacts))
    print('DONE', fold, part, metrics['auroc'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output')
    parser.add_argument('--checkpoints', help='Evaluate the six released module directories without fitting')
    parser.add_argument('--phase',choices=['fit','bank','infer','all'],default='all')
    args = parser.parse_args()
    if args.checkpoints and args.phase=='fit':
        parser.error('--checkpoints is for frozen evaluation only')
    output = resolve(args.output or (checkpoints.DEFAULT_OUTPUT if args.checkpoints else 'outputs/cer'))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'runner.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, policy, wire = configuration(output)
        if args.checkpoints:
            checkpoints.configure(cfg,args.checkpoints)
        manifest = dict(cfg=cfg, policy=policy, qwen=wire,
                        protocol='Dream-HCM; seed42+fold; original enhancement training; TRAIN-only memory; VALID-only per-model thresholds; all VALID locked before EXTERNAL')
        path = output / 'study.json'
        if path.exists() and read(path) != manifest:
            raise ValueError('Study changed; use a fresh output')
        write_json(path, manifest)
        torch.set_num_threads(1)
        device = torch.device('cuda:0')
        if args.phase in ('fit','all') and not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required')
        for fold in (range(5) if args.phase in ('fit','all') else []):
            print('FROZEN fold' if args.checkpoints else 'TRAIN fold', fold, 'seed', 42 + fold, flush=True)
            if args.checkpoints:
                checkpoints.seed_bank(output, fold)
            data.prepare(cfg, fold, ('train','valid','external'), device)
            if not args.checkpoints:
                training.fit(cfg, output, fold, device)
            torch.cuda.empty_cache()
        if args.phase == 'fit': return
        if args.phase == 'bank':
            for fold in range(5):
                train, model, _, source = restore(cfg,output,fold)
                memory(cfg,policy,output,fold,train,model,source)
            return
        print('All five enhancement models ready; waiting for Qwen readiness', flush=True)
        client = qwen.Client(dict(qwen=wire, qwen_cache_dir=str(output / 'preflight_cache')))
        # Service startup may overlap enhancement fitting; no silent Auto fallback.
        deadline = time.monotonic() + 900
        while True:
            try:
                client.preflight()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(15)
        for fold in range(5):
            evaluate(cfg, policy, wire, output, fold, 'valid')
        locked = {}
        for directory in (output / 'models', output / 'seed_42'):
            for p in directory.rglob('*'):
                if p.is_file():
                    locked[str(p)] = sha(p)
        path = output / 'validation_lock.json'
        if path.exists():
            if read(path)['study'] != digest(manifest):
                raise ValueError('Validation lock belongs to a different study')
            locked = read(path)['artifacts']
        else:
            write_json(path, dict(study=digest(manifest), artifacts=locked))
        for fold in range(5):
            if cfg['code_identity'] != code_identity() or any(sha(p) != h for p, h in locked.items()):
                raise ValueError('Locked validation/model/code changed')
            evaluate(cfg, policy, wire, output, fold, 'external')
        write_json(output / 'complete.json', dict(study=digest(manifest), status='complete'))


if __name__ == '__main__':
    main()
