"""Score an unlabeled case with one fitted Dream-HCM fold and verified CER."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from cer_agent import checkpoints, data, experience, pipeline, runner, training
from cer_agent.common import NAMES, digest, read, resolve, sha
from cer_agent.enhancement import NeighborIndex, EnhancedEnvironment
from dream_hcm.data.cohort import read_case
from dream_hcm.fusion_utils import make_pair_loader
from dream_hcm.train_fusion import build_fusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--output', help='Trained study or private cache for released weights')
    parser.add_argument('--checkpoints', type=Path, help='Frozen Dream-HCM module directory')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true', help='Extract TRAIN features and build the fold bank')
    mode.add_argument('--check', action='store_true', help='Verify frozen models and bank offline on CPU')
    mode.add_argument('--case-json', type=Path, help='New case JSON beside LGE and mask')
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.umask(0o077)
    if not args.checkpoints and not args.case_json:
        parser.error('--prepare and --check require --checkpoints')
    output = resolve(args.output or (checkpoints.DEFAULT_OUTPUT if args.checkpoints else 'outputs/cer'))
    fold = args.fold
    directory = output / 'seed_42' / f'fold_{fold}'
    if args.checkpoints:
        cfg, policy, wire = runner.configuration(output)
        checkpoints.configure(cfg, args.checkpoints)
        _, spec = checkpoints.specification(cfg, fold)
        threshold = spec['threshold']
        if not args.prepare:
            checkpoints.seed_bank(output, fold)
        if args.prepare:
            data.prepare(cfg, fold, ('train',), torch.device(cfg['train']['device']))
        if not data.cache_path(cfg, fold, 'train').is_file():
            raise SystemExit('Missing TRAIN features. Run --checkpoints ... --prepare for this fold first.')
        if not args.prepare and not (directory/'memory/metrics.json').is_file():
            raise SystemExit('Missing CER bank. Run --checkpoints ... --prepare for this fold first.')
    else:
        study = read(output/'study.json')
        cfg, policy, wire = study['cfg'], study['policy'], study['qwen']
        if cfg['code_identity'] != runner.code_identity():
            raise ValueError('A matching Dream-HCM C experiment is required')
        lock = read(output/'validation_lock.json')
        if lock['study'] != digest(study) or any(sha(p) != h for p,h in lock['artifacts'].items()):
            raise ValueError('Locked model or validation evidence changed')
        threshold = read(directory/'thresholds.json')['threshold']
    if args.checkpoints and not args.prepare:
        paths, states, saved = checkpoints.load_weights(cfg, fold)
        train, source = checkpoints.inference_features(cfg, fold)
        known_ids = set(train['case_id'])
    else:
        _, paths, states, saved, source = data.sources(cfg, fold)
        train = data.read_cache(cfg, fold, 'train', source)
        known_ids = set().union(*source['ids'].values())
    model,_ = training.restored(cfg,output,fold,train,saved,source)
    bank, marker, raw = runner.memory(cfg,policy,output,fold,train,model,source)
    np.testing.assert_array_equal(bank['case_id'], train['case_id'])
    if args.prepare:
        print(f'Fold {fold} TRAIN bank prepared.')
        return
    if args.check:
        build_fusion(cfg,paths,states,fold,torch.device('cpu'))
        print(f'Fold {fold} weights, tokenizer files, threshold and TRAIN bank verified offline.')
        return
    row = read_case(args.case_json, query=True)
    if row['case_id'] in known_ids:
        raise ValueError('Use a new pseudonym')
    device = torch.device(cfg['train']['device'])
    native, processor = build_fusion(cfg,paths,states,fold,device)
    native.eval()
    tok = AutoTokenizer.from_pretrained(resolve(cfg['model']['text']['pretrained']),local_files_only=True)
    batch = next(iter(make_pair_loader(pd.DataFrame([row]),cfg,processor,NAMES,False,tok)))
    b = {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
    with torch.inference_mode(), torch.autocast(device.type,enabled=device.type=='cuda' and cfg['train']['amp']):
        features = (native.table(b['table']),native.text(b['input_ids'],b['attention_mask']),native.image(b['image']))
    query = {'case_id':np.asarray([row['case_id']])}
    query.update({'h_'+m:h.float().cpu().numpy() for m,(_,h) in zip(NAMES,features)})
    env = EnhancedEnvironment(model,train,query,NeighborIndex(train).lookup(query,policy['feature_k']))
    target = output/'new_cases'/f'fold_{fold}'
    client = dict(qwen=wire,qwen_cache_dir=str(target/'cache'))
    pred = pipeline.predict(client,policy,query,env,bank,experience.Index(train),marker['calibration'],
                            {r['case_id']:r for r in raw['records']},target/'episodes',marker['bank_sha256'])
    score = float(pred.probability.iloc[0])
    print(json.dumps(dict(probability=score,threshold=threshold,prediction=int(score>=threshold),
                          weights=[float(pred['weight_'+m].iloc[0]) for m in NAMES])))


if __name__=='__main__':
    main()
