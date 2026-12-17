#!/usr/bin/env python
"""CRO entry point. --phase prepare is read-only with respect to baseline/model weights."""
import argparse
import hashlib
import json
import fcntl
from pathlib import Path
import yaml
from dream_hcm.utils import resolve
from cro_agent.runner import Runner, MAX_SEARCH_ROUNDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--phase',choices=['prepare','check-qwen','search'],default='prepare')
    p.add_argument('--folds',type=int,nargs='+',default=list(range(5)))
    args=p.parse_args()
    if not args.folds or len(set(args.folds))!=len(args.folds) or not set(args.folds)<=set(range(5)):p.error('folds must be unique values 0..4')
    cfg=yaml.safe_load(resolve(args.config).read_text())
    if cfg.get('c_search'):
        p.error('The previous C search was removed; use a new design and configuration')
    if cfg.get('analysis_version')=='v3':
        from cro_agent import analysis
        analysis.install(cfg.get('search_split'))
        # Runner includes the resolved config in its immutable run signature.
        cfg['analysis_code_sha256']=hashlib.sha256(Path(analysis.__file__).read_bytes()).hexdigest()
    elif cfg.get('analysis_version') not in (None,'v2'):
        p.error('analysis_version must be v2 or v3')
    if not cfg['worker_devices'] or len(set(cfg['worker_devices']))!=len(cfg['worker_devices']):p.error('worker_devices must be nonempty and unique')
    if not 1<=cfg.get('b_rounds',cfg.get('rounds',3))<=MAX_SEARCH_ROUNDS:
        p.error(f'b_rounds must be 1..{MAX_SEARCH_ROUNDS}')
    if cfg.get('search_split')!='outer_fold' and (len(cfg['confirmation_seeds'])!=2 or len(set([42]+cfg['confirmation_seeds']))!=3):
        p.error('two distinct confirmation seeds required, different from 42')
    if args.phase=='check-qwen':
        from cro_agent import runner as runner_module
        q=cfg['qwen']
        client=runner_module.QwenClient(q['base_url'],q['model'],q['timeout'])
        # Exercise the same structured-output contract as the real search without loading patient data.
        ids=['f%03d' % i for i in range(61)]
        if cfg.get('analysis_version')=='v3':
            fields=[{'id':field,'name':'test_'+field,'auc_strength':0.1} for field in ids]
            profile={'fields':fields,'all_correlations':[(ids[j],ids[i],0.0)
                     for i in range(len(ids)) for j in range(i)],'high_correlations':[]}
        else:
            fields=[{'id':field,'name':'test_'+field,'unit':None,'missing':0.0,
                     'median':1.0,'unique':10,'train_univariate_auroc':0.5} for field in ids]
            profile={'fields':fields,'high_correlations':[],'training_centers':[]}
        for mode in ('B',):
            payload={'mode':mode,'round':0,'budget':1,'minimum_raw':30,
                     'training_profile':profile,'current_best_plan':{'keep_raw':ids,'phenotypes':[]},
                     'all_raw_ids':ids,'current_best_auc':0.5,'feedback':[],
                     'attempt':0,'allow_stop':False}
            answer,_=client.propose(payload,42)
            print(json.dumps({'mode':mode,'action':answer['action'],
                              'candidate_count':len(answer['candidates'])},ensure_ascii=False))
        return
    if args.phase == 'search':
        import torch
        for name in cfg['worker_devices']:
            device=torch.device(name)
            if device.type=='cuda' and (not torch.cuda.is_available() or (device.index or 0)>=torch.cuda.device_count()):
                p.error('Worker GPU unavailable: '+name+'; check CUDA_VISIBLE_DEVICES and worker_devices')
    lock_dir=resolve(cfg['output_dir']);lock_dir.mkdir(parents=True,exist_ok=True)
    lock_file=(lock_dir/'.controller.lock').open('a')
    try:fcntl.flock(lock_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another controller is running in this output directory')
    try:
        if cfg.get('search_split')=='outer_fold':
            saved_splits = None
            for fold in args.folds:
                folder = resolve(cfg['output_dir']) / f'fold_{fold}'
                plan_path = folder / 'search/plans/B.json'
                locked_path = folder / 'search/plans/locked.json'
                split_path = folder / 'search_split.json'
                if (cfg.get('search_only') and args.phase in ('prepare', 'search') and
                        all(path.is_file() for path in (plan_path, locked_path, split_path))):
                    from cro_agent.plans import digest
                    from cro_agent.runner import load_data
                    from dream_hcm.utils import load_config
                    if saved_splits is None:
                        _, saved_splits, _, _ = load_data(
                            load_config(cfg['base_config']), resolve(cfg['baseline_dir']))
                    saved = json.loads(split_path.read_text())
                    locked = json.loads(locked_path.read_text())
                    plan = json.loads(plan_path.read_text())
                    current = saved_splits[fold]
                    if (saved['train_ids'] != current['train'].case_id.tolist() or
                            saved['valid_ids'] != current['valid'].case_id.tolist() or
                            locked['plan_hashes']['B'] != digest(plan)):
                        raise ValueError(f'Saved B fold {fold} differs from current internal data')
                    if args.phase == 'prepare':
                        print(json.dumps({'fold': fold,
                                          'validation_center': cfg.get('search_center',
                                              current['valid'].center.iloc[0]),
                                          'train': len(current['train']),
                                          'valid': len(current['valid']),
                                          'saved_plan': True}, ensure_ascii=False))
                    else:
                        print(f'B fold {fold} already complete; saved plan verified', flush=True)
                    continue
                runner=Runner(dict(cfg,search_fold=fold))
                try:
                    if args.phase=='prepare':
                        print(json.dumps({'fold':fold,'validation_center':runner.search_center,
                                          'train':len(runner.b_fit),'valid':len(runner.b_valid)},ensure_ascii=False))
                    if args.phase=='search':runner.search()

                finally:runner.close()
        else:
            p.error('Use the final outer_fold protocol')
    finally:
        lock_file.close()

if __name__=='__main__':main()
