"""Historical-cohort audit and independent table-feature searches."""
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from .analysis import profile
from dream_hcm.data.cohort import load_case_frame, select_stage, split_fold
from dream_hcm.train_encoders import validate_checkpoint
from dream_hcm.data.table import TablePreprocessor
from dream_hcm.utils import load_config, resolve
from .plans import dictionary, identity, validate, digest, feature_signature
from .client import QwenClient
from .training import atomic_json, search_worker

MAX_SEARCH_ROUNDS = 60


def load_data(base,baseline):
    """Fit CRO on the same ordered clinical cases as the native encoders."""
    frame, columns = load_case_frame(base, geometry=False)
    table = select_stage(frame, 'table')
    splits, metrics, audit, hashes = [], [], [], {}
    for fold in range(5):
        parts = split_fold(table, base, fold)
        path = baseline / f'fold_{fold}/table_best.pt'
        metric = path.with_name('table_metrics.json')
        state = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(state, base, 'table', fold, columns, parts, False)
        result = json.loads(metric.read_text())
        valid = parts['valid']
        if len(valid) != result['valid']['n'] or int(valid.label.sum()) != result['valid']['positives']:
            raise ValueError('Clinical validation counts changed')
        prep = TablePreprocessor(columns).fit(parts['train'])
        old = TablePreprocessor.from_state_dict(state['table_preprocessor'])
        if not np.array_equal(prep.mean, old.mean) or not np.array_equal(prep.std, old.std):
            raise ValueError('Clinical preprocessing statistics changed')
        for p in (path, metric):
            hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        splits.append({k: v[columns + ['case_id', 'center', 'label']].copy() for k,v in parts.items()})
        metrics.append(result)
        audit.append(dict(fold=fold, counts={k: len(v) for k,v in parts.items()}, mean_std_exact=True))
    return columns, splits, metrics, dict(dataset_sha256=frame.attrs['dataset_sha256'],
                                          baseline_hashes=hashes, audit=audit)


class Runner:

    def __init__(self,cfg):
        self.cfg=cfg;self.search_mode=cfg.get('search_split')
        self.fold=cfg.get('search_fold') if self.search_mode=='outer_fold' else None
        if self.search_mode!='outer_fold' or self.fold not in range(5):
            raise ValueError('outer_fold search requires search_fold=0..4')
        self.root=resolve(cfg['output_dir'])/(f'fold_{self.fold}' if self.fold is not None else '')
        self.baseline=resolve(cfg['baseline_dir'])
        # Never place output files in historical fold directories.
        if self.root==self.baseline or any(self.root==self.baseline/f'fold_{i}' or self.baseline/f'fold_{i}' in self.root.parents for i in range(5)):
            raise ValueError('Agent output must not overwrite historical baseline')
        self.base=load_config(cfg['base_config']);self.columns,self.splits,self.baseline_metrics,self.audit=load_data(self.base,self.baseline)
        self.fields=dictionary(self.columns)
        if not 1<=cfg.get('b_rounds',cfg.get('rounds',3))<=MAX_SEARCH_ROUNDS:
            raise ValueError(f'B search rounds must be 1..{MAX_SEARCH_ROUNDS}')
        if cfg['qwen'].get('revision','unrecorded')=='unrecorded':
            print('NOTE: Qwen revision unrecorded; set qwen.revision for reproducible formal runs.',flush=True)
        self.settings=dict(cfg['training'],model=cfg['model'],max_phenotype_missing=cfg['max_phenotype_missing'])
        self.search_seed=42+self.fold
        self.b_fit,self.b_valid=(self.splits[self.fold][key] for key in ('train','valid'))
        self.search_center=self.base['data']['validation_centers'][self.fold]
        self.search_epoch_selection=cfg['search_epoch_selection']
        if self.search_epoch_selection!='outer_valid':
            raise ValueError('Expected outer_valid selection')
        if self.settings.get('accumulation_steps',1)!=1:raise ValueError('Agent1 supports accumulation_steps=1')
        self.root.mkdir(parents=True,exist_ok=True)
        core = Path(__file__).parent
        code_paths = [core / name for name in
                      ('client.py', 'plans.py', 'runner.py', 'training.py', 'analysis.py', '__main__.py')]
        code_paths += [resolve(path) for path in
                       ('dream_hcm/models/table.py', 'dream_hcm/data/table.py',
                        'dream_hcm/data/cohort.py', 'dream_hcm/metrics.py')]
        code={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths}
        signature=digest({'cfg':cfg,'base':self.base,'audit':self.audit,'fields':self.fields,'code':code})
        manifest=self.root/'run_manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:
            raise ValueError('Code/config/data changed. Use a new output_dir; existing run is immutable.')
        atomic_json(manifest,{'signature':signature,'config':cfg,'base_config':self.base,'data_audit':self.audit,'code':code,
                              'status':'Leave-one-center-out feature selection on internal cases'})
        atomic_json(self.root/'field_dictionary.json',self.fields)
        atomic_json(self.root/'search_split.json',
                    {'fold':self.fold,'seed':self.search_seed,'validation_center':self.search_center,
                     'train_ids':self.b_fit.case_id.tolist(),'valid_ids':self.b_valid.case_id.tolist(),
                     'train_events':int(self.b_fit.label.sum()),'valid_events':int(self.b_valid.label.sum())})
        self.pools=[];self.cursor=0
        self.client=QwenClient(cfg['qwen']['base_url'],cfg['qwen']['model'],cfg['qwen']['timeout'])

    def pool(self):
        if not self.pools:
            self.pools=[ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn')) for _ in self.cfg['worker_devices']]
        return self.pools

    def jobs(self,fn,jobs):
        pools=self.pool();futures=[]
        for job in jobs:
            i=self.cursor%len(pools);self.cursor+=1
            job=dict(job,device=self.cfg['worker_devices'][i]);futures.append(pools[i].submit(fn,job))
        return [f.result() for f in futures]

    def close(self):
        for pool in self.pools:pool.shutdown(wait=True)

    def evaluate(self,plan,seeds):
        jobs=[]
        for seed in seeds:
            split={'center':self.search_center,'r':self.b_fit,'q':self.b_valid}
            split['selection_protocol']='outer-valid-best-auroc-v1'
            split['plan_hash']=digest(plan)
            path=self.root/'search'/'cache'/digest(plan)/f'seed_{seed}'
            jobs.append(dict(split,seed=seed,plan=plan,fields=self.fields,settings=self.settings,path=str(path)))
        results=self.jobs(search_worker,jobs)
        if any(r['status']!='ok' for r in results):return {'status':'rejected','details':results}
        return {'status':'ok','mean_auc':float(np.mean([r['metrics']['auroc'] for r in results])),
                'mean_auprc':float(np.mean([r['metrics']['auprc'] for r in results])),'details':results}

    def search(self):
        """Search the raw-field subset on the configured fold."""
        root = self.root / 'search'
        lock = root / 'plans' / 'locked.json'
        if lock.exists():
            self.check_lock()
            print(self.search_center+' B search already locked', flush=True)
            return
        base = identity(self.fields)
        seeds = [self.search_seed]
        reference = self.evaluate(base, seeds)
        if reference['status'] != 'ok':
            raise RuntimeError(self.search_center+' A reference failed: ' + str(reference))
        summary = profile(self.b_fit, self.fields)
        incumbent, incumbent_result = base, reference
        feedback, seen, avoid_drop_fields = [], {feature_signature(base)}, set()
        directory = root / 'search_B'
        rounds = self.cfg.get('b_rounds', self.cfg.get('rounds', 3))
        records = []
        for round_no in range(rounds):
            accepted = evaluated = False
            for attempt in range(3):
                response_path = directory / f'round_{round_no}_attempt_{attempt}_response.json'
                payload = {
                    'mode': 'B', 'round': round_no, 'budget': 1,
                    'minimum_raw': self.cfg['minimum_raw'],
                    'training_profile': summary, 'current_best_plan': incumbent,
                    'all_raw_ids': [field['id'] for field in self.fields],
                    'current_best_auc': incumbent_result['mean_auc'],
                    'feedback': feedback[-4:], 'attempt': attempt,
                    'allow_stop': False,
                    'avoid_drop_fields': sorted(avoid_drop_fields),
                }
                if response_path.exists():
                    answer = json.loads(response_path.read_text())
                else:
                    answer, dialogue = self.client.propose(payload, self.search_seed + round_no + attempt * 1000)
                    atomic_json(directory / f'round_{round_no}_attempt_{attempt}_dialogue.json', dialogue)
                    atomic_json(response_path, answer)
                item = {'round': round_no, 'attempt': attempt, 'mode': 'B'}
                plan = None
                removed = []
                try:
                    if answer['action'] != 'evaluate_plan' or len(answer['candidates']) != 1:
                        raise ValueError('Submit exactly one B candidate per round')
                    candidate = answer['candidates'][0]
                    plan = validate(candidate['plan'], self.fields, 'B', self.cfg['minimum_raw'])
                    removed = sorted(set(incumbent['keep_raw']) - set(plan['keep_raw']))
                    if len(removed) != 1 or set(plan['keep_raw']) - set(incumbent['keep_raw']):
                        raise ValueError('B must delete exactly one raw field')
                    signature = feature_signature(plan)
                    if signature in seen:
                        raise ValueError('Duplicate feature set; change the deleted field')
                    seen.add(signature)
                    avoid_drop_fields.update(removed)
                    result = self.evaluate(plan, seeds)
                    if result['status'] != 'ok':
                        raise ValueError('Candidate evaluation rejected: ' + str(
                            [row.get('error') for row in result['details'] if row['status'] != 'ok']))
                    evaluated = True
                    delta = result['mean_auc'] - incumbent_result['mean_auc']
                    accepted = delta > 0
                    item.update({'plan': plan, 'reason': candidate.get('reason', ''),
                                 'plan_hash': digest(plan), 'result': result,
                                 'delta_auc': float(delta), 'accepted': accepted})
                    if accepted:
                        incumbent, incumbent_result = plan, result
                        avoid_drop_fields.clear()
                except (ValueError, KeyError, TypeError) as error:
                    item['error'] = str(error)
                feedback_item = {'round': round_no, 'attempt': attempt,
                                 'accepted': accepted, 'removed_fields': removed}
                if 'error' in item:
                    feedback_item['error'] = item['error']
                else:
                    feedback_item.update({'candidate_auc': result['mean_auc'],
                                          'delta_auc': item['delta_auc']})
                feedback.append(feedback_item)
                atomic_json(directory / f'round_{round_no}_attempt_{attempt}_candidate.json', item)
                print(self.search_center, 'B round', round_no, 'attempt', attempt,
                      item.get('delta_auc', item.get('error')), 'accepted', accepted, flush=True)
                if evaluated:
                    break
            records.append({'round': round_no, 'evaluated': evaluated,
                            'accepted': accepted, 'best_auc': incumbent_result['mean_auc'],
                            'best_plan_hash': digest(incumbent)})
            atomic_json(directory / 'search_status.json', {
                'rounds_configured': rounds, 'rounds_completed': len(records),
                'valid_new_candidates': sum(row['evaluated'] for row in records),
                'rounds': records,
            })
        if not any(row['evaluated'] for row in records):
            raise RuntimeError(self.search_center+' B: no valid new candidates evaluated; see search logs')
        plans = {'A': base, 'B': incumbent}
        hashes = {}
        for group, plan in plans.items():
            plan = validate(plan, self.fields, minimum=self.cfg['minimum_raw'])
            atomic_json(root / 'plans' / f'{group}.json', plan)
            hashes[group] = digest(plan)
        protocol = ('outer-fold-B-direct-valid-v1' if getattr(self, 'search_epoch_selection', 'inner_stop_refit')=='outer_valid'
                    else 'outer-fold-B-only-v1' if self.fold is not None else 'centerA-B-only-v1')
        atomic_json(lock, {'plan_hashes': hashes, 'protocol': protocol,
                           'validation_center_used_for_selection':self.fold is not None,
                           'external_not_used_for_selection': True})

    def check_lock(self):
        path=self.root/'search'/'plans';lock=json.loads((path/'locked.json').read_text())
        for group in ('A','B'):
            if digest(json.loads((path/f'{group}.json').read_text()))!=lock['plan_hashes'][group]:raise ValueError('Locked plan modified')
