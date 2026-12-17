#!/usr/bin/env python
"""Additive nonlinear C search after locked B; the external center is never opened here."""
import argparse
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path


import pandas as pd
import torch
import yaml

from cro_agent.nonlinear import (additive_catalog, additive_spec,
                                            fit_additive_table, inspect_additive_candidate)
from dream_hcm.data.cohort import load_case_frame, select_stage, split_fold
from dream_hcm.metrics import classification_metrics, select_youden_threshold
from cro_agent.plans import dictionary, digest, validate
from cro_agent.training import atomic_json, predict
from dream_hcm.utils import load_config, resolve
from cro_agent.train_table import load_table


def ask(qwen, messages, schema, seed):
    body = {'model': qwen['model'], 'messages': messages, 'temperature': .3,
            'max_tokens': 384, 'seed': seed,
            'chat_template_kwargs': {'enable_thinking': False},
            'response_format': {'type': 'json_schema', 'json_schema':
                                {'name': 'agent1_c_additive', 'strict': True,
                                 'schema': schema}}}
    request = urllib.request.Request(
        qwen['base_url'].rstrip('/') + '/chat/completions',
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=qwen['timeout']) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError('Qwen HTTP %d: %s' %
                           (error.code, error.read(4096).decode('utf-8', 'replace'))) from error
    raw = data['choices'][0]['message']['content']
    return json.loads(raw), {'messages': messages, 'response': raw, 'seed': seed}


def choose(qwen, menu, feedback, seed):
    schema = {'type': 'object', 'properties': {
        'candidate_id': {'type': 'string', 'enum': [x['id'] for x in menu]},
        'clinical_hypothesis': {'type': 'string'}},
        'required': ['candidate_id', 'clinical_hypothesis'],
        'additionalProperties': False}
    messages = [
        {'role': 'system', 'content':
         '你是心肌肥厚结局预测的表格专家。只从菜单选一个具有临床解释的非线性候选。'
         '程序保留原始变量，候选只是新增一个变量；log适合压缩高值，piecewise表示阈值后额外变化，'
         'rcs表示平滑非线性。你不能直接看患者行或验证中心，只能请求受限的三组统计工具。'
         '不要猜测统计数值。返回候选ID和简短医学假设。'},
        {'role': 'user', 'content': json.dumps({'candidate_menu': menu,
             'recent_feedback': feedback[-3:]}, ensure_ascii=False)}]
    answer, log = ask(qwen, messages, schema, seed)
    if answer.get('candidate_id') not in {x['id'] for x in menu} or not answer.get('clinical_hypothesis'):
        raise ValueError('Qwen returned invalid candidate choice')
    return answer, log


def review(qwen, hypothesis, stats, seed):
    schema = {'type': 'object', 'properties': {
        'action': {'type': 'string', 'enum': ['evaluate_candidate', 'skip_candidate']},
        'reason': {'type': 'string'}},
        'required': ['action', 'reason'], 'additionalProperties': False}
    messages = [
        {'role': 'system', 'content':
         '统计工具已经计算原变量与新增变量在训练集随机分层三组的留出部分对结局的绝对相关系数。'
         '你只能根据这些聚合统计量和临床假设决定是否请求下游模型评价。'
         '若eligible_for_model为false，必须skip_candidate。'
         '绝对相关系数不能证明因果或跨中心泛化；不要编造指标。'},
        {'role': 'user', 'content': json.dumps({'hypothesis': hypothesis,
             'statistics_tool_result': stats}, ensure_ascii=False)}]
    answer, log = ask(qwen, messages, schema, seed)
    if answer.get('action') not in ('evaluate_candidate', 'skip_candidate'):
        raise ValueError('Qwen returned invalid review action')
    if not stats['eligible_for_model']:
        answer['action'] = 'skip_candidate'
        answer['reason'] = 'Mandatory 2-of-3 association gate failed. ' + answer.get('reason', '')
    return answer, log


def run_fold(cfg, fold):
    source_plan_key = 'source_B_plan_hash'
    baseline_auc_key = 'baseline_B_auroc'
    bcfg = yaml.safe_load(resolve(cfg['b_config']).read_text())
    base = load_config(resolve(bcfg['base_config']))
    frame, columns = load_case_frame(base)
    splits = split_fold(select_stage(frame, 'table'), base, fold)
    train, valid = splits['train'], splits['valid']
    fields = dictionary(columns)
    source = resolve(bcfg['output_dir']) / ('fold_%d' % fold)
    plan_path = source / 'search/plans/B.json'
    plan = validate(json.loads(plan_path.read_text()), fields, minimum=bcfg['minimum_raw'])
    locked = json.loads((source / 'search/plans/locked.json').read_text())
    split_info = json.loads((source / 'search_split.json').read_text())
    if (locked['plan_hashes']['B'] != digest(plan) or plan['phenotypes'] or
            split_info['train_ids'] != train.case_id.tolist() or
            split_info['valid_ids'] != valid.case_id.tolist()):
        raise ValueError('B plan or fold split changed')
    checkpoint_dir = cfg['b_checkpoint_dir']
    b_path = resolve(checkpoint_dir) / ('fold_%d' % fold) / 'table_best.pt'
    device = torch.device(cfg['worker_device'])
    b_model, b_processor, b_state = load_table(b_path, device)
    if ((b_state.get('group') != 'B') or
            b_state.get('plan_hash') != digest(plan) or
            b_state.get('train_case_ids') != train.case_id.tolist() or
            b_state.get('valid_case_ids') != valid.case_id.tolist() or
            b_state.get('seed') != 42 + fold):
        raise ValueError('B checkpoint differs from locked plan or data')
    settings = b_state['settings']
    b_scores = predict(b_model, b_processor.transform(valid), device, settings['amp'])
    b_auc = classification_metrics(valid.label, b_scores, .5)['auroc']
    del b_model, b_processor
    catalog = additive_catalog(train, fields, plan['keep_raw'])
    if not catalog:
        raise ValueError('No eligible complete continuous C variables')
    folder = resolve(cfg['output_dir']) / ('fold_%d' % fold)
    folder.mkdir(parents=True, exist_ok=True)
    progress_path = folder / 'progress.json'
    signature = {'protocol': 'additive-c-v2', 'fold': fold,
                 source_plan_key: digest(plan), 'source_B_checkpoint_sha256':
                 hashlib.sha256(b_path.read_bytes()).hexdigest(),
                 'train_case_ids': train.case_id.tolist(),
                 'valid_case_ids': valid.case_id.tolist(),
                 'rounds': cfg['c_rounds'], 'min_gain': cfg['min_valid_auroc_gain'],
                 'qwen_model': cfg['qwen']['model'],
                 'algorithm_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress['signature'] != signature:
            recorded = dict(progress['signature'])
            current = dict(signature)
            recorded.pop('algorithm_sha256', None)
            current.pop('algorithm_sha256', None)
            final_path = folder / 'C_final.json'
            if (recorded == current and progress['rounds_completed'] == cfg['c_rounds']
                    and final_path.is_file()):
                final = json.loads(final_path.read_text())
                if (final[source_plan_key] == digest(plan) and
                        final['features'] == progress['features'] and
                        final['rounds_completed'] == progress['rounds_completed']):
                    print('fold %d C already complete; archived result verified' % fold,
                          flush=True)
                    return
            raise ValueError('Existing C progress has a different source or configuration')
    else:
        progress = {'signature': signature, 'rounds_completed': 0,
                    'best_auroc': b_auc, 'features': [], 'records': [], 'tried': []}
        atomic_json(progress_path, progress)
    if progress['records'] and abs(progress['records'][0][baseline_auc_key] - b_auc) > 1e-12:
        raise ValueError('B validation AUROC changed since C began')
    for round_no in range(progress['rounds_completed'], cfg['c_rounds']):
        remaining = [item for item in catalog.values() if item['id'] not in progress['tried']]
        if not remaining:
            record = {'round': round_no, 'status': 'catalog_exhausted', 'accepted': False}
            progress['records'].append(record)
            progress['rounds_completed'] = round_no + 1
            atomic_json(progress_path, progress)
            continue
        # Rotate a bounded menu so the 8k-token server context cannot overflow.
        start = (round_no * 17) % len(remaining)
        menu = (remaining[start:] + remaining[:start])[:36]
        feedback = [{'candidate_id': r.get('candidate_id'), 'delta_auroc': r.get('delta_auroc'),
                     'status': r.get('status')} for r in progress['records'][-3:]]
        choice, selection_log = choose(cfg['qwen'], menu, feedback, 10000 + fold * 100 + round_no)
        candidate = catalog[choice['candidate_id']]
        stats = inspect_additive_candidate(train, candidate, 42 + fold)
        decision, review_log = review(cfg['qwen'], choice['clinical_hypothesis'], stats,
                                      20000 + fold * 100 + round_no)
        record = {'round': round_no, 'candidate_id': candidate['id'],
                  'clinical_hypothesis': choice['clinical_hypothesis'],
                  'statistics_tool': stats, 'decision': decision,
                  'selection_log': selection_log, 'review_log': review_log,
                  baseline_auc_key: b_auc, 'accepted': False,
                  'status': 'screen_rejected'}
        if decision['action'] == 'evaluate_candidate' and stats['eligible_for_model']:
            fid = candidate['field']
            x = pd.to_numeric(train[candidate['name']], errors='coerce').to_numpy(dtype=float)
            feature = {'id': candidate['id'], 'field': fid, 'kind': candidate['kind'],
                       'name': 'c_' + candidate['id'],
                       'spec': additive_spec(x, candidate['kind']),
                       'clinical_hypothesis': choice['clinical_hypothesis']}
            proposed = progress['features'] + [feature]
            model, processor, epoch, history = fit_additive_table(
                train, valid, fields, plan['keep_raw'], proposed, settings,
                42 + fold, str(device))
            scores = predict(model, processor.transform(valid), device, settings['amp'])
            auc = classification_metrics(valid.label, scores, .5)['auroc']
            delta = auc - progress['best_auroc']
            record.update({'status': 'model_evaluated', 'valid_auroc': auc,
                           'previous_best_auroc': progress['best_auroc'],
                           'delta_auroc': delta, 'selected_epoch': epoch})
            if delta > cfg['min_valid_auroc_gain']:
                checkpoint_rel = 'checkpoints/round_%02d.pt' % round_no
                checkpoint = folder / checkpoint_rel
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                threshold = select_youden_threshold(valid.label, scores)
                state = {'format': 'agent1-c-additive-v2', 'stage': 'table',
                         'group': 'C', 'fold': fold, 'model':
                         {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                         'processor': processor.state_dict(), 'settings': settings,
                         'seed': 42 + fold, 'epoch': epoch, 'threshold': threshold,
                         source_plan_key: digest(plan), 'features': proposed,
                         'train_case_ids': train.case_id.tolist(),
                         'valid_case_ids': valid.case_id.tolist()}
                temporary = checkpoint.with_suffix('.pt.tmp')
                torch.save(state, temporary)
                temporary.replace(checkpoint)
                atomic_json(folder / ('history_round_%02d.json' % round_no), history)
                record.update({'accepted': True, 'best_checkpoint_path': checkpoint_rel})
                progress['features'] = proposed
                progress['best_auroc'] = auc
                progress['best_checkpoint_path'] = checkpoint_rel
            del model, processor
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        progress['tried'].append(candidate['id'])
        progress['records'].append(record)
        progress['rounds_completed'] = round_no + 1
        atomic_json(progress_path, progress)
        print('fold %d C round %d %s %s delta %s accepted %s' %
              (fold, round_no, candidate['id'], record['status'],
               record.get('delta_auroc'), record['accepted']), flush=True)
    atomic_json(folder / 'C_final.json', {'fold': fold,
                'rounds_completed': progress['rounds_completed'],
                source_plan_key: digest(plan), 'valid_B_auroc': b_auc,
                'valid_C_auroc': progress['best_auroc'],
                'features': progress['features'],
                'best_checkpoint_path': progress.get('best_checkpoint_path')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    args = parser.parse_args()
    cfg = yaml.safe_load(resolve(args.config).read_text())
    if cfg['c_rounds'] != 30 or cfg['min_valid_auroc_gain'] != 0:
        parser.error('This C protocol requires 30 rounds and strictly positive AUROC gain')
    if not args.folds or any(f not in range(5) for f in args.folds):
        parser.error('folds must be 0..4')
    for fold in args.folds:
        run_fold(cfg, fold)


if __name__ == '__main__':
    main()
