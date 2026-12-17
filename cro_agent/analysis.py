"""Versioned Center A feature analysis for Agent1."""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .client import QwenClient


SYSTEM_V3 = """你是心肌肥厚预后预测的表格特征分析Agent。只能使用Center A训练部分的字段摘要、相关性对及候选反馈；30%验证部分只以程序返回的聚合AUC形式出现。其他中心和外部集不可见。不要编造患者资料或性能。
训练字段的auc_strength等于|单变量AUROC-0.5|，取值0到0.5；越接近0，单变量区分能力越弱。它不表示风险方向。低于0.5的原始AUROC也可能包含反向预测信息，绝不能把它直接称为弱信号。top_correlations只列出当前保留字段中|Spearman相关系数|最高的10%字段对，格式为“字段编号-字段编号:相关系数”，如“001-035:+0.934”代表f001与f035。进入前10%不等于高度冗余；判断冗余时须引用具体相关系数，并考虑两个字段的auc_strength。相关性和单变量强度都不能证明字段对多变量模型无用。
每轮只提交一个新方案。若候选没有提高聚合验证AUC，下轮仍从current_best_plan提出不同方案；完成全部设定轮次，不要在搜索中提出save_plan。
B任务：只提出drop_field和reason；每轮只删除current_best_plan中一个原始字段，不恢复字段，至少保留minimum_raw个字段。优先检查强度接近0的字段，或与另一个保留字段高度相关且自身强度较弱的字段。reason中说明具体依据；不要轻率删除有明确临床意义的字段。不得删除avoid_drop_fields中的字段，它们已在当前最优方案下试过；接受新最优方案后限制会重置。
收到无效或重复方案反馈后，修改实际删除的字段。只输出符合JSON schema的对象。"""


def profile(train, fields):
    """Compute train-only strength and all pair correlations for dynamic top-10% views."""
    names = [field['name'] for field in fields]
    numeric = train[names].apply(pd.to_numeric, errors='coerce')
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError('Agent1 v3 expects complete numeric Center A training fields')
    if numeric.nunique().lt(2).any():
        raise ValueError('Agent1 v3 cannot rank constant Center A training fields')
    labels = train.label.to_numpy(dtype=int)
    if len(np.unique(labels)) != 2:
        raise ValueError('Agent1 v3 requires both event classes in Center A training')
    summaries = []
    for field in fields:
        auc = roc_auc_score(labels, numeric[field['name']])
        summaries.append({'id': field['id'], 'name': field['name'],
                          'auc_strength': round(float(abs(auc - 0.5)), 4)})
    corr = numeric.corr(method='spearman').to_numpy()
    pairs = []
    for i in range(len(fields)):
        for j in range(i):
            value = float(corr[j, i])
            if not math.isfinite(value):
                raise ValueError('Nonfinite Center A feature correlation')
            pairs.append((fields[j]['id'], fields[i]['id'], value))
    pairs.sort(key=lambda pair: (-abs(pair[2]), pair[0], pair[1]))
    return {'fields': summaries, 'all_correlations': pairs, 'high_correlations': []}


def compact_profile(full, retained):
    """Keep only current fields and their strongest ceil(10%) correlation pairs."""
    retained = set(retained)
    fields = [field for field in full['fields'] if field['id'] in retained]
    pairs = [pair for pair in full['all_correlations']
             if pair[0] in retained and pair[1] in retained]
    expected = len(fields) * (len(fields) - 1) // 2
    if len(pairs) != expected:
        raise ValueError('Missing current-field correlation pairs')
    count = math.ceil(expected * 0.10)
    top = ['{}-{}:{:+.3f}'.format(left[1:], right[1:], value)
           for left, right, value in pairs[:count]]
    return {'fields': fields, 'top_correlations': top,
            'total_pairs': expected, 'top_fraction': 0.10}


class V3QwenClient(QwenClient):
    def propose(self, payload, seed):
        current = payload['current_best_plan']['keep_raw']
        compact = dict(payload)
        compact['training_profile'] = compact_profile(payload['training_profile'], current)
        # The ordered field list in the compact profile is sufficient for plan normalization.
        compact.pop('all_raw_ids', None)
        return super().propose(compact, seed)


def install(search_split=None):
    """Select the v3 prompt/profile for the configured search split."""
    from . import client, runner
    client.SYSTEM = (SYSTEM_V3.replace('Center A训练部分', '本折训练中心')
                     .replace('30%验证部分', '留出的验证中心')
                     .replace('其他中心和外部集不可见', '验证中心的逐例资料和外部集不可见')
                     if search_split == 'outer_fold' else SYSTEM_V3)
    runner.profile = profile
    runner.QwenClient = V3QwenClient
