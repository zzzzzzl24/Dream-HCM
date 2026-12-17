"""Current additive C: training-only screening, feature transforms, and table fitting.

The Qwen system prompts are in nonlinear_search.py.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from dream_hcm.data.table import TablePreprocessor
from dream_hcm.models.table import TableBranch
from cro_agent.training import predict
from dream_hcm.utils import seed_all


def additive_spec(x, kind):
    """Fit feature-only parameters; labels are never used to define a shape."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.unique(x).size < 10:
        raise ValueError('C requires complete continuous fields with >=10 values')
    if kind == 'log' and x.min() < 0:
        raise ValueError('log1p requires nonnegative values')
    if kind not in ('log', 'piecewise', 'rcs'):
        raise ValueError('Unsupported C transformation: ' + kind)
    mean, scale = float(x.mean()), max(float(x.std()), 1e-6)
    knots = np.quantile((x - mean) / scale, [.1, .5, .9]).tolist()
    if kind == 'rcs' and not knots[0] < knots[1] < knots[2]:
        raise ValueError('RCS knots are not distinct')
    return {'kind': kind, 'mean': mean, 'scale': scale, 'knots': knots}


def additive_value(x, spec):
    x = np.asarray(x, dtype=float)
    kind = spec['kind']
    if kind == 'log':
        return np.log1p(np.maximum(x, 0))
    z = (x - spec['mean']) / spec['scale']
    a, b, c = spec['knots']
    if kind == 'piecewise':
        return np.maximum(z - b, 0)
    if kind == 'rcs':
        def truncated(k):
            return (np.maximum(z-k, 0)**3 - np.maximum(z-c, 0)**3)/(c-k)
        return truncated(a) - truncated(b)
    raise ValueError('Unsupported C transformation: ' + str(kind))


def additive_catalog(train, fields, keep_raw):
    """List eligible field/shape pairs without training a predictive model."""
    catalog = {}
    for field in fields:
        fid, name = field['id'], field['name']
        if fid not in keep_raw:
            continue
        x = pd.to_numeric(train[name], errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(x).all() or np.unique(x).size < 10:
            continue
        for kind in ('log', 'piecewise', 'rcs'):
            try:
                additive_spec(x, kind)
            except ValueError:
                continue
            key = fid + '_' + kind
            catalog[key] = {'id': key, 'field': fid, 'name': name, 'kind': kind,
                            'unique': int(np.unique(x).size),
                            'min': round(float(x.min()), 3),
                            'median': round(float(np.median(x)), 3),
                            'max': round(float(x.max()), 3)}
    return catalog


def _absolute_corr(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    value = float(np.corrcoef(x, y)[0, 1])
    return abs(value) if np.isfinite(value) else 0.0


def inspect_additive_candidate(train, candidate, seed):
    """Deterministic statistics tool: three random stratified held-out groups.

    Shape parameters come from the other two groups. This screen does not fit
    the downstream table model; it checks only within-training association.
    """
    x = pd.to_numeric(train[candidate['name']], errors='coerce').to_numpy(dtype=float)
    y = train.label.to_numpy(dtype=int)
    rows = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for split_no, (fit_idx, held_idx) in enumerate(cv.split(x, y)):
        spec = additive_spec(x[fit_idx], candidate['kind'])
        raw = _absolute_corr(x[held_idx], y[held_idx])
        derived = _absolute_corr(additive_value(x[held_idx], spec), y[held_idx])
        rows.append({'group': split_no, 'n': len(held_idx),
                     'positives': int(y[held_idx].sum()),
                     'raw_abs_correlation': raw,
                     'new_abs_correlation': derived,
                     'delta': derived - raw,
                     'nondecreasing': derived >= raw - 1e-12})
    return {'candidate_id': candidate['id'], 'field': candidate['field'],
            'kind': candidate['kind'], 'groups': rows,
            'nondecreasing_groups': sum(row['nondecreasing'] for row in rows),
            'eligible_for_model': sum(row['nondecreasing'] for row in rows) >= 2}


class AdditiveShapeProcessor:
    """Keep every B raw field and append one scalar per selected C expression."""
    def __init__(self, fields, keep_raw, features):
        self.fields = fields
        self.keep_raw = list(keep_raw)
        self.features = [dict(item) for item in features]
        self.names = {field['id']: field['name'] for field in fields}
        self.columns = [self.names[fid] for fid in keep_raw]
        self.prep = None

    def raw(self, frame):
        result = frame[self.columns].apply(pd.to_numeric, errors='coerce').copy()
        for feature in self.features:
            x = pd.to_numeric(frame[self.names[feature['field']]], errors='coerce')
            result[feature['name']] = additive_value(x.to_numpy(dtype=float),
                                                      feature['spec'])
        return result

    def fit(self, frame):
        raw = self.raw(frame)
        self.prep = TablePreprocessor(raw.columns).fit(raw)
        return self

    def transform(self, frame):
        if self.prep is None:
            raise RuntimeError('Fit additive processor first')
        return self.prep.transform(self.raw(frame))

    def state_dict(self):
        return {'version': 'agent1-c-additive-v2', 'fields': self.fields,
                'keep_raw': self.keep_raw, 'features': self.features,
                'preprocessor': self.prep.state_dict()}

    @classmethod
    def from_state_dict(cls, state):
        if state['version'] != 'agent1-c-additive-v2':
            raise ValueError('Unknown additive C processor')
        obj = cls(state['fields'], state['keep_raw'], state['features'])
        obj.prep = TablePreprocessor.from_state_dict(state['preprocessor'])
        return obj


def fit_additive_table(train, valid, fields, keep_raw, features, settings,
                       seed, device_name):
    """One full downstream model fit for one C proposal; best valid epoch wins."""
    processor = AdditiveShapeProcessor(fields, keep_raw, features).fit(train)
    return _fit_with_processor(train, valid, processor, settings, seed, device_name)


def _fit_with_processor(train, valid, processor, settings, seed, device_name):
    seed_all(seed)
    torch.set_num_threads(2)
    device = torch.device(device_name)
    x, xv = processor.transform(train), processor.transform(valid)
    y = train.label.to_numpy(dtype=np.float32)
    model = TableBranch(x.shape[1], **settings['model']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    amp = settings['amp'] and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=settings['batch_size'], shuffle=True, num_workers=0)
    best, best_epoch, stale, history = -float('inf'), 0, 0, []
    best_state = None
    from dream_hcm.metrics import classification_metrics
    for epoch in range(1, settings['epochs']+1):
        model.train()
        total = 0.
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits, _ = model(xb)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()*len(yb)
        scores = predict(model, xv, device, amp)
        metric = classification_metrics(valid.label, scores, .5)
        auc = metric['auroc']
        if auc is None:
            raise ValueError('Validation center has only one outcome class')
        history.append({'epoch':epoch,'train_loss':total/len(train),'valid':metric})
        if auc > best:
            best, best_epoch, stale = auc, epoch, 0
            best_state = {key:value.detach().cpu().clone()
                          for key,value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= settings['patience']:
            break
    model.load_state_dict(best_state)
    return model, processor, best_epoch, history


