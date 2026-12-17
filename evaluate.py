"""Five-fold matched-cohort evaluation."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from dream_hcm.data.cohort import load_case_frame, select_stage, split_fold
from dream_hcm.utils import load_config, resolve
from cer_agent.common import scores

TIED_TOL = 1e-8

def harrell(event,time,risk,tied_tol=TIED_TOL):
    event=np.asarray(event,dtype=bool);time=np.asarray(time,dtype=float);risk=np.asarray(risk,dtype=float)
    assert event.shape==time.shape==risk.shape and event.ndim==1
    assert np.isfinite(time).all() and np.isfinite(risk).all() and (time>=0).all()
    # An observed event is comparable to a later event/censoring, or to a
    # censoring at exactly the same observed time; event/event time ties excluded.
    comparable=event[:,None]&((time[:,None]<time[None,:])|
                             ((time[:,None]==time[None,:])&(~event[None,:])))
    diff=(risk[:,None]-risk[None,:])[comparable]
    denominator=len(diff)
    if denominator==0:
        raise ValueError('No comparable survival pairs')
    tied=int((np.abs(diff)<=tied_tol).sum())
    concordant=int((diff>tied_tol).sum())
    discordant=int((diff<-tied_tol).sum())
    assert concordant+discordant+tied==denominator
    tied_time=int((comparable&(time[:,None]==time[None,:])).sum())
    return dict(cindex=(concordant+.5*tied)/denominator,comparable_pairs=denominator,
                concordant_pairs=concordant,discordant_pairs=discordant,tied_risk_pairs=tied,tied_time_pairs=tied_time)


def scalar_oracle(event,time,risk):
    numerator=denominator=0
    for i in range(len(time)):
        for j in range(i+1,len(time)):
            if time[i]==time[j]:
                if bool(event[i])==bool(event[j]):continue
                a,b=(i,j) if event[i] else (j,i)
            elif time[i]<time[j]:
                if not event[i]:continue
                a,b=i,j
            else:
                if not event[j]:continue
                a,b=j,i
            denominator+=1
            d=risk[a]-risk[b]
            numerator+=.5 if abs(d)<=TIED_TOL else int(d>0)
    return numerator/denominator if denominator else np.nan


def verify_metric():
    assert harrell([1,1,1],[1,2,3],[3,2,1])['cindex']==1
    assert harrell([1,1,1],[1,2,3],[1,2,3])['cindex']==0
    assert harrell([1,1,0],[0,1,2],[1,1,1])['cindex']==.5
    assert harrell([0,1,0],[1,2,3],[99,3,1])['cindex']==1
    assert harrell([1,0,1],[1,1,2],[3,2,1])['comparable_pairs']==2
    rng=np.random.default_rng(42)
    for _ in range(100):
        e=rng.integers(0,2,size=20).astype(bool);t=rng.integers(0,8,size=20);r=rng.integers(0,6,size=20)/10
        expected=scalar_oracle(e,t,r)
        if np.isfinite(expected):np.testing.assert_allclose(harrell(e,t,r)['cindex'],expected,atol=1e-14)
    # With event times all 1 and censoring all 2, C-index equals binary AUROC.
    y=np.array([1,1,1,0,0,0]);r=np.array([.2,.7,.7,.1,.7,.9])
    np.testing.assert_allclose(harrell(y,np.where(y==1,1,2),r)['cindex'],roc_auc_score(y,r),atol=1e-14)


METRICS = ['auroc','auprc','sensitivity','specificity','accuracy','balanced_accuracy','brier','cindex']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,help='CER output directory with seed_42/')
    parser.add_argument('--out', type=Path, default=Path('outputs/metrics'))
    args = parser.parse_args()
    verify_metric()
    cfg = load_config()
    frame, _ = load_case_frame(cfg, geometry=False)
    matched = select_stage(frame, 'fusion')
    times = frame.set_index('case_id').rename(columns={'label': 'event'})
    rows, valid_ids, external_ids = [], set(), None
    for fold in range(5):
        expected = split_fold(matched, cfg, fold)
        folder = resolve(args.study or 'outputs/cer')/'seed_42'/f'fold_{fold}'/'evaluation'
        for part in ('valid','external'):
            f = pd.read_csv(folder/f'{part}.csv', dtype={'case_id':str},
                            float_precision='round_trip').set_index('case_id').sort_index()
            if set(f.index) != set(expected[part].case_id):
                raise ValueError('Prediction IDs differ from the fold.')
            if not f.index.is_unique or f.threshold.nunique()!=1:
                raise ValueError('Duplicate cases or inconsistent thresholds')
            if part == 'valid':
                if not valid_ids.isdisjoint(f.index):
                    raise ValueError('Overlapping validation cohorts')
                valid_ids.update(f.index)
                threshold = float(f.threshold.iloc[0])
            else:
                if external_ids is None:
                    external_ids = f.index
                if not f.index.equals(external_ids):
                    raise ValueError('Unmatched external cohorts')
                checks = cfg['cohort_checks']
                if len(f)!=checks['external'] or f.label.sum()!=checks['events']:
                    raise ValueError('Unexpected external cohort')
            if not (f.threshold==threshold).all():
                raise ValueError('Threshold drift')
            t = times.loc[f.index]
            np.testing.assert_array_equal(t.event,f.label)
            np.testing.assert_array_equal(f.prediction,(f.probability>=threshold).astype(int))
            c = harrell(t.event,t.followup_days,f.probability)['cindex']
            rows.append(dict(method='Dream-HCM',fold=fold,split=part,cindex=c,
                             **scores(f.label,f.probability,threshold)))
    if not valid_ids.isdisjoint(external_ids):
        raise ValueError('Overlapping validation and external cohorts')
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['method','split'])[METRICS].agg(['mean','std'])
    args.out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.out/'per_fold.csv',index=False)
    summary.to_csv(args.out/'summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
