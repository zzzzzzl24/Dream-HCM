"""Train Dream-HCM encoders or check inputs."""
import argparse
from .utils import load_config, resolve
from .data.cohort import load_case_frame, preprocess
from .train_encoders import train_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check','train'])
    parser.add_argument('--stage', choices=['table','text','image'])
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--device')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--output')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = load_config()
    if args.smoke and (not args.output or resolve(args.output)==resolve(cfg['output_dir'])
                       or args.stage is None or args.fold is None):
        parser.error('Smoke tests require one stage, one fold and a separate output')
    if args.output:
        cfg['output_dir'] = args.output
    if args.command=='check':
        preprocess(cfg)
        return
    for stage in ('text','image'):
        path = resolve(cfg['model'][stage]['pretrained'])
        if args.stage in (None,stage) and not path.exists():
            raise FileNotFoundError(path)
    if args.device:
        cfg['train']['device'] = args.device
    if args.workers is not None:
        cfg['train']['workers'] = args.workers
    if args.smoke:
        cfg['train']['workers'] = 0
        cfg['train']['stages'][args.stage].update(epochs=1,batch_size=2)
    cohort = load_case_frame(cfg)
    for fold in range(5) if args.fold is None else [args.fold]:
        for stage in [args.stage] if args.stage else ('table','text','image'):
            train_stage(cfg, stage, fold, smoke=args.smoke, cohort=cohort)


if __name__=='__main__':
    main()
