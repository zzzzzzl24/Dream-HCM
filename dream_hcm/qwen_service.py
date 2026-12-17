"""Local Qwen service checks and explicit launch. No training imports at startup."""
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
URL = 'http://127.0.0.1:8000/v1'
MODEL = 'Qwen/Qwen3-32B'


def snapshot(default):
    override = os.getenv('DREAM_QWEN_TOKENIZER')
    local = ROOT / default
    if override:
        return (ROOT / Path(override).expanduser()).resolve()
    return local if local.exists() else Path.home() / 'models' / 'Qwen3-32B'


def settings():
    configs = [yaml.safe_load((ROOT / 'configs' / (name + '.yaml')).read_text())['qwen']
               for name in ('cro_selection', 'cro_nonlinear', 'cer')]
    if any(c['base_url'] != URL or c['model'] != MODEL for c in configs):
        raise SystemExit('All three Agent configs must match the local Qwen endpoint.')
    return configs


def online_check():
    _, nonlinear, cer = settings()
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                URL + '/models', timeout=5) as response:
            models = json.load(response)['data']
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'Qwen unavailable at {URL}. Check scripts/serve_qwen.sh. {exc}')
    if not any(m['id'] == MODEL for m in models):
        raise SystemExit(f'Missing served model {MODEL}')
    from cro_agent.nonlinear_search import choose
    from cer_agent.qwen import Client
    choose(nonlinear, [dict(id='f000_log', name='synthetic', transform='log')], [], 42)
    cer['tokenizer_path'] = str(snapshot(cer['tokenizer_path']))
    with tempfile.TemporaryDirectory() as tmp:
        Client(dict(qwen=cer, qwen_cache_dir=tmp)).preflight()
    print('CRO nonlinear and CER synthetic checks passed.')


def check_snapshot(path, revision):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    index = path / 'model.safetensors.index.json'
    if not index.is_file():
        raise SystemExit(f'Missing {index}. Set DREAM_QWEN_TOKENIZER to the full snapshot.')
    weights = json.loads(index.read_text())['weight_map']
    shards = set(weights.values())
    if len(shards) != 17 or shards != {p.name for p in path.glob('*.safetensors')}:
        raise SystemExit('Expected exactly the 17 indexed Qwen3-32B shards.')
    files = sorted(shards) + [index.name, 'config.json', 'tokenizer_config.json', 'tokenizer.json']
    verified = 0
    for name in files:
        meta = path / '.cache/huggingface/download' / (name + '.metadata')
        if meta.exists():
            if meta.read_text().splitlines()[0] != revision:
                raise SystemExit(f'Unexpected snapshot revision for {name}')
            verified += 1
        if name in shards:
            with safe_open(path / name, framework='pt', device='cpu') as f:
                if set(f.keys()) != {k for k, v in weights.items() if v == name}:
                    raise SystemExit(f'Tensor index mismatch in {name}')
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    tokenizer.apply_chat_template([dict(role='user', content='test')],
                                  add_generation_prompt=True, enable_thinking=False)
    print(f'{path} | 17 shard headers, {len(weights)} indexed tensors, tokenizer OK. '
          f'Revision metadata matched for {verified}/{len(files)} files.', flush=True)


def main(mode):
    if mode == 'check-client':
        return online_check()
    if mode != '--check':
        devices = mode.split(',')
        if (len(devices) != 4 or not all(d.isdecimal() for d in devices)
                or len(set(map(int, devices))) != 4 or os.getenv('CUDA_VISIBLE_DEVICES') != mode):
            raise SystemExit('Explicitly allocate four distinct GPUs via scripts/serve_qwen.sh.')
    from importlib.metadata import version
    for package, expected in [('vllm', '0.8.5+cu118'), ('torch', '2.6.0+cu118'),
                              ('transformers', '4.51.3'), ('xformers', '0.0.29.post2')]:
        if version(package) != expected:
            raise SystemExit(f'Expected {package}=={expected}, found {version(package)}')
    selection, _, cer = settings()
    path = snapshot(cer['tokenizer_path'])
    check_snapshot(path, selection['revision'])
    args = ['serve', str(path), '--served-model-name', MODEL, '--host', '127.0.0.1',
            '--port', '8000', '--dtype', 'bfloat16', '--tensor-parallel-size', '4',
            '--max-model-len', str(cer['context_length']), '--max-num-seqs', '1',
            '--enforce-eager', '--gpu-memory-utilization', '0.90', '--disable-log-requests']
    if mode == '--check':
        from vllm.entrypoints.cli.serve import ServeSubcommand
        from vllm.utils import FlexibleArgumentParser
        parser = FlexibleArgumentParser()
        command = ServeSubcommand()
        command.subparser_init(parser.add_subparsers())
        command.validate(parser.parse_args(args))
        print(f'Offline CLI check passed in {sys.prefix}. No server started.')
        return
    import torch
    if torch.cuda.device_count() != 4:
        raise SystemExit('Four visible GPUs required.')
    for i in range(4):
        free, total = torch.cuda.mem_get_info(i)
        if free < 0.90 * total:
            raise SystemExit(f'Insufficient free memory on visible GPU {i}.')
    executable = str(Path(sys.prefix) / 'bin/vllm')
    os.execv(executable, [executable] + args)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Use scripts/serve_qwen.sh or scripts/reproduce.sh check-qwen.')
    main(sys.argv[1])
