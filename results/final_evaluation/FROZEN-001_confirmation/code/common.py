"""Output-only I/O and immutable references for the authorized confirmation."""
from pathlib import Path
import hashlib
import json
import csv
import importlib.util
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
PROTOCOL = OUT.parent / 'protocol'
EXPECTED = 'b2d8d31d78383c8be40312d3be124ea39ea298b5ab304c6d5536f399937212a0'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def destination(name):
    p = OUT / name
    if not p.resolve().is_relative_to(OUT.resolve()):
        raise ValueError('Output escapes confirmation directory')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def js(name, obj):
    with destination(name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def text_file(name, value):
    with destination(name).open('x', encoding='utf-8', newline='\n') as f:
        f.write(value)


def csv_file(name, rows):
    if not rows:
        text_file(name, '')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with destination(name).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def metric_module():
    path = PROTOCOL / 'metric_implementation.py'
    spec = importlib.util.spec_from_file_location('sealed_metrics', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rows_for(ds):
    # Original processed snapshot contains all partitions; only test rows leave
    # this filter. No outcome/cost/label enters a predictive feature.
    path = ROOT / f'results/experiments/EXP-000_baseline/evidence/data/processed/{ds}.json'
    return sorted((r for r in read(path) if r['partition'] == 'test'), key=lambda r: r['qid'])


def all_entries():
    main = read(PROTOCOL / 'candidate_matrix.json')
    controls = []
    for ds in ('simpleqa', 'livecodebench'):
        controls.append({'id': f'{ds}__majority', 'dataset': ds, 'method': 'majority',
                         'checkpoint': f'results/experiments/EXP-000_baseline/evidence/models/{ds}/majority.joblib',
                         'metadata': f'results/experiments/EXP-000_baseline/evidence/models/{ds}/majority_metadata.json'})
        for name, index in read(PROTOCOL / 'evaluation_config.json')['controls_per_dataset'].items():
            controls.append({'id': f'{ds}__{name}', 'dataset': ds, 'method': name, 'constant_index': index})
    return main + controls


def md_table(headers, rows):
    def fmt(v):
        if v is None:
            return 'Undefined'
        if isinstance(v, float):
            return f'{v:.6f}'
        return str(v).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in rows])
