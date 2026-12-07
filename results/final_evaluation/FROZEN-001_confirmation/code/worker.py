"""One fresh subprocess, one frozen model/control, no fitting/scoring/API calls."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import random
import sys
import threading
import time
import traceback
import warnings
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from common import ROOT, OUT, PROTOCOL, read, js, csv_file, rows_for, all_entries, now
os.environ['MPLCONFIGDIR'] = str(OUT / 'provenance/matplotlib_cache')


class RSSMonitor:
    def __enter__(self):
        self.process = psutil.Process()
        self.base = self.peak = self.process.memory_info().rss
        self.samples = []
        self.stop = threading.Event()
        def poll():
            while not self.stop.wait(.05):
                v = self.process.memory_info().rss
                self.peak = max(self.peak, v)
                self.samples.append([time.perf_counter_ns(), v])
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        v = self.process.memory_info().rss
        self.peak = max(self.peak, v)
        self.samples.append([time.perf_counter_ns(), v])
        self.stop.set()
        self.thread.join()


def execute(entry):
    name = entry['id']
    folder = OUT / 'predictions' / name
    folder.mkdir()  # Exclusive, refuses replay.
    rows = rows_for(entry['dataset'])
    texts = [r['text'] for r in rows]
    random.seed(42)
    np.random.seed(42)
    neural = entry['method'].startswith('distilbert')
    constant = 'constant_index' in entry
    torch = None
    sync = lambda: None
    if neural:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        assert torch.cuda.is_available()
        assert torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 3050 Laptop GPU'
        sync = torch.cuda.synchronize
        cold = time.perf_counter()
        model = AutoModelForSequenceClassification.from_pretrained(ROOT / entry['checkpoint'], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(ROOT / entry['checkpoint'], local_files_only=True)
        assert {int(k): v for k, v in model.config.id2label.items()} == {0: 'Easy', 1: 'Medium', 2: 'Hard'}
        model = model.to(device='cuda:0', dtype=torch.float32).eval()
        sync()
        cold_seconds = time.perf_counter() - cold
        assert all(p.dtype == torch.float32 for p in model.parameters())
        def predict(values):
            logits = []
            with torch.inference_mode():
                for offset in range(0, len(values), 4):
                    batch = tokenizer(values[offset:offset+4], padding=True, truncation=True,
                                      max_length=entry['max_length'], return_tensors='pt')
                    batch = {k: v.to('cuda:0') for k, v in batch.items()}
                    logits.append(model(**batch).logits.cpu().numpy())
            z = np.concatenate(logits)
            return z.argmax(axis=1), z
    elif constant:
        cold_seconds = None
        def predict(values):
            return np.full(len(values), entry['constant_index'], dtype=np.int64), None
    else:
        import joblib
        # Only dependency resolution; importing this module does not call fit,
        # evaluate or simulate. The original helper is needed for majority.
        sys.path.insert(0, str(ROOT / 'src'))
        cold = time.perf_counter()
        estimator = joblib.load(ROOT / entry['checkpoint'])
        cold_seconds = time.perf_counter() - cold
        assert np.array_equal(estimator.classes_, [0, 1, 2])
        def predict(values):
            return np.asarray(estimator.predict(values), dtype=np.int64), None
    with threadpool_limits(limits=1, user_api='blas'):
        predict(texts[:min(4, len(texts))])
        sync()
        if neural:
            torch.cuda.reset_peak_memory_stats()
        totals, singles = [], []
        first, logits = None, None
        with RSSMonitor() as memory:
            for iteration in range(5):
                sync()
                start = time.perf_counter_ns()
                vector, z = predict(texts)
                sync()
                totals.append((time.perf_counter_ns() - start) / 1e6)
                if first is None:
                    first, logits = vector.copy(), z
                elif not np.array_equal(first, vector):
                    raise RuntimeError('Repeated batch prediction disagreement; stop, no retry')
            for i, text in enumerate(texts[:min(100, len(texts))]):
                sync()
                start = time.perf_counter_ns()
                vector, _ = predict([text])
                sync()
                singles.append((time.perf_counter_ns() - start) / 1e6)
                if int(vector[0]) != int(first[i]):
                    raise RuntimeError('Single versus batch prediction disagreement; stop, no retry')
    assert len(first) == len(rows) and np.isin(first, [0, 1, 2]).all()
    records = []
    for i, row in enumerate(rows):
        record = {'qid': row['qid'], 'prediction': int(first[i])}
        if neural:
            z = logits[i].astype(np.float64)
            e = np.exp(z - z.max())
            record.update(logits=logits[i].tolist(), class_probabilities=(e/e.sum()).tolist())
        records.append(record)
    js(f'predictions/{name}/prediction_records.json', records)
    overhead = {'id': name, 'dataset': entry['dataset'], 'method': entry['method'], 'complete_n': len(rows),
                'cold_load_seconds': cold_seconds, 'cold_load_scope': 'checkpoint/tokenizer deserialize + device transfer; library imports excluded',
                'full_pass_elapsed_ms': totals, 'batch_amortized_median_ms': float(np.median(np.array(totals) / len(rows))),
                'single_request_median_ms': float(np.median(singles)),
                'single_request_p95_ms': float(np.quantile(singles, .95, method='linear')),
                'single_requests_n': len(singles), 'rss_baseline_mib': memory.base / 2**20,
                'rss_peak_mib': memory.peak / 2**20, 'rss_peak_delta_mib': (memory.peak-memory.base) / 2**20,
                'gpu_peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if neural else None,
                'gpu_peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20 if neural else None,
                'latency_scope': 'constant decision-vector allocation/return; no classifier' if constant else 'saved request feature/token transform + forward/predict + argmax/CPU return',
                'all_repeated_classes_equal': True, 'all_single_classes_equal': True,
                'historical_training_seconds': read(ROOT / entry['metadata']).get('training_seconds') if 'metadata' in entry else None,
                'training_time_caveat': 'historical duration only; differing training/diagnostic instrumentation; never remeasured',
                'gpu_memory_caveat': 'CUDA allocated/reserved on loaded inference model after warmup, not total board usage' if neural else 'not applicable; CPU-only model/control'}
    js(f'overhead/{name}.json', overhead)
    csv_file(f'overhead/{name}_single_calls.csv', [{'sorted_question_index': i, 'qid': rows[i]['qid'], 'elapsed_ms': v} for i, v in enumerate(singles)])
    csv_file(f'overhead/{name}_rss_samples.csv', [{'perf_counter_ns': t, 'rss_bytes': v} for t, v in memory.samples])
    js(f'predictions/{name}/completed.json', {'completed_utc': now(), 'prediction_count': len(first), 'scoring_performed': False})
    print(f'Committed frozen prediction vector: {name} ({len(first)} requests); no scores inspected.', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', required=True)
    args = ap.parse_args()
    try:
        entry = next(r for r in all_entries() if r['id'] == args.id)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            execute(entry)
        js(f'predictions/{args.id}/warnings.json', [{'category': w.category.__name__, 'message': str(w.message)} for w in caught])
    except BaseException as error:
        js(f'failures/{args.id}.json', {'utc': now(), 'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc(), 'automatic_retry': False})
        raise
