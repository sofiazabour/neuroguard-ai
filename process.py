"""NeuroGuard EEG artifact candidate detection (HABS entry point).

    python process.py --data sample --out out/run1 [--config config.toml]

Replays every selected task-artefact recording through stream_engine (the same
code as the live demo, without wall-clock pacing) and writes:
  artifact_windows.csv      one row per 0.5 s window: phase, features, ratios, alerts
  calibration.csv           per-recording rest baseline (medians)
  task_intervals.csv        instructed task intervals of every recording (for evaluation)
  task_interval_summary.csv alert rate per recording and instructed task
  run.json                  configuration, inputs, latency, versions
  evaluation/               tables, summary.json and figures (see evaluate.py)
"""
import argparse
import json
import math
import platform
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from neuroguard_detector import DEFAULT_THRESHOLDS, calibrate
from stream_engine import (find_recordings, intervals, load_recording, stream,  # noqa: F401
                           task_for_window)

DEFAULT_CONFIG = Path(__file__).resolve().with_name('config.toml')
ALERTS = ['ocular_candidate', 'muscle_candidate', 'movement_candidate']
CONFIG_KEYS = {'dataset_variant', 'max_recordings', 'window_s'}


def load_config(path=DEFAULT_CONFIG):
    config = tomllib.loads(Path(path).read_text(encoding='utf-8'))
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
    config = {'dataset_variant': 'CURATED', 'max_recordings': 300, 'window_s': 0.5, **config}
    if config['dataset_variant'] not in ('CURATED', 'PREPROCESSED'):
        raise ValueError('dataset_variant must be CURATED or PREPROCESSED')
    m = config['max_recordings']
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError('max_recordings must be a positive integer')
    w = config['window_s']
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) \
            or not 0.1 <= w <= 5:
        raise ValueError('window_s must be between 0.1 and 5 seconds')
    return config


def git_state():
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True,
                                text=True, check=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=root,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None}


def process(data_dir: Path, out_dir: Path, *, config_path: Path = DEFAULT_CONFIG) -> None:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f'Output directory must be empty: {out_dir}')
    config = load_config(config_path)
    recordings = find_recordings(data_dir, config['dataset_variant'])
    if not recordings:
        raise FileNotFoundError(f"No {config['dataset_variant']} task-artefact BDF recordings found")
    selected = recordings[:config['max_recordings']]
    started = perf_counter()
    rows, baselines, skipped, periods = [], [], [], []
    for bdf in selected:
        try:
            rec = load_recording(bdf)
            windows = list(stream(rec, window_s=config['window_s']))
        except Exception as error:  # one odd recording must not stop a 200-recording run
            skipped.append({'recording': bdf.name, 'reason': f'{type(error).__name__}: {error}'})
            print(f'{bdf.name}: skipped ({error})', flush=True)
            continue
        rows.extend(windows)
        calib = [w for w in windows if w['phase'] == 'calibration']
        baselines.append({'participant': rec.participant, 'recording': rec.recording,
                          'calibration_windows': len(calib),
                          'calibration_end_s': rec.calibration_end_s,
                          **calibrate(calib)})
        periods.extend({'participant': rec.participant, 'recording': rec.recording, 'task': task,
                        'start_s': round(a, 4), 'end_s': round(b, 4)} for a, b, task in rec.periods)
        print(f'{rec.recording}: {len(windows)} windows', flush=True)
    if not rows:
        raise ValueError(f'No recording could be processed: {skipped}')
    out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out_dir / 'artifact_windows.csv', index=False)
    pd.DataFrame(baselines).to_csv(out_dir / 'calibration.csv', index=False)
    pd.DataFrame(periods).to_csv(out_dir / 'task_intervals.csv', index=False)
    detected = result[(result.phase == 'detection') & (result.task_interval != 'unlabeled')]
    summary = detected.groupby(['recording', 'task_interval'], as_index=False)[ALERTS].mean()
    summary.insert(2, 'windows', detected.groupby(['recording', 'task_interval']).size().values)
    summary.to_csv(out_dir / 'task_interval_summary.csv', index=False)
    latency = result.latency_ms.to_numpy()
    manifest = {
        'status': 'completed', 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'config': config, 'thresholds': DEFAULT_THRESHOLDS,
        'participants': sorted({b['participant'] for b in baselines}),
        'recordings': [b['recording'] for b in baselines], 'skipped': skipped,
        'recordings_found': len(recordings), 'recordings_processed': len(baselines),
        'inputs': [str(p.relative_to(data_dir)) for p in selected],
        'windows': len(result), 'elapsed_seconds': round(perf_counter() - started, 2),
        'latency_ms': {'median': round(float(np.median(latency)), 3),
                       'p95': round(float(np.percentile(latency, 95)), 3),
                       'max': round(float(latency.max()), 3)},
        'method': 'calibrated rule-based candidates (no machine learning, no signal cleaning)',
        'note': 'Task intervals are NOT window-level artifact ground truth. '
                'Alert rates per task are not clinical sensitivity.',
        'python': platform.python_version(), 'git': git_state(),
        'outputs': ['artifact_windows.csv', 'calibration.csv', 'task_intervals.csv',
                    'task_interval_summary.csv'],
    }
    (out_dir / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    try:  # tables and figures; a plotting problem must not lose the results above
        import matplotlib
        matplotlib.use('Agg')
        from evaluate import evaluate
        evaluate(out_dir, data_dir, variant=config['dataset_variant'])
    except Exception as error:
        print(f'Evaluation failed: {type(error).__name__}: {error}', flush=True)
    print(f'Wrote results to {out_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    process(args.data, args.out, config_path=args.config)


if __name__ == '__main__':
    main()
