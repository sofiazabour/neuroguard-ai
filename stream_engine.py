"""NeuroGuard simulated real-time EEG stream.

Replays a recorded HABS task-artefact BDF window by window, as an EEG headset
would deliver it. Each 0.5 s window is analysed as soon as its last sample has
"arrived": the detector only ever sees past and present samples, never the future.

    python stream_engine.py --data sample --participant P001            # as fast as possible
    python stream_engine.py --data sample --participant P001 --speed 1  # wall-clock pace

Protocol timings (metadata.json) are used for two things only:
  * choosing the calibration period (the initial rest, announced by the protocol);
  * the `task_interval` column, kept for *evaluation* and never read by the rules.
"""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from neuroguard_detector import calibrate, features, predict_candidates

TO_UV = {'V': 1e6, 'mV': 1e3, 'uV': 1., 'µV': 1., 'μV': 1., 'nV': 1e-3}
TASKS = {10000: 'rest', 10006: 'blink', 10008: 'horizontal_eye', 10010: 'vertical_eye',
         10012: 'head_rotation', 10014: 'head_tilting', 10016: 'jaw_clenching',
         10018: 'swallowing'}
# Family of artifact each instructed task is expected to produce (for evaluation only).
TASK_FAMILY = {'blink': 'ocular', 'horizontal_eye': 'ocular', 'vertical_eye': 'ocular',
               'head_rotation': 'movement', 'head_tilting': 'movement',
               'jaw_clenching': 'muscle', 'swallowing': 'muscle', 'rest': 'none'}
EEG = set('Fp1 Fp2 AF7 AF3 AF4 AF8 F9 F7 F5 F3 F1 Fz F2 F4 F6 F8 F10 FT7 FC5 FC3 FC1 FCz FC2 '
          'FC4 FC6 FT8 T9 T7 C5 C3 C1 C2 C4 C6 T8 T10 TP7 CP5 CP3 CP1 CP2 CP4 CP6 TP8 P9 P7 '
          'P5 P3 P1 Pz P2 P4 P6 P8 P10 PO7 PO5 PO3 POz PO4 PO6 PO8 O1 O2'.split())
FRONTAL_REQUIRED = ('Fp1', 'Fp2', 'AF7', 'AF3', 'AF4', 'AF8')


def intervals(metadata, duration):
    """Instructed task intervals, in seconds from the start of the BDF segment."""
    seg = metadata['dataset_export']['segments']['artefact']
    origin = float(seg['metadata_time_origin_s'])
    out = []
    for e in metadata.get('events', []):
        task = TASKS.get(int(e['marker_id']))
        if task is None or e.get('duration_s') is None:
            continue
        start = float(e['onset_s']) - origin
        end = start + float(e['duration_s'])
        if end > 0 and start < duration:
            out.append((max(0., start), min(duration, end), task))
    return sorted(out)


def task_for_window(start, end, periods):
    """Task label if the window lies entirely inside one instructed interval."""
    matching = [name for a, b, name in periods if start >= a and end <= b]
    return matching[0] if len(matching) == 1 else 'unlabeled'


def calibration_end(periods):
    """End of the initial rest: rest intervals that finish before the first task."""
    first_task = min((a for a, _, name in periods if name != 'rest'), default=float('inf'))
    ends = [b for _, b, name in periods if name == 'rest' and b <= first_task]
    if not ends:
        raise ValueError('No initial rest interval announced in the metadata')
    return max(ends)


@dataclass
class Recording:
    participant: str        # e.g. P437
    recording: str          # e.g. P437_day-2 (unit of analysis)
    signals_uv: np.ndarray  # (channels, samples), µV
    channels: list
    sfreq: float
    periods: list
    calibration_end_s: float

    @property
    def duration_s(self):
        return self.signals_uv.shape[1] / self.sfreq


def find_recordings(data_dir, variant='CURATED'):
    return sorted(Path(data_dir).glob(f'{variant}/P*/*_task-artefact_*.bdf'))


def load_recording(bdf):
    """Read EEG channels of a task-artefact BDF and its metadata.json."""
    from pyedflib import EdfReader
    bdf = Path(bdf)
    recording = bdf.name.split('_task-')[0]  # P001_day-1
    metadata_path = bdf.parent / f'{recording}_metadata.json'
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    with EdfReader(str(bdf)) as reader:
        labels = reader.getSignalLabels()
        indices = [i for i, c in enumerate(labels) if c in EEG]
        channels = [labels[i] for i in indices]
        if not any(c in channels for c in FRONTAL_REQUIRED):
            raise ValueError(f'No frontal EEG channels in {bdf}')
        rates = {float(reader.getSampleFrequency(i)) for i in indices}
        if len(rates) != 1:
            raise ValueError('EEG channels have different sample rates')
        n = min(int(reader.getNSamples()[i]) for i in indices)
        rows = []
        for i in indices:
            unit = reader.getPhysicalDimension(i).strip()
            if unit not in TO_UV:
                raise ValueError(f'Unknown EEG unit {unit!r} in {bdf.name}')
            rows.append(reader.readSignal(i, 0, n) * TO_UV[unit])
    sfreq = rates.pop()
    periods = intervals(metadata, n / sfreq)
    return Recording(bdf.parent.name, recording, np.asarray(rows), channels, sfreq, periods,
                     calibration_end(periods))


def stream(rec, window_s=0.5, speed=None, thresholds=None):
    """Yield one result per window, in arrival order.

    speed=None replays as fast as possible (offline batch, same results);
    speed=1 paces the replay on the wall clock (2 windows per second).
    Phases: 'warmup' (before the rest), 'calibration' (initial rest, baseline
    being built, no alerts), 'detection' (baseline frozen, alerts emitted).
    """
    size = int(round(rec.sfreq * window_s))
    if size < 8:
        raise ValueError('Window too short')
    calib, baseline = [], None
    wall0 = perf_counter()
    for first in range(0, rec.signals_uv.shape[1] - size + 1, size):
        last = first + size
        a, b = first / rec.sfreq, last / rec.sfreq
        if speed:  # wait until the window's last sample would have been recorded
            delay = wall0 + b / speed - perf_counter()
            if delay > 0:
                time.sleep(delay)
        arrived = perf_counter()
        window = rec.signals_uv[:, first:last]  # past samples only
        feat = features(window, rec.channels, rec.sfreq)
        task = task_for_window(a, b, rec.periods)
        pred = None
        if baseline is None and b > rec.calibration_end_s:
            baseline = calibrate(calib)
        if baseline is None:
            if task == 'rest':
                calib.append(feat)
                phase = 'calibration'
            else:
                phase = 'warmup'
        else:
            phase = 'detection'
            pred = predict_candidates(feat, baseline, thresholds)
        latency_ms = (perf_counter() - arrived) * 1000
        yield {'participant': rec.participant, 'recording': rec.recording, 'start_s': round(a, 4), 'end_s': round(b, 4),
               'sample_start': first, 'sample_stop': last, 'phase': phase,
               'task_interval': task, 'latency_ms': round(latency_ms, 3),
               'ocular_candidate': bool(pred and pred['ocular_candidate']),
               'muscle_candidate': bool(pred and pred['muscle_candidate']),
               'movement_candidate': bool(pred and pred['movement_candidate']),
               **feat, **({k: v for k, v in pred.items() if k.startswith('ratio_')} if pred else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('sample'))
    parser.add_argument('--participant', default='P001')
    parser.add_argument('--variant', default='CURATED')
    parser.add_argument('--speed', type=float, default=None,
                        help='1 = real time, 4 = four times faster; omit = no pacing')
    args = parser.parse_args()
    bdf = next((p for p in find_recordings(args.data, args.variant)
                if p.parent.name == args.participant), None)
    if bdf is None:
        raise SystemExit(f'No task-artefact recording for {args.participant} in {args.data}')
    rec = load_recording(bdf)
    print(f'{rec.recording}: {len(rec.channels)} EEG channels at {rec.sfreq:g} Hz, '
          f'{rec.duration_s:.0f} s, calibration until {rec.calibration_end_s:.1f} s')
    for r in stream(rec, speed=args.speed):
        alerts = [k.split('_')[0] for k in ('ocular_candidate', 'muscle_candidate',
                                            'movement_candidate') if r[k]]
        if r['phase'] != 'detection':
            status = r['phase']
        else:
            status = ('ALERT ' + '+'.join(alerts)) if alerts else 'ok'
        print(f"{r['start_s']:7.1f}-{r['end_s']:6.1f} s  {status:<24} "
              f"[{r['task_interval']}]  {r['latency_ms']:.2f} ms", flush=True)


if __name__ == '__main__':
    main()
