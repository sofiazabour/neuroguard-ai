"""Evaluate NeuroGuard alerts against the instructed task intervals.

    python evaluate.py --run out/run1 [--data sample]

Reads the outputs of process.py and writes, into <run>/evaluation/:
  task_alert_rates.csv   alert rate per instructed task (mean and spread over recordings)
  task_detection.csv     per recording and task: did the expected alert fire at least once?
  sensitivity_sweep.csv  trade-off when every threshold is scaled (0.5x to 2x)
  baseline_sweep.csv     same trade-off for a fixed (non-personalised) amplitude threshold
  summary.json           headline numbers for the report
  figures/*.png          figures for the report and the slides

Caveat: an instructed interval ("blink for 5 s") is not a window-level label.
Participants do not blink in every 0.5 s window, and they also blink at rest
("eyes open"). Rates here are agreement with the protocol, not sensitivity.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neuroguard_detector import DEFAULT_THRESHOLDS, rules
from stream_engine import TASK_FAMILY

ALERTS = {'ocular': 'ocular_candidate', 'muscle': 'muscle_candidate',
          'movement': 'movement_candidate'}
TASK_ORDER = ['rest', 'blink', 'horizontal_eye', 'vertical_eye', 'head_rotation',
              'head_tilting', 'jaw_clenching', 'swallowing']
COLORS = {'ocular': '#2a6fdb', 'muscle': '#d9642b', 'movement': '#2f9e6b'}


def load(run):
    windows = pd.read_csv(run / 'artifact_windows.csv')
    det = windows[(windows.phase == 'detection') & (windows.task_interval != 'unlabeled')].copy()
    det['any_alert'] = det[list(ALERTS.values())].any(axis=1)
    return windows, det


def task_alert_rates(det):
    per = det.groupby(['recording', 'task_interval'])[list(ALERTS.values()) + ['any_alert']].mean()
    agg = per.groupby('task_interval').agg(['mean', 'std', 'min', 'max']).round(3)
    agg.columns = [f'{a}_{s}' for a, s in agg.columns]
    order = [t for t in TASK_ORDER if t in agg.index]
    return per.reset_index(), agg.loc[order].reset_index()


def task_detection(det):
    """Event level: did the alert of the expected family fire during the interval?"""
    rows = []
    for (p, task), g in det.groupby(['recording', 'task_interval']):
        family = TASK_FAMILY.get(task)
        if family in ALERTS:
            rows.append({'recording': p, 'task': task, 'expected': family,
                         'detected': bool(g[ALERTS[family]].any()),
                         'first_alert_s': (float(g.loc[g[ALERTS[family]], 'start_s'].min())
                                           if g[ALERTS[family]].any() else None),
                         'any_alert_detected': bool(g.any_alert.any())})
    return pd.DataFrame(rows)


def sweep(det, scales=np.round(np.arange(0.5, 2.01, 0.1), 2)):
    ratios = det.filter(like='ratio_').rename(columns=lambda c: c[len('ratio_'):])
    rest = (det.task_interval == 'rest').to_numpy()
    family = det.task_interval.map(TASK_FAMILY).to_numpy()
    minutes_rest = rest.sum() * (det.end_s - det.start_s).median() / 60
    out = []
    cols = {k: ratios[k].to_numpy() for k in ratios.columns}
    for s in scales:
        pred = pd.DataFrame(rules(cols, DEFAULT_THRESHOLDS, s), index=det.index)
        any_alert = pred.any(axis=1).to_numpy()
        row = {'scale': float(s), 'rest_any_alert_rate': float(any_alert[rest].mean()),
               'rest_alerts_per_min': float(any_alert[rest].sum() / minutes_rest)}
        for fam, col in ALERTS.items():
            mask = family == fam
            row[f'{fam}_tasks_{fam}_alert_rate'] = float(pred[col].to_numpy()[mask].mean()) \
                if mask.any() else np.nan
        row['blink_ocular_alert_rate'] = float(pred.ocular_candidate.to_numpy()[
            (det.task_interval == 'blink').to_numpy()].mean())
        row['artifact_tasks_any_alert_rate'] = float(any_alert[np.isin(family, list(ALERTS))].mean())
        out.append(row)
    return pd.DataFrame(out)


def baseline_sweep(det, thresholds_uv=(50, 75, 100, 125, 150, 200, 250, 300, 400, 600)):
    """Classic non-personalised rule: flag when frontal peak-to-peak exceeds a fixed
    amplitude (100-150 µV is the usual rejection range), same for every participant."""
    rest = (det.task_interval == 'rest').to_numpy()
    tasks = det.task_interval.map(TASK_FAMILY).isin(list(ALERTS)).to_numpy()
    p2p = det.frontal_p2p_uv.to_numpy()
    return pd.DataFrame([{'threshold_uv': t, 'rest_any_alert_rate': float((p2p[rest] >= t).mean()),
                          'artifact_tasks_any_alert_rate': float((p2p[tasks] >= t).mean())}
                         for t in thresholds_uv])


def fig_task_rates(per, path):
    import matplotlib.pyplot as plt
    tasks = [t for t in TASK_ORDER if t in set(per.task_interval)]
    x = np.arange(len(tasks))
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    for i, (fam, col) in enumerate(ALERTS.items()):
        g = per.groupby('task_interval')[col]
        means = [g.mean().get(t, np.nan) * 100 for t in tasks]
        ax.bar(x + (i - 1) * 0.27, means, 0.27, label=fam, color=COLORS[fam])
        if per.recording.nunique() > 1:
            for j, t in enumerate(tasks):
                vals = per.loc[per.task_interval == t, col] * 100
                ax.scatter(np.full(len(vals), x[j] + (i - 1) * 0.27), vals, s=8,
                           color='black', alpha=0.5, zorder=3)
    ax.set_xticks(x, [t.replace('_', '\n') for t in tasks])
    ax.set_ylabel('Windows with alert (%)')
    ax.set_ylim(0, 100)
    n = per.recording.nunique()
    ax.set_title(f'Alert rate by instructed task ({n} recording{"s" if n > 1 else ""}, '
                 'detection phase)')
    ax.legend(title='Alert type', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_sweep(sw, base, path):
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for fam in ALERTS:
        col = f'{fam}_tasks_{fam}_alert_rate'
        if sw[col].notna().any():
            ax.plot(sw.rest_any_alert_rate * 100, sw[col] * 100, '-o', ms=3,
                    color=COLORS[fam], label=f'{fam} tasks → {fam} alert')
    ax.set_title('A. NeuroGuard by type (thresholds × 0.5 … 2)')
    ax.set_ylabel('Task windows with expected alert (%)')
    bx.plot(sw.rest_any_alert_rate * 100, sw.artifact_tasks_any_alert_rate * 100, '-o', ms=3,
            color='black', label='NeuroGuard (personal calibration)')
    bx.plot(base.rest_any_alert_rate * 100, base.artifact_tasks_any_alert_rate * 100, '--s',
            ms=3, color='grey', label='Fixed frontal P2P threshold (baseline)')
    for r in base.itertuples():
        if r.threshold_uv in (100, 150, 300):
            bx.annotate(f'{r.threshold_uv:g} µV', (r.rest_any_alert_rate * 100,
                        r.artifact_tasks_any_alert_rate * 100), fontsize=7, color='grey',
                        xytext=(4, -10), textcoords='offset points')
    bx.set_title('B. Any alert: NeuroGuard vs fixed threshold')
    bx.set_ylabel('Artifact-task windows with any alert (%)')
    default = sw.loc[(sw.scale - 1).abs().idxmin()]
    for a in (ax, bx):
        a.axvline(default.rest_any_alert_rate * 100, color='grey', ls=':', lw=1)
        a.text(default.rest_any_alert_rate * 100, 97, ' default thresholds', color='grey',
               fontsize=8, va='top')
        a.set_xlabel('Final-rest windows with any alert (%)')
        a.set(xlim=(0, 100), ylim=(0, 100))
        a.legend(frameon=False, fontsize=8, loc='lower right')
        a.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_timeline(windows, data_dir, recording, path, variant='CURATED'):
    import matplotlib.pyplot as plt
    from stream_engine import find_recordings, load_recording
    bdf = next((p for p in find_recordings(data_dir, variant)
                if p.name.startswith(recording + '_task-')), None)
    if bdf is None:
        return False
    rec = load_recording(bdf)
    w = windows[windows.recording == recording]
    fig, (ax, bx) = plt.subplots(2, 1, sharex=True, figsize=(11, 4.5), height_ratios=[3, 1],
                                 layout='constrained')
    t = np.arange(rec.signals_uv.shape[1]) / rec.sfreq
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, 0.5, 'highpass', fs=rec.sfreq, output='sos')  # display only
    shown = [c for c in ('Fp1', 'T9', 'O1') if c in rec.channels]
    for offset, ch in enumerate(shown):
        sig = np.clip(sosfiltfilt(sos, rec.signals_uv[rec.channels.index(ch)]), -190, 190)
        ax.plot(t[::4], sig[::4] - offset * 400, lw=0.5, color='black')
        ax.text(-2, -offset * 400, ch, fontsize=8, ha='right', va='center')
    shade = {'none': '#eeeeee', 'ocular': '#dbe7fb', 'muscle': '#fbe3d6', 'movement': '#d9f1e5'}
    for a, b, task in rec.periods:
        ax.axvspan(a, b, color=shade[TASK_FAMILY.get(task, 'none')], zorder=0)
        if task != 'rest':
            ax.text((a + b) / 2, 380, task.replace('_', ' '), rotation=90, fontsize=7,
                    ha='center', va='top')
    ax.axvspan(0, rec.calibration_end_s, ymin=0.96, color='grey')
    ax.text(rec.calibration_end_s / 2, 395, 'calibration (initial rest)', fontsize=7, color='white', ha='center', va='top')
    ax.set_ylim(-400 * len(shown) + 200, 420)
    ax.set_yticks([])
    ax.set_title(f'{recording}: EEG (0.5 Hz high-pass for display, ±190 µV), instructed tasks and alerts')
    for i, (fam, col) in enumerate(ALERTS.items()):
        hit = w[w[col]]
        bx.scatter(hit.start_s + 0.25, np.full(len(hit), i), marker='|', s=80, color=COLORS[fam])
    bx.set_yticks(range(3), list(ALERTS))
    bx.set_xlabel('Time (s)')
    bx.set_ylim(-0.6, 2.6)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def evaluate(run, data_dir=None, timeline_recording=None, variant='CURATED'):
    run = Path(run)
    out = run / 'evaluation'
    figs = out / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    windows, det = load(run)
    per, rates = task_alert_rates(det)
    rates.to_csv(out / 'task_alert_rates.csv', index=False)
    detection = task_detection(det)
    detection.to_csv(out / 'task_detection.csv', index=False)
    sw = sweep(det)
    sw.to_csv(out / 'sensitivity_sweep.csv', index=False)
    base = baseline_sweep(det)
    base.to_csv(out / 'baseline_sweep.csv', index=False)
    default = sw.loc[(sw.scale - 1).abs().idxmin()]
    manifest = json.loads((run / 'run.json').read_text())
    summary = {
        'participants': int(det.participant.nunique()),
        'recordings': int(det.recording.nunique()),
        'windows_total': int(len(windows)),
        'windows_evaluated': int(len(det)),
        'blink_ocular_alert_rate': round(float(default.blink_ocular_alert_rate), 3),
        'ocular_tasks_ocular_alert_rate': round(float(default.ocular_tasks_ocular_alert_rate), 3),
        'muscle_tasks_muscle_alert_rate': round(float(default.muscle_tasks_muscle_alert_rate), 3),
        'movement_tasks_movement_alert_rate':
            round(float(default.movement_tasks_movement_alert_rate), 3),
        'artifact_tasks_any_alert_rate': round(float(default.artifact_tasks_any_alert_rate), 3),
        'rest_any_alert_rate': round(float(default.rest_any_alert_rate), 3),
        'rest_alerts_per_min': round(float(default.rest_alerts_per_min), 2),
        'tasks_with_expected_alert': f"{int(detection.detected.sum())}/{len(detection)}",
        'latency_ms': manifest.get('latency_ms'),
        'note': 'Rest = detection-phase rest (final rest), never used for calibration. '
                'Agreement with instructed intervals, not clinical sensitivity.',
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    fig_task_rates(per, figs / 'task_alert_rates.png')
    fig_sweep(sw, base, figs / 'sensitivity_sweep.png')
    if data_dir:
        r = timeline_recording or sorted(windows.recording.unique())[0]
        fig_timeline(windows, Path(data_dir), r, figs / f'timeline_{r}.png', variant)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='process.py output directory')
    parser.add_argument('--data', type=Path, help='data directory, for the timeline figure')
    parser.add_argument('--recording', help='recording for the timeline figure, e.g. P001_day-1')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    print(json.dumps(evaluate(args.run, args.data, args.recording), indent=2))


if __name__ == '__main__':
    main()
