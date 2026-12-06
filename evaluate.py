"""Evaluate NeuroGuard alerts against the instructed task intervals.

    python evaluate.py --run out/run1 [--data sample]

Reads the outputs of process.py and writes, into <run>/evaluation/:
  task_alert_rates.csv   alert rate per instructed task (mean and spread over recordings)
  task_detection.csv     per recording and task: did the expected alert fire at least once?
  recording_dispersion.csv  spread over recordings (median, quartiles) of the expected-alert
                         rate per task, and of the false-alert rate in the final rest
  detection_delays.csv   per artifact task interval: delay from instructed onset to alert
  recording_quality.csv  one row per recording, unusual recordings flagged for inspection
  sensitivity_sweep.csv  trade-off when every threshold is scaled (0.5x to 2x)
  baseline_sweep.csv     same trade-off for a fixed (non-personalised) amplitude threshold
  summary.json           headline numbers for the report
  figures/*.png          figures for the report and the slides

Caveat: an instructed interval ("blink for 5 s") is not a window-level label.
Participants do not blink in every 0.5 s window, and they also blink at rest
("eyes open"). Rates here are agreement with the protocol, not sensitivity.
Delays are measured from the instructed onset, so they include the participant's
reaction time to the instruction.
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


def spread(values):
    x = pd.Series(values, dtype=float).dropna()
    if x.empty:
        return {'n': 0, 'median': None, 'q1': None, 'q3': None}
    q1, median, q3 = np.percentile(x, [25, 50, 75])
    return {'n': int(len(x)), 'median': round(float(median), 3), 'q1': round(float(q1), 3),
            'q3': round(float(q3), 3)}


def expected_rates(det):
    """Per recording and task: share of windows with the expected alert type
    (for the final rest: share with any alert, i.e. false alerts)."""
    rows = []
    for (recording, task), g in det.groupby(['recording', 'task_interval']):
        col = ALERTS.get(TASK_FAMILY.get(task))
        rows.append({'recording': recording, 'task': task,
                     'expected': TASK_FAMILY[task] if col else 'none',
                     'windows': len(g), 'rate': float((g[col] if col else g.any_alert).mean())})
    return pd.DataFrame(rows)


def recording_dispersion(expected):
    rows = []
    for task in [t for t in TASK_ORDER if t in set(expected.task)]:
        g = expected[expected.task == task]
        rows.append({'task': task, 'measure': ('any alert (false alert)' if task == 'rest'
                                               else f'{g.expected.iloc[0]} alert'),
                     'recordings': len(g), **{k: v for k, v in spread(g.rate).items() if k != 'n'},
                     'min': round(g.rate.min(), 3), 'max': round(g.rate.max(), 3)})
    return pd.DataFrame(rows)


def detection_delays(windows, intervals):
    """For each artifact task interval in the detection phase: time from the instructed
    onset to the end of the first overlapping window with the expected alert, i.e. the
    moment the alert is emitted (computation time, < 1 ms, is ignored)."""
    det = windows[windows.phase == 'detection'].sort_values(['recording', 'start_s'])
    by_recording = dict(tuple(det.groupby('recording')))
    rows = []
    for iv in intervals.itertuples():
        family = TASK_FAMILY.get(iv.task)
        w = by_recording.get(iv.recording)
        if family not in ALERTS or w is None:
            continue
        hit = w[(w.start_s < iv.end_s) & (w.end_s > iv.start_s)]
        if hit.empty:
            continue
        ends = hit.end_s.to_numpy()
        expected = hit[ALERTS[family]].to_numpy()
        any_alert = hit[list(ALERTS.values())].any(axis=1).to_numpy()
        rows.append({'recording': iv.recording, 'task': iv.task, 'expected': family,
                     'onset_s': iv.start_s, 'duration_s': round(iv.end_s - iv.start_s, 3),
                     'detected': bool(expected.any()),
                     'delay_s': round(ends[expected][0] - iv.start_s, 3) if expected.any()
                     else np.nan,
                     'delay_any_alert_s': round(ends[any_alert][0] - iv.start_s, 3)
                     if any_alert.any() else np.nan})
    return pd.DataFrame(rows, columns=['recording', 'task', 'expected', 'onset_s', 'duration_s',
                                       'detected', 'delay_s', 'delay_any_alert_s'])


def recording_quality(det, delays, calibration):
    """One row per recording, to spot recordings that need a look (bad channel, odd
    calibration...). Flags are hints for inspection, not exclusions."""
    family = det.task_interval.map(TASK_FAMILY)
    rest = det[det.task_interval == 'rest'].groupby('recording').any_alert
    q = pd.DataFrame({
        'participant': det.groupby('recording').participant.first(),
        'final_rest_windows': rest.size(),
        'final_rest_any_alert_rate': rest.mean().round(3),
        'artifact_tasks_any_alert_rate':
            det[family.isin(list(ALERTS))].groupby('recording').any_alert.mean().round(3),
    })
    if not delays.empty:
        ev = delays.groupby('recording')
        q['events_detected'] = ev.detected.sum()
        q['events'] = ev.size()
        q['median_delay_s'] = ev.delay_s.median().round(3)
    q = q.join(calibration.set_index('recording')[['calibration_windows']])
    q['final_rest_windows'] = q.final_rest_windows.fillna(0).astype(int)
    r = q.final_rest_any_alert_rate
    q1, q3 = r.quantile([0.25, 0.75]) if r.notna().sum() >= 5 else (np.nan, np.nan)
    flags = []
    for row in q.itertuples():
        f = []
        if row.final_rest_windows == 0:
            f.append('no_final_rest')
        elif row.final_rest_any_alert_rate >= 0.5:
            f.append('many_rest_alerts')
        elif row.final_rest_any_alert_rate > q3 + 1.5 * (q3 - q1):
            f.append('rest_alerts_outlier')
        if getattr(row, 'events', 0) and row.events_detected == 0:
            f.append('no_expected_alert')
        flags.append(';'.join(f))
    q['flags'] = flags
    return q.sort_values('final_rest_any_alert_rate', ascending=False).reset_index()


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
        if 1 < per.recording.nunique() <= 30:  # beyond that, see recording_dispersion.png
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


def _box(ax, i, values, color, n_total):
    """Quartile box (no whisker outliers) with one jittered dot per value."""
    if len(values) == 0:
        return
    ax.boxplot(values, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
               boxprops={'facecolor': color + '30', 'edgecolor': color, 'lw': 1.2},
               medianprops={'color': color, 'lw': 2.2}, whiskerprops={'color': color},
               capprops={'color': color})
    jitter = np.random.default_rng(i).uniform(-0.17, 0.17, len(values))
    ax.scatter(i + jitter, values, s=7, color=color, lw=0, zorder=3,
               alpha=0.45 if n_total > 30 else 0.85)


def _family_legend(ax, families, extra=None):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLORS[f] + '30', edgecolor=COLORS[f], label=f'{f} tasks')
               for f in ALERTS if f in families]
    if extra:
        handles.append(Patch(facecolor='#88888830', edgecolor='#888888', label=extra))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc='upper right',
              bbox_to_anchor=(1, 1.02), ncols=len(handles))


def fig_dispersion(expected, path):
    import matplotlib.pyplot as plt
    tasks = [t for t in TASK_ORDER if t in set(expected.task)]
    tasks = [t for t in tasks if t != 'rest'] + (['rest'] if 'rest' in tasks else [])
    n = expected.recording.nunique()
    fig, ax = plt.subplots(figsize=(9, 4.2), layout='constrained')
    for i, t in enumerate(tasks):
        color = COLORS.get(TASK_FAMILY.get(t), '#888888')
        _box(ax, i, expected.loc[expected.task == t, 'rate'].to_numpy() * 100, color, n)
    ax.set_xticks(range(len(tasks)), ['final rest\n(any alert)' if t == 'rest'
                                      else t.replace('_', '\n') for t in tasks])
    ax.set_ylabel('Windows with alert (%)')
    ax.set_ylim(-3, 110)
    ax.set_title(f'Spread across {n} recording{"s" if n > 1 else ""}: expected alert type per '
                 'task, false alerts at rest', fontsize=10, loc='left')
    _family_legend(ax, set(expected.expected), 'final rest' if 'rest' in tasks else None)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_delay(delays, path, window_s=0.5):
    import matplotlib.pyplot as plt
    tasks = [t for t in TASK_ORDER if t in set(delays.task)]
    fig, ax = plt.subplots(figsize=(9, 4.2), layout='constrained')
    labels = []
    for i, t in enumerate(tasks):
        g = delays[delays.task == t]
        _box(ax, i, g.delay_s.dropna().to_numpy(), COLORS[g.expected.iloc[0]], len(g))
        labels.append(f'{t.replace("_", chr(10))}\n{int(g.detected.sum())}/{len(g)} detected')
    ax.axhline(window_s, color='#888888', ls=':', lw=1)
    ax.text(len(tasks) - 0.45, window_s, f'one window ({window_s:g} s)', color='#666666',
            fontsize=8, ha='right', va='bottom')
    ax.set_xticks(range(len(tasks)), labels, fontsize=8)
    ax.set_xlim(-0.6, len(tasks) - 0.4)
    ax.set_ylim(0, max(5.0, float(delays.duration_s.max())) * 1.08)
    ax.set_ylabel('Instructed onset → first expected alert (s)')
    ax.set_title('Detection delay per artifact task (includes reaction time to the instruction)',
                 fontsize=10, loc='left')
    _family_legend(ax, set(delays.expected))
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    ax.set_axisbelow(True)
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
    expected = expected_rates(det)
    recording_dispersion(expected).to_csv(out / 'recording_dispersion.csv', index=False)
    if (run / 'task_intervals.csv').exists():
        delays = detection_delays(windows, pd.read_csv(run / 'task_intervals.csv'))
    else:  # run made before task_intervals.csv existed
        print('No task_intervals.csv: rerun process.py for detection delays', flush=True)
        delays = detection_delays(windows, pd.DataFrame(columns=['recording', 'task',
                                                                 'start_s', 'end_s']))
    delays.to_csv(out / 'detection_delays.csv', index=False)
    quality = recording_quality(det, delays, pd.read_csv(run / 'calibration.csv'))
    quality.to_csv(out / 'recording_quality.csv', index=False)
    family = det.task_interval.map(TASK_FAMILY)
    per_recording = {
        'artifact_tasks_any_alert_rate':
            spread(det[family.isin(list(ALERTS))].groupby('recording').any_alert.mean()),
        'rest_any_alert_rate': spread(det[det.task_interval == 'rest']
                                      .groupby('recording').any_alert.mean()),
    }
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
        'per_recording': per_recording,
        'detection_delay_s': {'events': int(len(delays)), 'detected': int(delays.detected.sum()),
                              **{k: v for k, v in spread(delays.delay_s).items() if k != 'n'}},
        'latency_ms': manifest.get('latency_ms'),
        'recordings_skipped': len(manifest.get('skipped', [])),
        'recordings_flagged': int((quality['flags'] != '').sum()),  # not .flags (pandas attribute)
        'note': 'Rest = detection-phase rest (final rest), never used for calibration. '
                'Agreement with instructed intervals, not clinical sensitivity. '
                'Delays include reaction time to the instruction.',
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    fig_task_rates(per, figs / 'task_alert_rates.png')
    fig_sweep(sw, base, figs / 'sensitivity_sweep.png')
    fig_dispersion(expected, figs / 'recording_dispersion.png')
    if not delays.empty:
        fig_delay(delays, figs / 'detection_delay.png',
                  manifest.get('config', {}).get('window_s', 0.5))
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
