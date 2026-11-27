"""NeuroGuard AI live dashboard: simulated real-time EEG quality monitoring.

    pip install -r requirements-app.txt
    streamlit run app_live.py

Replays a HABS task-artefact recording through stream_engine.stream at wall-clock
pace and shows the signals, the current alert and the detection history.
"""
from pathlib import Path
from time import perf_counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from stream_engine import TASK_FAMILY, find_recordings, load_recording, stream

ROOT = Path(__file__).resolve().parent
SHOWN = ['Fp1', 'Fp2', 'F7', 'F8', 'T9', 'O1']
VIEW_S = 6.0
HISTORY_S = 40.0
COLORS = {'ocular': '#2a6fdb', 'muscle': '#d9642b', 'movement': '#2f9e6b'}
MESSAGES = {
    'ocular': ('Ocular artifact candidate', 'Blink or eye movement likely: large slow '
               'deflection on frontal electrodes.'),
    'muscle': ('Muscle artifact candidate', 'High-frequency activity on temporal '
               'electrodes (jaw, swallowing).'),
    'movement': ('Movement artifact candidate', 'Large amplitude across the whole scalp '
                 '(head or cable movement).'),
}

st.set_page_config(page_title='NeuroGuard AI', page_icon='🧠', layout='wide')


@st.cache_resource(show_spinner='Loading EEG recording…')
def recording(path):
    return load_recording(Path(path))


def sidebar():
    st.sidebar.header('Replay')
    candidates = [d for d in ('data', 'sample') if (ROOT / d).is_dir()]
    data = st.sidebar.selectbox('Data folder', candidates)
    files = {p.parent.name: p for p in find_recordings(ROOT / data)}
    if not files:
        st.error(f'No CURATED/Pxxx/*task-artefact*.bdf in {data}/')
        st.stop()
    participant = st.sidebar.selectbox('Participant', list(files))
    speed = st.sidebar.select_slider('Speed', options=[1, 2, 4, 8, 16], value=2,
                                     format_func=lambda v: f'{v}× real time')
    start = st.sidebar.slider('Start at (s)', 0, 200, 0, step=5,
                              help='Calibration (initial rest) is always computed first.')
    run = st.sidebar.button('▶ Start replay', type='primary', use_container_width=True)
    st.sidebar.button('■ Stop', use_container_width=True)
    st.sidebar.caption('The detector only uses samples already received. Task labels '
                       'from the protocol are shown for comparison, never used by the rules.')
    return files[participant], speed, start, run


def signal_chart(rec, end_sample):
    first = max(0, end_sample - int(VIEW_S * rec.sfreq))
    step = max(1, int(rec.sfreq // 125))
    names = [c for c in SHOWN if c in rec.channels]
    frames = []
    for k, ch in enumerate(names):
        x = rec.signals_uv[rec.channels.index(ch), first:end_sample:step]
        x = np.clip(x - np.median(x), -150, 150) - k * 200
        frames.append(pd.DataFrame({'t': np.arange(first, end_sample, step)[:len(x)] / rec.sfreq,
                                    'uV': x, 'channel': ch}))
    df = pd.concat(frames)
    return (alt.Chart(df).mark_line(strokeWidth=0.8)
            .encode(x=alt.X('t:Q', title='Time (s)', scale=alt.Scale(zero=False, nice=False)),
                    y=alt.Y('uV:Q', axis=None),
                    color=alt.Color('channel:N', sort=names, legend=alt.Legend(orient='left')))
            .properties(height=330))


def history_chart(history, now):
    if not history:
        return None
    df = pd.DataFrame(history)
    df = df[df.end_s > now - HISTORY_S]
    rows = [{'start': r.start_s, 'end': r.end_s, 'type': t}
            for r in df.itertuples() for t in COLORS if getattr(r, f'{t}_candidate')]
    base = pd.DataFrame(rows or [{'start': now, 'end': now, 'type': 'ocular'}])
    return (alt.Chart(base).mark_bar()
            .encode(x=alt.X('start:Q', title='Time (s)', scale=alt.Scale(domain=[max(0, now - HISTORY_S), now])),
                    x2='end:Q', y=alt.Y('type:N', title=None, scale=alt.Scale(domain=list(COLORS))),
                    color=alt.Color('type:N', scale=alt.Scale(domain=list(COLORS),
                                                             range=list(COLORS.values())),
                                    legend=None))
            .properties(height=120))


def status_box(r):
    if r['phase'] != 'detection':
        return 'info', 'Calibrating on initial rest…' if r['phase'] == 'calibration' \
            else 'Waiting for the initial rest…', 'No alerts are emitted before the personal baseline is ready.'
    found = [t for t in COLORS if r[f'{t}_candidate']]
    if not found:
        return 'success', 'Signal OK', 'No artifact candidate in the last 0.5 s window.'
    title = ' + '.join(MESSAGES[t][0] for t in found)
    return 'warning', title, ' '.join(MESSAGES[t][1] for t in found)


def main():
    bdf, speed, start_s, run = sidebar()
    rec = recording(str(bdf))
    st.title('🧠 NeuroGuard AI')
    st.caption(f'EEG signal quality monitoring · participant **{rec.participant}** · '
               f'{len(rec.channels)} channels at {rec.sfreq:g} Hz · 0.5 s windows · '
               f'calibration until {rec.calibration_end_s:.0f} s')
    metrics = st.empty()
    status = st.empty()
    left, right = st.columns([3, 2])
    with left:
        st.subheader('Live EEG')
        signals = st.empty()
        st.subheader('Detections (last 40 s)')
        timeline = st.empty()
    with right:
        st.subheader('Recent events')
        log = st.empty()
    if not run:
        status.info('Choose a participant and press **Start replay**.')
        signals.altair_chart(signal_chart(rec, int(min(10, rec.duration_s) * rec.sfreq)),
                             use_container_width=True)
        return
    history, events, latencies = [], [], []
    last_draw = 0.0
    for r in stream(rec, speed=speed):
        if r['end_s'] < start_s and r['phase'] == 'detection':
            continue  # skip ahead, baseline already frozen
        history.append(r)
        latencies.append(r['latency_ms'])
        found = [t for t in COLORS if r[f'{t}_candidate']]
        if found:
            events.insert(0, {'time (s)': f"{r['start_s']:.1f}", 'alert': ' + '.join(found),
                              'protocol task': r['task_interval']})
        if perf_counter() - last_draw < 0.2 and r['end_s'] < rec.duration_s - 0.5:
            continue  # keep the UI responsive at high speed
        last_draw = perf_counter()
        n_alerts = sum(any(h[f'{t}_candidate'] for t in COLORS) for h in history
                       if h['phase'] == 'detection')
        n_det = sum(h['phase'] == 'detection' for h in history)
        with metrics.container():
            c = st.columns(5)
            c[0].metric('EEG time', f"{r['end_s']:.1f} s")
            c[1].metric('Phase', r['phase'][:5] + '.' if r['phase'] == 'calibration' else r['phase'])
            c[2].metric('Latency', f"{r['latency_ms']:.2f} ms",
                        help='Features + rules for the last window')
            c[3].metric('Median lat.', f'{np.median(latencies):.2f} ms')
            c[4].metric('Flagged', f'{n_alerts}/{n_det}' if n_det else '–')
        kind, title, text = status_box(r)
        getattr(status, kind)(f'**{title}** — {text}  \n'
                              f"Protocol task (for comparison): `{r['task_interval']}`"
                              + (f" → expected **{TASK_FAMILY[r['task_interval']]}**"
                                 if TASK_FAMILY.get(r['task_interval']) not in (None, 'none') else ''))
        signals.altair_chart(signal_chart(rec, r['sample_stop']), use_container_width=True)
        chart = history_chart(history, r['end_s'])
        if chart is not None:
            timeline.altair_chart(chart, use_container_width=True)
        log.dataframe(pd.DataFrame(events[:15] or [{'time (s)': '', 'alert': 'none yet',
                                                    'protocol task': ''}]),
                      hide_index=True, use_container_width=True)
    st.success('Replay finished.')


main()
