"""NeuroGuard tests on synthetic EEG (no dataset access needed). Run:
    python -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pyedflib import FILETYPE_BDFPLUS, highlevel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import detection_delays  # noqa: E402
from neuroguard_detector import calibrate, features, predict_candidates  # noqa: E402
from process import load_config, process, task_for_window  # noqa: E402
from stream_engine import load_recording, stream  # noqa: E402

RATE = 250
CHANNELS = ['Fp1', 'Fp2', 'F9', 'F10', 'O1']
# (marker, onset_s, duration_s): initial rest, blink, jaw clenching, final rest.
EVENTS = [(10000, 1.0, 25.0), (10006, 30.0, 5.0), (10016, 40.0, 5.0), (10000, 48.0, 10.0)]


def synthetic_eeg(seconds=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * RATE) / RATE
    x = rng.normal(0, 8, (len(CHANNELS), len(t)))
    blink = (t >= 30) & (t < 35)
    x[:2, blink] += 150 * np.sin(2 * np.pi * 2 * t[blink])  # slow frontal deflections
    jaw = (t >= 40) & (t < 45)
    x[2:4, jaw] += rng.normal(0, 60, (2, jaw.sum())) + 40 * np.sin(2 * np.pi * 60 * t[jaw])
    return x


def write_participant(data_dir, participant='P001', seed=0, day=1):
    folder = Path(data_dir) / 'CURATED' / participant
    folder.mkdir(parents=True, exist_ok=True)
    bdf = folder / f'{participant}_day-{day}_task-artefact_multimodal.bdf'
    headers = [highlevel.make_signal_header(c, dimension='uV', sample_frequency=RATE,
                                            physical_min=-1000, physical_max=1000,
                                            digital_min=-8388608, digital_max=8388607)
               for c in CHANNELS]
    highlevel.write_edf(str(bdf), list(synthetic_eeg(seed=seed)), headers,
                        file_type=FILETYPE_BDFPLUS)
    metadata = {'events': [{'marker_id': m, 'onset_s': o, 'duration_s': d} for m, o, d in EVENTS],
                'dataset_export': {'segments': {'artefact': {'metadata_time_origin_s': 0.0}}}}
    (folder / f'{participant}_day-{day}_metadata.json').write_text(json.dumps(metadata))
    return bdf


class DetectorTests(unittest.TestCase):
    def test_rules_on_scaled_windows(self):
        t = np.arange(500) / 1000
        x = np.stack([10 * np.sin(2 * np.pi * 3 * t), 8 * np.sin(2 * np.pi * 3 * t),
                      5 * np.sin(2 * np.pi * 40 * t), 5 * np.sin(2 * np.pi * 40 * t)])
        names = ['Fp1', 'Fp2', 'F9', 'F10']
        base = features(x, names, 1000)
        cal = calibrate([base] * 30)
        quiet = predict_candidates(base, cal)
        self.assertFalse(any(quiet[k] for k in ('ocular_candidate', 'muscle_candidate',
                                                'movement_candidate')))
        self.assertTrue(predict_candidates(features(x * [[5], [5], [1], [1]], names, 1000),
                                           cal)['ocular_candidate'])
        self.assertTrue(predict_candidates(features(x * [[1], [1], [5], [5]], names, 1000),
                                           cal)['muscle_candidate'])

    def test_invalid_windows_are_rejected(self):
        with self.assertRaises(ValueError):
            features(np.full((2, 100), np.nan), ['Fp1', 'Fp2'], 250)
        with self.assertRaises(ValueError):
            features(np.zeros((2, 100)), ['O1', 'O2'], 250)
        with self.assertRaises(ValueError):
            calibrate([{}] * 5)

    def test_task_interval_alignment(self):
        periods = [(10., 70., 'rest'), (75., 80., 'blink')]
        self.assertEqual(task_for_window(75., 75.5, periods), 'blink')
        self.assertEqual(task_for_window(74.75, 75.25, periods), 'unlabeled')

    def test_detection_delay_is_time_of_first_expected_alert(self):
        starts = np.arange(0, 10, 0.5)
        windows = pd.DataFrame({'recording': 'R', 'participant': 'P', 'phase': 'detection',
                                'start_s': starts, 'end_s': starts + 0.5,
                                'ocular_candidate': (starts >= 3.5) & (starts < 5),
                                'muscle_candidate': False, 'movement_candidate': False})
        intervals = pd.DataFrame({'recording': 'R', 'task': ['rest', 'blink', 'jaw_clenching'],
                                  'start_s': [0.0, 2.2, 6.0], 'end_s': [2.0, 7.2, 9.0]})
        delays = detection_delays(windows, intervals).set_index('task')
        self.assertEqual(list(delays.index), ['blink', 'jaw_clenching'])  # no delay for rest
        self.assertAlmostEqual(delays.loc['blink', 'delay_s'], 1.8)  # alert emitted at 4.0 s
        self.assertFalse(delays.loc['jaw_clenching', 'detected'])
        self.assertTrue(np.isnan(delays.loc['jaw_clenching', 'delay_s']))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'data'
        self.out = self.root / 'out'

    def test_stream_phases_and_detections(self):
        rec = load_recording(write_participant(self.data))
        rows = pd.DataFrame(stream(rec))
        self.assertAlmostEqual(rec.calibration_end_s, 26.0)
        self.assertEqual(set(rows.phase), {'warmup', 'calibration', 'detection'})
        early = rows[rows.phase != 'detection']
        self.assertFalse(early[['ocular_candidate', 'muscle_candidate']].any().any())
        by_task = rows[rows.phase == 'detection'].groupby('task_interval')
        self.assertGreater(by_task.ocular_candidate.mean()['blink'], 0.8)
        self.assertGreater(by_task.muscle_candidate.mean()['jaw_clenching'], 0.8)
        self.assertLess(by_task[['ocular_candidate', 'muscle_candidate']].mean()
                        .loc['rest'].max(), 0.1)

    def test_stream_is_causal(self):
        rec = load_recording(write_participant(self.data))
        before = pd.DataFrame(stream(rec)).set_index('start_s')
        cut = int(40 * RATE)
        rec.signals_uv[:, cut:] = 0.0  # change the future only
        after = pd.DataFrame(stream(rec)).set_index('start_s')
        past = before.index[before.end_s <= 40]
        cols = ['phase', 'ocular_candidate', 'muscle_candidate', 'movement_candidate',
                'frontal_p2p_uv']
        pd.testing.assert_frame_equal(before.loc[past, cols], after.loc[past, cols])

    def test_paced_stream_follows_wall_clock(self):
        rec = load_recording(write_participant(self.data))
        import time
        t0 = time.perf_counter()
        for i, _ in enumerate(stream(rec, speed=20)):
            if i == 9:  # 10 windows = 5 s of EEG = 0.25 s at 20x
                break
        self.assertGreaterEqual(time.perf_counter() - t0, 0.24)

    def test_process_cli_and_evaluation(self):
        write_participant(self.data, 'P001', seed=0)
        write_participant(self.data, 'P002', seed=1)
        write_participant(self.data, 'P002', seed=2, day=2)  # own day-2 metadata
        result = subprocess.run([sys.executable, str(ROOT / 'process.py'), '--data',
                                 str(self.data), '--out', str(self.out)],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        manifest = json.loads((self.out / 'run.json').read_text())
        self.assertEqual(manifest['participants'], ['P001', 'P002'])
        self.assertEqual(manifest['recordings'], ['P001_day-1', 'P002_day-1', 'P002_day-2'])
        self.assertEqual(manifest['skipped'], [])
        self.assertLess(manifest['latency_ms']['median'], 50)
        summary = pd.read_csv(self.out / 'task_interval_summary.csv')
        self.assertEqual(len(set(summary.recording)), 3)
        report = json.loads((self.out / 'evaluation' / 'summary.json').read_text())
        self.assertEqual((report['participants'], report['recordings']), (2, 3))
        self.assertGreater(report['blink_ocular_alert_rate'], 0.8)
        self.assertEqual(report['tasks_with_expected_alert'], '6/6')
        self.assertEqual(report['per_recording']['rest_any_alert_rate']['n'], 3)
        delays = report['detection_delay_s']
        self.assertEqual((delays['events'], delays['detected']), (6, 6))
        self.assertLessEqual(delays['median'], 1.0)  # synthetic artifacts start at the onset
        quality = pd.read_csv(self.out / 'evaluation' / 'recording_quality.csv')
        self.assertEqual(sorted(quality.recording), manifest['recordings'])
        self.assertEqual(report['recordings_flagged'], 0)
        for name in ('task_alert_rates.png', 'sensitivity_sweep.png', 'timeline_P001_day-1.png',
                     'recording_dispersion.png', 'detection_delay.png'):
            self.assertTrue((self.out / 'evaluation' / 'figures' / name).stat().st_size > 1000)

    def test_previous_results_are_preserved(self):
        write_participant(self.data)
        self.out.mkdir()
        (self.out / 'keep.txt').write_text('keep me')
        with self.assertRaisesRegex(ValueError, 'Output directory must be empty'):
            process(self.data, self.out)
        self.assertEqual((self.out / 'keep.txt').read_text(), 'keep me')

    def test_no_recordings_has_clear_error_and_no_output(self):
        self.data.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, 'task-artefact'):
            process(self.data, self.out)
        self.assertFalse(self.out.exists())

    def test_recording_limit(self):
        write_participant(self.data, 'P001')
        write_participant(self.data, 'P002')
        config = self.root / 'one.toml'
        config.write_text('max_recordings = 1\n')
        process(self.data, self.out, config_path=config)
        self.assertEqual(json.loads((self.out / 'run.json').read_text())['participants'], ['P001'])

    def test_invalid_configuration_is_rejected(self):
        for setting in ('dataset_variant = "RAW"\n', 'max_recordings = 0\n',
                        'max_recordings = true\n', 'window_s = 0.01\n', 'window_s = nan\n',
                        'typo = 1\n'):
            with self.subTest(setting=setting):
                path = self.root / 'bad.toml'
                path.write_text(setting)
                with self.assertRaises(ValueError):
                    load_config(path)


if __name__ == '__main__':
    unittest.main()
