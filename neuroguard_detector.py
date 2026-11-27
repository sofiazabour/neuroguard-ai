"""Exploratory, calibration-based EEG artifact-type *candidates*.

Not a validated clinical detector. No task labels are used to decide predictions.
"""
import numpy as np

FRONTAL = ('Fp1','Fp2','AF7','AF3','AF4','AF8')
TEMPORAL = ('F9','F10','T9','T10','FT7','FT8')


def features(signals_uv, channel_names, sfreq):
    """signals_uv shape (channels, samples), one 0.5-second window."""
    x = np.asarray(signals_uv, dtype=float)
    if x.ndim != 2 or x.shape[1] < 8 or not np.isfinite(x).all():
        raise ValueError('Invalid EEG window')
    x = x - np.median(x, axis=1, keepdims=True)
    names = list(channel_names)
    frontal = [names.index(c) for c in FRONTAL if c in names]
    temporal = [names.index(c) for c in TEMPORAL if c in names]
    if not frontal:
        raise ValueError('No frontal EEG channels available')
    p2p = np.ptp(x, axis=1)
    diff = np.mean(np.abs(np.diff(x, axis=1)), axis=1)
    # Welch-like short-window spectral estimate with Hann taper; no external dependency.
    taper = np.hanning(x.shape[1])
    spectrum = np.abs(np.fft.rfft(x * taper, axis=1)) ** 2
    hz = np.fft.rfftfreq(x.shape[1], 1.0 / sfreq)
    high = (hz >= 30) & (hz <= min(90, sfreq / 2))
    low = (hz >= 0.5) & (hz <= 8)
    def bandpower(idx, mask):
        return float(np.median(spectrum[np.ix_(idx, np.where(mask)[0])].sum(axis=1))) if idx and mask.any() else 0.0
    return {
        'frontal_p2p_uv': float(np.median(p2p[frontal])),
        'frontal_line_diff_uv': float(np.median(diff[frontal])),
        'temporal_line_diff_uv': float(np.median(diff[temporal])) if temporal else float(np.median(diff)),
        'frontal_low_power': bandpower(frontal, low),
        'temporal_high_power': bandpower(temporal if temporal else list(range(len(names))), high),
        'global_p2p_uv': float(np.median(p2p)),
    }


FEATURE_NAMES = ('frontal_p2p_uv','frontal_line_diff_uv','temporal_line_diff_uv',
                 'frontal_low_power','temporal_high_power','global_p2p_uv')


def calibrate(rest_features):
    """Only initial rest windows; no future or test labels."""
    if len(rest_features) < 20:
        raise ValueError('Need at least 20 initial-rest windows for calibration')
    return {k: max(float(np.median([r[k] for r in rest_features])), 1e-9) for k in FEATURE_NAMES}


# Ratios to the participant's own initial-rest median. Fixed a priori, not fitted on test data.
DEFAULT_THRESHOLDS = {
    'ocular_p2p': 2.5, 'ocular_low_power': 2.0,
    'muscle_high_power': 3.0, 'muscle_line_diff': 1.8,
    'movement_p2p': 3.0,
}


def ratios(feat, baseline):
    return {k: float(feat[k] / baseline[k]) for k in FEATURE_NAMES}


def rules(ratio, thresholds=None, scale=1.0):
    """Apply the rules to feature/baseline ratios (floats or numpy arrays). `scale`
    multiplies every threshold (scale < 1 = more sensitive); used only for the
    sensitivity sweep in evaluate.py."""
    t = {k: v * scale for k, v in (thresholds or DEFAULT_THRESHOLDS).items()}
    # Multi-label candidates: ocular and muscle artifacts can co-occur.
    ocular = (np.asarray(ratio['frontal_p2p_uv']) >= t['ocular_p2p']) & \
             (np.asarray(ratio['frontal_low_power']) >= t['ocular_low_power'])
    muscle = (np.asarray(ratio['temporal_high_power']) >= t['muscle_high_power']) & \
             (np.asarray(ratio['temporal_line_diff_uv']) >= t['muscle_line_diff'])
    movement = (np.asarray(ratio['global_p2p_uv']) >= t['movement_p2p']) & ~ocular & ~muscle
    return {'ocular_candidate': ocular, 'muscle_candidate': muscle,
            'movement_candidate': movement}


def predict_candidates(feat, baseline, thresholds=None):
    """Transparent provisional rules; thresholds must be validated, not optimized on test."""
    ratio = ratios(feat, baseline)
    flags = {k: bool(v) for k, v in rules(ratio, thresholds).items()}
    return {**flags, **{f'ratio_{k}': round(v, 4) for k, v in ratio.items()}}
