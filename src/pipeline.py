"""The paper's pipeline in one place, with the Paderborn settings.

chart          : 45-d model-space chart per vibration window
OrbitDetector  : whitened distance to the nearest healthy condition centroid
unit_threshold : unit-level cross-conformal alarm threshold
order_spectrum : envelope spectrum of a record on a shaft-order grid
type_fault     : physics-anchored typing, outer vs inner race

The experiment scripts inline the same steps.
"""
import numpy as np

from . import anchors, geometry, models

BAND = (2000.0, 12000.0)            # excited resonance band (Hz)
STAGES = (8, 4)                     # envelope decimation factors
ORDERS = np.arange(0.005, 16.0, 0.005)


def chart(Y, fs=64000):
    """Carrier AR(24) + 2 scales, envelope AR(16) + 3 scales -> (n, 45)."""
    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, stages=STAGES, band=BAND, fs=fs)
    return np.hstack([A_c, S_c, A_e, S_e])


class OrbitDetector:
    """Fit on healthy windows and their condition labels; score any window.
    No condition label is needed at scoring time."""

    def fit(self, X, cond):
        self.scaler = geometry.Standardizer().fit(X)
        Xs = self.scaler.transform(X)
        self.W = geometry.fit_whitener(Xs, cond)
        self.centroids = geometry.healthy_centroids(Xs @ self.W, cond)
        return self

    def score(self, X):
        Xw = self.scaler.transform(X) @ self.W
        r = geometry.nearest_centroid_center(Xw, self.centroids)
        return np.linalg.norm(r, axis=1)


def unit_threshold(X, cond, unit, alpha=0.05):
    """Refit without each healthy unit, score that unit's windows, and return
    the (1 - alpha) quantile of the pooled out-of-unit scores."""
    held = []
    for u in np.unique(unit):
        m = unit == u
        held.append(OrbitDetector().fit(X[~m], cond[~m]).score(X[m]))
    return float(np.quantile(np.concatenate(held), 1 - alpha))


def order_spectrum(x, rpm, fs=64000, orders=ORDERS):
    """Band-passed envelope power spectrum of one record, resampled on a
    shaft-order grid using the measured speed."""
    env = models._envelope(np.asarray(x, np.float64)[None], BAND, fs, STAGES)[0]
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(env.size, np.prod(STAGES) / fs)
    return np.interp(orders * rpm / 60.0, freqs, spec)


def type_fault(spectra, orders=ORDERS, tol_rel=0.025, tol_min=0.06):
    """Average one bearing's order spectra and compare the outer- and
    inner-race anchor energies (anchors.BPFO / anchors.BPFI, 6203 bearing).
    Returns ('OR' or 'IR', margin) with margin = log10(E_I / E_O); a margin
    near zero is a reason to abstain."""
    S = np.mean(np.atleast_2d(spectra), axis=0, keepdims=True)
    eo, ei = anchors.type_score(orders, S, tol_rel=tol_rel, tol_min=tol_min)
    margin = float(np.log10((ei[0] + 1e-12) / (eo[0] + 1e-12)))
    return ("IR" if ei[0] > eo[0] else "OR"), margin
