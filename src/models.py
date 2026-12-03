"""Per-window model fitting: closed-form, fixed shared structure.

Representations:
  signal_features : naive signal-space baseline (log band energies + log std)
  ar_features     : ridge AR(p) coefficients + log residual/signal scale
  pole_features   : mechanistic reparametrization of AR fit (dominant poles)
  ESN.readout     : ridge readout on a fixed shared random reservoir
"""
import numpy as np


def signal_features(Y, n_bands=8):
    out = []
    for y in Y:
        spec = np.abs(np.fft.rfft(y)) ** 2
        bands = np.array_split(spec[1:], n_bands)
        out.append(np.r_[[np.log(b.sum() + 1e-12) for b in bands],
                         np.log(y.std() + 1e-12)])
    return np.asarray(out)


def fit_ar_window(y, p=10, lam=1e-3):
    y = np.asarray(y, float)
    L = y.size
    X = np.column_stack([y[p - 1 - k: L - 1 - k] for k in range(p)])
    t = y[p:]
    a = np.linalg.solve(X.T @ X + lam * L * np.eye(p), X.T @ t)
    resid = t - X @ a
    return a, np.log(resid.std() + 1e-12), np.log(y.std() + 1e-12)


def ar_features(Y, p=10):
    A, scales = [], []
    for y in Y:
        a, lr, ls = fit_ar_window(y, p)
        A.append(a)
        scales.append([lr, ls])
    return np.asarray(A), np.asarray(scales)


def pole_features(A, n_pairs=4):
    """Dominant-pole coordinates: per kept pole (angle, -log|z|), selected by
    radius, then sorted by angle for a canonical ordering."""
    out = []
    for a in A:
        roots = np.roots(np.r_[1.0, -a])
        roots = roots[roots.imag >= -1e-9]
        roots = roots[np.argsort(-np.abs(roots))][:n_pairs]
        roots = roots[np.argsort(np.angle(roots))]
        feat = []
        for z in roots:
            feat += [np.angle(z), -np.log(np.abs(z) + 1e-9)]
        feat += [0.0, 3.0] * (n_pairs - len(roots))
        out.append(feat)
    return np.asarray(out)


def _envelope(Y, band, fs, stages):
    """Canonical demodulation: bandpass around excited resonances FIRST, then
    Hilbert envelope, then decimate. Without the bandpass the impact rhythm is
    buried under broadband noise and low-frequency machine components."""
    from scipy.signal import butter, decimate, hilbert, sosfiltfilt
    Y = np.asarray(Y, np.float64)
    if band is not None:
        sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
        Y = sosfiltfilt(sos, Y, axis=-1)
    env = np.abs(hilbert(Y, axis=-1))
    for q in stages:
        env = decimate(env, q, ftype="fir", axis=-1)
    return env


def envelope_features(Y, stages=(8, 4), p=16, band=None, fs=64000):
    """Slow half of the chart: AR model of the band-limited envelope. The
    carrier AR sees which resonances ring; the envelope AR sees the impact
    rhythm (bearing characteristic frequencies and their modulation)."""
    env = _envelope(Y, band, fs, stages)
    A, S = [], []
    for e in env:
        mu = e.mean()
        a, lr, ls = fit_ar_window(e - mu, p)
        A.append(a)
        S.append([np.log(mu + 1e-12), ls, lr])
    return np.asarray(A), np.asarray(S)


def envelope_spectrum_features(Y, stages=(8, 4), n_bands=12, fmax=600.0,
                               band=None, fs=64000):
    """Log band energies of the envelope spectrum, the field-standard
    representation (baseline)."""
    env = _envelope(Y, band, fs, stages)
    fs_env = fs / np.prod(stages)
    out = []
    for e in env:
        spec = np.abs(np.fft.rfft(e - e.mean())) ** 2
        freqs = np.fft.rfftfreq(e.size, 1.0 / fs_env)
        keep = (freqs > 5.0) & (freqs < fmax)
        bands = np.array_split(spec[keep], n_bands)
        out.append(np.r_[[np.log(b.sum() + 1e-12) for b in bands],
                         np.log(e.mean() + 1e-12), np.log(e.std() + 1e-12)])
    return np.asarray(out)


class ESN:
    """Fixed shared random reservoir; per-window identifiable ridge readout."""

    def __init__(self, n=64, sr=0.9, input_scale=0.5, leak=1.0, seed=0):
        rng = np.random.default_rng(seed)
        W = rng.standard_normal((n, n)) / np.sqrt(n)
        ev = np.max(np.abs(np.linalg.eigvals(W)))
        self.W = (sr / ev) * W
        self.win = input_scale * rng.standard_normal(n)
        self.n, self.leak = n, leak

    def readout_features(self, Y, norm_const, washout=100, lam=1e-2, chunk=64):
        B, L = Y.shape
        n = self.n
        out = np.zeros((B, n + 1))
        U = np.asarray(Y, np.float64) / norm_const
        for s0 in range(0, B, chunk):
            Yc = U[s0:s0 + chunk]
            b = Yc.shape[0]
            H = np.zeros((b, n))
            states = np.empty((b, L - 1, n), dtype=np.float32)
            for t in range(L - 1):
                Hn = np.tanh(Yc[:, t:t + 1] * self.win[None, :] + H @ self.W.T)
                H = (1.0 - self.leak) * H + self.leak * Hn
                states[:, t] = H
            S = states[:, washout:, :].astype(np.float64)      # (b, T, n)
            T = S.shape[1]
            ones = np.ones((b, T, 1))
            S1 = np.concatenate([S, ones], axis=2)             # (b, T, n+1)
            tgt = Yc[:, washout + 1: L]                        # (b, T)
            G = np.einsum("btm,btn->bmn", S1, S1)
            cvec = np.einsum("btm,bt->bm", S1, tgt)
            G += lam * T * np.eye(n + 1)[None]
            out[s0:s0 + b] = np.linalg.solve(G, cvec[..., None])[..., 0]
        return out
