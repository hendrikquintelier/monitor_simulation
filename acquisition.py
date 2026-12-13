import numpy as np
from scipy.signal import butter, sosfilt
import config as c


def quantize(v):
    scale = 2 ** (c.BITS - 1)
    codes = np.rint(v * (scale / c.FULL_SCALE))
    return codes.clip(-scale, scale-1).astype(np.int16), int(
        np.count_nonzero((codes < -scale) | (codes >= scale)))


def stream():
    rng = np.random.default_rng(42)
    n = c.ANALOG // 1000
    t = np.arange(n) / c.ANALOG
    # Integer cycles per ms for all synthetic tones.
    phase = np.arange(c.CHANNELS)[:, None] * 0.4
    carrier = (2e-3*np.sin(2*np.pi*c.FC*t + phase)).astype('f')
    emi = (80e-6*np.sin(2*np.pi*21_350_000*t + phase*2)
           / (1 + phase)).astype('f')
    sos = butter(8, 48e6, fs=c.ANALOG, output='sos').astype('f')
    state = np.zeros((len(sos), c.CHANNELS, 2), 'f')
    for ms in range(c.MS):
        v = rng.standard_normal(carrier.shape, dtype='f') * 1e-4 + carrier
        if 200 <= ms < 232:
            v += emi
        if ms == 215:
            v[:, :500] += 0.01
        v, state = sosfilt(sos, v * 10**(c.GAIN_DB/20), zi=state)
        yield quantize(v[:, ::4])
