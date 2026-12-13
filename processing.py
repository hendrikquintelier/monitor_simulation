import numpy as np
from scipy import signal, fft
import config as c


class Monitor:
    def __init__(self):
        n = c.ADC // 1000
        self.mix = np.exp(-2j*np.pi*c.FC*np.arange(n)/c.ADC).astype('F')
        self.rotation = np.exp(-2j*np.pi*(c.FC % 1000)/1000)
        self.phase = 1
        self.filters = []
        fs = c.ADC
        for d in (5, 5, 2):
            sos = signal.iirdesign(1e6, fs/(2*d), .1, 80, fs=fs,
                                   output='sos').astype('f')
            self.filters.append((d, sos, np.zeros((len(sos), c.CHANNELS, 2), 'F')))
            fs //= d
        self.tail = np.empty((c.CHANNELS, 0), 'f')
        self.frames = 0
        self.windows = [signal.windows.hann(k).astype('f') for k in (2500, c.FFT)]

    def step(self, adc):
        x = adc * self.mix * np.complex64(self.phase)
        self.phase *= self.rotation
        for d, sos, state in self.filters:
            x, state[:] = signal.sosfilt(sos, x, zi=state)
            x = x[:, ::d]
        narrow = fft.fftshift(fft.fft(x*self.windows[0]), axes=-1)[:, 250:2251]
        data = np.concatenate((self.tail, adc), axis=1)
        end = data.shape[1] // c.FFT * c.FFT
        self.tail = data[:, end:].copy()
        blocks = data[:, :end].reshape(c.CHANNELS, -1, c.FFT)
        self.frames += blocks.shape[1]
        broad = fft.rfft(blocks*self.windows[1])
        return abs(narrow)**2, (abs(broad)**2).mean(axis=1)


class Detector:
    def __init__(self, width):
        self.total = np.zeros((c.CHANNELS, width))
        self.prev = False
        self.active = False
        self.history = []

    def step(self, power, end):
        if end <= c.CAL_MS:
            self.total += power
            return None
        db = 10*np.log10(np.maximum(power, 1e-20) /
                         np.maximum(self.total*4/c.CAL_MS, 1e-20))
        self.history.append(db.max(axis=0))
        above = db > c.THRESHOLD_DB
        confirmed = above & self.prev
        self.prev = above
        rising = confirmed.any() and not self.active
        self.active = confirmed.any()
        if rising:
            ch, k = np.unravel_index(np.where(confirmed, db, -np.inf).argmax(), db.shape)
            return int(ch), int(k), float(db[ch,k])
