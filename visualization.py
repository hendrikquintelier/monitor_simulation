import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import config as c


def plot(detectors, path):
    fig, axes = plt.subplots(2, figsize=(10, 6), constrained_layout=True)
    for ax, detector, bounds in zip(axes, detectors, [
            (c.FC/1e6-1, c.FC/1e6+1), (0, c.ADC/2e6)]):
        data = np.array(detector.history)
        # Preserve narrow peaks when reducing the display resolution.
        bins = np.linspace(0, data.shape[1], 401, dtype=int)[:-1]
        img = np.maximum.reduceat(data, bins, axis=1)
        im = ax.imshow(img.T, origin='lower', aspect='auto', interpolation='nearest',
                       extent=(c.CAL_MS, c.CAL_MS+4*len(data), *bounds),
                       vmin=0, vmax=25, cmap='magma')
        ax.set_ylabel('MHz')
    axes[0].set_title('ETpathfinder | Peak across probes per 4 ms')
    axes[1].set_xlabel('Time (ms)')
    fig.colorbar(im, ax=axes, label='dB above baseline')
    fig.savefig(path)
    plt.close(fig)
