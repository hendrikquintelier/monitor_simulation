import csv
import json
from pathlib import Path
import resource
import time
import numpy as np
import config as c
from acquisition import stream
from processing import Detector, Monitor
from buffering import Ring
from throughput import simulate


def clean(folder):
    if folder.is_symlink():
        raise ValueError('Unsafe output directory')
    folder.mkdir(exist_ok=True)
    for name in ('events.csv', 'metrics.json', 'spectra.png', 'first.raw'):
        path = folder / name
        if path.is_symlink():
            raise ValueError('Unsafe output path')
        path.unlink(missing_ok=True)


def run():
    if c.RING_MS < c.PRE+c.POST or c.CAL_MS % 4 or c.MS < c.CAL_MS+4:
        raise ValueError('Check buffer size and calibration duration')
    out = Path(__file__).resolve().parent / 'output'
    clean(out)
    start = time.perf_counter()
    cpu = time.process_time()
    ring = Ring(c.RING_MS)
    monitor = Monitor()
    detectors = [Detector(2001), Detector(c.FFT//2+1)]
    events = []
    clips = saved = 0
    for i, (adc, count) in enumerate(stream()):
        clips += count
        ring.push(i, adc)
        powers = monitor.step(adc)
        if i % 4 == 0:
            sums = list(powers)
        else:
            for a, b in zip(sums, powers):
                a += b
        end = i+1
        if end % 4 == 0:
            for j, detector in enumerate(detectors):
                hit = detector.step(sums[j], end)
                if hit:
                    ch, k, db = hit
                    hz = k*c.ADC/c.FFT if j else c.FC+(k-1000)*1000
                    events.append(dict(trigger_ms=end, band=['narrow','broad'][j],
                                       channel=ch, Hz=hz, dB=db, capture='incomplete'))
        for event in events:
            trigger = event['trigger_ms']
            if trigger+c.POST == end and trigger >= c.PRE:
                blocks = ring.read(trigger-c.PRE, end)
                if c.SAVE_RAW and not saved:
                    with (out/'first.raw').open('xb') as f:
                        for block in blocks:
                            block.tofile(f)
                    saved = 1
                    event['capture'] = 'saved'
                else:
                    for _ in blocks:
                        pass
                    event['capture'] = 'verified'
    elapsed = time.perf_counter()-start
    samples = monitor.frames*c.FFT+monitor.tail.shape[1]
    if samples != c.MS*(c.ADC//1000):
        raise RuntimeError('Broadband sample count mismatch')
    metrics = dict(seconds=elapsed, cpu_seconds=time.process_time()-cpu,
                   RTF=elapsed*1000/c.MS, clipped=clips, samples_per_channel=samples,
                   tail_samples=monitor.tail.shape[1], triggers=len(events))
    with (out/'events.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, ['trigger_ms','band','channel','Hz','dB','capture'])
        writer.writeheader()
        writer.writerows(events)
    from visualization import plot
    plot(detectors, out/'spectra.png')
    metrics['peak_MiB_Linux'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    metrics['queue_by_interval_ms'] = {
        ms: simulate(interval_ms=ms, input_MB_s=c.ADC*c.CHANNELS*2/1e6,
                     event_ms=c.PRE+c.POST) for ms in (500, 1000, 2500)}
    report = json.dumps(metrics, indent=2)
    (out/'metrics.json').write_text(report)
    print(report)


if __name__ == '__main__':
    run()
