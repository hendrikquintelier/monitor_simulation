# monitor_simulation

## ETpathfinder streaming simulation (WSL / Linux)

Run in a Python virtual environment with Python 3.10+.

    python -m pip install -r requirements.txt
    python -m unittest -v
    python main.py

The original monitor.py is a separate IQ demo. Configure the new model in config.py.
Keep the 1 ms block and fixed sample rates for the supplied filters and FFT bins.
Use MS in multiples of four and CAL_MS in positive multiples of four.
For a quick single-channel run set CHANNELS = 1.

Each run clears only output/events.csv, metrics.json, spectra.png and first.raw
inside output. Move results elsewhere to retain them. Run one instance at a time.
SAVE_RAW writes only the first complete window (200 MB by default), native
int16 ordered by millisecond, zero-based channel, then sample within the ms.

### Signal model

Four simulated probes share a 500 MS/s time grid. White input noise (100 µV RMS),
2 mV peak pickup at 21.2 MHz, a 21.35 MHz tone at 200–232 ms and a 1 µs
pulse at 215 ms feed a 30 dB gain stage and an illustrative eighth-order
48 MHz Butterworth filter. Sample every fourth point and quantize at ±1 V,
14 bits. These are engineering assumptions. Hardware response, clock jitter,
LNA compression, coupling and PDH susceptibility require measurements.

Stateful complex mixing and elliptic low-pass stages decimate by 5 × 5 × 2.
Hann FFTs cover ±1 MHz at 1 kHz spacing. Simultaneous 16384-point real FFTs
cover DC to 62.5 MHz. Each ms averages the completed broadband frames.
The final partial frame stays in memory and is counted separately.
Both detectors average four 1 ms contributions. The first 64 ms train the baseline.
Two consecutive updates above +9 dB in the same channel and bin trigger
one row on the rising edge per band. Overlapping signals can merge.
A short pulse can be missed. Two rows can describe one physical disturbance.

The ring retains 250 one-ms blocks. For each trigger read [trigger−100, trigger+100)
ms and check block indices and CRC32 against ingestion. Incomplete windows
are flagged. This offline model pauses during writes. It cannot certify FPGA timing.
metrics.json reports pipeline time excluding plotting, wall time divided by
simulated duration, Linux peak RSS and sample counts. Plot history grows with MS.
Use throughput.simulate for long runs without waveform generation.

### Capacity model

An independent one-hour periodic queue model assumes 1500 MB/s shared memory,
100 MB/s output, 512 MB extra queue capacity and no merging. Whole events
arrive instantaneously. Acquisition writes have priority. No FFT traffic,
DMA contention, read deadlines or burst jitter are modeled. Counts describe
queue admission only. Adapt rates to measured hardware before drawing conclusions.
