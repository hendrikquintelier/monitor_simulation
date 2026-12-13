import tempfile
import unittest
from pathlib import Path
import numpy as np
from acquisition import quantize
from buffering import Ring
from main import clean
from processing import Monitor, Detector
from throughput import simulate


class Tests(unittest.TestCase):
    def test_adc(self):
        codes, clipped = quantize(np.array([-2., 0., 2.]))
        self.assertEqual(codes.tolist(), [-8192, 0, 8191])
        self.assertEqual(clipped, 2)

    def test_wrap(self):
        r = Ring(3)
        for i in range(7):
            r.push(i, np.arange(i*10, i*10+10))
        np.testing.assert_array_equal(np.concatenate(list(r.read(4,7))), np.arange(40,70))
        with self.assertRaises(BufferError):
            list(r.read(3,6))
        with self.assertRaises(ValueError):
            r.push(8, np.arange(10))

    def test_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('first.raw','other.csv'):
                (root/name).touch()
            clean(root)
            self.assertEqual(list(root.iterdir()), [root/'other.csv'])

    def test_queue(self):
        self.assertGreater(simulate(interval_ms=500)['dropped'], 0)
        self.assertEqual(simulate(interval_ms=2500)['dropped'], 0)

    def test_frequency(self):
        m = Monitor()
        x = np.cos(2*np.pi*21.35e6*np.arange(125000)/125e6)
        for _ in range(3):
            narrow, broad = m.step(np.tile(x.astype('f'), (4,1)))
        self.assertEqual(narrow[0].argmax(), 1150)
        self.assertEqual(broad[0].argmax(), round(21.35/125*16384))
        self.assertEqual(m.frames*16384+m.tail.shape[1], 375000)
