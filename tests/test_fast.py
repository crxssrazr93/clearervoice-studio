"""CPU checks for the speed changes, with stand-in models (no weights, no GPU).

Run from the app folder: .venv/bin/python -m unittest tests.test_fast
"""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import clearvoice.utils.decode as cvd  # noqa: E402
import fast_mossformer  # noqa: E402
from dereverb import CHUNK, Dereverb  # noqa: E402

# the FFT and decode settings of config/inference/MossFormer2_SE_48K.yaml
ARGS = SimpleNamespace(sampling_rate=48000, one_time_decode_length=20, decode_window=4,
                       win_type="hamming", win_len=1920, win_inc=384, fft_len=1920, num_mels=60)


class MaskModel(torch.nn.Module):
    """Returns a mask that varies over time and frequency but ignores the (dithered) features."""

    def forward(self, fb):
        b, t, _ = fb.shape
        f = ARGS.fft_len // 2 + 1
        tt = torch.arange(t, dtype=torch.float32)[:, None]
        ff = torch.arange(f, dtype=torch.float32)[None, :]
        return [(0.5 + 0.4 * torch.sin(0.1 * tt + 0.01 * ff)).expand(b, t, f)]


class TestMossFormerBatch(unittest.TestCase):
    def tearDown(self):
        fast_mossformer.install(1)

    def _run(self, seconds):
        x = np.random.default_rng(0).standard_normal((1, int(seconds * ARGS.sampling_rate))) * 0.1
        stock = fast_mossformer._stock or cvd.decode_one_audio_mossformer2_se_48k
        a = stock(MaskModel(), "cpu", x, ARGS)
        fast_mossformer.install(5)
        b = cvd.decode_one_audio_mossformer2_se_48k(MaskModel(), "cpu", x, ARGS)
        return a, b

    def test_long_audio_matches_stock(self):
        for seconds in (21, 47.3, 60):  # partial last batch, odd padding, exact stride
            a, b = self._run(seconds)
            self.assertEqual(a.shape, b.shape)
            self.assertLess(np.abs(a - b).max(), 1e-6, seconds)

    def test_short_audio_uses_stock(self):
        a, b = self._run(5)
        self.assertLess(np.abs(a - b).max(), 1e-6)

    def test_batch_one_restores_stock(self):
        fast_mossformer.install(8)
        fast_mossformer.install(8)
        fast_mossformer.install(1)
        self.assertIs(cvd.decode_one_audio_mossformer2_se_48k, fast_mossformer._stock)


class Half(torch.nn.Module):
    def forward(self, x):  # (B, 2, n) -> (B, 2, n), like the one stem model
        return x * 0.5


class TestDereverbOverlapAdd(unittest.TestCase):
    def test_fp16_flag_off_on_cpu_keeps_overlap_add(self):
        d = Dereverb.__new__(Dereverb)
        d.torch, d.device, d.fp16, d.model = torch, "cpu", False, Half()
        x = np.random.default_rng(1).standard_normal((2, CHUNK * 3 + 1234)).astype(np.float32)
        y = d._demix(x)
        self.assertEqual(y.shape, x.shape)
        self.assertLess(np.abs(y - 0.5 * x).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
