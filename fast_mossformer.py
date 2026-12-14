"""
Batched decoding for MossFormer2_SE_48K (same model, same windows, same sound).

ClearVoice decodes long audio in 4 s windows with a 3 s stride, one window per model
call. On an RTX 3060 that is launch bound: about 75k tiny kernels a minute of audio,
with the GPU busy 0.9 s of every 4.8 s. This replaces the library's
decode_one_audio_mossformer2_se_48k with a version that sends `batch` windows per
model call. Features, STFT, ISTFT and the kept edges are the library's own, so only
the batching differs. On a 60 s clip it went from 4.3 s to about 1.5 s (14x to 41x
real time), 55 to 61 dB SNR against the stock path (the stock path differs from
itself by about 44 dB, because the fbank uses dither).

Set CV_MOSS_BATCH=1 to keep the stock decoder. Audio up to 20 s (one pass) always
uses the stock decoder.
"""
import os

import numpy as np
import torch
import torchaudio

DEFAULT_BATCH = 16
_stock = None


def _feats(seg, args):
    from clearvoice.utils.misc import compute_fbank
    fb = compute_fbank(seg.unsqueeze(0), args)
    tr = torch.transpose(fb, 0, 1)
    d1 = torchaudio.functional.compute_deltas(tr)
    d2 = torchaudio.functional.compute_deltas(d1)
    return torch.cat([fb, torch.transpose(d1, 0, 1), torch.transpose(d2, 0, 1)], dim=1)


def _decoder(stock, batch):
    import clearvoice.utils.decode as cvd
    from clearvoice.utils.misc import stft, istft

    def decode(model, device, inputs, args):
        inputs = inputs[0, :]
        if inputs.shape[0] <= args.sampling_rate * args.one_time_decode_length:
            return stock(model, device, inputs[None], args)
        inputs = inputs * cvd.MAX_WAV_VALUE
        window = int(args.sampling_rate * args.decode_window)
        stride = int(window * 0.75)
        t = inputs.shape[0]
        # same padding as the stock decoder
        if t < window:
            inputs = np.concatenate([inputs, np.zeros(window - t)], 0)
        elif t < window + stride:
            inputs = np.concatenate([inputs, np.zeros(window + stride - t)], 0)
        elif (t - window) % stride != 0:
            inputs = np.concatenate([inputs, np.zeros(t - (t - window) // stride * stride)], 0)
        audio = torch.from_numpy(inputs).type(torch.FloatTensor)
        t = audio.shape[0]
        outputs = torch.from_numpy(np.zeros(t))
        give_up = (window - stride) // 2
        starts = list(range(0, t - window + 1, stride))
        for b in range(0, len(starts), batch):
            idx = starts[b:b + batch]
            segs = [audio[i:i + window] for i in idx]
            fb = torch.stack([_feats(s, args) for s in segs]).to(device)
            with torch.no_grad():
                masks = model(fb)[-1].detach().cpu()
            for k, i in enumerate(idx):
                ms = stft(segs[k], args).cpu() * masks[k:k + 1].permute(2, 1, 0)
                out = istft(ms[:, :, 0] + 1j * ms[:, :, 1], args, window)
                if i == 0:
                    outputs[i:i + window - give_up] = out[:-give_up]
                else:
                    out = out[-window:]
                    outputs[i + give_up:i + window - give_up] = out[give_up:-give_up]
        return outputs.numpy() / cvd.MAX_WAV_VALUE

    return decode


def install(batch=None):
    """Swap in the batched decoder. Safe to call more than once. Returns the batch size used."""
    global _stock
    import clearvoice.utils.decode as cvd
    if batch is None:
        batch = int(os.environ.get("CV_MOSS_BATCH", DEFAULT_BATCH))
    if _stock is None:
        _stock = cvd.decode_one_audio_mossformer2_se_48k
    cvd.decode_one_audio_mossformer2_se_48k = _stock if batch <= 1 else _decoder(_stock, batch)
    return batch
