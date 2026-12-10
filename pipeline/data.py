import csv, io, math, random, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from pipeline.common import *

# ----------------------------------------------------------------------------- audio io
def _to_mono16k(x, sr):
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x.astype(np.float32)


def trim_silence(x, top_db=30, frame=400):
    """Cut leading/trailing frames quieter than max-frame-energy - top_db (silence-shortcut diagnostic)."""
    n = len(x) // frame
    if n < 3:
        return x
    e = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    keep = np.where(e > e.max() * 10 ** (-top_db / 20))[0]
    if len(keep) == 0:
        return x
    return x[keep[0] * frame: (keep[-1] + 1) * frame]


def fit_len(x, mode="center", rng=None):
    n = len(x)
    if n >= CLIP:
        s = (n - CLIP) // 2 if mode == "center" else (rng or random).randint(0, n - CLIP)
        return x[s:s + CLIP]
    return np.tile(x, math.ceil(CLIP / max(n, 1)))[:CLIP]


def read_clip(path, mode="center", trim=False, rng=None):
    """16 kHz mono, exactly CLIP samples. mode: 'random' (train) or 'center' (eval)."""
    info = sf.info(path)
    if not trim and info.samplerate == SR and info.frames >= CLIP:
        n = info.frames
        s = (n - CLIP) // 2 if mode == "center" else (rng or random).randint(0, n - CLIP)
        x, _ = sf.read(path, start=s, frames=CLIP, dtype="float32", always_2d=False)
        return x.mean(1).astype(np.float32) if x.ndim > 1 else x
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    x = _to_mono16k(x, sr)
    if trim:
        x = trim_silence(x)
    return fit_len(x, mode, rng)


# ----------------------------------------------------------------------------- corruptions / augmentation
def add_noise_snr(x, snr_db, rng):
    p = float((x ** 2).mean()) + 1e-12
    return (x + rng.standard_normal(len(x)).astype(np.float32) * math.sqrt(p / 10 ** (snr_db / 10))).astype(np.float32)


def telephone(x):
    """8 kHz sampling (4 kHz bandwidth) and back."""
    y = signal.resample_poly(x, 1, 2)
    return signal.resample_poly(y, 2, 1).astype(np.float32)[: len(x)]


def _ff(args, data):
    return subprocess.run([str(FFMPEG)] + args, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout


def codec_ffmpeg(x, kind):
    """(fallback, slow on Windows: ~150 ms per process spawn) kind: mp3_64k, mp3_128k, opus_16k, ... ; encode+decode through ffmpeg, return same-length float32."""
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    name, br = kind.split("_")
    base = ["-loglevel", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0"]
    if name == "mp3":
        enc = _ff(base + ["-c:a", "libmp3lame", "-b:a", br, "-f", "mp3", "pipe:1"], pcm)
        dec = _ff(["-loglevel", "error", "-f", "mp3", "-i", "pipe:0", "-f", "s16le", "-ar", "16000", "-ac", "1", "pipe:1"], enc)
    else:
        enc = _ff(base + ["-c:a", "libopus", "-b:a", br, "-application", "voip", "-f", "ogg", "pipe:1"], pcm)
        dec = _ff(["-loglevel", "error", "-f", "ogg", "-i", "pipe:0", "-f", "s16le", "-ar", "16000", "-ac", "1", "pipe:1"], enc)
    y = np.frombuffer(dec, dtype=np.int16).astype(np.float32) / 32767
    return fit_len(y, "center") if len(y) != len(x) else y


def codec_av(x, kind):
    """In-process MP3 / Opus encode+decode with PyAV (libmp3lame / libopus); ~50 ms, no process spawn."""
    import io, av
    name, br = kind.split("_"); bitrate = int(br[:-1]) * 1000
    cname, fmt = ("libmp3lame", "mp3") if name == "mp3" else ("libopus", "ogg")
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    out = av.open(buf, "w", format=fmt)
    st = out.add_stream(cname, rate=16000, layout="mono"); st.bit_rate = bitrate
    ctx = st.codec_context
    rs = av.AudioResampler(format=ctx.format.name, layout="mono", rate=16000, frame_size=ctx.frame_size or 0)
    fr = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono"); fr.sample_rate = 16000
    for f in rs.resample(fr) + rs.resample(None):
        for p in st.encode(f): out.mux(p)
    for p in st.encode(None): out.mux(p)
    out.close(); buf.seek(0)
    inp = av.open(buf); rs2 = av.AudioResampler(format="s16", layout="mono", rate=16000); ys = []
    for f in inp.decode(audio=0):
        for g in rs2.resample(f): ys.append(g.to_ndarray().reshape(-1))
    for g in rs2.resample(None): ys.append(g.to_ndarray().reshape(-1))
    inp.close()
    y = np.concatenate(ys).astype(np.float32) / 32767
    return fit_len(y, "center") if len(y) != len(x) else y


def codec(x, kind):
    try:
        return codec_av(x, kind)
    except Exception:
        return codec_ffmpeg(x, kind)


def _rand_fir(rng, taps=101, depth_db=15.0):
    f = np.sort(rng.uniform(100, 7900, size=rng.integers(2, 6)))
    freqs = np.concatenate([[0], f, [8000]])
    gains = 10 ** (-rng.uniform(0, depth_db, size=len(freqs)) / 20)
    return signal.firwin2(taps, freqs, gains, fs=SR)


def rawboost(x, rng):
    """RawBoost-style (Tak et al. 2022) series pipeline, simplified: LnL convolutive noise,
    ISD impulsive signal-dependent noise, SSI stationary signal-independent coloured noise."""
    peak = np.abs(x).max() + 1e-9
    y = x
    if rng.random() < 0.7:  # LnL: random band-wise filtering (+ mild non-linearity)
        y = signal.fftconvolve(y, _rand_fir(rng), mode="same")
        y = y + 0.1 * rng.uniform(0, 1) * np.tanh(3 * y) * 0.3
    if rng.random() < 0.5:  # ISD
        m = rng.random(len(y)) < rng.uniform(0, 0.1)
        y = y + m * y * rng.uniform(-1, 1, len(y)) * rng.uniform(0, 2)
    if rng.random() < 0.7:  # SSI
        n = signal.fftconvolve(rng.standard_normal(len(y)), _rand_fir(rng, depth_db=30), mode="same")
        snr = rng.uniform(10, 40)
        y = y + n * math.sqrt((y ** 2).mean() / 10 ** (snr / 10) / (n ** 2).mean() + 1e-12)
    y = y / (np.abs(y).max() + 1e-9) * peak
    return y.astype(np.float32)


class TrainAug:
    def __init__(self, p_raw=0.7, p_codec=0.35):
        self.p_raw, self.p_codec = p_raw, p_codec
        self.kinds = ["mp3_64k", "mp3_96k", "mp3_128k", "opus_12k", "opus_16k", "opus_24k"]

    def __call__(self, x, rng):
        if rng.random() < self.p_raw:
            x = rawboost(x, rng)
        if rng.random() < self.p_codec:
            try:
                x = codec(x, self.kinds[rng.integers(len(self.kinds))])
            except Exception:
                pass
        return x.astype(np.float32)


# ----------------------------------------------------------------------------- manifests / datasets
def load_manifest(name):
    df = pd.read_csv(MANIFESTS / f"{name}.csv")
    return df


class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, df, mode="center", trim=False, aug=None, seed=0, abs_paths=False):
        self.df = df.reset_index(drop=True)
        self.paths = self.df["path"].tolist()
        self.labels = self.df["label"].to_numpy()
        self.mode, self.trim, self.aug, self.seed, self.abs = mode, trim, aug, seed, abs_paths
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        p = self.paths[i] if self.abs else str(DATA / self.paths[i])
        rng_py = random.Random(hash((self.seed, self.epoch, i)) & 0xFFFFFFFF)
        try:
            x = read_clip(p, self.mode, self.trim, rng_py)
        except Exception as e:
            log(f"READ ERROR {p}: {e!r}")
            x = np.zeros(CLIP, np.float32)
        if self.aug is not None:
            x = self.aug(x, np.random.default_rng(abs(hash((self.seed, self.epoch, i))) % (2**32)))
        return torch.from_numpy(x), int(self.labels[i]), i


def make_loader(ds, batch, shuffle, workers=4, drop_last=False, persistent=True):
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
                                       persistent_workers=persistent and workers > 0, drop_last=drop_last, prefetch_factor=4 if workers else None)
