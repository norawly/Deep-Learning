"""B0 (LFCC + LR / GMM), B1 (AASIST wrapper), TriBranch (+ ablations).
Uniform interface: model(x:(B,T) float) -> logits (B,2); class 1 = spoof (positive). score = logit1 - logit0.
model(x, extra=True) -> (logits, dict(emb=..., [w=..., hA/hB/hC=..., act=...]))
"""
import importlib.util, json, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torchaudio
from pipeline.common import *


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================ B0: LFCC classical
class LFCCFront(nn.Module):
    def __init__(self, n_lfcc=20):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(sample_rate=SR, n_filter=70, n_lfcc=n_lfcc, f_min=0.0, f_max=8000.0,
                                               speckwargs=dict(n_fft=512, win_length=400, hop_length=160))

    @torch.no_grad()
    def frames(self, x):  # (B,T) -> (B,40,N): static + delta
        with torch.autocast("cuda", enabled=False):
            c = self.lfcc(x.float())
            return torch.cat([c, torchaudio.functional.compute_deltas(c)], 1)

    def stats(self, x):  # (B,80)
        f = self.frames(x)
        return torch.cat([f.mean(-1), f.std(-1)], 1)


class LFCCLogReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = LFCCFront()
        self.register_buffer("mu", torch.zeros(80)); self.register_buffer("sd", torch.ones(80))
        self.lin = nn.Linear(80, 1)

    def forward(self, x, extra=False):
        s = self.lin((self.front.stats(x) - self.mu) / self.sd)[:, 0]
        lg = torch.stack([torch.zeros_like(s), s], 1)
        return (lg, dict(emb=self.front.stats(x))) if extra else lg


class LFCCGMM(nn.Module):
    """Two diagonal GMMs on 40-d LFCC(+delta) frames; score = mean frame log-likelihood ratio (spoof - bona)."""
    def __init__(self, k=64, d=40):
        super().__init__()
        self.front = LFCCFront()
        for n in ("b", "s"):
            self.register_buffer(f"w_{n}", torch.full((k,), 1.0 / k)); self.register_buffer(f"mu_{n}", torch.zeros(k, d))
            self.register_buffer(f"var_{n}", torch.ones(k, d))
        self.register_buffer("gm", torch.zeros(d)); self.register_buffer("gs", torch.ones(d))

    def _ll(self, f, n):  # f (B,N,d) -> (B,N)
        w, mu, var = getattr(self, f"w_{n}"), getattr(self, f"mu_{n}"), getattr(self, f"var_{n}")
        diff = f[:, :, None, :] - mu[None, None]
        lp = -0.5 * ((diff ** 2 / var).sum(-1) + torch.log(var).sum(-1) + f.shape[-1] * math.log(2 * math.pi))
        return torch.logsumexp(lp + torch.log(w), -1)

    def forward(self, x, extra=False):
        f = ((self.front.frames(x).transpose(1, 2)) - self.gm) / self.gs
        s = (self._ll(f, "s") - self._ll(f, "b")).mean(1)
        lg = torch.stack([torch.zeros_like(s), s], 1)
        return (lg, dict(emb=f.mean(1))) if extra else lg


# ============================================================================ B1: AASIST (official code, from scratch)
def build_aasist():
    p = ROOT / "third_party" / "aasist" / "models" / "AASIST.py"
    spec = importlib.util.spec_from_file_location("aasist_official", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cfg = json.loads((ROOT / "third_party" / "aasist" / "config" / "AASIST.conf").read_text())["model_config"]
    return mod.Model(cfg)


class AASISTWrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = build_aasist()

    def forward(self, x, extra=False):
        h, out = self.m(x)
        # official code: index 1 = bonafide. Flip so that index 1 = spoof (our convention).
        lg = out.flip(1)
        return (lg, dict(emb=h)) if extra else lg


# ============================================================================ TriBranch
class SincConv(nn.Module):
    def __init__(self, out_ch=32, k=129, sr=SR, min_low=50.0, min_band=50.0):
        super().__init__()
        self.out_ch, self.k, self.sr, self.min_low, self.min_band = out_ch, k, sr, min_low, min_band
        mel = np.linspace(2595 * np.log10(1 + 30 / 700), 2595 * np.log10(1 + (sr / 2 - min_low - min_band) / 700), out_ch + 1)
        hz = 700 * (10 ** (mel / 2595) - 1)
        self.low = nn.Parameter(torch.tensor(hz[:-1], dtype=torch.float32).view(-1, 1))
        self.band = nn.Parameter(torch.tensor(np.diff(hz), dtype=torch.float32).view(-1, 1))
        n = torch.arange(-(k // 2), k // 2 + 1, dtype=torch.float32)
        self.register_buffer("n", n.view(1, -1) / sr)
        self.register_buffer("win", torch.hamming_window(k, periodic=False))

    def forward(self, x):  # (B,1,T)
        low = self.min_low + self.low.abs()
        high = torch.clamp(low + self.min_band + self.band.abs(), self.min_low, self.sr / 2)
        band = (high - low)[:, 0]
        def sinc(f):
            a = 2 * math.pi * f * self.n
            z = a == 0
            a_safe = torch.where(z, torch.ones_like(a), a)  # avoid 0/0 -> NaN gradients at the centre tap
            return torch.where(z, torch.ones_like(a), torch.sin(a_safe) / a_safe)
        f = (2 * high * sinc(high) - 2 * low * sinc(low)) * self.win
        f = f / (2 * band[:, None] + 1e-8)
        return F.conv1d(x, f.view(self.out_ch, 1, self.k), padding=self.k // 2)


class Res1D(nn.Module):
    def __init__(self, i, o, s, k=7):
        super().__init__()
        self.c1 = nn.Conv1d(i, o, k, s, k // 2, bias=False); self.b1 = nn.BatchNorm1d(o)
        self.c2 = nn.Conv1d(o, o, k, 1, k // 2, bias=False); self.b2 = nn.BatchNorm1d(o)
        self.sk = nn.Conv1d(i, o, 1, s, bias=False) if (i != o or s != 1) else nn.Identity()

    def forward(self, x):
        y = F.leaky_relu(self.b1(self.c1(x)), 0.2)
        return F.leaky_relu(self.b2(self.c2(y)) + self.sk(x), 0.2)


def stat_pool(x):  # (B,C,T) -> (B,2C)
    return torch.cat([x.mean(-1), x.std(-1)], 1)


class BranchA(nn.Module):  # raw waveform: codec / vocoder traces
    def __init__(self, d):
        super().__init__()
        self.sinc = SincConv(32, 129); self.bn = nn.BatchNorm1d(32)
        ch = [32, 32, 48, 64, 64, 64]
        self.blocks = nn.ModuleList([Res1D(ch[i], ch[i + 1], 2) for i in range(5)])
        self.fc = nn.Sequential(nn.Linear(128, d), nn.LayerNorm(d))

    def forward(self, x):
        h = F.max_pool1d(F.leaky_relu(self.bn(torch.abs(self.sinc(x.unsqueeze(1)))), 0.2), 4)
        for b in self.blocks:
            h = b(h)
        return self.fc(stat_pool(h)), h.abs().mean(1)  # emb, (B,T') activation profile


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class BranchB(nn.Module):  # log-mel spectrogram: spectral artefacts
    def __init__(self, d):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=512, win_length=400, hop_length=160, n_mels=64, f_min=20, f_max=8000)
        self.net = nn.Sequential(cbr(1, 16), nn.MaxPool2d(2), cbr(16, 32), cbr(32, 32), nn.MaxPool2d(2), cbr(32, 48), cbr(48, 48),
                                 nn.MaxPool2d(2), cbr(48, 64), nn.MaxPool2d((2, 1)))  # (B,64,4,50)
        self.fc = nn.Sequential(nn.Linear(2 * 64 * 4, d), nn.LayerNorm(d))
        self.last_mel = None

    def forward(self, x, keep_grad=False):
        with torch.autocast("cuda", enabled=False):
            m = torch.log(self.mel(x.float()) + 1e-6)
            m = (m - m.mean((1, 2), keepdim=True)) / (m.std((1, 2), keepdim=True) + 1e-5)
        if keep_grad:
            m.retain_grad(); self.last_mel = m
        h = self.net(m.unsqueeze(1))
        B, C, Fq, T = h.shape
        z = h.reshape(B, C * Fq, T)
        return self.fc(stat_pool(z)), h.abs().mean((1, 2))


class BranchC(nn.Module):  # frame prosody: energy, ZCR, flux, centroid, F0 -> BiGRU (rhythm, pauses, splices)
    def __init__(self, d, hop=160):
        super().__init__()
        self.hop = hop
        self.register_buffer("win", torch.hann_window(400))
        self.inp = nn.Sequential(nn.Linear(6, 32), nn.ReLU())
        self.gru = nn.GRU(32, 48, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(2 * 96, d), nn.LayerNorm(d))

    @torch.no_grad()
    def feats(self, x):
        x = x.float()
        S = torch.stft(x, 512, self.hop, 400, self.win, center=True, return_complex=True).abs()  # (B,257,N)
        N = S.shape[-1]
        fr = F.pad(x, (200, 200), mode="reflect").unfold(-1, 400, self.hop)[:, :N]  # (B,N,400)
        logE = torch.log((fr ** 2).mean(-1) + 1e-8)
        zcr = (fr[..., 1:].sign() != fr[..., :-1].sign()).float().mean(-1)
        P = S / (S.sum(1, keepdim=True) + 1e-8)
        flux = torch.cat([torch.zeros_like(P[:, :1, :1]).squeeze(1), (P[:, :, 1:] - P[:, :, :-1]).pow(2).sum(1).sqrt()], 1)
        fr_hz = torch.linspace(0, SR / 2, 257, device=x.device).view(1, -1, 1)
        cent = (P * fr_hz).sum(1) / 4000.0
        try:
            f0 = torchaudio.functional.detect_pitch_frequency(x, SR, frame_time=self.hop / SR, win_length=30, freq_low=60, freq_high=400)
            f0 = F.interpolate(f0.unsqueeze(1), size=N, mode="linear", align_corners=False)[:, 0]
        except Exception:
            f0 = torch.full_like(logE, 100.0)
        voiced = (logE > logE.amax(1, keepdim=True) - 6.0).float()  # within ~26 dB of loudest frame
        lf0 = torch.log(f0.clamp(50, 500)) * voiced
        def inorm(v):
            return (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-5)
        return torch.stack([inorm(logE), inorm(zcr), inorm(flux), inorm(cent), inorm(lf0), voiced], -1)  # (B,N,6)

    def forward(self, x):
        f = self.feats(x)
        o, _ = self.gru(self.inp(f))
        return self.fc(torch.cat([o.mean(1), o.amax(1)], 1)), o.norm(dim=-1)


class TriBranch(nn.Module):
    def __init__(self, branches="ABC", d=128):
        super().__init__()
        self.branches = branches
        self.A = BranchA(d) if "A" in branches else None
        self.B = BranchB(d) if "B" in branches else None
        self.C = BranchC(d) if "C" in branches else None
        nb = len(branches)
        self.gate = nn.Sequential(nn.Linear(nb * d, 64), nn.ReLU(), nn.Linear(64, nb)) if nb > 1 else None
        self.cls = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))
        self.d = d

    def forward(self, x, extra=False, keep_grad=False):
        hs, acts, full_h, full_a = [], [], {}, {}
        for name in "ABC":
            if name in self.branches:
                m = getattr(self, name)
                h, a = m(x, keep_grad) if name == "B" else m(x)
                hs.append(h); full_h[name] = h
                full_a[name] = F.adaptive_avg_pool1d(a.unsqueeze(1).float(), 50)[:, 0]
        if self.gate is not None:
            w = F.softmax(self.gate(torch.cat(hs, 1)).float(), -1)
            fused = sum(w[:, i:i + 1].to(hs[i].dtype) * hs[i] for i in range(len(hs)))
        else:
            w = torch.ones(x.shape[0], 1, device=x.device); fused = hs[0]
        lg = self.cls(fused)
        if not extra:
            return lg
        W = torch.zeros(x.shape[0], 3, device=x.device)
        idx = ["ABC".index(c) for c in self.branches]
        W[:, idx] = w
        ex = dict(emb=fused, w=W)
        for name in "ABC":
            ex["h" + name] = full_h.get(name, torch.zeros(x.shape[0], self.d, device=x.device))
            ex["act" + name] = full_a.get(name, torch.zeros(x.shape[0], 50, device=x.device))
        return lg, ex


def build_model(name, branches="ABC"):
    if name == "b0_lr": return LFCCLogReg()
    if name == "b0_gmm": return LFCCGMM()
    if name == "aasist": return AASISTWrap()
    if name == "tribranch": return TriBranch(branches)
    raise ValueError(name)
