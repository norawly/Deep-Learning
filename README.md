# Lightweight Deep Learning for Detecting Synthetic and Manipulated Speech

Course project, **Deep Learning in Cybersecurity** (AITU, 2026-2027).
Author: Zhengisbay Nurali, CS-2411.

**Research question.** Can a small model (< 1 M parameters) trained on one benchmark (ASVspoof 2019 LA) detect synthetic speech it has not seen: real-world recordings, unseen codecs, compressed or noisy audio?

**Short answer (from the experiments below).** On the training benchmark, yes: our 0.5 M-parameter model reaches 7.2 % EER, close to the 0.3 M-parameter AASIST (3.5 %). Outside that benchmark, no: every model we trained, including AASIST, is near chance on In-the-Wild and on unseen codecs. Augmentation fixes robustness to noise and compression but does not fix generalisation. All numbers are recorded as obtained, with no tuning on test data.

## Results

Positive class = spoof. EER in %, lower is better. The threshold is chosen once on LA **dev** and applied unchanged to every test set. `n=3` means mean ± std over 3 seeds; other rows have a single seed.

| model | params | LA eval | In-the-Wild | CPU ms / 4 s clip | seeds |
|---|---|---|---|---|---|
| B0 LFCC + logistic regression | 81 | 19.69 | 55.13 | 1.6 | 1 |
| B0 LFCC + GMM | 10,368 | 14.09 | 34.16 | 4.8 | 1 |
| B1 AASIST (official code) | 297,866 | **3.50** | 40.19 | 262 | 1 |
| **TriBranch** (ours) | 504,533 | 7.16 ± 0.56 | 59.46 ± 7.95 | 132 | 3 |
| TriBranch + augmentation | 504,533 | 9.25 | 41.83 | 134 | 1 |

Other findings (full tables in the `results` branch):

- **Unseen codecs (Codecfake C1-C3, a 3 x 3000-file sample):** 16-83 % EER depending on model and subset; most are near 50 %.
- **Noise and compression (2000 LA eval files):** TriBranch without augmentation goes from 7.5 % (clean) to 44 % at 20 dB SNR; with augmentation it stays at 11.8 %. AASIST: 3.0 % to 8.9 %.
- **Silence shortcut:** trimming leading/trailing silence raises EER for every model (AASIST 3.6 % to 25.6 %, TriBranch 7.1 % to 25.9 %), so part of the LA performance relies on silence duration.
- **Ablation (1 seed each):** the log-mel branch alone (`abl_B`, 151 k parameters) gets 7.5 % on LA; the prosody branch is worse on LA but better on In-the-Wild (`abl_C` 30.9 %). Single-seed differences are within the seed noise we measured for TriBranch (In-the-Wild std 8 points), so they are indications, not conclusions.

Everything, including per-test PR-AUC / F1 / precision / recall / FPR, latency and figures:
[`results/SUMMARY.md`](https://github.com/norawly/Deep-Learning/blob/results/results/SUMMARY.md) on the `results` branch (also `all_metrics.csv`, `figures/`, `metrics/`, `curves/`).

## Model: TriBranch

Three parallel branches over a 4 s, 16 kHz clip, fused by an attention gate that gives each branch a per-example weight (logged for analysis):

- **A:** raw waveform, SincConv + residual 1D CNN;
- **B:** log-mel spectrogram, 2D CNN;
- **C:** prosody features (log energy, ZCR, spectral flux, centroid, log F0, voiced flag), BiGRU.

Output score = logit(spoof) - logit(bona fide). Code: [`pipeline/models.py`](pipeline/models.py).

## Data and protocol

| set | use | note |
|---|---|---|
| ASVspoof 2019 LA | train / dev / eval | official split, never mixed |
| In-the-Wild | test only | |
| Codecfake C1-C3 | test only | **sample**: 1500 real + 1500 fake per subset, fetched by HTTP range, not the full set |
| LA eval corruptions | test only | 2000 files x {clean, SNR 20/10/5, MP3 64k, Opus 16k, 8 kHz telephone} |

Metrics: EER (main), PR-AUC, F1, precision, recall, FPR, parameter count, CPU (4 threads) and GPU latency. 64 000-sample random crop for training, centre crop for testing. Fixed seeds. Datasets and weights are not stored in the repository.

## Reproduce

Windows 11, Python 3.11, NVIDIA GPU (RTX 2070 Super 8 GB used), about 100 GB free on an SSD. The pipeline uses one project folder (`C:\DLCS`) and keeps all caches inside it.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip install -r requirements.txt
# data (resumable): LA 2019 + In-the-Wild archives, then extract and build manifests
.\.venv\Scripts\python -m pipeline.download LA.zip release_in_the_wild.zip
.\.venv\Scripts\python -m pipeline.prepare_data la itw
.\.venv\Scripts\python -m pipeline.get_codecfake      # Codecfake sample by HTTP range (no 4 GB zips)
.\.venv\Scripts\python -m pipeline.make_subsets       # LA-eval subset and corruption sets
# the whole experiment queue (resumable, rebuilds the report after every job)
powershell -ExecutionPolicy Bypass -File pipeline\run_all.ps1
.\.venv\Scripts\python tools\status.py -w     # live progress
```

Notes: do not run `pipeline.download` without file names: it would also fetch the full 4 GB Codecfake archives, which this project does not use. The queue is defined in [`pipeline/queue.yaml`](pipeline/queue.yaml). `ffmpeg` is expected in `tools/ffmpeg/bin` (used as a fallback codec path; MP3/Opus augmentation normally runs in-process through PyAV). The full queue took about 12 hours on the hardware above (AASIST alone 3.7 h). AASIST code is the official implementation, see [`third_party/SOURCE.md`](third_party/SOURCE.md).

## Repository layout

- `pipeline/` data download and preparation, models, training, evaluation, report builder, queue runner
- `tools/` live status monitor, listening test (`listening_test.py`)
- `docs/` project description, course requirements, experiment rules, plan
- `notes/` related work, AI-use log
- `report/` report outline, review checklist (report, model card and slides are in progress)
- `third_party/aasist/` official AASIST code (MIT)
- branch `results`: metrics, figures and curves only (no audio, no weights)

## Limitations

- No generalisation beyond ASVspoof 2019 LA (see above); not suitable for real-world use.
- AASIST and all ablations have one seed; only TriBranch has three.
- Codecfake is a sample, not the full dataset.
- The LA benchmark has a known silence shortcut; part of the LA score reflects it.
- Voices were not cloned for this project. Only public datasets are used.

## AI use

Parts of the code and documentation were written with Claude (Claude Code) with the instructor's permission and are disclosed in [`notes/AI_USE_LOG.md`](notes/AI_USE_LOG.md).
