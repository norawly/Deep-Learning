# AI use log

| Date | Tool | Purpose | What I verified |
|---|---|---|---|
| 2026-12-07 | Claude | topic selection, source search, project structure | |
| 2026-12-09 | Claude Code (Sonnet 5.5) | Wrote the whole autonomous experiment pipeline on the Windows PC: downloaders (LA 2019, In-the-Wild, Codecfake sample via HTTP range), data/aug code (RawBoost-style, noise, MP3/Opus), models (LFCC+LR/GMM, AASIST wrapper over official code, TriBranch + ablations), training/logging, evaluation, report/bundle, queue runner, listening-test script. Closed `webwallpaper64` and `NVIDIA Overlay` with the author's consent. | TO BE FILLED BY AUTHOR: read the code, rerun smoke test, check numbers in results/SUMMARY.md against raw scores in results/scores/. |
| 2026-12-10 | Claude Code (Sonnet 5.5) | Fixed NaN gradients in SincConv, replaced ffmpeg-process codec augmentation with in-process PyAV, monitored and ran the experiment queue, wrote README, report outline, review checklist, PLAN update. | TO BE FILLED BY AUTHOR |

Instructor permission to use AI: stated by the author on 2026-12-10 (form and date of the permission: TO BE FILLED BY AUTHOR).
