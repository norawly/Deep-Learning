# Results summary

_Auto-generated 2026-12-09 17:02 by `pipeline/report.py`. Partial results are normal while the queue runs._

**Protocol.** Positive class = spoof. EER is threshold-free (main metric). F1 / precision / recall / FPR use the threshold chosen at the EER point on ASVspoof2019 LA **dev** only, then applied unchanged to every test. Input 16 kHz, 4 s (64 000 samples), centre crop at test, random crop in training. In-the-Wild and Codecfake are test-only. Mean ± std over seeds where n>1 (n shown). Nothing was tuned on test data.

## 1. Main table (EER %, lower is better)
| model | seeds | params | dev EER | LA eval EER | In-the-Wild EER | CPU ms/4s clip | GPU ms/4s clip |
|---|---|---|---|---|---|---|---|
| b0_gmm | 1 | 10,368 | 5.22 | 14.09 | 34.16 | 4.18 | 1.99 |
| b0_lr | 1 | 81 | 5.82 | 19.69 | 55.13 | 1.57 | 1.49 |


## 2. EER (%) on all test sets
| model | la_eval | itw | codecfake_C1 |
|---|---|---|---|
| b0_gmm | 14.09 | 34.16 | 62.87 |
| b0_lr | 19.69 | 55.13 | 83.03 |


## 3. PR-AUC
| model | la_eval | itw |
|---|---|---|
| b0_gmm | 0.99 | 0.66 |
| b0_lr | 0.98 | 0.31 |


## 4. F1 at dev threshold
| model | la_eval | itw |
|---|---|---|
| b0_gmm | 0.90 | 0.55 |
| b0_lr | 0.76 | 0.51 |


## 5. Precision / recall / FPR at dev threshold (In-the-Wild)
| model | precision | recall | FPR |
|---|---|---|---|
| b0_gmm | 0.39 | 0.95 | 0.89 |
| b0_lr | 0.37 | 0.83 | 0.85 |


## 6. Silence-shortcut diagnostic (LA eval subset 10k: normal vs leading/trailing silence trimmed, EER %)
| model | la_eval_sub | la_eval_sub_trim |
|---|---|---|
| b0_gmm | 14.76 | 22.50 |
| b0_lr | 19.81 | 29.43 |

A large rise after trimming means the model partly relies on silence duration (known ASVspoof2019 shortcut).

## 8. Run status and cost
| job | status | time | note |
|---|---|---|---|
| b0_lr | done | 8 min |  |
| b0_gmm | done | 12 min |  |
| aasist_s0 | running | 0 min |  |



Project folder size: 28.7 GB (budget 100), runs/: 0.0 GB, free disk: 137 GB.