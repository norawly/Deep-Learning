# Results summary

_Auto-generated 2026-12-10 05:37 by `pipeline/report.py`. Partial results are normal while the queue runs._

**Protocol.** Positive class = spoof. EER is threshold-free (main metric). F1 / precision / recall / FPR use the threshold chosen at the EER point on ASVspoof2019 LA **dev** only, then applied unchanged to every test. Input 16 kHz, 4 s (64 000 samples), centre crop at test, random crop in training. In-the-Wild and Codecfake are test-only. Mean ± std over seeds where n>1 (n shown). Nothing was tuned on test data.

## 1. Main table (EER %, lower is better)
| model | seeds | params | dev EER | LA eval EER | In-the-Wild EER | CPU ms/4s clip | GPU ms/4s clip |
|---|---|---|---|---|---|---|---|
| aasist | 1 | 297,866 | 1.18 | 3.50 | 40.19 | 262.04 | 12.02 |
| abl_A | 1 | 246,274 | 3.86 | 12.12 | 49.28 | 21.21 | 3.32 |
| abl_AB | 1 | 405,428 | 0.16 | 6.99 | 56.52 | 26.85 | 5.62 |
| abl_AC | 1 | 353,700 | 1.25 | 7.94 | 32.82 | 120.61 | 86.02 |
| abl_B | 1 | 150,962 | 0.12 | 7.51 | 63.30 | 5.79 | 2.17 |
| abl_BC | 1 | 258,388 | 0.19 | 6.73 | 71.54 | 111.07 | 81.82 |
| abl_C | 1 | 99,234 | 4.16 | 10.07 | 30.85 | 107.96 | 79.12 |
| b0_gmm | 1 | 10,368 | 5.22 | 14.09 | 34.16 | 4.81 | 2.00 |
| b0_lr | 1 | 81 | 5.82 | 19.69 | 55.13 | 1.58 | 1.39 |
| tb_aug | 1 | 504,533 | 1.81 | 9.25 | 41.83 | 134.45 | 84.77 |
| tb | 3 | 504,533 | 0.15 ± 0.05 (n=3) | 7.16 ± 0.56 (n=3) | 59.46 ± 7.95 (n=3) | 131.79 ± 3.62 (n=3) | 86.45 ± 1.13 (n=3) |


## 2. EER (%) on all test sets
| model | la_eval | itw | codecfake_C1 | codecfake_C2 | codecfake_C3 |
|---|---|---|---|---|---|
| aasist | 3.50 | 40.19 | 32.33 | 50.87 | 57.33 |
| abl_A | 12.12 | 49.28 | 73.27 | 52.80 | 19.33 |
| abl_AB | 6.99 | 56.52 | 52.47 | 50.13 | 31.80 |
| abl_AC | 7.94 | 32.82 | 39.83 | 50.87 | 50.30 |
| abl_B | 7.51 | 63.30 | 47.27 | 48.73 | 16.07 |
| abl_BC | 6.73 | 71.54 | 46.97 | 49.40 | 18.00 |
| abl_C | 10.07 | 30.85 | 42.63 | 51.17 | 53.13 |
| b0_gmm | 14.09 | 34.16 | 62.87 | 49.13 | 49.90 |
| b0_lr | 19.69 | 55.13 | 83.03 | 50.87 | 28.43 |
| tb_aug | 9.25 | 41.83 | 45.90 | 48.00 | 49.57 |
| tb | 7.16 ± 0.56 (n=3) | 59.46 ± 7.95 (n=3) | 54.81 ± 6.48 (n=3) | 50.02 ± 1.46 (n=3) | 29.43 ± 1.86 (n=3) |


## 3. PR-AUC
| model | la_eval | itw |
|---|---|---|
| aasist | 1.00 | 0.45 |
| abl_A | 0.99 | 0.36 |
| abl_AB | 1.00 | 0.36 |
| abl_AC | 1.00 | 0.64 |
| abl_B | 1.00 | 0.39 |
| abl_BC | 1.00 | 0.30 |
| abl_C | 1.00 | 0.69 |
| b0_gmm | 0.99 | 0.66 |
| b0_lr | 0.98 | 0.31 |
| tb_aug | 1.00 | 0.59 |
| tb | 1.00 ± 0.00 (n=3) | 0.44 ± 0.10 (n=3) |


## 4. F1 at dev threshold
| model | la_eval | itw |
|---|---|---|
| aasist | 0.95 | 0.59 |
| abl_A | 0.84 | 0.43 |
| abl_AB | 0.91 | 0.49 |
| abl_AC | 0.91 | 0.59 |
| abl_B | 0.91 | 0.46 |
| abl_BC | 0.91 | 0.47 |
| abl_C | 0.89 | 0.59 |
| b0_gmm | 0.90 | 0.55 |
| b0_lr | 0.76 | 0.51 |
| tb_aug | 0.92 | 0.53 |
| tb | 0.91 ± 0.01 (n=3) | 0.47 ± 0.03 (n=3) |


## 5. Precision / recall / FPR at dev threshold (In-the-Wild)
| model | precision | recall | FPR |
|---|---|---|---|
| aasist | 0.45 | 0.83 | 0.59 |
| abl_A | 0.38 | 0.50 | 0.49 |
| abl_AB | 0.34 | 0.87 | 0.99 |
| abl_AC | 0.44 | 0.88 | 0.66 |
| abl_B | 0.32 | 0.80 | 0.99 |
| abl_BC | 0.33 | 0.83 | 0.99 |
| abl_C | 0.45 | 0.86 | 0.63 |
| b0_gmm | 0.39 | 0.95 | 0.89 |
| b0_lr | 0.37 | 0.83 | 0.85 |
| tb_aug | 0.39 | 0.87 | 0.81 |
| tb | 0.33 ± 0.02 (n=3) | 0.82 ± 0.07 (n=3) | 0.99 ± 0.00 (n=3) |


## 6. Silence-shortcut diagnostic (LA eval subset 10k: normal vs leading/trailing silence trimmed, EER %)
| model | la_eval_sub | la_eval_sub_trim |
|---|---|---|
| aasist | 3.61 | 25.55 |
| abl_A | 12.07 | 28.38 |
| abl_AB | 7.10 | 24.25 |
| abl_AC | 7.73 | 36.55 |
| abl_B | 7.35 | 23.13 |
| abl_BC | 6.59 | 23.93 |
| abl_C | 10.19 | 36.12 |
| b0_gmm | 14.76 | 22.50 |
| b0_lr | 19.81 | 29.43 |
| tb_aug | 9.10 | 34.17 |
| tb | 7.10 ± 0.47 (n=3) | 25.90 ± 1.21 (n=3) |

A large rise after trimming means the model partly relies on silence duration (known ASVspoof2019 shortcut).

## 7. Robustness (EER %, 2000 LA eval files, same files under each corruption)
| model | robust_clean | robust_snr20 | robust_snr10 | robust_snr5 | robust_mp3_64k | robust_opus_16k | robust_tel8k |
|---|---|---|---|---|---|---|---|
| aasist | 3.03 | 8.93 | 15.67 | 26.70 | 3.20 | 6.40 | 2.87 |
| abl_A | 12.60 | 47.83 | 26.87 | 28.90 | 16.77 | 16.17 | 16.47 |
| abl_AB | 7.03 | 55.97 | 70.63 | 75.30 | 10.00 | 10.90 | 11.00 |
| abl_AC | 7.97 | 26.23 | 29.17 | 31.00 | 9.20 | 9.97 | 9.20 |
| abl_B | 7.37 | 29.97 | 57.20 | 45.80 | 12.67 | 13.37 | 12.67 |
| abl_BC | 6.87 | 20.50 | 34.40 | 37.77 | 13.13 | 11.00 | 12.00 |
| abl_C | 10.97 | 52.17 | 53.23 | 51.60 | 11.77 | 13.63 | 14.07 |
| b0_gmm | 11.83 | 71.20 | 38.57 | 30.50 | 15.43 | 15.83 | 15.83 |
| b0_lr | 19.00 | 27.83 | 36.23 | 37.47 | 26.97 | 20.63 | 33.77 |
| tb_aug | 9.37 | 11.80 | 13.90 | 14.17 | 9.53 | 9.60 | 8.87 |
| tb | 7.46 ± 0.45 (n=3) | 44.24 ± 5.78 (n=3) | 62.90 ± 7.81 (n=3) | 63.83 ± 4.31 (n=3) | 17.78 ± 2.58 (n=3) | 13.20 ± 1.59 (n=3) | 14.16 ± 1.91 (n=3) |


## 8. Run status and cost
| job | status | time | note |
|---|---|---|---|
| b0_lr | done | 8 min |  |
| b0_gmm | done | 12 min |  |
| aasist_s0 | done | 221 min |  |
| tb_s0 | done | 58 min |  |
| tb_aug_s0 | done | 47 min |  |
| abl_AB_s0 | done | 26 min |  |
| abl_AC_s0 | done | 48 min |  |
| abl_BC_s0 | done | 43 min |  |
| abl_A_s0 | done | 25 min |  |
| abl_B_s0 | done | 21 min |  |
| abl_C_s0 | done | 40 min |  |
| tb_s1 | done | 49 min |  |
| tb_s2 | done | 71 min |  |
| eval_all | done | 28 min |  |



Project folder size: 29.7 GB (budget 100), runs/: 0.8 GB, free disk: 155 GB.