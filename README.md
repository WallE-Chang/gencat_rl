# Replication Package: Large Language Model-Driven Multidimensional Adaptive Item Selection and Original-Scale Score Estimation via Trajectory-Level Reinforcement Learning

This repository is anonymized for double-blind peer review at *Behavior Research Methods*.

## 1. Raw Public Archival Data Sources
Both raw datasets are publicly available at the Open-Source Psychometrics Project (`https://openpsychometrics.org/_rawdata/`):
- **DASS-42**: `DASS_data_21.02.19.zip` (39,775 raw records -> 39,377 deduplicated valid records -> 8:1:1 split with `seed=2026`: Train 31,501 / Val 3,937 / Test 3,939; evaluation uses the first N = 1,000 test respondents).
- **IPIP-50**: `IPIP-FFM-data-8Nov2018.zip` (SHA-256: `d19ca933d974c371a48896c7dce61c005780953c21fe88bb9a95382d8ef22904`; 1,015,341 raw records -> `IPC=1`, valid 1-5 ratings, and exact deduplication -> 602,468 valid records -> 8:1:1 split with `seed=2026`: Train 481,974 [fixed 100,000 subset] / Val 60,246 / Test 60,248; evaluation uses the first N = 1,000 test respondents).

## 2. Repository Contents
- `verify_results.py`: Zero-dependency Python standard-library verification script. Run `python3 verify_results.py` to recompute MSE, macro RMSE, MAE, macro Pearson r, macro Lin's CCC, and subscale-level r/CCC across DASS-42 and IPIP-50 (reproducing Tables 5 and 6).
- `anonymized_test1000_predictions/`: Fully anonymized respondent-level ground-truth and predicted subscale sum scores (`participant_id` 0..999) for GRPO, Bayesian Multidimensional PCM, and SFT-T across both scales.
- `summary_json/`: Complete paired-bootstrap evaluation summaries (5,000 resamples, seed 2026) corresponding to Tables 3-6.
- `item_banks/`: Public-domain DASS-42 and IPIP-50 item banks, subscale assignments, and reverse-keying flags.
- `code/`: Core Python modules for Bayesian multidimensional PCM calibration and expected posterior sum-score variance selection (`multidimensional_irt.py`), held-out Test1000 evaluation (`run_mirt_test1000.py`, `run_test1000.py`), psychometric concordance metrics (`psychometric_scores.py`), and programmatic vector figure generation (`build_brm_en_figures.py`).
