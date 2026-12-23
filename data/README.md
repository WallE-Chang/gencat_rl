# Data Sources & Deterministic Preprocessing

We do not redistribute bulk raw respondent archives from the Open-Source Psychometrics Project. Instead, you can download both public-domain archival datasets directly from the official source and reproduce our exact 8:1:1 train/validation/test splits (`seed = 2026`).

## 1. Official Raw Archive Downloads

- **Platform Portal**: https://openpsychometrics.org/_rawdata/
- **DASS-42**: `DASS_data_21.02.19.zip`
  - Raw records: 39,775 -> Exact deduplication: 39,377
  - Split (`seed=2026`, 8:1:1): Train 31,501 / Val 3,937 / Test 3,939 (held-out evaluation cohort: first `N = 1,000` test respondents)
  - Public-domain scoring key: https://www2.psy.unsw.edu.au/dass/DASSFAQ.htm (0--3 per item, 14 items per subscale, range 0--42; no DASS-21 x2 multiplier)
- **IPIP-50**: `IPIP-FFM-data-8Nov2018.zip`
  - SHA-256: `d19ca933d974c371a48896c7dce61c005780953c21fe88bb9a95382d8ef22904`
  - Raw records: 1,015,341 -> `IPC = 1`, all 50 items valid in 1--5, exact deduplication: 602,468
  - Split (`seed=2026`, 8:1:1): Train 481,974 (fixed 100,000 subset for model training & baseline calibration) / Val 60,246 / Test 60,248 (held-out evaluation cohort: first `N = 1,000` test respondents)
  - Public-domain scoring key: https://ipip.ori.org/newBigFive5broadKey.htm (0--4 per item after reverse keying, 10 items per subscale, range 0--40)

Place the downloaded archives into `data/raw/` (`DASS_data.zip` and `IPIP-FFM-data-8Nov2018.zip`) and run:

```bash
PYTHONPATH=src python3 scripts/prepare_data.py
PYTHONPATH=src python3 scripts/prepare_ipip50.py
PYTHONPATH=src python3 scripts/prepare_ipip50_100k.py
```

## 2. Included Public Metadata & Item Banks

`data/item_banks/` includes:
- Full item stems, subscale memberships, and reverse-scoring keys (`DASS42_items_and_keys.csv`, `IPIP50_items_and_keys.csv`, `*_items_public.json`)
- Deterministic dataset manifests and training-set summary statistics (`*_manifest.json`, `*_train_stats.json`)
- Original platform codebook (`ipip50_100k_codebook.txt`) documenting respondent informed consent for research use.
