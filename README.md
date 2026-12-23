# GenCAT-RL: Large Language Model-Driven Multidimensional Adaptive Item Selection and Original-Scale Score Estimation via Trajectory-Level Reinforcement Learning

Official code, replication data, calibrated psychometric baselines, and Electronic Supplementary Material (**Online Resource 1**) for the manuscript:

> **Large Language Model-Driven Multidimensional Adaptive Item Selection and Original-Scale Score Estimation via Trajectory-Level Reinforcement Learning**  
> Rubing Bai (Guangxi Normal University) and Wanli Chang (Hong Kong Baptist University)  
> *Submitted to Behavior Research Methods*

---

## Electronic Supplementary Material (Online Resource 1)

- **[docs/Online_Resource_1_ESM.pdf](docs/Online_Resource_1_ESM.pdf)** (LaTeX source: [docs/Online_Resource_1_ESM.tex](docs/Online_Resource_1_ESM.tex)):
  - **Appendix A**: Model architecture and training hyperparameter tables (Tables S1 & S2)
  - **Appendix B**: Offline-replay JSON action space, SFT objective, and GRPO terminal composite reward equations
  - **Appendix C**: Mathematical specifications of ridge regression, unidimensional PCM, and Bayesian multidimensional PCM (expected posterior sum-score variance reduction)
  - **Appendix D**: Verbatim English system prompts for DASS-42 and IPIP-50

---

## Quick Verification (Zero External Dependencies)

To independently reproduce **all core metrics in Tables 3, 4, 5, and 6** across both DASS-42 and IPIP-50 ($N = 1,000$ held-out test respondents per scale) using only Python's standard library:

```bash
python3 verify_results.py
```

To regenerate the publication-ready English vector figures (**Figures 2 & 3**) directly from the anonymized Test1000 predictions (requires `numpy` and `matplotlib`):

```bash
python3 scripts/reproduce_figures.py
```

To run the unit test suite:

```bash
PYTHONPATH=src:. pytest -q
```

---

## Key Results Summary (Held-Out Test Set, $N = 1,000$ per Scale, 10-Item Budget)

| End-to-End System | DASS-42 MSE $\downarrow$ | DASS-42 Macro CCC $\uparrow$ | IPIP-50 MSE $\downarrow$ | IPIP-50 Macro CCC $\uparrow$ |
|---|---:|---:|---:|---:|
| Random + Ridge | 21.564 | 0.900 | 26.847 | 0.720 |
| Unidimensional PCM (end-to-end) | 36.545 | 0.771 | 31.044 | 0.542 |
| Multidimensional PCM (end-to-end) | 17.640 | 0.918 | 20.039 | 0.811 |
| SFT-T selection + SFT-R scoring | 18.973 | 0.922 | 22.129 | 0.810 |
| SFT-T (end-to-end) | 17.984 | 0.924 | 21.790 | 0.809 |
| **GRPO (end-to-end, 100 steps)** | **15.768** | **0.931** | **19.173** | **0.831** |

---

## Repository Structure

```text
.
├── verify_results.py                       # Zero-dependency script reproducing Tables 3-6
├── pyproject.toml                          # Package metadata & pytest configuration
├── docs/
│   └── Online_Resource_1_ESM.pdf           # Electronic Supplementary Material (Appendices A-D)
├── src/gencat/                             # Core Python library
│   ├── env.py / multiturn.py               # Offline-replay adaptive testing environment & JSON protocol
│   ├── irt.py / irt_scoring.py             # Unidimensional PCM calibration, scoring & Fisher selection
│   ├── multidimensional_irt.py             # Bayesian multidimensional PCM & posterior sum-score variance selection
│   ├── aligned_baselines.py                # Training-aligned Ridge, proration & mean imputation
│   ├── grpo_rollout.py / concentration.py  # GRPO trajectory rollout & cross-respondent Jaccard penalty
│   └── verl_trainer.py / verl_agent_loop.py # verl 0.8.0 SFT & GRPO integration
├── scripts/                                # Preprocessing, training, evaluation & plotting entrypoints
├── configs/                                # verl SFT-R, SFT-T & GRPO YAML configs + chat template
├── data/
│   ├── README.md                           # Raw OpenPsychometrics download links & SHA-256 checksums
│   └── item_banks/                         # Public-domain DASS-42 & IPIP-50 item banks, keys & manifests
├── results/
│   ├── anonymized_test1000_predictions/    # Anonymized N=1,000 respondent-level CSVs (all 14 conditions)
│   ├── calibrated_mirt/                    # Calibrated multidimensional PCM parameters (.npz & calibration.json)
│   ├── summary_json/                       # Complete 5,000-resample paired bootstrap summaries
│   └── figures/                            # Publication vector Figures 1-3 (.pdf & .png)
└── tests/                                  # Unit tests for environment, leakage prevention, IRT & rewards
```

---

## Full End-to-End Reproduction Pipeline

1. **Download Raw Archival Datasets** (see [data/README.md](data/README.md) for URLs and SHA-256 verification) and run deterministic 8:1:1 splits (`seed = 2026`):
   ```bash
   PYTHONPATH=src python3 scripts/prepare_data.py
   PYTHONPATH=src python3 scripts/prepare_ipip50.py
   PYTHONPATH=src python3 scripts/prepare_ipip50_100k.py
   ```
2. **Calibrate Training-Aligned Psychometric & Statistical Baselines** (Ridge, Unidimensional PCM, Bayesian Multidimensional PCM):
   ```bash
   PYTHONPATH=src python3 scripts/run_aligned_random10_baselines.py
   PYTHONPATH=src python3 scripts/run_mirt_test1000.py
   ```
3. **Train Progressive LLM Systems** (requires `verl == 0.8.0`, `vllm`, and 8 GPUs; base models `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.8-27B`):
   - **SFT-R**: `PYTHONPATH=src python3 scripts/prepare_random10_sft.py` + `scripts/train_sft.py --config configs/train/sft_qwen9_random10_fullparam_v1.yaml`
   - **SFT-T**: `PYTHONPATH=src python3 scripts/prepare_aligned_sft.py` + `scripts/train_sft.py --config configs/train/sft_qwen9_fullparam_aligned_v1.yaml`
   - **GRPO (100 steps)**: `PYTHONPATH=src python3 scripts/prepare_grpo_train.py` + `scripts/train_rl.py` with the GRPO YAML configs in `configs/train/`
4. **Evaluate Held-Out Test1000 Cohort**:
   ```bash
   PYTHONPATH=src python3 scripts/run_test1000.py
   ```

---

## License & Ethics

- Source code is released under the [MIT License](LICENSE).
- The DASS-42 and IPIP-50 instruments are in the public domain. Raw human response archives originate from the [Open-Source Psychometrics Project](https://openpsychometrics.org/_rawdata/) (collected with explicit participant consent for research use) and are not redistributed in raw form here. All test-set prediction CSVs in `results/anonymized_test1000_predictions/` contain only sequential indices (`0..999`) and numeric subscale scores with zero personally identifiable information.
