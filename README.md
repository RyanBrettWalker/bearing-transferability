# Transferability of vibration-based bearing diagnosis under held-out-component evaluation

Code for the paper *Transferability of Vibration-Based Condition Monitoring Methods for Bearing Fault Diagnosis: A Comparative Study under Held-Out-Component Evaluation* (citation to be added on publication).

The code compares three families of methods on identical, leakage-checked splits:
- **classical indicators**: raw-spectrum, envelope (spectral-kurtosis band) and cepstral fault-frequency indicators, combined by logistic regression;
- **feature-based ML**: spectral entropy with an RBF SVM, and a 19-feature random forest;
- **deep learning**: Hilbert-envelope Morlet scalograms with ImageNet-pretrained SqueezeNet 1.1 (frozen features + logistic regression, and end-to-end fine-tuning).

Test data are separated from training at increasing levels: **T0** random non-overlapping windows (same recordings and bearings), **T1** held-out operating condition, **T2** held-out physical bearings, and T1+T2. Every split is checked automatically for shared windows, recordings, conditions and bearings (`src/splits.py`). Metrics are balanced accuracy, detection and false-alarm rates and AUC, with 95% intervals and paired tests from a bootstrap that resamples whole bearings (`src/metrics.py`).

## Requirements
Python 3.12; see `requirements.txt` (CPU is sufficient; fine-tuning takes several hours per run). The SqueezeNet ImageNet weights are downloaded by torchvision on first use.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip ...
```

## Data
The datasets are not redistributed; see [DATA.md](DATA.md) for sources, licences and the expected `data/` layout. About 33 GB of disk space is needed including the signal cache.

## Run order
All scripts are run from the repository root. Outputs go to `results/<topic>/` (CSV + NOTE files) and `manuscript/figs/`.

| Step | Command | Paper |
|---|---|---|
| 1. Metadata and signal cache | `python src/paderborn_meta.py`, `python src/cwru_meta.py`, `python src/data.py cache` | Section 3 |
| 2. Spectral entropy features and protocol check | `python scripts/gate_repro.py` | 5.2 |
| 3. CNN features | `python scripts/embed.py pb_N15_M07_F10` (repeat for `pb_N09_M07_F10`, `pb_N15_M01_F10`, `pb_N15_M07_F04`), `embed.py cwru`, `embed.py uored`, `embed.py pb_N15_M07_F10 --lowpass 10000` | 4.3 |
| 4. Classical indicators (features) | `python scripts/classical_eval.py compute` | 4.1 |
| 5. Other features | `python scripts/noise_floor.py`, `python scripts/mf_features.py all` | 4.2, 5.3 |
| 6. Separation ladder | `python scripts/split_inflation.py`, then `python scripts/classical_eval.py evaluate` | 5.1, 5.3, Table 2, Fig. 10 |
| 7. UORED | `python scripts/uored_eval.py` | 5.5 |
| 8. Prior-work scenarios, fold seeds, paired tests | `python scripts/comparability.py` | 5.3, 5.4 |
| 9. Seeded vs natural faults | `python scripts/seeded_natural.py` | 5.4 |
| 10. Leave-one-bearing-out, spectral-entropy mechanism, envelope check | `python scripts/lobo.py`, `python scripts/se_case.py`, `python scripts/envelope_check.py` | 5.1-5.3 |
| 11. Multi-feature forest, false alarms | `python scripts/mf_eval.py` | 5.3, Tables 2-3 |
| 12. Window length, low-pass check | `python scripts/window_sensitivity.py`, `python scripts/lowpass_compare.py` | 5.3 |
| 13. Fine-tuning | `python scripts/finetune.py`, `python scripts/finetune.py --balanced`, `python scripts/finetune_compare.py` | 5.3, Table 4, Fig. 11 |
| 14. Figures | `python scripts/make_tsne_flowchart.py`, `python scripts/make_figures.py`, `python scripts/make_figures_col.py` | Figs 2, 3, 10-14 |

`tests/test_pipeline.py` runs nine checks on the loaders, windowing, splits (including deliberate leaks that must be caught) and metrics; it needs the Paderborn and CWRU metadata from step 1.

## Notes and known limitations
- CWRU has a single healthy bearing. In the CWRU "T2f" split faulty bearings are held out by fault size, but the healthy bearing is only separated by load (trained at loads 0-2, tested at load 3), so the healthy side is a T1 separation.
- UORED ball-fault bearings were recorded at a different load when faulty and are excluded from the main UORED analysis; fault type is confounded with bearing manufacturer, so only healthy-vs-faulty is evaluated.
- One Paderborn recording (KA08, N15_M01_F10, repetition 2) is corrupt and excluded via the `usable` flag.
- Paired-test p-values invert the bootstrap percentile interval (two-sided, twice the smaller tail fraction); with 2000 resamples, values below 0.001 are reported as p < 0.001. They are not corrected for multiple comparisons.
- The classical indicators use a simple 2 kHz demodulation-band search up to 12 kHz and nominal shaft speeds; they are a conservative stand-in for expert analysis.
- `gear_rig_inspect.py` and the rig figure need the in-house rig recordings (`data/gear_rig_raw/*.lvm`), which are available from the authors on request.
- The manual classical analysis and the architecture comparison in the paper were carried out in MATLAB; that code is at https://github.com/evanmarlow1/Gearbox-Condition-Monitoring.

## Licence
Code: MIT (see LICENSE). Datasets remain under their own licences.
