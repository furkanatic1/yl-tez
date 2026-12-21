# Time-aware, explainable unsupervised detection of stealthy network attacks

Code for the M.Sc. thesis and the journal article *Timely detection of post-compromise network behaviour under a
fixed alert budget: sensor, host-context and detector choices in unsupervised anomaly detection* (journal manuscript) on how the **sensor view** (Zeek vs. NFStream),
the **context** (single flow vs. host time window) and the **detector** (Isolation Forest, ECOD, Dense AE,
LSTM-AE, max-|z| reference) affect **time-to-detect** of stealthy attacks at a fixed false-alarm budget,
and whether the resulting alarms can be explained. Anomaly detection is studied as a **complement** to
signature-based IDS (alarms without a signature name), not as a replacement.

The pre-specified analysis plan (frozen as git tag `analysis-plan-v1`, 8 Nov 2026; not registered in an external
registry, hence not called a preregistration) and its deviation log are in
[`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md). Decisions referenced as `K<n>` in code comments are
listed there.

## Data (not redistributed)

| Dataset | Raw source | Labels used |
|---|---|---|
| CIC-IDS-2017 (Mon–Fri) | UNB/CIC PCAPs | CNS2022 corrected flow labels (Distrinet); original CIC labels for AS3 |
| CSE-CIC-IDS2018 (Wed 28-02, Thu 01-03, Fri 02-03) | AWS open data PCAPs (per-machine captures) | CNS2022 corrected flow labels |
| CTU-13 scenario 9 (external validation, exploratory) | Stratosphere Lab: distributed Bro logs (`conn`, `dns`, `ssl`) and bidirectional flow labels; no malware binaries | infection times from the scenario README (`scripts/ctu13_prepare.py`) |

`scripts/make_manifest.py` writes `docs/DATA_MANIFEST.md` (file list + published hashes). Datasets must be
obtained from the original providers under their terms.

## Environment

* Ubuntu 24.04; Python environment managed by `uv` (`pyproject.toml`, `uv.lock`); CPU-only PyTorch.
* Sensors in pinned containers with networking disabled: Zeek 9.0.0 (`scripts/run_zeek.sh`, image digest pinned;
  `configs/zeek/yltez.zeek` + `third_party/zeek-long-connections` for 5-min long-connection snapshots) and
  NFStream 6.6.0 (`docker/nfstream`, `scripts/run_nfstream.sh`).
* CPUs without AVX: `MKL_ENABLE_INSTRUCTIONS=SSE4_2` is set by `train_detect.py` (K51).
* Data root `YL_DATA` (default `/data`). Run all Python with `-I`.

## Pipeline

| Step | Script(s) | Output |
|---|---|---|
| Sensor processing | `process_2017.sh`, `process_2018.sh` (+ `fix_2018_pcaps.py`, `pcap_repair.py`, `pcap_trim_truncated.py`, `merge_2018.py`, `dedup_2018.py`) | per-day Zeek logs / NFStream flows |
| Labels | `labels_to_parquet.py`, `transfer_labels.py`, `finalize_labels.py`, `episodes.py` | flow labels, attack episodes |
| Features | `flow_features.py`, `window_features.py` (W ∈ {60, 300, 900} s), `beacon_features.py`, `qc_features.py` | `features/{flow,window,beacon}` |
| Splits | `make_splits.py` | interleaved train/val blocks, attack-host exclusion, guard intervals |
| Train + score | `train_detect.py` (one run), `run_main.py` (resumable queue; `ops/systemd/yl-main.service`) | `results/runs/<run_id>/` |
| Evaluation | `evaluate_runs.py` (`recalibrate.py` for thresholds, K73; window thresholds unchanged since K55) | TTD per episode, FA/hour, chance control |
| Statistics | `stats_main.py` (primary tests, Holm, LOCO), `diag_results.py`, `explore_runs.py`/`explore_summary.py` (host permutation, oracle equal-FA) | `results/stats*/` |
| Sensitivities / ablations | `compare_ext.py`, `abl_compare.py`, `as3_eval.py`, `tail_sens.py`, `cost_table.py` | `results/stats_*` |
| Explainability (AS5) | `train_detect.py --xai`, `xai_summary.py` (stability), `xai_faith_summary.py` (deletion test), `xai_case.py` (case tables) | `results/xai/` |
| Figures | `make_figures.py --lang en` | `results/figures/` |

Key metrics: time-to-detect per episode (undetected = ∞), RMST₆₀, detection within 1/5/15/60 min, false-alarm
events per hour at a validation-calibrated budget of B alarm events/hour/network (B = 5 primary; 300 s refractory).

## Reproducing the main results

The published experiments used the original split rule, in which a few records before the first block of a training day
fell into validation; reproduce them with `make_splits.py ... --legacy-grid` (recorded as `legacy_grid` in the split
report). Without the flag these records are excluded (`pre_grid`, K84). Either way they are removed from threshold
calibration (K73).

```bash
uv sync
.venv/bin/python -I scripts/run_main.py --dry-run   # job list and the post jobs that would be skipped
.venv/bin/python -I scripts/run_main.py             # all default stages (resumable; or via the systemd unit)
.venv/bin/python -m pytest -q tests
```

The default stages are `main` (174 runs), the planned sensitivities and ablations (`sens_epochs`, `abl_beacon`,
`abl_W`, `prep`, `lodo`, `xcal`, `xai`, `abl_dport`, `sens_guard`, `abl_L`, `xai_faith`) and `post`. Each post job
runs only after its prerequisite stage and only if that stage is part of the selected stages; with
`--stages main,post` the jobs of unselected stages are skipped and listed. `post_eval3` first recalibrates the
thresholds from the stored validation scores (`recal.json`; definition K73, recorded per run in `results/threshold_manifest.csv`) and then runs, in this order,
`evaluate_runs.py '*_main' --thr-file recal.json --out eval3 --summary summary_all.csv --n-chance 200`,
`stats_main.py --eval-dir eval3 --out stats3`, `diag_results.py`, `tail_sens.py`, `as3_eval.py` and
`explore_runs.py '*_main' --thr-file recal.json --out explore3` (see `scripts/run_main.py`). A job whose prerequisite
stage has a failed job is not started (logged as `BLOKE`, transitively), so analyses never run on incomplete
results; check `results/main/run_main.log` for `HATA`/`BLOKE` lines.

## Reproducing the exploratory analyses of the article

All exploratory analyses are logged in the deviation log (`docs/ANALYSIS_PLAN.md` §12) and use the same budget,
threshold rule and metrics as the main experiment. They require the results of the default `run_main.py` stages (including `sens_epochs` and `abl_L`).

```bash
# K65 phase 1: complementary summaries on existing scores (paired tests at the oracle threshold, x4 training
# budget, effect sizes and sign-flip tests, tau and seed sensitivity, LSTM length by validation loss, telemetry,
# alarm-class breakdown); logs in results/k65/logs/
bash ops/k65_faz1.sh
# other exploratory analyses on existing scores (K53/K58/K63): rolling recalibration, pre-attack negative control,
# episode manifest, cost table
.venv/bin/python -u -I scripts/rolling_recal.py '*_main'
.venv/bin/python -I scripts/neg_control.py '*_main' --thr-file recal.json
.venv/bin/python -I scripts/episode_manifest.py
.venv/bin/python -I scripts/cost_table.py
# K65 phase 2 and peer-review package (thinning, rules, sequence-input AE, common features, uncleaned training,
# last-window score, Deep SVDD, consistent FA scope, AMOC); new training runs
.venv/bin/python -u -I scripts/run_k65.py --dry-run
.venv/bin/python -u -I scripts/run_k65.py --workers 2
# CTU-13 scenario 9 external validation (data under $YL_DATA/raw/ctu13/s09/)
bash scripts/run_ctu13.sh s09 all
.venv/bin/python -u -I scripts/ctu13_diag.py s09
# host-relative score (B11): CTU-13 + CIC window runs, evaluation and paired comparison
.venv/bin/python -u -I scripts/run_k65.py --stages k65_hrel,k65_hrel_post,k65_hrel_cmp --workers 2
# LSTM warm-up / common-support check of the LSTM - dense AE comparison (K71)
.venv/bin/python -u -I scripts/check_common_support.py
# K72/K73/K72b recomputation of all evaluations after the validation-support and CTU-13 destination fixes
# (archives K55-era outputs to /data/results_k55; no retraining except CTU-13); it also reproduces the plan section 10
# sensitivity analyses of the robustness table (stats3/primary_tests_<arm|budget|variant>.csv)
bash ops/k72_recompute.sh
# oracle-threshold diagnostic (non-monotone FA count; see deviation log)
.venv/bin/python -u -I scripts/check_oracle.py 'cic*_main' --explore-dir explore3 --thr-file recal.json
```

Outputs: `results/k65/`, `results/k65q/` (queue log), `results/eval_k65`, `results/explore_k65`, `results/ctu13/`,
`results/b11/`. Synthetic end-to-end test generators (no real data) are kept outside the repository.

## Derived artefacts (`artifacts/`)

Small, text-based outputs needed to check the reported numbers without re-running the pipeline
(written by `scripts/export_artifacts.py`):

| Folder | Content |
|---|---|
| `artifacts/results/` | evaluation, statistics and exploratory outputs as CSV/JSON: per-episode time to detection for every run and variant (`ttd_*.csv`, `ttdx_*.csv`; enough to recompute the paired tests, bootstrap intervals and Holm correction), FA/hour, chance controls, hypothesis tests, sensitivity analyses, CTU-13, host-relative score, XAI summaries |
| `artifacts/runs/<run_id>/` | per-run configuration (`config.json`), calibrated thresholds (`recal*.json`) and run report (`report.json`); model scores are not included |
| `artifacts/labels/` | attack episodes (CIC-IDS-2017, CSE-CIC-IDS2018) and CTU-13 episode/bot tables |
| `artifacts/splits/` | split definitions that fit the size limit |

Not included (tens of GB; regenerated by the pipeline from the original datasets): raw captures, sensor outputs,
flow features, flow-level transferred labels, per-record split assignments and model scores.

## Citation

See `CITATION.cff`. Tagged releases of this repository (code and derived artefacts) are archived on Zenodo;
the DOI of the release used in the article is given in the article and on the GitHub release page.

## Security notes

Sensors run with `--network none`, read-only inputs and no file extraction; the training service runs under
systemd with `IPAddressDeny=any`, `MemoryMax` and read-only system paths. Downloaded data are treated as untrusted
(no code is executed from data directories). No credentials are stored in this repository.

## License

Code: MIT (see `LICENSE`). Derived data: CC BY 4.0 (see `LICENSE-DATA.md`). Raw captures are not redistributed; obtain them from the original providers.
