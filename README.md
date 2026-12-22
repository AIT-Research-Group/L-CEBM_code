# L-CEBM

**Forecast maritime drift and estimate search areas with a latent conditional energy-based model.**

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Dataset](#dataset) · [Results](#test-results) · [Reproduction guide](#reproduction-guide) · [Research files](#research-files) · [MIT license](#license)

## Why L-CEBM?

A forecast can place the center of a drifting ensemble close to its target and still underestimate how far individual objects spread. For search planning, two questions matter together. How many plausible positions fall inside the search region? How much area must a crew cover?

L-CEBM combines a physics-based leeway track with learned trajectory corrections. The included experiments let you compare search regions at 80% and 95% nominal coverage, inspect individual forecasts, and test how the model changes when you remove a component.

## Quickstart

**Inspect one forecast without installing anything.** Open the [scenario workbooks](results/result/) and select test scenario 0. Its `Scenario` sheet describes a life raft released at 108.023° E, 9.928° N. Compare methods in `Results`, then inspect the positions in `Endpoints`. The [scenario index](results/scenario_index.csv) maps this example to `case_00043`.

**Explore the test results on CPU.** Use Python 3.11 or newer. The experiments used Python 3.13.

```bash
git clone https://github.com/AIT-Research-Group/L-CEBM_code.git
cd L-CEBM_code
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas
python -c "import pandas as pd; print(pd.read_csv('results/tables/table_3.csv')[['row', 'centroid_offset_km_mean', 'POC80_mean']].to_string(index=False))"
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` in place of the `source` command.

The command displays the mean endpoint centroid offset in kilometers and the fraction of reference endpoints inside each nominal 80% region.

## How it works

1. A [dataset builder](src/data/pa1_dataset_builder.py) constructs the environmental inputs and a leeway trajectory from the forcing data.
2. A [Transformer encoder](src/models/full_model.py) represents the observed context. Langevin sampling draws latent variables from a conditional energy model.
3. A waypoint planner and residual decoder generate trajectories relative to the leeway track. The second stage uses a dispersion head and [containment losses](src/losses/total_objective.py) to adjust ensemble spread.
4. The [evaluation pipeline](scripts/pa1_eval.py) compares 128 forecast trajectories per scenario with a 32-member OpenDrift Leeway reference ensemble.

## Test results

The second training stage reduced the mean distance between predicted and reference endpoint centroids from **0.93 to 0.64 km**. The nominal 80% search region captured **82%** of reference endpoints, up from 72%. This gain required a larger mean search area, from 245 to 319 km².

| Method | Centroid offset (km) | Endpoint energy distance (km) | Coverage at 80% | Area at 80% (km²) | Coverage at 95% | Area at 95% (km²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | 3.16 | 1.23 | 84% | 440 | 95% | 820 |
| Leeway | 1.23 | 0.46 | 84% | 387 | 95% | 786 |
| Deterministic Transformer | 0.84 | 0.36 | 84% | 385 | 95% | 772 |
| Gaussian latent | 0.96 | 0.29 | 86% | 386 | 95% | 710 |
| L-CEBM stage 1 | 0.93 | 0.32 | 72% | 245 | 89% | 437 |
| L-CEBM stage 2 | 0.64 | 0.24 | 82% | 319 | 93% | 587 |

Lower centroid offset and energy distance indicate better agreement with the reference ensemble. Interpret area together with empirical coverage. A smaller region can miss more reference endpoints.

Values are means over nine held-out scenarios, averaged across seeds 42, 43, and 44 for trained models. [Full metrics](results/tables/table_3.csv) includes population standard deviations and trajectory errors. Stage 1 had lower mean final displacement error (6.35 km) than stage 2 (7.09 km).

[Validation-fitted correction](results/tables/table_4.csv) · [Ablations](results/tables/table_5.csv) · [Paired comparisons](results/tables/paired_comparison_test_offset.csv)

## Dataset

The dataset combines **60 simulated drift scenarios** with [HYCOM GLBy0.08 surface currents and ERA5 winds at 10 m](data/forcing/). Each scenario represents one release of a person, life raft, or fishing vessel. OpenDrift Leeway simulates 32 possible trajectories per release, for **1,920 reference trajectories** in total. The 32 members of a scenario share a release and stay together in the same split.

Release locations range from 9.410° to 10.562° N and 107.422° to 108.565° E off southern Vietnam. The environmental fields cover 12:00 UTC on 1 January through 12:00 UTC on 2 January 2024.

### Scenario splits

| Object class | OpenDrift code | Training | Validation | Test | Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Person in water | `PIW-1` | 14 | 4 | 2 | 20 |
| Life raft | `LIFE-RAFT-DB-10` | 14 | 2 | 4 | 20 |
| Fishing vessel | `FISHING-VESSEL-DB` | 14 | 3 | 3 | 20 |
| **Total** | | **42** | **9** | **9** | **60** |

The [scenario index](results/scenario_index.csv) links each case ID to its split, release coordinates, timestamps, and leeway coefficients. The [split metadata](data/opendrift_v2/metadata.json) lists case IDs in archive order and defines the environmental channels.

### Forecast task

Samples are spaced 15 minutes apart. The model receives 12 historical samples spanning 2 hours and 45 minutes, then predicts 84 future positions over **21 hours**. Positions are eastward and northward distances in kilometers from the ensemble centroid at the last historical sample.

The [dataset builder](src/data/pa1_dataset_builder.py) samples future currents and winds along a leeway track calculated from that last centroid. This keeps the future reference positions out of the environmental inputs. The evaluation compares 128 generated trajectories per forecast with the 32 simulated reference trajectories.

### Array layout

The [processed NumPy archives](data/opendrift_v2/) contain one row per scenario. Shapes below omit the leading scenario dimension.

| Array | Shape per scenario | Contents |
| :--- | :--- | :--- |
| `x_past` | `12 × 6` | Centroid position, velocity, and scaled acceleration along both axes |
| `e_past`, `e_future` | `12 × 13`, `84 × 13` | Current, wind, and leeway velocity components, speeds, directions, and current–wind alignment |
| `object_meta` | `4` | Encoded object class and three leeway coefficients |
| `leeway_baseline` | `84 × 2` | Physics-based forecast track |
| `reference_trajectories` | `32 × 84 × 2` | Future positions of all reference members |
| `reference_endpoints` | `32 × 2` | Final positions used to evaluate search regions |
| `x_future` | `84 × 2` | Mean reference trajectory |

To inspect a case, load the test archive from the repository root and use the printed ID to locate the corresponding [raw OpenDrift simulation](outputs/opendrift/raw_real_materialize/).

```python
import numpy as np

with np.load("data/opendrift_v2/test.npz") as test:
    print(test["case_ids"][0])
    print(test["reference_trajectories"][0].shape)  # (32, 84, 2)
```

**Scope of inference.** The reference trajectories are simulated. The nine test cases share a single forcing window. These results measure agreement with OpenDrift under those conditions. Performance on observed incidents, other seasons, and different sea states remains unverified.

## Reproduction guide

Start with the environment from the [quickstart](#quickstart). Run commands from the repository root in a fresh clone because the scripts overwrite generated results and reports.

### Regenerate forecasts from the supplied checkpoints

```bash
python -m pip install -r requirements.txt
python scripts/export_scenarios.py
python scripts/build_per_scenario_results.py
python scripts/make_result_excel.py
```

The [scoring script](scripts/build_per_scenario_results.py) uses sampling seeds `1000 + seed` and bootstrap seed `4242`. It checks scenario averages against the archived evaluation with a relative tolerance of `1e-5`.

Inspect the [test scores](results/per_scenario_test.csv), [validation scores](results/per_scenario_val.csv), [predicted ensembles](results/predicted_ensembles/), or [nine scenario workbooks](results/result/).

### Retrain in a separate directory

Use Bash with the full dependencies installed. The processed splits are included. Run `python scripts/pa1_build_dataset.py` only to rebuild them from the archived simulations.

```bash
export PA1_OUT=outputs/PA1_retrain
PY=python bash scripts/pa1_final.sh
python scripts/pa1_eval.py --split val
```

Review the [evaluation protocol](docs/README_PA1_run_rules.md) and freeze model choices before opening the test split. In the same shell, run

```bash
python scripts/pa1_eval.py --split test --unseal
unset PA1_OUT
```

The results above use [archived checkpoints](outputs/PA1_final/) and the [selected stage 2 configuration](configs/pa1/final_stage2.yaml). Retraining can produce numerical differences across hardware and library versions. OpenDrift 1.14.11 is needed only to regenerate the raw simulations.

## Research files

| Research task | Resources |
| :--- | :--- |
| Review scenario scores | [Test](results/per_scenario_test.csv) · [Validation](results/per_scenario_val.csv) |
| Inspect a forecast | [Scenario index](results/scenario_index.csv) · [Ensembles](results/predicted_ensembles/) · [Workbooks](results/result/) |
| Recreate a figure | [Figure data](results/figure_data/) · [Plotting script](scripts/pa1_figures.py) |
| Review an experiment | [Protocol](docs/README_PA1_run_rules.md) · [Run log](docs/RUN_LOG.md) · [Configurations](configs/pa1/) |

### Model checkpoints

| Method | Folder in outputs/PA1_final | Stage |
|---|---|---|
| L-CEBM stage 1 / stage 2 | `EA_lcebm` | 1 / 2 |
| Gaussian latent | `EB_gaussian` | 2 |
| Dispersion head only | `EC_dispersion_only` | 2 |
| Containment losses only | `ED_losses_only` | 2 |
| No physics baseline | `EE_nophysics` | 2 |
| B3 Deterministic Transformer | `B3_deterministic` | 1 |
| B1 Constant velocity, B2 Leeway baseline | computed in `scripts/pa1_eval.py` (no training) | – |

Each trained run is organized under `outputs/PA1_final/<variant>/seed<seed>/stage<stage>/`.

## Data attribution

HYCOM GLBy0.08 surface currents are in the public domain. ERA5 wind data are provided by the Copernicus Climate Change Service. Contains modified Copernicus Climate Change Service information 2024. Reference ensembles were generated with the OpenDrift Leeway module.

## License

The original source code in this repository is available under the [MIT License](LICENSE). This grant covers the code only. It does not grant rights to datasets, trained checkpoints, or third-party materials.
