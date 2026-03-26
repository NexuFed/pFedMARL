# pFedMARL

This repository contains the cleaned reproduction code for the pFedMARL experiments from our ICASSP 2026 submission. It is intentionally scoped to the paper path instead of the broader internal research workspace.

## Scope

- Dataset: DCASE Task 2
- Models: AE and AST
- Federated method: pFedMARL plus the paper comparison modes
- RL backend: TD3

The repo intentionally excludes unrelated datasets, broader tuning pipelines, add-ons outside the paper path, and lab-specific cluster orchestration. The retained comparison modes are the ones needed by the paper: pFedMARL, Ditto, FedAvg, Local, and the centralized baseline.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The paper configs still contain legacy `/mnt/nvme_nfs/...` paths. They are remapped automatically at load time.

- `PFEDMARL_DATA_ROOT`: root folder that contains `DCASET2`
- `PFEDMARL_LOG_ROOT`: root folder for TensorBoard and optional MLflow logs

Example:

```bash
export PFEDMARL_DATA_ROOT=/data
export PFEDMARL_LOG_ROOT=/logs
```

With that setup, the dataset is expected at `/data/DCASET2`.

The supported reproduction path in this public repo is raw WAV loading through NVIDIA DALI. The older feature-preprocessing and memmap pipeline from the internal repo has been removed on purpose.

## Reproduce The Paper Runs

The retained ICASSP experiment configs are:

- `.config/fl_paper/012/14_qs_tinyast_w.yaml`
- `.config/fl_paper/012/14_ls_tinyast_w.yaml`
- `.config/fl_paper/012/14_cs_tinyast_w.yaml`

Run a single paper experiment:

```bash
python src/main.py env .config/fl_paper/012/14_cs_tinyast_w.yaml
```

Run the full ICASSP comparison batch used by `evaluate_rl_icassp.py`:

```bash
bash scripts/icassp_runs.sh
```

Pass shared overrides to the full comparison batch:

```bash
bash scripts/icassp_runs.sh --override rl.environment_config.max_servers=1
```

VS Code also includes a `Run pFedMARL Experiment` launch configuration that lets you pick one of the retained YAMLs directly.

## Other Commands

Generate an example config:

```bash
python src/main.py create-config --output-path .config/example_config.yaml
```

Run standalone model training without the RL environment:

```bash
python src/main.py train .config/example_config.yaml
```

## Repository Layout

- `.config/fl_paper`: retained ICASSP experiment configs
- `src/main.py`: CLI entrypoint
- `src/environments`: pFedMARL federated environment
- `src/reinforcement_learning/td3`: TD3 training loop
- `src/models/ae` and `src/models/ast`: supported model backbones
- `src/data/dcase_task_2`: DCASE Task 2 dataset support

## Notes

- `python src/main.py env ...` is the paper command path.
- TensorBoard is enabled by default. MLflow remains optional.
- `scripts/icassp_runs.sh` runs the comparison modes with the run names expected by `src/scripts/test/evaluate_rl_icassp.py`.
- The code still accepts the legacy environment aliases `maddpg_global_local` and `maddpg_fed_sgd` for backward compatibility.
