#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_NAME="${EXPERIMENT_NAME:-ICASSPv12_no}"

CONFIGS=(
    ".config/fl_paper/012/14_qs_tinyast_w.yaml"
    ".config/fl_paper/012/14_ls_tinyast_w.yaml"
    ".config/fl_paper/012/14_cs_tinyast_w.yaml"
)

RUNS=(
    "--override rl.environment_name=ditto --override rl.logger_config.run_name=td3_ditto_local_loss-rl --override logger.run_name=td3_ditto_local_loss --override rl.environment_config.ditto_manual=False --override rl.environment_config.single_ditto_round=True"
    "--override rl.environment_name=ditto --override rl.logger_config.run_name=ditto-rl --override logger.run_name=ditto --override rl.environment_config.ditto_lambda=0.5"
    "--override rl.environment_name=baseline --override rl.logger_config.run_name=baseline-rl --override logger.run_name=baseline"
    "--override rl.environment_name=maddpg_fed_sgd --override rl.environment_config.max_global_steps=0 --override rl.logger_config.run_name=local-rl --override logger.run_name=local"
    "--override rl.environment_name=maddpg_fed_sgd --override rl.environment_config.max_global_steps=150 --override rl.logger_config.run_name=fedavg-rl --override logger.run_name=fedavg"
)

COMMON_OVERRIDES=(
    "--override" "rl.algorithm_config.perform_test=False"
    "--override" "data.data_loader_settings.num_workers=-1"
    "--override" "feature.audio_params.use_dali=True"
    "--override" "data.super_dataset.create_dataset=False"
    "--override" "device.fast=False"
    "--override" "device.verbose=False"
    "--override" "device.progress_bar=False"
    "--override" "fl.max_rounds=100"
    "--override" "logger.experiment_name=${EXPERIMENT_NAME}"
    "--override" "rl.logger_config.experiment_name=${EXPERIMENT_NAME}"
    "--override" "rl.environment_config.validations_per_round=0"
    "--override" "logger.mlflow_use=False"
    "--override" "rl.logger_config.mlflow_use=False"
)

for config in "${CONFIGS[@]}"; do
    for run in "${RUNS[@]}"; do
        read -r -a run_overrides <<< "${run}"
        echo "Running ${config} with ${run}"
        python src/main.py env "${config}" \
            "${run_overrides[@]}" \
            "${COMMON_OVERRIDES[@]}" \
            "$@"
    done
done
