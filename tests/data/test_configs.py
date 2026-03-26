from pathlib import Path

import pytest

from config.data_model import DatasetType
from config.pydentic_definition import ConfigModel, parse_config
from models.ast.ast_module import ASTModel


CONFIGS = sorted(Path(".config/fl_paper").glob("*/*.yaml"))
EVALUATOR_PATH = Path("scripts/evaluation/evaluate_rl_icassp.py")
RUNNER_PATH = Path("scripts/icassp_runs.sh")


def test_default_config_is_pfedmarl_focused():
    config = ConfigModel()

    assert config.data.datasets
    assert all(
        dataset.dataset_class is DatasetType.DCASEModel for dataset in config.data.datasets
    )
    assert config.data.preprocessor.use_preprocessing is False
    assert config.network.network_class is ASTModel
    assert config.rl.environment_name == "pfedmarl"
    assert config.rl.algorithm_name == "td3"


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda path: path.stem)
def test_retained_paper_configs_parse(config_path: Path):
    config = parse_config(config_path)

    assert all(
        dataset.dataset_class is DatasetType.DCASEModel for dataset in config.data.datasets
    )
    assert config.data.preprocessor.use_preprocessing is False
    assert config.data.super_dataset.create_dataset is False
    assert config.feature.audio_params.use_dali is True
    assert config.network.network_class is ASTModel
    assert config.rl.algorithm_name == "td3"


def test_icassp_evaluator_targets_expected_comparison_modes():
    evaluator = EVALUATOR_PATH.read_text()

    for entry in (
        'pFedMARL = "td3_ditto_local_loss"',
        'Ditto = "ditto"',
        'FedAvg = "fedavg"',
        'Local = "local"',
        'Baseline = "baseline"',
    ):
        assert entry in evaluator


def test_icassp_runner_matches_evaluator_run_names():
    runner = RUNNER_PATH.read_text()

    for run_name in (
        "td3_ditto_local_loss",
        "ditto",
        "fedavg",
        "local",
        "baseline",
    ):
        assert f"logger.run_name={run_name}" in runner
