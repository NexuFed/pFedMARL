# %%
import logging
import os
import pickle
import sys
from enum import Enum
from pathlib import Path

import lightning as L
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from grpc import server
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

# import seaborn as sns
from tbparse import SummaryReader

# %%
# Set the root path to the parent directory
current_path = Path(__file__).resolve()
root_path = current_path.parents[2]
sys.path.append(str(root_path))

import utils.plot_functions as plot_functions
from federated_learning.data_creator import DataCreator
from config.config_model import Config, parse_config

# %% Init logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# %%
def isnotebook():
    try:
        shell = get_ipython().__class__.__name__
        if shell == "ZMQInteractiveShell":
            return True  # Jupyter notebook or qtconsole
        elif shell == "TerminalInteractiveShell":
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
    except NameError:
        return False


# %% Seaborn plot style
EXPORT_PGF = False
# sns.set_theme(style="darkgrid", palette="muted", color_codes=True)


# ['gtk3agg', 'gtk3cairo', 'gtk4agg', 'gtk4cairo', 'macosx', 'nbagg', 'notebook', 'qtagg', 'qtcairo', 'qt5agg', 'qt5cairo', 'tkagg', 'tkcairo', 'webagg', 'wx', 'wxagg', 'wxcairo', 'agg', 'cairo', 'pdf', 'pgf', 'ps', 'svg', 'template', 'inline']
if not isnotebook():
    if os.name == "posix" and "DISPLAY" not in os.environ:
        matplotlib.use("WebAgg")
    else:
        try:
            matplotlib.use("Qt5Agg")
        except ImportError:
            matplotlib.use("WebAgg")
    matplotlib.use("WebAgg")
else:
    try:
        matplotlib.use("ipympl")
    except ImportError:
        matplotlib.use("notebook")

print(f"Using matplotlib backend: {matplotlib.get_backend()}")

# RUB Colors
red = np.array((198, 77, 50), dtype=float) * (1 / 255)
green = np.array((148, 193, 27), dtype=float) * (1 / 255)
blue = np.array((0, 53, 96), dtype=float) * (1 / 255)
orange = np.array((228, 136, 65), dtype=float) * (1 / 255)
gray = np.array((221, 221, 221), dtype=float) * (1 / 255)
rub_colors = [
    tuple(blue),
    tuple(green),
    tuple(orange),
    tuple(red),
    tuple(gray),
]
matplotlib.rcParams["axes.prop_cycle"] = cycler(color=rub_colors)

if EXPORT_PGF:
    matplotlib.use("pgf")
    matplotlib.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "font.family": "serif",
            "text.usetex": True,
            "pgf.rcfonts": False,
        }
    )
else:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "svg.fonttype": "none",
        }
    )

# %%
ROOT_PATH = Path(__file__).parents[3]
export_tex = True

# %%
CONFIG_PATH = ROOT_PATH / ".config" / "fl_paper"

# EXPERIMENT_NAME = "ICASSPv2-50epochs-15clients-50rounds"
EXPERIMENT_NAME = "ICASSPv2-100epochs-35clients-100rounds"
# EXPERIMENT_NAME = "ICASSPv2-200epochs-35clients-200rounds"
# EXPERIMENT_NAME = "ICASSPv2-200epochs-50clients-200rounds"
# EXPERIMENT_NAME = "ICASSPv3-50rounds"
experiments = {
    "quantity_skew": CONFIG_PATH / "004" / "001_14_qs_ast.yaml",
    "label_skew": CONFIG_PATH / "004" / "002_14_ls_ast.yaml",
    "cluster_skew": CONFIG_PATH / "004" / "003_14_cs_ast.yaml",
}

EXPERIMENT_NAME = "ICASSPv7-adversarial-100rounds"
# EXPERIMENT_NAME = "ICASSPv6-adversarial-feature-100rounds"
# EXPERIMENT_NAME = "ICASSPv5-adversarial-feature-50rounds"
experiments = {
    "quantity_skew": CONFIG_PATH / "006" / "001_14_qs_tinyast.yaml",
    "label_skew": CONFIG_PATH / "006" / "002_14_ls_tinyast.yaml",
    "cluster_skew": CONFIG_PATH / "006" / "003_14_cs_tinyast.yaml",
}

EXPERIMENT_NAME = "ICASSPv8-adversarial-feature"
# EXPERIMENT_NAME = "ICASSPv8-adversarial"
EXPERIMENTS = {
    "quantity_skew": CONFIG_PATH / "007" / "14_qs_tinyast.yaml",
    "label_skew": CONFIG_PATH / "007" / "14_ls_tinyast.yaml",
    "cluster_skew": CONFIG_PATH / "007" / "14_cs_tinyast.yaml",
}
ADVERSARIAL_CLIENTS = [1, 10]

EXPERIMENT_NAME = "ICASSPv9-adversarial-feature"
# EXPERIMENT_NAME = "ICASSPv9-adversarial-weight-0.2"
EXPERIMENT_POST_NAME = "_14"
EXPERIMENT_POST_NAME = ""
EXPERIMENTS = {
    # "label_skew": CONFIG_PATH / "debug_qs_ast.yaml",
    # "label_skew": CONFIG_PATH / "tune_ls_tinyast.yaml",
    "quantity_skew": CONFIG_PATH / "009" / "05_qs_ast.yaml",
    "label_skew": CONFIG_PATH / "009" / "05_ls_ast.yaml",
    "cluster_skew": CONFIG_PATH / "009" / "05_cs_ast.yaml",
    # "quantity_skew": CONFIG_PATH / "009" / "14_qs_tinyast.yaml",
    # "label_skew": CONFIG_PATH / "009" / "14_ls_tinyast.yaml",
    # "cluster_skew": CONFIG_PATH / "009" / "14_cs_tinyast.yaml",
}

EXPERIMENT_NAME = "ICASSP_Debug_v1"
EXPERIMENT_NAME = "ICASSP_Debug_v2"
EXPERIMENT_POST_NAME = ""
EXPERIMENTS = {
    "label_skew": CONFIG_PATH / "debug_qs_ast.yaml",
}

EXPERIMENT_NAME = "ICASSPv11"
EXPERIMENT_POST_NAME = "_weight"
EXPERIMENTS = {
    "quantity_skew": CONFIG_PATH / "011" / "07_qs_ast_w.yaml",
    "label_skew": CONFIG_PATH / "011" / "07_ls_ast_w.yaml",
    "cluster_skew": CONFIG_PATH / "011" / "07_cs_ast_w.yaml",
}
EXPERIMENT_POST_NAME = "_feature"
EXPERIMENTS = {
    "quantity_skew": CONFIG_PATH / "011" / "07_qs_ast_f.yaml",
    "label_skew": CONFIG_PATH / "011" / "07_ls_ast_f.yaml",
    "cluster_skew": CONFIG_PATH / "011" / "07_cs_ast_f.yaml",
}
EXPERIMENT_POST_NAME = "_250epoch"
EXPERIMENTS = {
    # "quantity_skew": CONFIG_PATH / "07_qs_ast_f.yaml",
    "weight": CONFIG_PATH / "011" / "07_cs_ast_w_250.yaml",
    "feature": CONFIG_PATH / "011" / "07_cs_ast_f_250.yaml",
}
EXPERIMENT_POST_NAME = "_14"
EXPERIMENTS = {
    "quantity_skew": CONFIG_PATH / "011" / "14_qs_tinyast_w.yaml",
    "label_skew": CONFIG_PATH / "011" / "14_ls_tinyast_w.yaml",
    "cluster_skew": CONFIG_PATH / "011" / "14_cs_tinyast_w.yaml",
}

EXPERIMENT_NAME = "ICASSPv12_weight"
EXPERIMENT_NAME = "ICASSPv12_feature"
EXPERIMENT_NAME = "ICASSPv12_no"
EXPERIMENT_POST_NAME = "_v3"
EXPERIMENTS = {
    "quantity_skew": CONFIG_PATH / "012" / "14_qs_tinyast_w.yaml",
    "label_skew": CONFIG_PATH / "012" / "14_ls_tinyast_w.yaml",
    "cluster_skew": CONFIG_PATH / "012" / "14_cs_tinyast_w.yaml",
}

LOAD_PICKLE = True
ADVERSARIAL_CLIENTS = set()


class Environment(str, Enum):
    pFedMARL = "td3_ditto_local_loss"
    Ditto = "ditto"
    FedAvg = "fedavg"
    Local = "local"
    Baseline = "baseline"

    # pFedMARLv11 = "td3_gl"
    # pFedMARLv12 = "td3_gl_after"
    # pFedMARLv21 = "td3_ditto"
    # pFedMARLv22 = "td3_ditto_loss"
    # pFedMARLv23 = "td3_ditto_local"
    # pFedMARLv24 = "td3_ditto_local_loss"
    # Debug = "td3_debug"


class Experiment(str, Enum):
    QS = "quantity_skew"
    LS = "label_skew"
    CS = "cluster_skew"
    # W = "weight"
    # F = "feature"


OUTPUT_PATH = ROOT_PATH / ".experiments_v2" / (EXPERIMENT_NAME + EXPERIMENT_POST_NAME)
# %% Get configs of runs
for name, config_path in EXPERIMENTS.items():
    config = parse_config(config_path)
    config.logger.log_dir
    EXPERIMENTS[name] = {}
    for environment in Environment:
        env_config_path = config.logger.log_dir / config_path.stem / EXPERIMENT_NAME
        pattern = f"{config_path.stem}.{environment.value}_v*.yaml"
        # Get highest version number
        env_config_path = sorted(
            env_config_path.glob(pattern=pattern),
            key=lambda x: x.stem.split("_v")[-1],
        )

        if len(env_config_path) == 0:
            env_config_path = config.logger.log_dir / config_path.stem
            pattern = f"{config_path.stem}.{environment.value}_v*.yaml"
            # Get highest version number
            env_config_path = sorted(
                env_config_path.glob(pattern=pattern),
                key=lambda x: x.stem.split("_v")[-1],
            )

        if len(env_config_path) == 0:
            continue
        else:
            env_config_path = env_config_path[-1]

        # check if tb_path exists
        if not env_config_path.exists():
            logger.error(f"TensorBoard path {env_config_path} does not exist.")
            continue

        EXPERIMENTS[name][environment.name] = env_config_path

# %% Load data
configs: dict[str, Config] = {}
tb_data: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}

for exp_idx, (experiment, config_files) in enumerate(EXPERIMENTS.items()):
    experiment_path = OUTPUT_PATH / experiment
    experiment_path.mkdir(parents=True, exist_ok=True)

    if LOAD_PICKLE and (OUTPUT_PATH / "tb_data.pkl").exists():
        logger.info(f"Loading TensorBoard data from {OUTPUT_PATH / 'tb_data.pkl'}")
        with open(OUTPUT_PATH / "tb_data.pkl", "rb") as f:
            tb_data = pickle.load(f)
        with open(OUTPUT_PATH / "configs.pkl", "rb") as f:
            configs = pickle.load(f)
        for key in tb_data.keys():
            for key2 in tb_data[key].keys():
                for key3 in tb_data[key][key2].keys():
                    if key3 == "client":
                        for client_data in tb_data[key][key2][key3]:
                            if "tag" in client_data["text"]:
                                if (
                                    client_data["text"]["tag"].values[0]
                                    == "adversarial"
                                ):
                                    adversarial_idx = tb_data[key][key2][key3].index(
                                        client_data
                                    )
                                    ADVERSARIAL_CLIENTS.add(adversarial_idx)
        break

    tb_data[experiment] = {}
    configs[experiment] = {}

    for name, config_file in config_files.items():
        tb_data[experiment][name] = {}
        configs[experiment][name] = {}

        configs[experiment][name] = parse_config(config_file)

        configs[experiment][name].rl.logger_config.experiment_name = EXPERIMENT_NAME
        # configs[experiment][name].fl.num_clients = 15

        tb_path = (
            configs[experiment][name].rl.logger_config.tensorboard_dir
            / configs[experiment][name].rl.logger_config.experiment_name
            / config_file.stem
        )

        rl_model_path = str(tb_path).replace(
            Environment[name].value, Environment[name].value + "-rl"
        )

        tb_paths = {
            "server": tb_path,
            "rl": Path(rl_model_path),
            "client": list(tb_path.glob("client_*")),
        }

        for key, path in tb_paths.items():
            if isinstance(path, list):
                # continue
                tb_data[experiment][name][key] = []
                for p in path:
                    reader = SummaryReader(p)
                    tb_data[experiment][name][key].append(
                        {
                            "path": p,
                            "scalars": reader.scalars.pivot_table(
                                index="step", columns="tag", values="value"
                            ),
                            "hparams": reader.hparams,
                            "text": reader.text,
                        }
                    )
                    if "tag" in tb_data[experiment][name]["client"][-1]["text"]:
                        if (
                            tb_data[experiment][name]["client"][-1]["text"][
                                "tag"
                            ].values[0]
                            == "adversarial"
                        ):
                            adversarial_idx = (
                                len(tb_data[experiment][name]["client"]) - 1
                            )
                            logger.info(f"Adversarial client found: {adversarial_idx}")
                            ADVERSARIAL_CLIENTS.add(adversarial_idx)

            else:
                if not path.exists():
                    logger.error(f"TensorBoard path {path} does not exist.")
                    continue
                reader = SummaryReader(path)
                try:
                    tb_data[experiment][name][key] = {
                        "path": path,
                        "scalars": reader.scalars.pivot_table(
                            index="step", columns="tag", values="value"
                        ),
                        "hparams": reader.hparams,
                        "text": reader.text,
                    }
                except KeyError as e:
                    logger.error(f"Error reading TensorBoard data from {path}: {e}")
                    continue

# Save TensorBoard data and configs
with open(OUTPUT_PATH / "tb_data.pkl", "wb") as f:
    pickle.dump(tb_data, f)
with open(OUTPUT_PATH / "configs.pkl", "wb") as f:
    pickle.dump(configs, f)


## %%
def _highlight_within_env(
    row,
    *,
    group_levels: tuple = ("Experiment", "Environment"),
    how="max",
    highlight: str = "font-weight:bold; textbf:--rwrap;",
    leave_out: list | None = None,
):
    """
    For a single DataFrame row (passed by Styler.apply with axis=1),
    highlight the max/min within each (Experiment, Environment) block
    i.e. across the 'Target' level (L/G).
    """
    if isinstance(group_levels, (str, int)):
        level = group_levels
    else:
        level = group_levels[0] if len(group_levels) == 1 else list(group_levels)

    out = pd.Series("", index=row.index)
    for _, vals in row.groupby(level=level):
        if vals.notna().any():  # ignore all-NaN blocks
            vals_orig = vals.copy()
            if isinstance(leave_out, list):
                for leave_out_key in leave_out:
                    if leave_out_key in vals:
                        del vals[leave_out_key]
            elif isinstance(leave_out, str):
                if leave_out in vals:
                    del vals[leave_out]
            chosen = vals.max(skipna=True) if how == "max" else vals.min(skipna=True)
            mask = vals_orig == chosen
            out.loc[vals_orig.index[mask]] = highlight
    return out


def create_table(
    tb_data,
    num_clients: int,
    client_mode: bool = True,
    table_name: str = "final_values",
    clients_separate: bool = False,
    ignore_adversarial: bool = True,
    add_server: bool = False,
    add_index_description: bool = True,
    exclude_environments: list = [],
):
    if add_server:
        targets = ["L", "G", "S"]
    else:
        targets = ["L", "G"]

    if not clients_separate:
        columns = [
            (env.name, target)
            for env in list(Environment)
            for target in targets
            if env not in exclude_environments
        ]
        # Only one entry for baseline, not all targets
        if (
            hasattr(Environment, "Baseline")
            and Environment.Baseline not in exclude_environments
        ):
            columns.remove((Environment.Baseline.name, "L"))
            if add_server:
                columns.remove((Environment.Baseline.name, "S"))
        if (
            hasattr(Environment, "Local")
            and Environment.Local not in exclude_environments
        ):
            if add_server:
                columns.remove((Environment.Local.name, "S"))

        index = [
            (experiment.name, metric)
            for experiment in list(Experiment)
            for metric in ["MSE Mean", "MSE Std", "F1 Mean", "F1 Std", "L2-Norm"]
        ]
        df = pd.DataFrame(
            columns=columns,
            index=index,
        )
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["Algorithm", "Data"])
        if add_index_description:
            df.index = pd.MultiIndex.from_tuples(df.index, names=["Scenario", "Metric"])
    else:
        columns = [
            (experiment.name, env.name, target)
            for experiment in list(Experiment)
            for env in list(Environment)
            for target in targets
            if env not in exclude_environments
        ]
        index = [
            (metric, f"client{client_id}")
            for metric in ["MSE", "F1", "L2-Norm"]
            for client_id in range(num_clients)
        ]

        df = pd.DataFrame(
            columns=columns,
            index=index,
        )
        df.columns = pd.MultiIndex.from_tuples(
            df.columns, names=["Scenario", "Algorithm", "Data"]
        )
        df.index = pd.MultiIndex.from_tuples(df.index, names=["Metric", "Client"])

    for experiment in Experiment:
        for environment in Environment:
            if environment in exclude_environments:
                continue
            try:
                data = tb_data[experiment.value][environment.name]["rl"]["scalars"]
            except:
                logger.error(
                    f"Data for {experiment.name} {environment.name} not found. Skipping."
                )
                continue

            mse_local = np.array([])
            mse_global = np.array([])
            mse_server = np.array([])
            acc_local = np.array([])
            acc_global = np.array([])
            acc_server = np.array([])
            l2_norms = np.array([])

            for i in range(num_clients):
                if ignore_adversarial and i in ADVERSARIAL_CLIENTS:
                    continue

                # client_data = tb_data[Experiment(experiment).name][Environment(name).value][
                #     "client"
                # ][i]["scalars"]
                try:
                    client_data = data.loc[
                        data[f"fine/client{i}_loss"].last_valid_index()
                    ]
                except KeyError:
                    logger.error(
                        f"Client data for {experiment.name} {environment.name} client {i} not found. Skipping."
                    )
                    continue

                if client_mode:
                    local_string = f"client{i}"
                    global_string = f"client{i}_on_server0"
                else:
                    local_string = f"server{0}_on_client{i}"
                    global_string = f"server{0}"
                server_string = "server0"

                mse_local = np.append(
                    mse_local, client_data[f"fine/{local_string}_loss_recon"]
                )
                mse_global = np.append(
                    mse_global, client_data[f"fine/{global_string}_loss_recon"]
                )
                mse_server = np.append(
                    mse_server, client_data[f"fine/{server_string}_loss_recon"]
                )
                acc_local = np.append(
                    acc_local, client_data[f"fine/{local_string}_acc_machine"]
                )
                acc_global = np.append(
                    acc_global, client_data[f"fine/{global_string}_acc_machine"]
                )
                acc_server = np.append(
                    acc_server, client_data[f"fine/{server_string}_acc_machine"]
                )
                l2_norms = np.append(
                    l2_norms, client_data[f"observation/norms_client_{i}"]
                )

                if clients_separate:
                    df.loc[
                        ("MSE", f"client{i}"), (experiment.name, environment.name, "L")
                    ] = mse_local[-1]
                    df.loc[
                        ("MSE", f"client{i}"), (experiment.name, environment.name, "G")
                    ] = mse_global[-1]
                    df.loc[
                        ("F1", f"client{i}"), (experiment.name, environment.name, "L")
                    ] = acc_local[-1]
                    df.loc[
                        ("F1", f"client{i}"), (experiment.name, environment.name, "G")
                    ] = acc_global[-1]
                    df.loc[
                        ("L2-Norm", f"client{i}"),
                        (experiment.name, environment.name, "L"),
                    ] = l2_norms[-1]

            if not clients_separate:
                df.loc[(experiment.name, "MSE Mean"), (environment.name, "G")] = (
                    mse_global.mean()
                )
                df.loc[(experiment.name, "MSE Std"), (environment.name, "G")] = (
                    mse_global.std()
                )
                df.loc[(experiment.name, "F1 Mean"), (environment.name, "G")] = (
                    acc_global.mean()
                )
                df.loc[(experiment.name, "F1 Std"), (environment.name, "G")] = (
                    acc_global.std()
                )
                df.loc[(experiment.name, "L2-Norm"), (environment.name, "G")] = (
                    l2_norms.mean()
                )

                if environment == Environment.Baseline:
                    continue

                df.loc[(experiment.name, "MSE Mean"), (environment.name, "L")] = (
                    mse_local.mean()
                )
                df.loc[(experiment.name, "MSE Std"), (environment.name, "L")] = (
                    mse_local.std()
                )

                df.loc[(experiment.name, "F1 Mean"), (environment.name, "L")] = (
                    acc_local.mean()
                )
                df.loc[(experiment.name, "F1 Std"), (environment.name, "L")] = (
                    acc_local.std()
                )

                if environment == Environment.Local or not add_server:
                    continue

                df.loc[(experiment.name, "MSE Mean"), (environment.name, "S")] = (
                    mse_server.mean()
                )
                df.loc[(experiment.name, "MSE Std"), (environment.name, "S")] = (
                    mse_server.std()
                )
                df.loc[(experiment.name, "F1 Mean"), (environment.name, "S")] = (
                    acc_server.mean()
                )
                df.loc[(experiment.name, "F1 Std"), (environment.name, "S")] = (
                    acc_server.std()
                )

                # Replace metric names
                # df.rename(
                #     index={
                #         "MSE Mean": r"MSE Mean $\downarrow$",
                #         "MSE Std": r"MSE Std $\downarrow$",
                #         "F1 Mean": r"F1 Mean $\uparrow$",
                #         "F1 Std": r"F1 Std $\downarrow$",
                #         "L2-Norm": r"L2-Norm $\downarrow$",
                #     },
                #     inplace=True,
                # )

    # Round every number to 2 decimal places
    df = df.astype(float).round(2)

    (OUTPUT_PATH / "tables").mkdir(parents=True, exist_ok=True)

    def get_column_string(df: pd.DataFrame) -> str:
        # Start with "l" for the index column and a "|" after it
        column_str = ""
        num_levels = len(df.index.names)
        for j in range(num_levels):
            column_str += "l"
        column_str += "|"

        # Iterate over multiindex and add "c" for each entry and a "|" at each level change
        for j in range(len(df.columns)):
            column_str += "c"
            if j + 1 < len(df.columns):
                if (
                    df.columns[j][0 : len(df.columns.names) - 1]
                    != df.columns[j + 1][0 : len(df.columns.names) - 1]
                ):
                    column_str += "|"
        return column_str

    column_str = get_column_string(df)

    idx = pd.IndexSlice
    if not clients_separate:
        df_sorted = df.swaplevel(0, 1, axis="columns").sort_index(
            axis=1, level=[0], inplace=False
        )

        def style_table(df: pd.DataFrame, idx, leave_out=None):
            return (
                df.style.apply(
                    _highlight_within_env,
                    axis=1,
                    subset=idx[pd.IndexSlice[:, "MSE Mean"], :],
                    group_levels=("Data",),
                    how="min",
                    leave_out=leave_out,
                )
                .apply(
                    _highlight_within_env,
                    axis=1,
                    subset=idx[pd.IndexSlice[:, "F1 Mean"], :],
                    group_levels=("Data",),
                    how="max",
                    leave_out=leave_out,
                )
                # .apply(
                #     _highlight_within_env,
                #     axis=1,
                #     subset=idx[pd.IndexSlice[:, "F1 Std"], :],
                #     group_levels=("Data",),
                #     how="min",
                #     leave_out=leave_out,
                # )
                # .apply(
                #     _highlight_within_env,
                #     axis=1,
                #     subset=idx[pd.IndexSlice[:, "F1 Std"], :],
                #     group_levels=("Data",),
                #     how="min",
                #     leave_out=leave_out,
                # )
                .format("{:.2f}")
            )

        leave_out = []
        if hasattr(Environment, "Baseline"):
            leave_out.append(Environment.Baseline.name)
        if hasattr(Environment, "Local"):
            leave_out.append(Environment.Local.name)

        styled = style_table(df_sorted, idx, leave_out)
        styled_2 = style_table(df, idx, leave_out)
        styled_2.to_latex(
            OUTPUT_PATH / "tables" / f"{table_name}_v3.tex",
            convert_css=True,
            hrules=True,
            clines="skip-last;index",
            multirow_align="c",
            multicol_align="c",
            column_format=column_str,
        )

        # Only keep "S" columns
        df_3 = df.copy()
        for col in df_3.columns:
            if col[1] != "S":
                df_3.drop(columns=[col], inplace=True)
        df_3.columns = df_3.columns.droplevel(1)

        df_3 = df_3.T
        for col in df_3.columns:
            if col[1] not in ["MSE Mean", "F1 Mean"]:
                df_3.drop(columns=[col], inplace=True)

        df_3 = df_3.swaplevel(0, 1, axis="columns").sort_index(
            axis=1, level=[0], inplace=False
        )

        column_str = get_column_string(df_3)
        styled_3 = (
            df_3.style.format("{:.2f}")
            # .apply(
            #     _highlight_within_env,
            #     axis=1,
            #     subset=idx["MSE Mean"],
            #     group_levels=("Scenario",),
            #     how="min",
            #     leave_out=leave_out,
            # )
            # .apply(
            #     _highlight_within_env,
            #     axis=1,
            #     subset=idx["F1 Mean"],
            #     group_levels=("Scenario",),
            #     how="max",
            #     leave_out=leave_out,
            # )
        )
        styled_3.to_latex(
            OUTPUT_PATH / "tables" / f"{table_name}_server_only.tex",
            convert_css=True,
            hrules=True,
            clines="skip-last;index",
            multirow_align="c",
            multicol_align="c",
            column_format=column_str,
        )
    else:
        styled = (
            df.swaplevel(1, 2, axis="columns")
            .sort_index(axis=1, level=[0, 1], inplace=False)
            .style
            # MSE → highlight the minimum per (Experiment, Environment)
            .apply(
                _highlight_within_env,
                axis=1,
                subset=idx[pd.IndexSlice["MSE", :], :],
                group_levels=("Scenario", "Data"),
                how="min",
            )
            # F1 → highlight the maximum per (Scenario, Algorithm)
            .apply(
                _highlight_within_env,
                axis=1,
                subset=idx[pd.IndexSlice["F1", :], :],
                group_levels=("Scenario", "Data"),
                how="max",
            )
            .format("{:.2f}")
        )

    styled.to_html(OUTPUT_PATH / "tables" / f"{table_name}.html")
    styled.to_latex(
        OUTPUT_PATH / "tables" / f"{table_name}_v2.tex", convert_css=True, hrules=True
    )
    styled.to_excel(OUTPUT_PATH / "tables" / f"{table_name}.xlsx")

    df.astype(str).to_latex(
        OUTPUT_PATH / "tables" / f"{table_name}_v1.tex",
        escape=False,
        multicolumn_format="c",
        column_format=column_str,
        longtable=False,
        float_format="%.2f",
    )
    df.to_csv(OUTPUT_PATH / "tables" / f"{table_name}_csv.tex")

    return df


# %%

df = create_table(
    tb_data,
    num_clients=config.fl.num_clients,
    client_mode=True,
    table_name="mean_client_performance",
    clients_separate=False,
    ignore_adversarial=config.fl.adversarial.adversary_type == "feature_noise",
    exclude_environments=[Environment.Baseline],
)


df = create_table(
    tb_data,
    num_clients=config.fl.num_clients,
    client_mode=False,
    table_name="mean_server_performance",
    clients_separate=False,
    ignore_adversarial=config.fl.adversarial.adversary_type == "feature_noise",
)

df = create_table(
    tb_data,
    num_clients=config.fl.num_clients,
    client_mode=True,
    table_name="client_performance",
    clients_separate=True,
    ignore_adversarial=False,
)

df = create_table(
    tb_data,
    num_clients=config.fl.num_clients,
    client_mode=False,
    table_name="server_performance",
    clients_separate=True,
    ignore_adversarial=False,
)

df = create_table(
    tb_data,
    num_clients=config.fl.num_clients,
    client_mode=True,
    table_name="mean_performance",
    clients_separate=False,
    ignore_adversarial=config.fl.adversarial.adversary_type == "feature_noise",
    add_server=True,
)
# %% Table Results
# (Mean, Std)
# (Local-Local, Local-Global)
# (MSE, F1, L2-Norm)

# %% Mean Actions vs. Communication Rounds

# %% Loss vs. Communication Rounds

# %% Data Distribution Plot
# plt.close("all")
base_size = 1.0 * config.fl.num_clients * 0.11
fig, axs = plt.subplots(
    1,
    len(Experiment),
    figsize=(
        base_size * len(Experiment),
        base_size,
    ),
    sharey=True,
)

for j, environment in enumerate(Environment):
    for i, experiment in enumerate(Experiment):
        try:
            config: Config = configs[experiment.value][environment.name]
        except KeyError:
            logger.error(
                f"Config for {experiment.name} {environment.name} not found. Skipping."
            )
            continue
        # config.fl.alpha_in = 1000.0
        L.seed_everything(seed=config.seed)
        data_creator = DataCreator(config)
        data_creator.divide_dataset(
            num_subsets=config.fl.num_clients,
            key=config.fl.client_key,
            multiple_datasets=config.fl.multiple_datasets,
            **config.fl.distribution.model_dump(),
        )
        fig_temp = data_creator.plot_class_distribution(
            scale_factor=100.0 / (config.fl.num_clients * 0.3),
            ax=axs[i],
            increase_index=True,
            is_subplot=i != 0,
            title=experiment.name,
            # aspect="auto",
            adversarial_indices=ADVERSARIAL_CLIENTS,
            grid=False,
            every_n_ticks=3,
        )
    break
plot_functions.export_plot(
    "data_distribution",
    fig,
    f"{OUTPUT_PATH / 'figures'}",
    export_pdf_tex=export_tex,
    export_eps_tex=export_tex,
)
# plt.show()

# %% Plot Data Distribution Test
data_creator = DataCreator(config)
data_creator.divide_dataset(
    num_subsets=config.fl.num_clients,
    key=config.fl.client_key,
    alpha_in=0.4,
    alpha_out=0.0,
    labels_per_cluster=3,
    multiple_datasets=config.fl.multiple_datasets,
    cluster_skew=False,
    # num_clusters=4,
    # labels_per_cluster=12,
)
fig_temp = data_creator.plot_class_distribution(
    scale_factor=100.0 / (config.fl.num_clients * 0.1),
    increase_index=True,
    is_subplot=i != 0,
    title=experiment.name,
    # aspect="auto",
)
plot_functions.export_plot(
    "data_distribution_test",
    fig_temp,
    f"{OUTPUT_PATH / 'figures'}",
    export_pdf_tex=export_tex,
    export_eps_tex=export_tex,
)


# %% Plot actions
def plot_actions(
    tb_data,
    x_key: str = "fl/fl_round",
    y_key: str = "device_observation/action",
    figsize: tuple | None = None,
    device_type: str = "client",
    rolling_window: int = 10,
    y_limits: tuple | None = (0, 1),
    title: str | None = None,
    label_last_value: bool = True,
):
    if figsize is None:
        figsize = (6 * len(Experiment), 4 * len(Environment))
    fig, axs = plt.subplots(
        len(Environment),
        len(Experiment),
        figsize=figsize,
        sharex=True,
        sharey=True,
    )
    collection_position = config.rl.algorithm_config.initial_collect_steps
    for exp_idx, experiment in enumerate(Experiment):
        for env_idx, environment in enumerate(Environment):
            try:
                env_data = tb_data[experiment.value][environment.name]
            except KeyError:
                logger.warning(
                    f"Data for {experiment.name} {environment.name} not found. Skipping."
                )
                continue
            for dev_idx in range(config.fl.num_clients):
                if device_type == "client":
                    device_data = env_data[device_type][dev_idx]["scalars"]
                    key = y_key
                else:
                    device_data = env_data[device_type]["scalars"]
                    key2 = f"{y_key}_{dev_idx}"
                    if key2 in device_data.columns:
                        key = key2
                    else:
                        key = y_key

                y_values = device_data[key].to_numpy()
                mask = np.isfinite(y_values)

                y_values = (
                    pd.Series(y_values[mask])
                    .rolling(window=rolling_window, min_periods=1)
                    .mean()
                )

                if device_type == "client":
                    x_values = device_data[x_key].to_numpy()[mask]
                else:
                    x_values = list(range(len(y_values)))  # config.fl.max_rounds - 1
                    epochs = config.fl.max_rounds - 1
                    x_values = np.arange(0, epochs, step=epochs / len(y_values))

                if dev_idx in ADVERSARIAL_CLIENTS:
                    linestyle = "--"
                    linewidth = 2
                    label = f"Adversarial Client {dev_idx}"
                else:
                    linestyle = "-"
                    linewidth = 1
                    label = f"Client {dev_idx}"

                if label_last_value:
                    label += f" ({y_values.iloc[-1]:.2f})"

                axs[env_idx, exp_idx].plot(
                    x_values, y_values, label=label, linestyle=linestyle
                )
            axs[env_idx, exp_idx].set_title(f"{experiment.name} {environment.name}")
            axs[env_idx, exp_idx].set_xlabel(x_key)
            axs[env_idx, exp_idx].set_ylabel(y_key)
            axs[env_idx, exp_idx].set_ylim(y_limits)
            axs[env_idx, exp_idx].set_xlim(0, config.fl.max_rounds)

            # vline at collection_position
            axs[env_idx, exp_idx].axvline(
                x=collection_position,
                color="red",
                linestyle="--",
                label="Initial Collect Steps",
            )

    # One legend underneath whole figure
    handles, labels = axs[1, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=(config.fl.num_clients + 1) // 2,
        bbox_to_anchor=(0.5, 0),
    )
    # fig.subplots_adjust(bottom=0.8, wspace=0.33)
    # set title
    if title is not None:
        fig.suptitle(title)

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    export_name = device_type + "_" + y_key.replace("/", "_")

    plot_functions.export_plot(
        export_name,
        fig,
        f"{OUTPUT_PATH / 'figures'}",
        export_pdf_tex=export_tex,
        export_eps_tex=export_tex,
    )


# plt.close("all")
plot_actions(
    tb_data=tb_data,
    device_type="client",
    rolling_window=1,
    y_key="test_global/loss",
    y_limits=(0, 7),
    title="Client Global Loss",
)
plot_actions(
    tb_data=tb_data,
    device_type="client",
    rolling_window=1,
    y_key="test_local/loss",
    y_limits=(0, 7),
    title="Client Local Loss",
)
plot_actions(
    tb_data=tb_data,
    device_type="server",
    rolling_window=5,
    y_key="test_global/loss",
    y_limits=(0, 7),
    title="Server Global Loss",
)

plot_actions(
    tb_data=tb_data,
    device_type="server",
    rolling_window=100,
    y_key="device_observation/norms",
    y_limits=(0, 1.5),
    title="Norms",
)
plot_actions(
    tb_data=tb_data,
    device_type="server",
    rolling_window=100,
    y_key="device_observation/similarities",
    y_limits=(0, 0.5),
    title="Cosine Similarities",
)
plot_actions(
    tb_data=tb_data,
    device_type="server",
    rolling_window=100,
    y_key="device_observation/action",
    y_limits=(0, 1),
    title="Server Actions",
)
plot_actions(
    tb_data=tb_data,
    device_type="client",
    rolling_window=100,
    y_key="device_observation/action",
    y_limits=(0, 1),
    title="Client Actions",
)
# plt.show()


# %%


def plot_mean_client_metric(
    metric: str = "test_local/loss", device="client", smooth_window=1
):
    fig, axs = plt.subplots(1, 3, figsize=(6 * 3, 4), sharey=True, sharex=True)
    epochs = 100

    for idx, experiment in enumerate(Experiment):
        # ax2 = axs[idx].twinx()
        for environment in Environment:
            if "action" in metric and environment != Environment.pFedMARL:
                continue
            try:
                data = tb_data[experiment.value][environment.name]["rl"]["scalars"]
            except:
                logger.error(
                    f"Data for {experiment.name} {environment.name} not found. Skipping."
                )
                continue

            client_losses = pd.DataFrame()
            adversarial_losses = pd.DataFrame()
            for i in range(config.fl.num_clients):
                key = f"{metric}"
                if device == "client":
                    client_loss = (
                        tb_data[experiment.value][environment.name][device][i][
                            "scalars"
                        ][key]
                        .dropna()
                        .reset_index(drop=True)
                    )
                    client_epochs = (
                        tb_data[experiment.value][environment.name][device][i][
                            "scalars"
                        ]["fl/fl_round"]
                        .dropna()
                        .reset_index(drop=True)
                    )
                else:
                    data = tb_data[experiment.value][environment.name]["server"][
                        "scalars"
                    ]
                    key2 = f"{metric}_{i}"
                    if key2 in data.columns:
                        key = key2
                    client_loss = data[key].dropna().reset_index(drop=True)
                    client_epochs = pd.Series(
                        list(range(len(client_loss)))
                    ).reset_index(drop=True)
                client_loss.index = np.arange(0, epochs, step=epochs / len(client_loss))
                client_epochs.index = np.arange(
                    0, epochs, step=epochs / len(client_epochs)
                )

                if i in ADVERSARIAL_CLIENTS and "action" in metric:
                    adversarial_losses = pd.concat(
                        [adversarial_losses, client_loss.rename(f"Client {i}")],
                        axis=1,
                    )
                else:
                    client_losses = pd.concat(
                        [client_losses, client_loss.rename(f"Client {i}")], axis=1
                    )

            client_losses.mean(axis=1).rolling(
                window=smooth_window, min_periods=1
            ).mean().plot(
                label=f"{experiment.name} {environment.name}",
                ax=axs[idx],
                # color="C0",
            )
            if "action" in metric:
                adversarial_losses.mean(axis=1).rolling(
                    window=smooth_window, min_periods=1
                ).mean().plot(
                    label=f"{experiment.name} {environment.name}",
                    ax=axs[idx],
                    style="--",
                    color=matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][
                        list(Environment).index(Environment.pFedMARL)
                    ],
                )
        # client_epochs.plot(
        #     style="--",
        #     color="red",
        #     # label=f"{experiment.name} {environment.name} Client {i}",
        #     ax=ax2,
        # )
        collection_position = config.rl.algorithm_config.initial_collect_steps
        axs[idx].axvline(
            x=collection_position,
            color="red",
            linestyle="--",
            label="Initial Collect Steps",
        )
        axs[idx].set_title(f"{experiment.name}")
        axs[idx].set_xlabel("FL Rounds")
        axs[idx].set_ylabel("MSE Loss")

    fig.legend(loc="upper right")
    # fig.tight_layout()
    fig.suptitle(f"Mean {device.capitalize()} {metric}", y=1.02)
    plot_functions.export_plot(
        f"mean_{device}_{metric.replace('/', '_')}",
        fig,
        f"{OUTPUT_PATH / 'figures'}",
        export_pdf_tex=export_tex,
        export_eps_tex=export_tex,
    )
    return fig, axs


# plt.close("all")
fig = plt.figure()
_, axs = plot_mean_client_metric("test_local/acc_machine", smooth_window=10)
fig.axes.append(axs[-1])
_, axs = plot_mean_client_metric("test_global/acc_machine", smooth_window=10)
fig.axes.append(axs[-1])
_, axs = plot_mean_client_metric("device_observation/action", smooth_window=10)
fig.axes.append(axs[-1])

_, axs = plot_mean_client_metric(
    "test_local/acc_machine", device="server", smooth_window=10
)
fig.axes.append(axs[-1])
_, axs = plot_mean_client_metric(
    "test_global/acc_machine", device="server", smooth_window=10
)
fig.axes.append(axs[-1])
_, axs = plot_mean_client_metric(
    "device_observation/action", device="server", smooth_window=10
)
fig.axes.append(axs[-1])
# plt.show()


# %%
def plot_mean_experiment_metric(
    experiment: Experiment,
    metrics: list = [
        ("test_local/acc_machine", "client", "Accuracy"),
        ("test_global/acc_machine", "server", "Accuracy"),
        ("device_observation/action", "client", "Action"),
        ("device_observation/action", "server", "Action"),
    ],
    smooth_window=1,
    size_row: float = 4,
    size_col: float = 6,
    exclude_environments: list = [],
):
    n_rows = 2
    n_cols = int(np.ceil(len(metrics) / n_rows))
    # fig, axs = plt.subplots(
    #     n_rows,
    #     n_cols,
    #     figsize=(size_col * n_cols, size_row * n_rows),
    #     sharey="row",
    #     sharex=True,
    # )
    fig = plt.figure(figsize=(size_col * n_cols, size_row * n_rows))
    axs = np.empty((n_rows, n_cols), dtype=object)
    axs[:] = None
    for idx, metric in enumerate(metrics):
        ax = fig.add_subplot(
            n_rows,
            n_cols,
            idx + 1,
            sharex=axs[0, 0],
            sharey=axs[1, 0] if idx >= n_cols else None,
        )
        axs[idx // n_cols, idx % n_cols] = ax

    epochs = 100

    for idx, (metric, device, label) in enumerate(metrics):
        for idx_2, environment in enumerate(Environment):
            if environment in exclude_environments:
                continue
            # ax2 = axs[idx].twinx()
            if "action" in metric and environment != Environment.pFedMARL:
                continue
            if device == "server" and environment == Environment.Local:
                continue
            try:
                data = tb_data[experiment.value][environment.name]["rl"]["scalars"]
            except:
                logger.error(
                    f"Data for {experiment.name} {environment.name} not found. Skipping."
                )
                continue

            client_losses = pd.DataFrame()
            adversarial_losses = pd.DataFrame()
            for i in range(config.fl.num_clients):
                key = f"{metric}"
                if device == "client":
                    client_loss = (
                        tb_data[experiment.value][environment.name][device][i][
                            "scalars"
                        ][key]
                        .dropna()
                        .reset_index(drop=True)
                    )
                    client_epochs = (
                        tb_data[experiment.value][environment.name][device][i][
                            "scalars"
                        ]["fl/fl_round"]
                        .dropna()
                        .reset_index(drop=True)
                    )
                else:
                    data = tb_data[experiment.value][environment.name]["server"][
                        "scalars"
                    ]
                    key2 = f"{metric}_{i}"
                    if key2 in data.columns:
                        key = key2
                    client_loss = data[key].dropna().reset_index(drop=True)
                    client_epochs = pd.Series(
                        list(range(len(client_loss)))
                    ).reset_index(drop=True)

                client_loss.index = np.arange(0, epochs, step=epochs / len(client_loss))
                client_epochs.index = np.arange(
                    0, epochs, step=epochs / len(client_epochs)
                )

                if i in ADVERSARIAL_CLIENTS and "action" in metric:
                    adversarial_losses = pd.concat(
                        [adversarial_losses, client_loss.rename(f"Client {i}")],
                        axis=1,
                    )
                else:
                    client_losses = pd.concat(
                        [client_losses, client_loss.rename(f"Client {i}")], axis=1
                    )

            ax_pos = (idx // n_cols, idx % n_cols)

            client_losses.mean(axis=1).rolling(
                window=smooth_window, min_periods=1
            ).mean().plot(
                label=f"{environment.name}",
                ax=axs[ax_pos],
                color=matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][
                    list(Environment).index(environment)
                ],
            )

            if "action" in metric:
                adversarial_losses.mean(axis=1).rolling(
                    window=smooth_window, min_periods=1
                ).mean().plot(
                    label=f"Adversarial {environment.name}",
                    ax=axs[ax_pos],
                    style="--",
                    color=matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][
                        list(Environment).index(environment)
                    ],
                )
        if ax_pos[1] == 0:
            axs[ax_pos].set_ylabel(label)
            if ax_pos[0] == 0 and label == "Accuracy":
                axs[ax_pos].set_ylim(0.6, 1)
        axs[ax_pos].set_xlabel(r"Communication round $\tau$")
        collection_position = config.rl.algorithm_config.initial_collect_steps
        if ax_pos[0] > 0:
            axs[ax_pos].axvline(
                x=collection_position,
                color="red",
                linestyle="--",
                label="Initial Collect Steps",
            )
        if idx < n_cols:
            axs[ax_pos].set_title(f"{device.capitalize()}")

    # fig.suptitle(f"Mean {device.capitalize()} {metric}", y=1.02)

    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles2, labels2 = axs[-1, -1].get_legend_handles_labels()
    handles += handles2[1:]
    labels += labels2[1:]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels) // 2,
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.25, wspace=0.20, hspace=0.15)
    # fig.tight_layout(rect=[0, 0.05, 1, 1])

    plot_functions.export_plot(
        f"mean_{experiment.name}",
        fig,
        f"{OUTPUT_PATH / 'figures'}",
        export_pdf_tex=export_tex,
        export_eps_tex=export_tex,
    )
    return fig, axs


plt.close("all")
plot_mean_experiment_metric(
    Experiment.CS,
    smooth_window=10,
    size_row=2,
    size_col=3,
    exclude_environments=[Environment.Baseline],
)
plot_mean_experiment_metric(
    Experiment.LS,
    smooth_window=10,
    size_row=2,
    size_col=3,
    exclude_environments=[Environment.Baseline],
)
plot_mean_experiment_metric(
    Experiment.QS,
    smooth_window=10,
    size_row=2,
    size_col=3,
    exclude_environments=[Environment.Baseline],
)
plt.show()


# %%
def create_round_plot(
    losses,
    export_name="tmp",
    figsize=(3, 2.2),
    ymin=10,
    ymax=100,
    xlabel=r'Round \$\tau\$',
    ylabel=r'MSE',
    title=None,
    indicate_std=False,
    zoom=False,
    zoom_position=[0.25, 0.7, 0.3, 0.3],
    zoom_window=(150, 200, 10, 30),
    smooth_window=None,
    is_subplot=False,
    ax=None,
    finish=False,
    legend=True,
):  # fmt: skip
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    if zoom:
        x1, x2, y1, y2 = zoom_window
        # Position of the inset
        axins = ax.inset_axes(
            zoom_position,
            xlim=(x1, x2),
            ylim=(y1, y2),
            xticklabels=[],
            yticklabels=[],
        )  # [x, y, width, height] in axes coordinates

    baseline_cols = [col for col in losses.columns if isinstance(col, tuple)]

    envs = set([col[0] for col in baseline_cols])

    for env in envs:
        baseline_cols = [
            col for col in losses.columns if isinstance(col, tuple) and col[0] == env
        ]
        epochs = losses["epoch"].mean(axis=1).to_numpy()
        values = losses.loc[:, baseline_cols].mean(axis=1).to_numpy()
        std_values = losses.loc[:, baseline_cols].std(axis=1).to_numpy()

        # Apply smoothing
        if smooth_window is not None:
            values = (
                pd.Series(values).rolling(window=smooth_window, min_periods=1).mean()
            )
            std_values = (
                pd.Series(std_values)
                .rolling(window=smooth_window, min_periods=1)
                .mean()
            )

        upper_values = values + std_values
        lower_values = values - std_values

        mask = np.isfinite(values)

        # epochs = data[env.name]["server"]["scalars"]["fl/overall_epoch"].to_numpy()
        # values = data[env.name]["server"]["scalars"][key].to_numpy()
        # mask = np.isfinite(values)
        # print(env.name, epochs[mask].shape, values[mask].shape)

        if indicate_std:
            ax.fill_between(
                epochs[mask],
                lower_values[mask],
                upper_values[mask],
                alpha=0.2,
            )
            if zoom:
                axins.fill_between(
                    epochs[mask],
                    lower_values[mask],
                    upper_values[mask],
                    alpha=0.2,
                )

        ax.plot(
            epochs[mask],
            values[mask],
            label=r"\small " + env,
        )

        if zoom:
            axins.plot(
                epochs[mask],
                values[mask],
                label=env,
            )
        if zoom:
            mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="0.5")
            axins.patch.set_edgecolor("black")
            axins.patch.set_linewidth(1)

    ax.set_ylim(ymin=ymin, ymax=ymax)
    ax.set_xlabel(xlabel) if xlabel else None

    if legend:
        ax.legend()
    if not is_subplot:
        ax.set_ylabel(ylabel)
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.set_title(title) if title else None
    # fig.tight_layout()

    if isnotebook() and finish:
        fig.tight_layout()
        plt.show()
    elif finish:
        fig.tight_layout()
        plot_functions.export_plot(
            export_name,
            fig,
            f"{OUTPUT_PATH}",
            export_pdf_tex=export_tex,
            export_eps_tex=export_tex,
        )

    return fig


# %%
experiment = Experiment.CS
environment = Environment.Ditto
metric = "test_local/loss"
data = tb_data[experiment.value][environment.name]["rl"]["scalars"]

for i in range(config.fl.num_clients):
    key = f"{metric}"
    client_loss = (
        tb_data[experiment.value][environment.name]["client"][i]["scalars"][key]
        .dropna()
        .reset_index(drop=True)
    )
    client_epochs = (
        tb_data[experiment.value][environment.name]["client"][i]["scalars"][
            "fl/fl_round"
        ]
        .dropna()
        .reset_index(drop=True)
    )
    client_loss.index = np.arange(0, epochs, step=epochs / len(client_loss))
    client_epochs.index = np.arange(0, epochs, step=epochs / len(client_epochs))


# %%
def get_from_on(
    tb_data,
    num_clients: int,
    environment: Environment,
    experiment: Experiment,
    metric="loss_recon",
    from_name="server",
    on_name="client",
    server_only: bool = False,
    num_servers=1,
    logger_device: str = "rl",
):
    env_data = tb_data[experiment.value][environment.name]  # [logger_device]["scalars"]

    losses = pd.DataFrame()

    num_from = num_servers if from_name == "server" else num_clients
    num_to = num_clients if on_name == "client" else num_servers

    for from_idx in range(num_from):
        for to_idx in range(num_to):
            from_n = from_name + str(from_idx)
            on_n = on_name + str(to_idx)

            name = from_name if not server_only else logger_device

            if isinstance(env_data[name], list):
                if from_idx >= len(env_data[name]):
                    logger.error(f"Index {from_idx} out of range for {name} in {name}.")
                    continue
                device_data = env_data[name][from_idx]["scalars"]
            else:
                device_data = env_data[name]["scalars"]

            if logger_device == "rl" and server_only:
                if from_n == on_n:
                    key = f"fine/{from_n}_{metric}"
                else:
                    key = f"fine/{from_n}_on_{on_n}_{metric}"
            elif name == "server":
                if on_name == "server":
                    key = "device_observation/loss_global"
                elif on_name == "client":
                    key = f"device_observation/loss_local{to_idx}"
            elif name == "client":
                if on_name == "server":
                    key = "device_observation/loss_global"
                else:
                    key = "device_observation/loss_local"

            if key not in device_data.columns:
                continue

            values = device_data[key].to_numpy()
            mask = np.isfinite(values)

            if "epoch" not in losses.columns:
                # losses["epoch"] = device_data["fl/overall_epoch"].to_numpy()[mask]
                losses["epoch"] = device_data["fl/fl_round"].to_numpy()  # [mask]

            if num_from != 1 and num_to == 1:
                losses[(environment.name, from_n)] = values  # [mask]
            elif num_from == 1 and num_to != 1:
                losses[(environment.name, on_n)] = values  # [mask]
            else:
                losses[(environment.name, from_n, on_n)] = values  # [mask]

    # Remove last index
    # losses = losses[:-1]

    return losses


# %% Create Round Plot
# plt.close("all")
fig, axes = plt.subplots(
    len(Experiment),
    3,
    figsize=(4 * 3, 2 * len(Experiment)),
    sharey=True,
    sharex=True,
)
environment = Environment.Ditto
for exp_idx, experiment in enumerate(Experiment):
    for dev_idx, (from_name, on_name) in enumerate(
        zip(["client", "client", "server"], ["client", "server", "client"])
    ):
        try:
            num_clients = configs[experiment.value][environment.name].fl.num_clients
        except KeyError:
            logger.error(f"Data for {experiment} {name} not found. Skipping.")
            continue

        losses = pd.DataFrame()
        for env_idx, env in enumerate(Environment):
            try:
                loss = get_from_on(
                    tb_data=tb_data,
                    num_clients=num_clients,
                    environment=env,
                    experiment=experiment,
                    from_name=from_name,
                    on_name=on_name,
                )
                losses = pd.concat([losses, loss], axis=1)
            except KeyError:
                logger.error(
                    f"Data for {experiment.name} {env.name} not found. Skipping."
                )
                continue

        title_from_name = from_name.capitalize()
        title_on_name = "local" if on_name == "client" else "global"

        create_round_plot(
            losses=losses,
            ax=axes[exp_idx, dev_idx],
            export_name="client_loss",
            zoom=False,
            indicate_std=False,
            title=f"{title_from_name} on {title_on_name} data ({experiment})",
            is_subplot=False,
            finish=False,
            # legend=False if exp_idx != 0 else True,
            legend=True,
            xlabel=None
            if exp_idx != len(experiments) - 1
            else r"Communication round \$\tau\$",
            ymin=0.0,
            ymax=1.0,
        )

plt.show()


# %% End
pass
