"""Mamba-style residual baseline for MKD-Gov anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.mkd_gov.features import GAMMAS, TIMESTAMP_COLUMN, make_mkd_split_masks

DEFAULT_CONFIG_PATH = CONFIG_DIR / "mkd_gov_mamba.yaml"
BASE_TARGETS = ("P_kW", "Q_eff_kVar", "PF", "CO2")
CONTEXT_NUMERIC = (
    "temperature_c",
    "solar_radiation_wh_m2",
    "wind_speed_10m",
    "PV_proxy",
    "Wind_proxy",
    "hour_sin",
    "hour_cos",
)
LOAD_TYPE_CATEGORIES = ("Light_Load", "Medium_Load", "Maximum_Load")
METADATA_CONTEXT_COLUMNS = (
    "Load_Type",
    "WeekStatus",
    "hour_of_day",
    "month",
    "is_weekend",
    "temperature_c",
    "relative_humidity_percent",
    "wind_speed_10m",
    "solar_radiation_wh_m2",
    "PV_proxy",
    "Wind_proxy",
)


@dataclass(frozen=True)
class Standardizer:
    """Column-wise standardization state."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> Standardizer:
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return (values * self.scale + self.mean).astype(np.float32)

    def to_payload(self) -> dict[str, list[float]]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, list[float]]) -> Standardizer:
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            scale=np.asarray(payload["scale"], dtype=np.float32),
        )


@dataclass(frozen=True)
class SequenceArrays:
    """Sequence model arrays and prediction metadata."""

    x: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


@dataclass(frozen=True)
class GammaTargetSpec:
    """Target-column mapping for one gamma scenario."""

    gamma: float
    target_variables: tuple[str, ...]
    clean_feature_columns: tuple[str, ...]
    injected_clean_columns: tuple[str, ...]
    injected_obs_columns: tuple[str, ...]


@dataclass(frozen=True)
class PreparedGammaData:
    """Prepared train/validation/test arrays for one gamma."""

    spec: GammaTargetSpec
    input_columns: tuple[str, ...]
    train: SequenceArrays
    validation: SequenceArrays
    test: SequenceArrays
    x_scaler: Standardizer
    y_scaler: Standardizer


class SelectiveStateBlock(nn.Module):
    """Small Mamba-style gated state block implemented in local PyTorch."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.state = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.out = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        stacked, _ = self.state(sequence)
        return self.norm(sequence + self.dropout(self.out(stacked)))


class MambaResidualBaseline(nn.Module):
    """Sequence-to-one residual baseline with Mamba-style state blocks."""

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        d_model: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [SelectiveStateBlock(d_model=d_model, dropout=dropout) for _ in range(n_layers)],
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        hidden = self.input(sequence)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden[:, -1, :])


def load_mamba_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the MKD-Gov Mamba configuration."""
    return load_yaml(path)


def target_spec_for_gamma(gamma: float) -> GammaTargetSpec:
    """Return clean/test target column mapping for one gamma."""
    gamma = float(gamma)
    if abs(gamma) < 1e-12:
        return GammaTargetSpec(
            gamma=0.0,
            target_variables=BASE_TARGETS,
            clean_feature_columns=BASE_TARGETS,
            injected_clean_columns=tuple(f"{variable}_clean" for variable in BASE_TARGETS),
            injected_obs_columns=tuple(f"{variable}_obs" for variable in BASE_TARGETS),
        )
    safe = safe_gamma_name(gamma)
    return GammaTargetSpec(
        gamma=gamma,
        target_variables=(safe, "Q_eff_kVar", "PF", "CO2"),
        clean_feature_columns=(raw_gamma_column(gamma), "Q_eff_kVar", "PF", "CO2"),
        injected_clean_columns=(f"{safe}_clean", "Q_eff_kVar_clean", "PF_clean", "CO2_clean"),
        injected_obs_columns=(f"{safe}_obs", "Q_eff_kVar_obs", "PF_obs", "CO2_obs"),
    )


def prepare_gamma_data(
    features: pd.DataFrame,
    injected_test: pd.DataFrame,
    *,
    gamma: float,
    sequence_length: int,
    horizon: int,
) -> PreparedGammaData:
    """Prepare standardized sequence arrays for one gamma."""
    feature_frame = _prepare_feature_frame(features)
    split_masks = make_mkd_split_masks(feature_frame[TIMESTAMP_COLUMN])
    spec = target_spec_for_gamma(gamma)
    train_frame = _clean_model_frame(feature_frame.loc[split_masks.train], spec)
    validation_frame = _clean_model_frame(feature_frame.loc[split_masks.validation], spec)
    test_frame = _test_model_frame(
        injected_test,
        spec,
        feature_frame.loc[split_masks.test],
    )
    input_columns = tuple([*spec.target_variables, *CONTEXT_NUMERIC, *_load_type_columns()])
    warmup_rows = int(sequence_length) + int(horizon) - 1
    validation_frame_with_context = _with_warmup_context(
        previous_frame=train_frame,
        current_frame=validation_frame,
        warmup_rows=warmup_rows,
    )
    test_frame_with_context = _with_warmup_context(
        previous_frame=validation_frame,
        current_frame=test_frame,
        warmup_rows=warmup_rows,
    )

    x_scaler = Standardizer.fit(train_frame.loc[:, input_columns].to_numpy(dtype=np.float32))
    y_scaler = Standardizer.fit(train_frame.loc[:, spec.target_variables].to_numpy(dtype=np.float32))

    train = _make_sequences(
        train_frame,
        input_columns=input_columns,
        target_columns=spec.target_variables,
        sequence_length=sequence_length,
        horizon=horizon,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
    )
    validation = _make_sequences(
        validation_frame_with_context,
        input_columns=input_columns,
        target_columns=spec.target_variables,
        sequence_length=sequence_length,
        horizon=horizon,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
    )
    test = _make_sequences(
        test_frame_with_context,
        input_columns=input_columns,
        target_columns=spec.target_variables,
        sequence_length=sequence_length,
        horizon=horizon,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
    )
    return PreparedGammaData(
        spec=spec,
        input_columns=input_columns,
        train=train,
        validation=validation,
        test=test,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
    )


def train_gamma_model(
    prepared: PreparedGammaData,
    config: dict[str, Any],
    *,
    device: str,
    max_epochs: int | None = None,
) -> tuple[MambaResidualBaseline, dict[str, Any]]:
    """Train one gamma model and return the best model plus history."""
    model_config = config["model"]
    epochs = int(max_epochs or model_config["max_epochs"])
    patience = int(model_config["early_stopping_patience"])
    model = MambaResidualBaseline(
        input_dim=prepared.train.x.shape[-1],
        output_dim=prepared.train.y.shape[-1],
        d_model=int(model_config["d_model"]),
        n_layers=int(model_config["n_layers"]),
        dropout=float(model_config["dropout"]),
    ).to(device)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(prepared.train.x),
            torch.from_numpy(prepared.train.y),
        ),
        batch_size=int(model_config["batch_size"]),
        shuffle=True,
    )
    validation_x = torch.from_numpy(prepared.validation.x).to(device)
    validation_y = torch.from_numpy(prepared.validation.y).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(model_config["learning_rate"]))
    loss_fn = nn.HuberLoss() if model_config.get("loss") == "huber" else nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(validation_x), validation_y).detach().cpu())
        train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "epochs_trained": len(history),
        "best_validation_loss": best_loss,
        "history": history,
    }


def predict_sequences(
    model: MambaResidualBaseline,
    sequences: SequenceArrays,
    y_scaler: Standardizer,
    *,
    device: str,
    batch_size: int = 4096,
) -> np.ndarray:
    """Predict original-scale targets for sequence arrays."""
    model.eval()
    predictions = []
    loader = DataLoader(torch.from_numpy(sequences.x), batch_size=int(batch_size), shuffle=False)
    with torch.no_grad():
        for batch in loader:
            pred = model(batch.to(device)).detach().cpu().numpy()
            predictions.append(pred)
    if not predictions:
        return np.empty((0, sequences.y.shape[-1]), dtype=np.float32)
    return y_scaler.inverse_transform(np.vstack(predictions))


def checkpoint_payload(
    *,
    model: MambaResidualBaseline,
    prepared: PreparedGammaData,
    config: dict[str, Any],
    train_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build a serializable checkpoint payload."""
    return {
        "model_state_dict": model.state_dict(),
        "gamma": prepared.spec.gamma,
        "target_variables": list(prepared.spec.target_variables),
        "input_columns": list(prepared.input_columns),
        "x_scaler": prepared.x_scaler.to_payload(),
        "y_scaler": prepared.y_scaler.to_payload(),
        "sequence_length": int(config["sequence_length"]),
        "horizon": int(config["horizon"]),
        "model": dict(config["model"]),
        "train_rows": int(prepared.train.metadata.shape[0]),
        "validation_rows": int(prepared.validation.metadata.shape[0]),
        "train_summary": train_summary,
    }


def load_checkpoint_model(
    path: str | Path,
    *,
    device: str,
) -> tuple[MambaResidualBaseline, dict[str, Any], Standardizer, Standardizer]:
    """Load a trained checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model_config = payload["model"]
    model = MambaResidualBaseline(
        input_dim=len(payload["input_columns"]),
        output_dim=len(payload["target_variables"]),
        d_model=int(model_config["d_model"]),
        n_layers=int(model_config["n_layers"]),
        dropout=float(model_config["dropout"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    x_scaler = Standardizer.from_payload(payload["x_scaler"])
    y_scaler = Standardizer.from_payload(payload["y_scaler"])
    return model, payload, x_scaler, y_scaler


def checkpoint_path_for_gamma(output_dir: str | Path, gamma: float) -> Path:
    """Return checkpoint path for one gamma."""
    return Path(output_dir) / f"mamba_gamma_{safe_gamma_suffix(gamma)}.pt"


def safe_gamma_suffix(gamma: float) -> str:
    """Return filename-safe gamma suffix."""
    return f"{float(gamma):.1f}".replace(".", "_")


def safe_gamma_name(gamma: float) -> str:
    """Return Step-2-safe P_net target variable name."""
    return f"P_net_gamma_{safe_gamma_suffix(gamma)}"


def raw_gamma_column(gamma: float) -> str:
    """Return Step-1 raw P_net column name."""
    return f"P_net_gamma_{float(gamma):.1f}"


def resolve_device(device: str) -> str:
    """Resolve auto/cpu/cuda device names."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def configured_gammas(config: dict[str, Any]) -> list[float]:
    """Return configured gamma values."""
    return [float(value) for value in config["targets"]["net"]["gamma_values"]]


def _prepare_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared[TIMESTAMP_COLUMN] = pd.to_datetime(
        prepared[TIMESTAMP_COLUMN],
        errors="coerce",
        format="mixed",
    )
    return _add_context_columns(prepared.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True))


def _clean_model_frame(frame: pd.DataFrame, spec: GammaTargetSpec) -> pd.DataFrame:
    context_columns = [
        TIMESTAMP_COLUMN,
        "Load_Type",
        "WeekStatus",
        "hour_of_day",
        "month",
        "is_weekend",
        "temperature_c",
        "relative_humidity_percent",
        "solar_radiation_wh_m2",
        "wind_speed_10m",
        "PV_proxy",
        "Wind_proxy",
    ]
    model_frame = frame[
        [
            *[column for column in context_columns if column in frame.columns],
            *spec.clean_feature_columns,
        ]
    ].copy()
    rename_map = {
        source: target
        for source, target in zip(spec.clean_feature_columns, spec.target_variables, strict=True)
        if source != target
    }
    model_frame = model_frame.rename(columns=rename_map)
    return _add_context_columns(model_frame)


def _test_model_frame(
    injected_test: pd.DataFrame,
    spec: GammaTargetSpec,
    test_context: pd.DataFrame,
) -> pd.DataFrame:
    context_columns = [
        TIMESTAMP_COLUMN,
        "Load_Type",
        "WeekStatus",
        "hour_of_day",
        "month",
        "is_weekend",
        "temperature_c",
        "relative_humidity_percent",
        "solar_radiation_wh_m2",
        "wind_speed_10m",
        "PV_proxy",
        "Wind_proxy",
    ]
    context = _add_context_columns(
        test_context[[column for column in context_columns if column in test_context.columns]].copy(),
    )
    model_frame = context[context_columns].copy()
    injected = injected_test.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    model_frame = model_frame.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    if len(model_frame) != len(injected):
        msg = "Injected test rows do not match MKD-Gov test context rows."
        raise ValueError(msg)
    if not model_frame[TIMESTAMP_COLUMN].reset_index(drop=True).equals(
        pd.to_datetime(injected[TIMESTAMP_COLUMN], errors="coerce", format="mixed").reset_index(
            drop=True,
        ),
    ):
        msg = "Injected test timestamps do not align with MKD-Gov test context."
        raise ValueError(msg)
    for target, clean_column, obs_column in zip(
        spec.target_variables,
        spec.injected_clean_columns,
        spec.injected_obs_columns,
        strict=True,
    ):
        model_frame[target] = injected_test[obs_column].astype(float)
        model_frame[f"{target}_clean_eval"] = injected_test[clean_column].astype(float)
        model_frame[f"{target}_obs_eval"] = injected_test[obs_column].astype(float)
    return _add_context_columns(model_frame)


def _add_context_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    timestamp = pd.to_datetime(result[TIMESTAMP_COLUMN], errors="coerce", format="mixed")
    if "hour_of_day" not in result:
        result["hour_of_day"] = timestamp.dt.hour
    if "month" not in result:
        result["month"] = timestamp.dt.month
    if "is_weekend" not in result:
        result["is_weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype(int)
    if "WeekStatus" not in result:
        result["WeekStatus"] = np.where(result["is_weekend"].astype(bool), "Weekend", "Weekday")
    if "relative_humidity_percent" not in result:
        result["relative_humidity_percent"] = 0.0
    hour = result["hour_of_day"].astype(float)
    result["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    result["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    for load_type in LOAD_TYPE_CATEGORIES:
        result[f"Load_Type__{load_type}"] = (result["Load_Type"] == load_type).astype(float)
    return result


def _load_type_columns() -> list[str]:
    return [f"Load_Type__{load_type}" for load_type in LOAD_TYPE_CATEGORIES]


def _with_warmup_context(
    *,
    previous_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    warmup_rows: int,
) -> pd.DataFrame:
    if len(previous_frame) < warmup_rows:
        msg = f"Need at least {warmup_rows} previous rows for cross-boundary warm-up."
        raise ValueError(msg)
    return pd.concat(
        [
            previous_frame.tail(warmup_rows),
            current_frame,
        ],
        ignore_index=True,
    )


def _make_sequences(
    frame: pd.DataFrame,
    *,
    input_columns: tuple[str, ...],
    target_columns: tuple[str, ...],
    sequence_length: int,
    horizon: int,
    x_scaler: Standardizer,
    y_scaler: Standardizer,
) -> SequenceArrays:
    input_values = x_scaler.transform(frame.loc[:, input_columns].to_numpy(dtype=np.float32))
    target_values = y_scaler.transform(frame.loc[:, target_columns].to_numpy(dtype=np.float32))
    rows = len(frame) - sequence_length - horizon + 1
    if rows <= 0:
        msg = "Not enough rows for configured sequence_length and horizon."
        raise ValueError(msg)
    x = np.empty((rows, sequence_length, len(input_columns)), dtype=np.float32)
    y = np.empty((rows, len(target_columns)), dtype=np.float32)
    metadata_rows = []
    for row in range(rows):
        target_index = row + sequence_length + horizon - 1
        x[row] = input_values[row : row + sequence_length]
        y[row] = target_values[target_index]
        metadata = {
            "timestamp": frame.iloc[target_index][TIMESTAMP_COLUMN],
        }
        for column in METADATA_CONTEXT_COLUMNS:
            if column in frame.columns:
                metadata[column] = frame.iloc[target_index][column]
        for target in target_columns:
            metadata[f"{target}_clean_eval"] = float(
                frame.iloc[target_index].get(f"{target}_clean_eval", frame.iloc[target_index][target]),
            )
            metadata[f"{target}_obs_eval"] = float(
                frame.iloc[target_index].get(f"{target}_obs_eval", frame.iloc[target_index][target]),
            )
        metadata_rows.append(metadata)
    return SequenceArrays(x=x, y=y, metadata=pd.DataFrame(metadata_rows))
