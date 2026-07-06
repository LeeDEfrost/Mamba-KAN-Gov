"""KAN residual explainer for MKD-Gov Mamba residuals."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.mkd_gov.mamba_residual import Standardizer, safe_gamma_suffix

DEFAULT_CONFIG_PATH = CONFIG_DIR / "mkd_gov_kan.yaml"
FORBIDDEN_INPUT_TOKENS = (
    "_obs",
    "_clean",
    "P_kW",
    "P_net",
    "Q_eff_kVar",
    "PF",
    "CO2",
)


@dataclass(frozen=True)
class KanTrainingData:
    """Prepared KAN arrays for one gamma/target."""

    frame: pd.DataFrame
    input_columns: tuple[str, ...]
    x_scaler: Standardizer
    y_scaler: Standardizer
    grid_min: np.ndarray
    grid_max: np.ndarray


class AdditiveSplineKAN(nn.Module):
    """Lightweight additive KAN with learnable piecewise-linear feature curves."""

    def __init__(
        self,
        *,
        input_dim: int,
        n_knots: int,
        grid_min: np.ndarray,
        grid_max: np.ndarray,
    ) -> None:
        super().__init__()
        self.n_knots = int(n_knots)
        self.register_buffer("grid_min", torch.as_tensor(grid_min, dtype=torch.float32))
        self.register_buffer("grid_max", torch.as_tensor(grid_max, dtype=torch.float32))
        self.knot_values = nn.Parameter(torch.zeros(input_dim, self.n_knots))
        self.bias = nn.Parameter(torch.zeros(1))

    def contributions(self, x: torch.Tensor) -> torch.Tensor:
        """Return one additive contribution per input feature."""
        span = torch.clamp(self.grid_max - self.grid_min, min=1e-6)
        clipped = torch.minimum(torch.maximum(x, self.grid_min), self.grid_max)
        position = (clipped - self.grid_min) / span * float(self.n_knots - 1)
        left = torch.floor(position).long().clamp(0, self.n_knots - 1)
        right = (left + 1).clamp(0, self.n_knots - 1)
        weight = (position - left.to(position.dtype)).clamp(0.0, 1.0)
        feature_index = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        left_values = self.knot_values[feature_index, left]
        right_values = self.knot_values[feature_index, right]
        return (1.0 - weight) * left_values + weight * right_values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.contributions(x).sum(dim=1) + self.bias

    def regularization_loss(self, *, lambda_sparse: float, lambda_smooth: float) -> torch.Tensor:
        sparse = self.knot_values.abs().mean()
        if self.n_knots >= 3:
            second = self.knot_values[:, 2:] - 2.0 * self.knot_values[:, 1:-1] + self.knot_values[:, :-2]
            smooth = second.square().mean()
        else:
            smooth = torch.zeros((), device=self.knot_values.device)
        return float(lambda_sparse) * sparse + float(lambda_smooth) * smooth


def load_kan_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load KAN configuration."""
    return load_yaml(path)


def kan_input_columns(config: dict[str, Any]) -> tuple[str, ...]:
    """Return fixed KAN input columns and validate no current target observations leak in."""
    inputs = config["inputs"]
    columns = list(inputs["numeric"])
    columns.extend(f"Load_Type__{value}" for value in inputs["load_type_categories"])
    columns.extend(f"WeekStatus__{value}" for value in inputs["weekstatus_categories"])
    _validate_kan_inputs(columns)
    return tuple(columns)


def build_kan_feature_frame(residual_bank: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add KAN context features to a Mamba residual bank."""
    frame = residual_bank.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    if "hour_of_day" not in frame:
        frame["hour_of_day"] = frame["timestamp"].dt.hour
    if "month" not in frame:
        frame["month"] = frame["timestamp"].dt.month
    if "is_weekend" not in frame:
        frame["is_weekend"] = frame["timestamp"].dt.dayofweek.isin([5, 6]).astype(int)
    if "WeekStatus" not in frame:
        frame["WeekStatus"] = np.where(frame["is_weekend"].astype(bool), "Weekend", "Weekday")
    hour = frame["hour_of_day"].astype(float)
    month = frame["month"].astype(float)
    frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    frame["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    frame["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    frame["mamba_pred_target"] = frame["y_pred"].astype(float)
    for category in config["inputs"]["load_type_categories"]:
        frame[f"Load_Type__{category}"] = (frame["Load_Type"] == category).astype(float)
    for category in config["inputs"]["weekstatus_categories"]:
        frame[f"WeekStatus__{category}"] = (frame["WeekStatus"] == category).astype(float)
    for column in kan_input_columns(config):
        if column not in frame:
            frame[column] = 0.0
    return frame


def prepare_kan_training_data(
    residual_bank: pd.DataFrame,
    config: dict[str, Any],
    *,
    gamma: float,
    target_variable: str,
) -> KanTrainingData:
    """Prepare standardized KAN training data for one gamma and target variable."""
    input_columns = kan_input_columns(config)
    frame = build_kan_feature_frame(residual_bank, config)
    frame = frame[
        (frame["gamma"].astype(float) == float(gamma))
        & (frame["target_variable"].astype(str) == str(target_variable))
    ].copy()
    if frame.empty:
        msg = f"No residual-bank rows for gamma={gamma}, target={target_variable}."
        raise ValueError(msg)
    train = frame[frame["split"] == "train"]
    if train.empty:
        msg = f"No train residual rows for gamma={gamma}, target={target_variable}."
        raise ValueError(msg)
    x_scaler = Standardizer.fit(train.loc[:, input_columns].to_numpy(dtype=np.float32))
    y_scaler = Standardizer.fit(train[["residual_clean"]].to_numpy(dtype=np.float32))
    train_x = x_scaler.transform(train.loc[:, input_columns].to_numpy(dtype=np.float32))
    grid_min = train_x.min(axis=0)
    grid_max = train_x.max(axis=0)
    same = np.abs(grid_max - grid_min) < 1e-6
    grid_min = np.where(same, grid_min - 1.0, grid_min)
    grid_max = np.where(same, grid_max + 1.0, grid_max)
    return KanTrainingData(
        frame=frame,
        input_columns=input_columns,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        grid_min=grid_min.astype(np.float32),
        grid_max=grid_max.astype(np.float32),
    )


def train_kan_model(
    training_data: KanTrainingData,
    config: dict[str, Any],
    *,
    device: str,
    max_epochs: int | None = None,
    seed: int | None = None,
) -> tuple[AdditiveSplineKAN, dict[str, Any]]:
    """Train a KAN residual model for one gamma/target."""
    if seed is not None:
        torch.manual_seed(int(seed))
    model_config = config["model"]
    model = AdditiveSplineKAN(
        input_dim=len(training_data.input_columns),
        n_knots=int(model_config["n_knots"]),
        grid_min=training_data.grid_min,
        grid_max=training_data.grid_max,
    ).to(device)
    train = training_data.frame[training_data.frame["split"] == "train"]
    validation = training_data.frame[training_data.frame["split"] == "val"]
    train_x = training_data.x_scaler.transform(
        train.loc[:, training_data.input_columns].to_numpy(dtype=np.float32),
    )
    train_y = training_data.y_scaler.transform(
        train[["residual_clean"]].to_numpy(dtype=np.float32),
    ).ravel()
    validation_x = training_data.x_scaler.transform(
        validation.loc[:, training_data.input_columns].to_numpy(dtype=np.float32),
    )
    validation_y = training_data.y_scaler.transform(
        validation[["residual_clean"]].to_numpy(dtype=np.float32),
    ).ravel()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=int(model_config["batch_size"]),
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(model_config["learning_rate"]))
    loss_fn = nn.HuberLoss() if model_config.get("loss") == "huber" else nn.MSELoss()
    validation_x_tensor = torch.from_numpy(validation_x).to(device)
    validation_y_tensor = torch.from_numpy(validation_y).to(device)
    max_epochs = int(max_epochs or model_config["max_epochs"])
    patience = int(model_config["early_stopping_patience"])
    best_loss = float("inf")
    best_state = None
    history = []
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y) + model.regularization_loss(
                lambda_sparse=float(model_config["lambda_sparse"]),
                lambda_smooth=float(model_config["lambda_smooth"]),
            )
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                loss_fn(model(validation_x_tensor), validation_y_tensor).detach().cpu(),
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(batch_losses)) if batch_losses else float("nan"),
                "validation_loss": validation_loss,
            },
        )
        if validation_loss < best_loss - 1e-8:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "epochs_trained": len(history),
        "best_validation_loss": best_loss,
        "train_rows": int(train.shape[0]),
        "validation_rows": int(validation.shape[0]),
        "history": history,
    }


def predict_kan(
    model: AdditiveSplineKAN,
    frame: pd.DataFrame,
    *,
    input_columns: tuple[str, ...],
    x_scaler: Standardizer,
    y_scaler: Standardizer,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict residual and return original-scale feature contributions."""
    x = x_scaler.transform(frame.loc[:, input_columns].to_numpy(dtype=np.float32))
    loader = DataLoader(torch.from_numpy(x), batch_size=4096, shuffle=False)
    predictions = []
    contributions = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred_scaled = model(batch).detach().cpu().numpy()
            contrib_scaled = model.contributions(batch).detach().cpu().numpy()
            predictions.append(pred_scaled)
            contributions.append(contrib_scaled)
    pred_scaled = np.concatenate(predictions, axis=0)
    contrib_scaled = np.concatenate(contributions, axis=0)
    pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
    contrib = contrib_scaled * float(y_scaler.scale[0])
    return pred.astype(float), contrib.astype(float)


def checkpoint_payload(
    *,
    model: AdditiveSplineKAN,
    training_data: KanTrainingData,
    config: dict[str, Any],
    gamma: float,
    target_variable: str,
    train_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build KAN checkpoint payload."""
    return {
        "model_state_dict": model.state_dict(),
        "gamma": float(gamma),
        "target_variable": target_variable,
        "input_columns": list(training_data.input_columns),
        "x_scaler": training_data.x_scaler.to_payload(),
        "y_scaler": training_data.y_scaler.to_payload(),
        "grid_min": training_data.grid_min.astype(float).tolist(),
        "grid_max": training_data.grid_max.astype(float).tolist(),
        "model": dict(config["model"]),
        "train_summary": train_summary,
        "input_policy": "exogenous_context_plus_mamba_prediction_no_current_observed_targets",
    }


def load_kan_checkpoint(
    path: str | Path,
    *,
    device: str,
) -> tuple[AdditiveSplineKAN, dict[str, Any], Standardizer, Standardizer]:
    """Load KAN checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model = AdditiveSplineKAN(
        input_dim=len(payload["input_columns"]),
        n_knots=int(payload["model"]["n_knots"]),
        grid_min=np.asarray(payload["grid_min"], dtype=np.float32),
        grid_max=np.asarray(payload["grid_max"], dtype=np.float32),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return (
        model,
        payload,
        Standardizer.from_payload(payload["x_scaler"]),
        Standardizer.from_payload(payload["y_scaler"]),
    )


def kan_checkpoint_path(output_dir: str | Path, gamma: float, target_variable: str) -> Path:
    """Return checkpoint path for one gamma and target variable."""
    safe_target = str(target_variable).replace(".", "_").replace("/", "_")
    return Path(output_dir) / f"kan_gamma_{safe_gamma_suffix(gamma)}__{safe_target}.pt"


def canonical_feature_contributions(
    input_columns: tuple[str, ...],
    contributions: np.ndarray,
) -> list[dict[str, float]]:
    """Collapse raw one-hot/sin-cos contributions into canonical feature names."""
    collapsed: dict[str, float] = {}
    for column, value in zip(input_columns, contributions, strict=True):
        canonical = canonical_feature_name(column)
        collapsed[canonical] = collapsed.get(canonical, 0.0) + abs(float(value))
    return [
        {"feature": feature, "importance": importance}
        for feature, importance in sorted(collapsed.items(), key=lambda item: (-item[1], item[0]))
    ]


def canonical_feature_name(column: str) -> str:
    """Return explanation-facing feature name."""
    if column.startswith("Load_Type__"):
        return "Load_Type"
    if column.startswith("WeekStatus__"):
        return "WeekStatus"
    if column in {"hour_sin", "hour_cos"}:
        return "hour_of_day"
    if column in {"month_sin", "month_cos"}:
        return "month"
    return column


def explain_correct(top_features: list[str], root_cause_feature_set: Any, *, k: int) -> bool:
    """Return whether top-k features overlap with the event root-cause set."""
    root = set(parse_root_cause_feature_set(root_cause_feature_set))
    return bool(set(top_features[:k]).intersection(root))


def r2_score(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Compute R-squared with a stable constant-target fallback."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((truth - pred) ** 2))
    ss_tot = float(np.sum((truth - truth.mean()) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _validate_kan_inputs(columns: list[str]) -> None:
    for column in columns:
        if column == "mamba_pred_target":
            continue
        if any(token in column for token in FORBIDDEN_INPUT_TOKENS):
            msg = f"KAN input leaks current target information: {column}"
            raise ValueError(msg)


def parse_root_cause_feature_set(value: Any) -> list[str]:
    """Parse root-cause feature metadata from parquet/list/string representations."""
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    if isinstance(value, tuple):
        return [str(item) for item in value if str(item)]
    if isinstance(value, np.ndarray):
        return [str(item) for item in value.tolist() if str(item)]
    if pd.isna(value):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped in {"[]", "None", "nan", "<NA>"}:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple, np.ndarray)):
            return parse_root_cause_feature_set(parsed)
        return [stripped]
    return [str(value)]
