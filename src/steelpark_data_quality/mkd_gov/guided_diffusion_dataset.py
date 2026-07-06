"""Dataset utilities for MKD-Gov guided diffusion imputation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from steelpark_data_quality.mkd_gov.diffusion_dataset import (
    TARGET_VARIABLES,
    EvalWindow,
    build_eval_windows,
    enforce_derived_condition_mask,
    make_self_supervised_mask,
    mask_observed_values,
)
from steelpark_data_quality.mkd_gov.guided_conditions import CORE_GUIDANCE_VARIABLES


@dataclass(frozen=True)
class GuidedEvalWindow(EvalWindow):
    """One guided evaluation window."""

    guidance: np.ndarray


class GuidedDiffusionWindowDataset(Dataset):
    """Self-supervised clean-window dataset with non-leaking guidance channels."""

    def __init__(
        self,
        values: np.ndarray,
        context: np.ndarray,
        *,
        window_length: int,
        stride: int,
        seed: int,
        guidance_mode: str,
    ) -> None:
        self.values = values.astype(np.float32)
        self.context = context.astype(np.float32)
        self.window_length = int(window_length)
        self.stride = int(stride)
        self.seed = int(seed)
        self.guidance_mode = str(guidance_mode)
        rows = len(values) - self.window_length + 1
        if rows <= 0:
            msg = "Not enough rows for configured guided diffusion window length."
            raise ValueError(msg)
        if self.guidance_mode not in {"mamba", "mamba_kan"}:
            msg = "guidance_mode must be 'mamba' or 'mamba_kan'."
            raise ValueError(msg)
        self.starts = np.arange(0, rows, self.stride, dtype=int)

    def __len__(self) -> int:
        return int(len(self.starts))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.starts[index])
        end = start + self.window_length
        x0 = self.values[start:end]
        context = self.context[start:end]
        raw_mask = make_self_supervised_mask(
            self.window_length,
            x0.shape[1],
            seed=self.seed + index,
        )
        effective_mask = enforce_derived_condition_mask(raw_mask)
        x_observed = mask_observed_values(x0, effective_mask)
        guidance = make_training_guidance(
            x_observed,
            effective_mask,
            guidance_mode=self.guidance_mode,
        )
        return {
            "x0": torch.from_numpy(x0.astype(np.float32)),
            "x_observed": torch.from_numpy(x_observed.astype(np.float32)),
            "raw_mask": torch.from_numpy(raw_mask.astype(np.float32)),
            "effective_mask": torch.from_numpy(effective_mask.astype(np.float32)),
            "context": torch.from_numpy(context.astype(np.float32)),
            "guidance": torch.from_numpy(guidance.astype(np.float32)),
        }


def make_training_guidance(
    x_observed: np.ndarray,
    effective_mask: np.ndarray,
    *,
    guidance_mode: str,
) -> np.ndarray:
    """Create train-time non-leaking surrogate guidance from observed window values."""
    mamba_yhat = np.zeros_like(x_observed, dtype=np.float32)
    mamba_available = np.zeros_like(x_observed, dtype=np.float32)
    core_indices = [TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES]
    mamba_yhat[:, core_indices] = _forward_fill_standardized(
        x_observed[:, core_indices],
        effective_mask[:, core_indices],
    )
    mamba_available[:, core_indices] = 1.0
    parts = [mamba_yhat, mamba_available]
    if guidance_mode == "mamba_kan":
        kan_rhat = np.zeros_like(x_observed, dtype=np.float32)
        kan_available = np.zeros_like(x_observed, dtype=np.float32)
        exog_indices = [
            TARGET_VARIABLES.index(variable)
            for variable in (
                "temperature_c",
                "solar_radiation_wh_m2",
                "wind_speed_10m",
                "PV_proxy",
                "Wind_proxy",
            )
        ]
        row_available = ~effective_mask[:, exog_indices].astype(bool).any(axis=1)
        kan_available[np.ix_(row_available, core_indices)] = 1.0
        parts.extend([kan_rhat, kan_available])
    return np.concatenate(parts, axis=1).astype(np.float32)


def build_guided_eval_windows(
    values: np.ndarray,
    context: np.ndarray,
    raw_mask: np.ndarray,
    guidance: np.ndarray,
    *,
    window_length: int,
) -> list[GuidedEvalWindow]:
    """Build guided test windows using the same coverage as Step 6 evaluation."""
    base_windows = build_eval_windows(
        values,
        context,
        raw_mask,
        window_length=window_length,
    )
    windows: list[GuidedEvalWindow] = []
    for base in base_windows:
        guidance_window = guidance[base.start : base.end]
        pad = int(window_length) - base.valid_length
        if pad > 0:
            guidance_window = np.vstack(
                [guidance_window, np.repeat(guidance_window[-1:], pad, axis=0)],
            )
        windows.append(
            GuidedEvalWindow(
                start=base.start,
                end=base.end,
                valid_length=base.valid_length,
                values=base.values,
                context=base.context,
                raw_mask=base.raw_mask,
                effective_mask=base.effective_mask,
                guidance=guidance_window.astype(np.float32),
            ),
        )
    return windows


def guidance_dim_for_mode(guidance_mode: str) -> int:
    """Return the per-timestep guidance feature count."""
    if guidance_mode == "mamba":
        return len(TARGET_VARIABLES) * 2
    if guidance_mode == "mamba_kan":
        return len(TARGET_VARIABLES) * 4
    msg = "guidance_mode must be 'mamba' or 'mamba_kan'."
    raise ValueError(msg)


def bundle_guidance_for_mode(bundle, *, guidance_mode: str) -> np.ndarray:
    """Return concatenated guidance tensors for a loaded condition bundle."""
    if guidance_mode == "mamba":
        return np.concatenate([bundle.mamba_yhat, bundle.mamba_available], axis=2).astype(
            np.float32,
        )
    if guidance_mode == "mamba_kan":
        if bundle.kan_rhat is None or bundle.kan_available is None:
            msg = "Mamba-KAN guided diffusion requires KAN guidance arrays."
            raise ValueError(msg)
        return np.concatenate(
            [
                bundle.mamba_yhat,
                bundle.mamba_available,
                bundle.kan_rhat,
                bundle.kan_available,
            ],
            axis=2,
        ).astype(np.float32)
    msg = "guidance_mode must be 'mamba' or 'mamba_kan'."
    raise ValueError(msg)


def _forward_fill_standardized(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    filled = np.asarray(values, dtype=np.float32).copy()
    missing = np.asarray(mask, dtype=bool)
    last = np.zeros(filled.shape[1], dtype=np.float32)
    for row in range(filled.shape[0]):
        observed = ~missing[row]
        last[observed] = filled[row, observed]
        filled[row, missing[row]] = last[missing[row]]
    return filled.astype(np.float32)
