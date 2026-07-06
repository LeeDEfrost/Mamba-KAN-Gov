"""Local PyTorch diffusion-only imputer for MKD-Gov."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from steelpark_data_quality.mkd_gov.diffusion_dataset import DiffusionScaler


@dataclass(frozen=True)
class DiffusionTrainingSummary:
    """Training history and best validation loss."""

    epochs_trained: int
    best_validation_loss: float
    history: list[dict[str, float]]


def linear_beta_schedule(num_steps: int, *, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Return a linear DDPM beta schedule."""
    if int(num_steps) <= 1:
        msg = "Diffusion num_steps must be greater than 1."
        raise ValueError(msg)
    return torch.linspace(float(beta_start), float(beta_end), int(num_steps), dtype=torch.float32)


class SinusoidalStepEmbedding(nn.Module):
    """Sinusoidal diffusion-step embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, step: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            torch.arange(half, device=step.device, dtype=torch.float32)
            * -(np.log(10_000.0) / max(half - 1, 1)),
        )
        args = step.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if embedding.shape[1] < self.dim:
            embedding = torch.nn.functional.pad(embedding, (0, self.dim - embedding.shape[1]))
        return embedding


class DiffusionDenoiser(nn.Module):
    """Compact Conv1d conditional denoiser."""

    def __init__(
        self,
        *,
        target_dim: int,
        context_dim: int,
        hidden_dim: int,
        time_embedding_dim: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.context_dim = int(context_dim)
        self.time_embedding = SinusoidalStepEmbedding(int(time_embedding_dim))
        input_dim = target_dim * 3 + context_dim + int(time_embedding_dim)
        layers: list[nn.Module] = [
            nn.Conv1d(input_dim, int(hidden_dim), kernel_size=3, padding=1),
            nn.SiLU(),
        ]
        for _ in range(int(n_layers) - 1):
            layers.extend(
                [
                    nn.Conv1d(int(hidden_dim), int(hidden_dim), kernel_size=3, padding=1),
                    nn.GroupNorm(1, int(hidden_dim)),
                    nn.SiLU(),
                    nn.Dropout(float(dropout)),
                ],
            )
        layers.append(nn.Conv1d(int(hidden_dim), target_dim, kernel_size=3, padding=1))
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x_t: torch.Tensor,
        step: torch.Tensor,
        x_observed: torch.Tensor,
        effective_mask: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        time_embedding = self.time_embedding(step).unsqueeze(1).expand(-1, x_t.shape[1], -1)
        features = torch.cat([x_t, x_observed, effective_mask, context, time_embedding], dim=-1)
        return self.network(features.transpose(1, 2)).transpose(1, 2)


class DiffusionOnlyImputer(nn.Module):
    """DDPM imputer wrapper with training and sampling helpers."""

    def __init__(
        self,
        *,
        target_dim: int,
        context_dim: int,
        hidden_dim: int,
        time_embedding_dim: int,
        n_layers: int,
        dropout: float,
        num_steps: int,
    ) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.context_dim = int(context_dim)
        self.num_steps = int(num_steps)
        self.denoiser = DiffusionDenoiser(
            target_dim=target_dim,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            time_embedding_dim=time_embedding_dim,
            n_layers=n_layers,
            dropout=dropout,
        )
        betas = linear_beta_schedule(num_steps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, x0: torch.Tensor, step: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward diffuse clean x0 to x_t."""
        alpha_bar = _extract(self.alpha_bars, step, x0)
        return torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise

    def predict_x0_from_noise(
        self,
        x_t: torch.Tensor,
        step: torch.Tensor,
        noise_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Recover predicted x0 from predicted noise."""
        alpha_bar = _extract(self.alpha_bars, step, x_t)
        return (x_t - torch.sqrt(1.0 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)

    def training_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        lambda_rec: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute diffusion noise loss plus masked L1 reconstruction loss."""
        x0 = batch["x0"]
        step = torch.randint(0, self.num_steps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, step, noise)
        noise_pred = self.denoiser(
            x_t,
            step,
            batch["x_observed"],
            batch["effective_mask"],
            batch["context"],
        )
        diffusion_loss = torch.nn.functional.mse_loss(noise_pred, noise)
        x0_pred = self.predict_x0_from_noise(x_t, step, noise_pred)
        loss_mask = batch["raw_mask"]
        denom = torch.clamp(loss_mask.sum(), min=1.0)
        rec_loss = torch.abs((x0_pred - x0) * loss_mask).sum() / denom
        loss = diffusion_loss + float(lambda_rec) * rec_loss
        return loss, {
            "diffusion_loss": float(diffusion_loss.detach().cpu()),
            "rec_loss": float(rec_loss.detach().cpu()),
            "loss": float(loss.detach().cpu()),
        }

    @torch.no_grad()
    def sample(
        self,
        *,
        x_observed: torch.Tensor,
        effective_mask: torch.Tensor,
        context: torch.Tensor,
        num_samples: int,
        device: str,
    ) -> torch.Tensor:
        """Sample standardized reconstructions with observed cells restored at the end."""
        self.eval()
        x_observed = x_observed.to(device)
        effective_mask = effective_mask.to(device)
        context = context.to(device)
        x_observed = x_observed.repeat(int(num_samples), 1, 1)
        effective_mask = effective_mask.repeat(int(num_samples), 1, 1)
        context = context.repeat(int(num_samples), 1, 1)
        x = torch.randn_like(x_observed)
        for step_index in reversed(range(self.num_steps)):
            step = torch.full((x.shape[0],), step_index, device=device, dtype=torch.long)
            noise_pred = self.denoiser(x, step, x_observed, effective_mask, context)
            beta = self.betas[step_index]
            alpha = self.alphas[step_index]
            alpha_bar = self.alpha_bars[step_index]
            mean = (x - beta / torch.sqrt(1.0 - alpha_bar) * noise_pred) / torch.sqrt(alpha)
            if step_index > 0:
                x = mean + torch.sqrt(beta) * torch.randn_like(x)
            else:
                x = mean
        return torch.where(effective_mask.bool(), x, x_observed).detach().cpu()


def train_diffusion_model(
    model: DiffusionOnlyImputer,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: dict[str, Any],
    *,
    device: str,
    max_epochs: int | None = None,
) -> tuple[DiffusionOnlyImputer, DiffusionTrainingSummary]:
    """Train the diffusion-only imputer with early stopping."""
    training_config = config["training"]
    epochs = int(max_epochs or training_config["max_epochs"])
    patience = int(training_config["early_stopping_patience"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_config["learning_rate"]))
    lambda_rec = float(training_config["lambda_rec"])
    model = model.to(device)
    best_loss = float("inf")
    best_state = None
    stale_epochs = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, loss_parts = model.training_loss(batch, lambda_rec=lambda_rec)
            loss.backward()
            optimizer.step()
            train_losses.append(loss_parts["loss"])
        validation_loss = _validation_loss(model, validation_loader, lambda_rec=lambda_rec, device=device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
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
    return model, DiffusionTrainingSummary(
        epochs_trained=len(history),
        best_validation_loss=float(best_loss),
        history=history,
    )


def checkpoint_payload(
    *,
    model: DiffusionOnlyImputer,
    config: dict[str, Any],
    scaler: DiffusionScaler,
    target_variables: tuple[str, ...],
    context_columns: tuple[str, ...],
    train_summary: DiffusionTrainingSummary,
) -> dict[str, Any]:
    """Build a serializable diffusion-only checkpoint payload."""
    return {
        "model_state_dict": model.state_dict(),
        "model": dict(config["model"]),
        "diffusion": dict(config["diffusion"]),
        "window": dict(config["window"]),
        "training": dict(config["training"]),
        "target_variables": list(target_variables),
        "context_columns": list(context_columns),
        "target_scaler": scaler.to_payload(),
        "train_summary": {
            "epochs_trained": int(train_summary.epochs_trained),
            "best_validation_loss": float(train_summary.best_validation_loss),
            "history": train_summary.history,
        },
        "training_mode": "self_supervised_diffusion_only_clean_train",
        "scaler_fit_split": "train",
        "input_policy": "diffusion_only_clean_features_missing_masks_no_mamba_kan_fusion_scores",
    }


def load_diffusion_checkpoint(
    path: str | Path,
    *,
    device: str,
) -> tuple[DiffusionOnlyImputer, dict[str, Any], DiffusionScaler]:
    """Load a diffusion-only checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model_config = payload["model"]
    diffusion_config = payload["diffusion"]
    model = DiffusionOnlyImputer(
        target_dim=len(payload["target_variables"]),
        context_dim=len(payload["context_columns"]),
        hidden_dim=int(model_config["hidden_dim"]),
        time_embedding_dim=int(model_config["time_embedding_dim"]),
        n_layers=int(model_config["n_layers"]),
        dropout=float(model_config["dropout"]),
        num_steps=int(diffusion_config["num_steps"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    scaler = DiffusionScaler.from_payload(payload["target_scaler"])
    return model, payload, scaler


def make_diffusion_model(
    config: dict[str, Any],
    *,
    target_dim: int,
    context_dim: int,
) -> DiffusionOnlyImputer:
    """Construct a configured diffusion-only model."""
    model_config = config["model"]
    diffusion_config = config["diffusion"]
    return DiffusionOnlyImputer(
        target_dim=target_dim,
        context_dim=context_dim,
        hidden_dim=int(model_config["hidden_dim"]),
        time_embedding_dim=int(model_config["time_embedding_dim"]),
        n_layers=int(model_config["n_layers"]),
        dropout=float(model_config["dropout"]),
        num_steps=int(diffusion_config["num_steps"]),
    )


def resolve_device(device: str) -> str:
    """Resolve auto/cpu/cuda without importing Mamba modules."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _validation_loss(
    model: DiffusionOnlyImputer,
    loader: DataLoader,
    *,
    lambda_rec: float,
    device: str,
) -> float:
    losses = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, _ = model.training_loss(batch, lambda_rec=lambda_rec)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _extract(values: torch.Tensor, step: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    extracted = values.gather(0, step).view(-1, 1, 1)
    return extracted.expand_as(target)
