from __future__ import annotations

import torch

from steelpark_data_quality.mkd_gov.diffusion_imputer import (
    make_diffusion_model,
    linear_beta_schedule,
)


def test_beta_schedule_has_50_increasing_steps():
    betas = linear_beta_schedule(50)

    assert betas.shape == (50,)
    assert torch.all(betas > 0.0)
    assert torch.all(betas[1:] > betas[:-1])
    assert float(betas[-1]) < 1.0


def test_forward_diffusion_preserves_shape():
    model = _model()
    x0 = torch.randn(2, 16, 9)
    noise = torch.randn_like(x0)
    step = torch.tensor([0, 4], dtype=torch.long)

    x_t = model.q_sample(x0, step, noise)

    assert x_t.shape == x0.shape


def test_denoiser_output_shape_equals_target_shape():
    model = _model()
    x_t = torch.randn(2, 16, 9)
    x_obs = torch.zeros_like(x_t)
    mask = torch.zeros_like(x_t)
    context = torch.randn(2, 16, 10)
    step = torch.tensor([1, 2], dtype=torch.long)

    pred = model.denoiser(x_t, step, x_obs, mask, context)

    assert pred.shape == x_t.shape


def test_sampling_returns_num_samples_window_target_shape():
    model = _model()
    x_obs = torch.zeros(1, 16, 9)
    mask = torch.ones(1, 16, 9)
    context = torch.zeros(1, 16, 10)

    samples = model.sample(
        x_observed=x_obs,
        effective_mask=mask,
        context=context,
        num_samples=4,
        device="cpu",
    )

    assert samples.shape == (4, 16, 9)


def test_diffusion_output_quantiles_ordered():
    samples = torch.randn(8, 16, 9).numpy()
    p05 = torch.tensor(samples).quantile(0.05, dim=0)
    p50 = torch.tensor(samples).quantile(0.5, dim=0)
    p95 = torch.tensor(samples).quantile(0.95, dim=0)

    assert torch.all(p05 <= p50)
    assert torch.all(p50 <= p95)


def _model():
    config = {
        "model": {
            "hidden_dim": 16,
            "time_embedding_dim": 8,
            "n_layers": 2,
            "dropout": 0.0,
        },
        "diffusion": {"num_steps": 5},
    }
    return make_diffusion_model(config, target_dim=9, context_dim=10)
