# MKD-Gov Research Blueprint

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-07-05
- Verification Status: PLAN_ONLY
- Version Label: mkd_gov_research_blueprint_v1
- Project Scope: steel-park source-load data governance after Benchmark A + weather alignment
- Current Boundary: research knowledge document only; no model training, code change, config change, or dependency change

## 1. Research Positioning

MKD-Gov is a proposed data-governance framework for steel industrial park source-load time-series under weather-driven renewable proxy stress. It should be treated as a downstream research and experiment blueprint on top of the current repository scaffold, not as a completed implementation.

The core scientific question is:

> How can anomalous and missing source-load time-series data in steel industrial parks be jointly detected, explained, and probabilistically reconstructed under weather-driven high-renewable stress scenarios while preserving operational physical consistency?

Use either `weather-driven high-renewable stress scenarios` or `renewable-proxy-driven net-load stress scenarios`. Do not describe the current proxy setup as real renewable penetration.

The research question decomposes into three subproblems:

1. Normal dynamic baseline: learn the normal long-sequence dynamics of steel load under production-state switching and weather variability, so that anomalies appear as deviations from context-aware dynamics rather than simple value-threshold violations.
2. Residual interpretability: decide whether a Mamba residual can be explained by normal coupling with temperature, solar radiation, wind speed, PV proxy, Wind proxy, calendar variables, or `Load_Type`.
3. Trustworthy repair after anomaly removal: reconstruct both raw missing points and anomaly-removed points under observed context, Mamba dynamic prediction, KAN residual explanation, uncertainty estimation, and physical boundary consistency.

The paper-level value is not "Mamba + KAN + Diffusion" as a model stack. The potential contribution is the closed-loop governance task: detection, explanation, repair, uncertainty, and physical consistency for steel-park source-load data.

## 2. Claim Boundaries

MKD-Gov has journal potential only if the experiments answer the mechanism questions below. Until then, the project should not claim sufficient top-tier novelty.

Required mechanism checks:

- Does Mamba improve point, block, and long-context anomaly detection over statistical and autoencoder baselines?
- Does KAN improve explanation of production-context mismatch, weather-coupling anomaly, and renewable-proxy coupling anomaly?
- Does Mamba/KAN-guided Diffusion improve anomaly-removed repair over Diffusion-only?
- Does physical projection reduce `PFError`, `RampViolationRate`, and `PhysicsViolationRate`?
- As `gamma` increases, do conventional methods show higher false alarm rates while MKD-Gov remains more stable?

## 3. Non-Negotiable Technical Constraints

- `gamma` is not a real renewable penetration ratio. It is a renewable-proxy-driven stress intensity.
- Compute all split-dependent quantiles only on the training split from `configs/benchmark_splits.yaml`.
- Do not place both `P_t` and `P^{net}_{t,\gamma}` in the same anomaly target vector; this double-counts the same active-load signal.
- In Diffusion conditions, do not use the true residual `r_t = y_t - yhat_t` for repaired points. Missing points have no true `y_t`, and anomaly points are polluted. Use the KAN-predicted residual explanation `rhat_t^{KAN}` instead.
- Report anomaly detection with AUPRC and event-level metrics, not only AUROC and point-level F1.
- Report reconstruction with probabilistic and physical metrics, not only MAE/RMSE.
- Treat the input/output paths below as planned artifacts unless a future implementation verifies them in the same run.

## 4. Data and Feature Definitions

Primary planned input:

`data/processed/benchmark_a_steel_weather/steel_weather_aligned_wide.parquet`

Planned feature output:

`data/processed/mkd_gov/mkd_features.parquet`

The aligned wide dataset should be transformed into target variables, exogenous variables, and derived stress-scenario variables.

### 4.1 Target Variables

Use:

```math
y_t = [P_t, Q_t, PF_t, CO2_t]
```

Active power:

```math
P_t = 4 * Usage\_kWh_t
```

If the source includes lagging and leading reactive energy, define effective signed reactive power as:

```math
Q_t = 4 * (Q^{lag}_t - Q^{lead}_t)
```

For anomaly detection, the first version may use a reactive magnitude:

```math
Q^{abs}_t = 4 * (Q^{lag}_t + Q^{lead}_t)
```

Recommended split:

- Use `Q^{abs}_t` for anomaly detection.
- Use signed `Q_t` for power-factor physical consistency.
- Explain this distinction in the paper and in experiment reports.

### 4.2 Exogenous Variables

Use:

```math
u_t = [T_t, RH_t, WS_t, SR_t, PV^{proxy}_t, Wind^{proxy}_t, C_t]
```

`C_t` should include calendar and operation-context variables such as hour, day, month, weekend, `Load_Type`, and `WeekStatus`.

PV proxy:

```math
PV^{proxy}_t =
\frac{\max(SR_t, 0)}{Q_{0.99}(\max(SR_t, 0)) + \epsilon}
```

Then clip to `[0, 1]`.

Wind proxy:

```math
Wind^{proxy}_t =
\begin{cases}
0, & v_t < v_{ci} \\
\frac{v_t^3-v_{ci}^3}{v_r^3-v_{ci}^3}, & v_{ci} \le v_t < v_r \\
1, & v_r \le v_t \le v_{co} \\
0, & v_t > v_{co}
\end{cases}
```

First-version constants:

```math
v_{ci}=3,\quad v_r=12,\quad v_{co}=25
```

### 4.3 Renewable-Proxy Net-Load Stress

Define:

```math
P^{net}_{t,\gamma}
=
P_t-\gamma S_P(\omega_{pv}PV^{proxy}_t+\omega_{wind}Wind^{proxy}_t)
```

where:

```math
\gamma \in \{0,0.2,0.4,0.6,0.8,1.0\}
```

```math
S_P = Q_{0.95}(P_{train}) - Q_{0.05}(P_{train})
```

```math
\omega_{pv}=0.6,\quad \omega_{wind}=0.4
```

Required wording:

> The parameter `gamma` does not represent the actual installed renewable penetration, but controls the intensity of weather-driven renewable-proxy net-load stress scenarios.

Use two evaluation modes:

```math
y^{base}_t=[P_t,Q_t,PF_t,CO2_t]
```

```math
y^{net}_{t,\gamma}=[P^{net}_{t,\gamma},Q_t,PF_t,CO2_t]
```

## 5. Mamba Dynamic Baseline

Mamba should be framed as a normal dynamic baseline model, not as a generic load forecaster.

```math
\hat{y}_{t:t+H,\gamma}
=
f^{Mamba}_{\theta}(y_{t-L:t-1,\gamma}, u_{t-L:t+H})
```

Candidate horizons:

```math
L \in \{96,288,672\}, \quad H \in \{1,4\}
```

First version:

```math
L=96,\quad H=1,\quad d_{model}=32,\quad n_{layers}=2
```

Residual:

```math
r_{t,\gamma}=y_{t,\gamma}-\hat{y}_{t,\gamma}
```

Robust residual standardization:

```math
z^M_{t,j}
=
\frac{|r_{t,j}-median(r_{g,j})|}
{1.4826 * MAD(r_{g,j})+\epsilon}
```

First-version grouping:

```math
g=(LoadType,hour\_of\_day)
```

If a group has fewer than 50 samples, fall back to:

```math
g=(hour\_of\_day)
```

Mamba score:

```math
S^M_t =
\sqrt{\sum_{j=1}^{d_y} w_j (z^M_{t,j})^2}
```

Use equal weights in the first version:

```math
w_j=\frac{1}{d_y}
```

Thresholds:

```math
\tau^{cal}_{\gamma}=Q_{0.995}(S^M_{val,\gamma})
```

```math
\tau^{transfer}=Q_{0.995}(S^M_{val,\gamma=0})
```

Use calibrated thresholds for ordinary comparison. Use transfer thresholds to test whether proxy net-load stress increases false alarms.

Event-level detection rule:

```math
I_{event,i}=
I\left(\sum_{t=s_i}^{e_i} A_t > 0\right)
```

## 6. KAN Residual Explanation

KAN should explain Mamba residuals, not duplicate the target prediction task.

```math
\hat{r}^{KAN}_{t,j}
=
b_j+\sum_{\ell=1}^{d_u}\phi_{j,\ell}(u_{t,\ell})
```

Unexplained residual:

```math
e^{KAN}_{t,j}=r_{t,j}-\hat{r}^{KAN}_{t,j}
```

KAN robust score:

```math
z^K_{t,j}
=
\frac{|e^{KAN}_{t,j}-median(e^{KAN}_{g,j})|}
{1.4826 * MAD(e^{KAN}_{g,j})+\epsilon}
```

```math
S^K_t =
\sqrt{\sum_{j=1}^{d_y} w_j (z^K_{t,j})^2}
```

Before fusion, use validation-set empirical CDF normalization:

```math
\bar{S}^M_t=F_{val,M}(S^M_t)
```

```math
\bar{S}^K_t=F_{val,K}(S^K_t)
```

Fusion score:

```math
S^{MK}_t
=
\alpha \bar{S}^M_t + (1-\alpha)\bar{S}^K_t
```

Tune:

```math
\alpha \in \{0.5,0.7,0.9\}
```

If the validation set has no real anomaly labels, use validation-only synthetic injection to choose `alpha`. Do not overlap validation injection with test injection.

Explanation contribution:

```math
I_{t,\ell}
=
\sum_j
|\phi_{j,\ell}(u_{t,\ell})-median_g(\phi_{j,\ell}(u_{\ell}))|
```

Top-k explanation:

```math
TopK_t=argsort_{\ell}(I_{t,\ell})
```

Explanation accuracy:

```math
ExplainAcc@k =
\frac{1}{N_A}
\sum_{t\in A}
I(F^{true}_t \cap TopK_t \ne \emptyset)
```

Suggested ground-truth factor sets for injected anomalies:

- Renewable-proxy coupling anomaly: `{SR, PV_proxy, WS, Wind_proxy}`.
- Production-context anomaly: `{LoadType, hour}`.
- PF physical anomaly: `{P, Q, PF}`.

## 7. Physical Consistency Score

Add physical evidence as an independent branch instead of asking KAN to learn obvious physics.

Calculated PF:

```math
PF^{calc}_t =
100 *
\frac{|P_t|}{\sqrt{P_t^2 + Q_t^2 + \epsilon}}
```

PF score:

```math
S^{PF}_t =
\frac{|PF_t-PF^{calc}_t|}{\sigma_{PF,g}+\epsilon}
```

Ramp score:

```math
S^{ramp}_t =
\frac{\max(0, |P_t-P_{t-1}|-R_g)}{R_g+\epsilon}
```

```math
R_g = Q_{0.99}(|P_t-P_{t-1}| \mid LoadType,hour)
```

Physical score:

```math
S^{phy}_t
=
S^{PF}_t
+
S^{ramp}_t
+
I(P_t<0)
+
I(PF_t<0 \vee PF_t>100)
```

Final anomaly decision:

```math
A_t =
I(S^{MK}_t>\tau^{MK})
\vee
I(S^{phy}_t>\tau^{phy})
```

## 8. Conditional Diffusion Repair

Unified repair mask:

```math
M^{repair}=M^{raw}\vee A
```

Training should use self-supervised random masks:

```math
M^{ssl}\sim \mathcal{M}
```

`\mathcal{M}` should include random missingness, block missingness, and variable-level missingness. Do not train only on MCAR random point masks.

Observed input:

```math
\tilde{x}_t=(1-M^{repair}_t)\odot x_t
```

Condition:

```math
c_t =
[
\tilde{x}_t,
M^{repair}_t,
u_t,
\hat{x}^{Mamba}_t,
\hat{r}^{KAN}_t,
S^{MK}_t,
S^{phy}_t
]
```

Forward diffusion:

```math
q(x_k|x_{k-1})
=
N(\sqrt{1-\beta_k}x_{k-1}, \beta_k I)
```

Noise-prediction loss:

```math
L_{diff}
=
E_{k,\epsilon}
[
|\epsilon-\epsilon_{\theta}(x_k,k,c)|_2^2
]
```

Reconstruction loss:

```math
L_{rec}
=
|M^{ssl}\odot(\hat{x}_0-x_0)|_1
```

Observed-consistency loss:

```math
L_{obs}
=
|(1-M^{ssl})\odot(\hat{x}_0-x_0)|_1
```

Physical loss:

```math
L_{phy}
=
\sum_t[
\max(0,-\hat{P}_t)
+
\max(0,\hat{PF}_t-100)
+
\max(0,-\hat{PF}_t)
+
|\hat{PF}_t-\hat{PF}^{calc}_t|
]
```

Ramp loss:

```math
L_{ramp}
=
\sum_t
\max(0, |\hat{P}_t-\hat{P}_{t-1}|-R_g)
```

Total loss:

```math
L =
L_{diff}
+
\lambda_{rec}L_{rec}
+
\lambda_{obs}L_{obs}
+
\lambda_{phy}L_{phy}
+
\lambda_{ramp}L_{ramp}
```

Sampling:

```math
\{\hat{x}^{(1)}_t,\ldots,\hat{x}^{(K)}_t\},\quad K=20
```

Point estimate:

```math
\hat{x}^{med}_t=median(\hat{x}^{(1:K)}_t)
```

90 percent interval:

```math
[\hat{x}^{0.05}_t,\hat{x}^{0.95}_t]
```

Uncertainty width:

```math
U_t=\hat{x}^{0.95}_t-\hat{x}^{0.05}_t
```

Required probabilistic metrics: `PICP`, `PINAW`, and `CRPS`.

## 9. Minimal Publishable Experiment Loop

### Phase 1: Feature Engineering

Input:

`data/processed/benchmark_a_steel_weather/steel_weather_aligned_wide.parquet`

Output:

`data/processed/mkd_gov/mkd_features.parquet`

Required fields:

- `P_kW`
- `Q_lag_kVar`
- `Q_lead_kVar`
- `Q_eff_kVar`
- `PF`
- `CO2`
- `PV_proxy`
- `Wind_proxy`
- `P_net_gamma_*` for `gamma in {0,0.2,0.4,0.6,0.8,1.0}`

Acceptance criteria:

- 35,040 rows for the one-year 15-minute Benchmark A setup.
- Continuous timestamps.
- No duplicate timestamps.
- No unexpected missing values in core variables.
- All proxies clipped to `[0, 1]`.
- All train quantiles computed from train split only.

### Phase 2: Anomaly Injection and Missing Masks

Planned outputs:

- `outputs/mkd_gov/features/anomaly_injected_test.parquet`
- `outputs/mkd_gov/features/injection_labels.parquet`
- `outputs/mkd_gov/features/missing_masks.npz`

Required anomaly classes:

- Point anomaly.
- Continuous block anomaly.
- Production-context anomaly.
- Electrical physical anomaly.
- Renewable-proxy coupling anomaly.

Required missingness classes:

- Random missingness.
- Continuous block missingness.
- Variable-level sensor failure.
- Anomaly-removed repair.

The most important governance loop is:

```text
Raw Data -> Anomaly Detection -> Repair Mask -> Probabilistic Reconstruction -> Physical Consistency Evaluation
```

### Phase 3: Mamba Residual Baseline

First version:

```text
L=96, H=1, d_model=32, n_layers=2
```

Output:

`outputs/mkd_gov/anomaly_scores/mamba_scores.parquet`

Required columns:

- `timestamp`
- `gamma`
- `target_variable`
- `y_true`
- `y_pred`
- `residual`
- `score_mamba`
- `threshold`
- `label`
- `anomaly_type`

Metrics:

- `Precision`
- `Recall`
- `F1`
- `AUROC`
- `AUPRC`
- `FAR`
- `Event-F1`

### Phase 4: KAN Residual Explainer

Outputs:

- `outputs/mkd_gov/anomaly_scores/kan_scores.parquet`
- `outputs/mkd_gov/reports/kan_explanations.parquet`
- `outputs/mkd_gov/figures/kan_feature_curves/*.png`

Priority explanation variables:

- `temperature`
- `solar_radiation`
- `wind_speed`
- `PV_proxy`
- `Wind_proxy`
- `hour`
- `Load_Type`

Metrics:

- `R2(r, rhat_KAN)`
- `ExplainAcc@1`
- `ExplainAcc@3`
- `Stability@3`

Low `R2` is not automatically a failure. It may indicate that most Mamba residuals are not normal source-load coupling effects, but closer to true data anomalies. Explanation accuracy must still improve on interpretable injected anomaly types.

### Phase 5: Mamba + KAN Fusion

Output:

`outputs/mkd_gov/anomaly_scores/mamba_kan_fused_scores.parquet`

Compare:

- Mamba-only.
- KAN-only.
- Mamba+KAN.
- Mamba+KAN+Physics.

Group reports by:

- Point anomaly.
- Block anomaly.
- Production-context anomaly.
- PF physical anomaly.
- Renewable-proxy coupling anomaly.

High-renewable-proxy stress reports:

- `FAR_gamma`
- `F1_gamma`
- `AUPRC_gamma`

Key figure:

```text
gamma -> FAR
```

### Phase 6: Diffusion Repair

Minimum comparison groups:

- Diffusion-only.
- Mamba-guided Diffusion.
- Mamba-KAN-guided Diffusion.
- Mamba-KAN-guided Diffusion + Physical Projection.

Outputs:

- `outputs/mkd_gov/imputation_results/diffusion_only.parquet`
- `outputs/mkd_gov/imputation_results/mkd_guided_diffusion.parquet`
- `outputs/mkd_gov/imputation_results/mkd_guided_diffusion_projected.parquet`

Metrics:

- `MAE`
- `RMSE`
- `SMAPE`
- `PICP`
- `PINAW`
- `CRPS`
- `PFError`
- `RampViolationRate`
- `PhysicsViolationRate`

Group by missingness type:

- Random 10 percent.
- Random 40 percent.
- Block 6h.
- Block 1d.
- Sensor failure.
- Anomaly-removed repair.

The most important group is `Anomaly-removed repair`; it separates MKD-Gov from ordinary imputation papers.

## 10. Baselines

First-version anomaly detection baselines:

- MAD.
- STL residual.
- Isolation Forest.
- LSTM-AE or Transformer-AE.
- Mamba-only.
- Mamba+KAN.
- Mamba+KAN+Physics.

Extended anomaly baselines:

- LOF.
- One-Class SVM.
- TranAD.
- GDN.

First-version reconstruction baselines:

- Forward fill.
- Linear interpolation.
- KNN imputation.
- Kalman smoother.
- SAITS.
- Diffusion-only.
- Mamba-guided Diffusion.
- Mamba-KAN-guided Diffusion.
- Mamba-KAN-guided Diffusion + Projection.

Extended reconstruction baselines:

- MICE.
- BRITS.
- SSSD.

## 11. Figures and Tables

Required figures:

1. MKD-Gov framework: Mamba dynamic baseline -> KAN residual explanation -> guided diffusion reconstruction -> physical projection.
2. Renewable-proxy net-load scenarios: show `P_t`, `PV_proxy`, `Wind_proxy`, and `P_net` under different `gamma`; caption must state proxy and stress intensity.
3. Mamba residual anomaly case: true value, prediction, residual, threshold, and detected points.
4. KAN source-load coupling curves: temperature, solar radiation, wind speed, PV proxy, Wind proxy, and `Load_Type`.
5. Diffusion reconstruction interval: true value, polluted or missing interval, reconstructed median, and 90 percent interval.
6. `gamma` sensitivity: FAR, F1, RMSE, PICP, or PhysicsViolationRate versus `gamma`.

Optional extension figure:

7. Explanation cases for context anomaly, renewable-proxy coupling anomaly, and PF inconsistency.

Required tables:

1. Dataset and variable descriptions.
2. Anomaly detection performance by anomaly type.
3. High-renewable-proxy robustness by `gamma`, reporting FAR and F1.
4. Reconstruction performance by missingness type.
5. Physical consistency: `PFError`, `RampViolationRate`, `PhysicsViolationRate`.
6. Ablation study for Mamba, KAN, Diffusion, and Physical Projection.

## 12. Contribution Wording

Use these contribution claims as draft language:

1. Propose a Mamba residual dynamic baseline for steel industrial park source-load time-series data governance, identifying point, block, and contextual anomalies under weather-driven renewable-proxy net-load stress scenarios.
2. Propose a KAN source-load coupling residual explanation mechanism that represents nonlinear relationships between Mamba residuals and weather, production-context labels, and PV/Wind proxies as visualizable univariate functions.
3. Propose a Mamba-KAN-guided conditional diffusion probabilistic reconstruction method that unifies raw missing points and anomaly-removed points into a repair mask, integrates dynamic prediction, residual explanation, and physical constraints, and outputs point estimates, intervals, and uncertainty.
4. Build an evaluation protocol for renewable-proxy-driven net-load stress scenarios, covering anomaly detection, event-level recognition, explanation accuracy, reconstruction, probabilistic calibration, physical consistency, and `gamma` sensitivity.

Avoid:

```text
We are the first to propose Mamba + KAN + Diffusion.
```

That wording makes the work look like model concatenation rather than a data-governance contribution.

## 13. Repository Anchors

Existing project files that should constrain future implementation:

- `configs/benchmark_splits.yaml`: chronological split and no-future-information policy.
- `configs/alignment_profiles.yaml`: 15-minute steel load and hourly source-weather alignment semantics.
- `configs/anomaly_profiles.yaml`: current injected anomaly profile vocabulary.
- `configs/missingness_profiles.yaml`: current artificial missingness and masked reconstruction vocabulary.
- `configs/physical_constraints.yaml`: current PF, active/reactive, non-negative, wind, and PV physical checks.
- `docs/source_grid_load_storage_data_processing_literature_review.md`: literature-review anchor for BRITS, SAITS, CSDI, anomaly detection, missing-value reconstruction, and alignment.
- `docs/benchmark_a_steel_load.md`: current steel-load benchmark boundary.
- `docs/benchmark_b_renewable_weather.md`: source-weather benchmark boundary.
- `docs/benchmark_configuration.md`: benchmark-suite scope and no-model-training boundary.

## 14. Literature Anchors

Use the existing literature review for already mapped references:

- SAITS: see `docs/source_grid_load_storage_data_processing_literature_review.md`, R15.
- CSDI: see `docs/source_grid_load_storage_data_processing_literature_review.md`, R16.
- BRITS and other imputation baselines: see R14-R19.
- Isolation Forest, LOF, TranAD, GDN, and other anomaly baselines: see the anomaly-detection section and evidence matrix in the same document.

Additional references that should be added to a future citation matrix before manuscript drafting:

- Mamba: selective state-space sequence modeling.
- KAN: Kolmogorov-Arnold Networks with learnable univariate edge functions.

Do not promote any citation into a manuscript bibliography until the citation title, authors, venue/status, DOI/arXiv identifier, and claim alignment are checked.

## 15. Implementation Readiness Checklist

Before implementation starts:

- Confirm that `steel_weather_aligned_wide.parquet` has 35,040 rows and continuous 15-minute timestamps.
- Confirm exact column names for active energy, lagging reactive energy, leading reactive energy, PF, CO2, weather variables, `Load_Type`, and `WeekStatus`.
- Define train/validation/test timestamp ranges from `configs/benchmark_splits.yaml`.
- Freeze random seeds for anomaly injection, missingness masks, and model training.
- Decide whether the first prototype implements a real Mamba package or a local state-space/sequence baseline with the same artifact contract.
- Decide whether KAN curves are implemented with an existing KAN library or with a constrained additive spline surrogate for the first reproducible experiment.
- Define physical projection rules separately from neural training losses so that ablation results can isolate physical projection.
- Add all generated experiment outputs under `outputs/mkd_gov/` or `data/processed/mkd_gov/`, not under source code directories.
