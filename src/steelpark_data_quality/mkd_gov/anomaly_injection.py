"""Synthetic anomaly injection for MKD-Gov test-split evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.features import (
    GAMMAS,
    PV_WEIGHT,
    SOLAR_RADIATION_COLUMN,
    TIMESTAMP_COLUMN,
    WIND_SPEED_COLUMN,
    WIND_WEIGHT,
    make_mkd_split_masks,
)

RANDOM_SEED = 20_260_705
CORE_TARGETS = ("P_kW", "Q_eff_kVar", "PF", "CO2")
POINT_RATE_K_PAIRS = ((0.01, 3.0), (0.03, 5.0), (0.05, 8.0))
BLOCK_LENGTH_SUBTYPES = ((4, "freeze"), (24, "drift"), (96, "plateau"))
CONTEXT_SAMPLES_PER_DIRECTION = 48
PF_DELTAS = (10.0, 20.0, 30.0)
PF_SAMPLES_PER_DELTA = 24
RENEWABLE_GAMMA_ETA_PAIRS = ((0.6, 0.1), (0.8, 0.2), (1.0, 0.3))
RENEWABLE_SAMPLES_PER_PROXY = 32
MIN_GROUP_SIZE = 3
EPSILON = 1e-9


@dataclass(frozen=True)
class AnomalyInjectionResult:
    """Anomaly-injection artifacts."""

    injected_test: pd.DataFrame
    labels: pd.DataFrame
    events: pd.DataFrame
    summary: dict[str, Any]


def build_anomaly_injection(
    features: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
) -> AnomalyInjectionResult:
    """Inject canonical MKD-Gov anomalies into the test split only."""
    prepared = features.copy()
    prepared[TIMESTAMP_COLUMN] = pd.to_datetime(
        prepared[TIMESTAMP_COLUMN],
        errors="coerce",
        format="mixed",
    )
    prepared = prepared.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    split_masks = make_mkd_split_masks(prepared[TIMESTAMP_COLUMN])
    train = prepared.loc[split_masks.train].reset_index(drop=True)
    test = prepared.loc[split_masks.test].reset_index(drop=True)
    if test.empty:
        msg = "MKD-Gov anomaly injection requires a non-empty test split."
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    injected = _initialize_injected_test(test)
    target_variables = list(CORE_TARGETS) + [_safe_p_net_name(gamma) for gamma in GAMMAS]
    occupied: dict[str, set[int]] = {variable: set() for variable in target_variables}
    event_specs: list[dict[str, Any]] = []

    _inject_block_anomalies(train, test, injected, occupied, event_specs, rng)
    _inject_point_anomalies(train, test, injected, occupied, event_specs, rng)
    _inject_context_anomalies(train, test, injected, occupied, event_specs, rng)
    _inject_pf_anomalies(test, injected, occupied, event_specs, rng)
    _inject_renewable_anomalies(train, test, injected, occupied, event_specs, rng)
    _sync_p_net_zero_to_p_kw(injected)

    events = pd.DataFrame(event_specs)
    labels = _build_dense_labels(test, target_variables, events)
    summary = summarize_anomaly_injection(prepared, injected, labels, events)
    return AnomalyInjectionResult(
        injected_test=injected,
        labels=labels,
        events=events,
        summary=summary,
    )


def summarize_anomaly_injection(
    features: pd.DataFrame,
    injected_test: pd.DataFrame,
    labels: pd.DataFrame,
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize anomaly-injection acceptance checks."""
    split_masks = make_mkd_split_masks(features[TIMESTAMP_COLUMN])
    train_val_timestamps = set(
        features.loc[split_masks.train | split_masks.validation, TIMESTAMP_COLUMN],
    )
    test_timestamps = set(features.loc[split_masks.test, TIMESTAMP_COLUMN])
    anomaly_labels = labels.loc[labels["is_anomaly"]]
    point_count_matches_events = int(anomaly_labels.shape[0]) == int(events["n_points"].sum())
    every_anomaly_has_required_fields = bool(
        not anomaly_labels.empty
        and anomaly_labels["event_id"].astype(str).str.len().gt(0).all()
        and anomaly_labels["anomaly_type"].astype(str).str.len().gt(0).all()
    )
    duplicated_anomaly_cells = int(
        anomaly_labels.duplicated(["timestamp", "target_variable"]).sum(),
    )
    event_interval_matches = _event_intervals_match_labels(events, anomaly_labels)
    block_interval_matches = _block_intervals_match_labels(events, anomaly_labels)
    return {
        "train_rows": int(split_masks.train.sum()),
        "validation_rows": int(split_masks.validation.sum()),
        "test_rows": int(split_masks.test.sum()),
        "injected_test_rows": int(injected_test.shape[0]),
        "label_rows": int(labels.shape[0]),
        "anomaly_label_rows": int(anomaly_labels.shape[0]),
        "event_rows": int(events.shape[0]),
        "events_by_type": events["anomaly_type"].value_counts().to_dict(),
        "anomaly_labels_by_type": anomaly_labels["anomaly_type"].value_counts().to_dict(),
        "checks": {
            "train_val_data_are_not_contaminated": not any(
                timestamp in train_val_timestamps for timestamp in injected_test[TIMESTAMP_COLUMN]
            ),
            "all_injected_anomalies_are_test_only": anomaly_labels["timestamp"].isin(
                test_timestamps,
            ).all(),
            "every_anomaly_point_has_event_id_and_type": every_anomaly_has_required_fields,
            "every_block_event_has_correct_start_and_end": block_interval_matches,
            "point_level_label_count_matches_injected_points": point_count_matches_events,
            "event_table_matches_injected_intervals": event_interval_matches,
            "no_unintended_overlap": duplicated_anomaly_cells == 0,
        },
    }


def _initialize_injected_test(test: pd.DataFrame) -> pd.DataFrame:
    context_columns = [
        TIMESTAMP_COLUMN,
        "PV_proxy",
        "Wind_proxy",
        "temperature_c",
        "relative_humidity_percent",
        "hour_of_day",
        "month",
        "is_weekend",
        "WeekStatus",
        "Load_Type",
        SOLAR_RADIATION_COLUMN,
        WIND_SPEED_COLUMN,
    ]
    injected = test[[column for column in context_columns if column in test.columns]].copy()
    for variable in CORE_TARGETS:
        injected[f"{variable}_clean"] = test[variable].astype(float).to_numpy()
        injected[f"{variable}_obs"] = test[variable].astype(float).to_numpy()
    for gamma in GAMMAS:
        source = f"P_net_gamma_{gamma:.1f}"
        safe = _safe_p_net_name(gamma)
        if abs(float(gamma)) < EPSILON:
            injected[f"{safe}_clean"] = injected["P_kW_clean"].astype(float).to_numpy()
            injected[f"{safe}_obs"] = injected["P_kW_obs"].astype(float).to_numpy()
        else:
            injected[f"{safe}_clean"] = test[source].astype(float).to_numpy()
            injected[f"{safe}_obs"] = test[source].astype(float).to_numpy()
    return injected


def _inject_block_anomalies(
    train: pd.DataFrame,
    test: pd.DataFrame,
    injected: pd.DataFrame,
    occupied: dict[str, set[int]],
    event_specs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> None:
    for variable in CORE_TARGETS:
        sigma = _global_sigma(train[variable])
        for length, subtype in BLOCK_LENGTH_SUBTYPES:
            rows = _sample_contiguous_rows(len(test), length, occupied[variable], rng)
            if subtype == "freeze":
                injected.loc[rows, f"{variable}_obs"] = injected.loc[rows[0], f"{variable}_obs"]
            elif subtype == "drift":
                sign = _random_sign(rng)
                drift = np.linspace(0.0, sign * 3.0 * sigma, num=length)
                injected.loc[rows, f"{variable}_obs"] = (
                    injected.loc[rows, f"{variable}_obs"].to_numpy() + drift
                )
            elif subtype == "plateau":
                injected.loc[rows, f"{variable}_obs"] = float(train[variable].median())
            else:
                msg = f"Unsupported block subtype: {subtype}"
                raise ValueError(msg)
            _mark_rows(occupied, [variable], rows)
            _append_event(
                event_specs,
                test,
                rows,
                "block",
                subtype,
                [variable],
                severity=float(length),
                root_cause_feature_set=[variable],
            )


def _inject_point_anomalies(
    train: pd.DataFrame,
    test: pd.DataFrame,
    injected: pd.DataFrame,
    occupied: dict[str, set[int]],
    event_specs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> None:
    sigma_lookup = _group_sigma_lookup(train)
    for variable in CORE_TARGETS:
        for rate, k_value in POINT_RATE_K_PAIRS:
            count = int(round(rate * len(test)))
            rows = _sample_available_rows(len(test), count, occupied[variable], rng)
            for row in rows:
                sigma = _sigma_for_row(train, test.loc[row], variable, sigma_lookup)
                sign = _random_sign(rng)
                injected.loc[row, f"{variable}_obs"] = (
                    injected.loc[row, f"{variable}_obs"] + sign * k_value * sigma
                )
                subtype = "spike" if sign > 0 else "drop"
                _mark_rows(occupied, [variable], [row])
                _append_event(
                    event_specs,
                    test,
                    [row],
                    "point",
                    subtype,
                    [variable],
                    severity=float(k_value),
                    root_cause_feature_set=[variable],
                )


def _inject_context_anomalies(
    train: pd.DataFrame,
    test: pd.DataFrame,
    injected: pd.DataFrame,
    occupied: dict[str, set[int]],
    event_specs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> None:
    directions = (
        ("Light_Load", "Maximum_Load", "light_to_maximum"),
        ("Maximum_Load", "Light_Load", "maximum_to_light"),
    )
    for source_load_type, replacement_load_type, subtype in directions:
        candidate_rows = [
            row
            for row in test.index[test["Load_Type"] == source_load_type].to_list()
            if all(row not in occupied[variable] for variable in CORE_TARGETS)
        ]
        if not candidate_rows:
            continue
        count = min(CONTEXT_SAMPLES_PER_DIRECTION, len(candidate_rows))
        rows = sorted(rng.choice(candidate_rows, size=count, replace=False).tolist())
        for row in rows:
            replacement = _sample_context_replacement(
                train,
                replacement_load_type,
                int(test.loc[row, "hour_of_day"]),
                rng,
            )
            for variable in CORE_TARGETS:
                injected.loc[row, f"{variable}_obs"] = float(replacement[variable])
            _mark_rows(occupied, CORE_TARGETS, [row])
            _append_event(
                event_specs,
                test,
                [row],
                "load_type_context",
                subtype,
                list(CORE_TARGETS),
                severity=1.0,
                root_cause_feature_set=["Load_Type", "hour_of_day"],
            )


def _inject_pf_anomalies(
    test: pd.DataFrame,
    injected: pd.DataFrame,
    occupied: dict[str, set[int]],
    event_specs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> None:
    for delta in PF_DELTAS:
        blocked_rows = occupied["P_kW"] | occupied["Q_eff_kVar"] | occupied["PF"]
        rows = _sample_available_rows(len(test), PF_SAMPLES_PER_DELTA, blocked_rows, rng)
        for row in rows:
            sign = _random_sign(rng)
            injected.loc[row, "PF_obs"] = injected.loc[row, "PF_obs"] + sign * delta
            _mark_rows(occupied, ["PF"], [row])
            _append_event(
                event_specs,
                test,
                [row],
                "pf_electrical_inconsistency",
                "pf_shift",
                ["PF"],
                severity=float(delta),
                root_cause_feature_set=["PF", "P_kW", "Q_eff_kVar"],
            )


def _inject_renewable_anomalies(
    train: pd.DataFrame,
    test: pd.DataFrame,
    injected: pd.DataFrame,
    occupied: dict[str, set[int]],
    event_specs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> None:
    p_scale = float(train["P_kW"].quantile(0.95) - train["P_kW"].quantile(0.05))
    thresholds = {
        "pv_high_netload_shift": float(train["PV_proxy"].quantile(0.8)),
        "wind_high_netload_shift": float(train["Wind_proxy"].quantile(0.8)),
    }
    for gamma, eta in RENEWABLE_GAMMA_ETA_PAIRS:
        target = _safe_p_net_name(gamma)
        for subtype, proxy_column, root_cause in (
            (
                "pv_high_netload_shift",
                "PV_proxy",
                [SOLAR_RADIATION_COLUMN, "PV_proxy"],
            ),
            (
                "wind_high_netload_shift",
                "Wind_proxy",
                [WIND_SPEED_COLUMN, "Wind_proxy"],
            ),
        ):
            candidate_rows = [
                row
                for row in test.index[test[proxy_column] > thresholds[subtype]].to_list()
                if row not in occupied[target]
            ]
            if not candidate_rows:
                continue
            count = min(RENEWABLE_SAMPLES_PER_PROXY, len(candidate_rows))
            rows = sorted(rng.choice(candidate_rows, size=count, replace=False).tolist())
            injected.loc[rows, f"{target}_obs"] = (
                injected.loc[rows, f"{target}_obs"].to_numpy() + eta * p_scale
            )
            _mark_rows(occupied, [target], rows)
            for row in rows:
                _append_event(
                    event_specs,
                    test,
                    [row],
                    "renewable_proxy_coupling",
                    subtype,
                    [target],
                    severity=float(eta),
                    root_cause_feature_set=root_cause,
                    gamma=float(gamma),
                )


def _build_dense_labels(
    test: pd.DataFrame,
    target_variables: list[str],
    events: pd.DataFrame,
) -> pd.DataFrame:
    event_by_cell: dict[tuple[pd.Timestamp, str], dict[str, Any]] = {}
    for event in events.to_dict("records"):
        for timestamp in event["timestamps"]:
            for variable in event["target_variables"]:
                event_by_cell[(timestamp, variable)] = event

    rows: list[dict[str, Any]] = []
    for timestamp in test[TIMESTAMP_COLUMN]:
        for variable in target_variables:
            event = event_by_cell.get((timestamp, variable))
            if event is None:
                rows.append(
                    {
                        "timestamp": timestamp,
                        "event_id": "",
                        "is_anomaly": False,
                        "anomaly_type": "",
                        "anomaly_subtype": "",
                        "target_variable": variable,
                        "gamma": np.nan,
                        "severity": np.nan,
                        "start_time": pd.NaT,
                        "end_time": pd.NaT,
                        "root_cause_feature_set": [],
                    },
                )
            else:
                rows.append(
                    {
                        "timestamp": timestamp,
                        "event_id": event["event_id"],
                        "is_anomaly": True,
                        "anomaly_type": event["anomaly_type"],
                        "anomaly_subtype": event["anomaly_subtype"],
                        "target_variable": variable,
                        "gamma": event["gamma"],
                        "severity": event["severity"],
                        "start_time": event["start_time"],
                        "end_time": event["end_time"],
                        "root_cause_feature_set": event["root_cause_feature_set"],
                    },
                )
    return pd.DataFrame(rows)


def _append_event(
    event_specs: list[dict[str, Any]],
    test: pd.DataFrame,
    rows: list[int],
    anomaly_type: str,
    anomaly_subtype: str,
    target_variables: list[str],
    *,
    severity: float,
    root_cause_feature_set: list[str],
    gamma: float = np.nan,
) -> None:
    timestamps = test.loc[rows, TIMESTAMP_COLUMN].to_list()
    effective_target_variables = _mirror_p_kw_to_p_net_zero(target_variables)
    event_specs.append(
        {
            "event_id": f"E{len(event_specs) + 1:06d}",
            "anomaly_type": anomaly_type,
            "anomaly_subtype": anomaly_subtype,
            "start_time": min(timestamps),
            "end_time": max(timestamps),
            "target_variables": effective_target_variables,
            "gamma": gamma,
            "severity": severity,
            "n_points": int(len(rows) * len(effective_target_variables)),
            "root_cause_feature_set": root_cause_feature_set,
            "timestamps": timestamps,
        },
    )


def _sync_p_net_zero_to_p_kw(injected: pd.DataFrame) -> None:
    """Keep gamma=0 net-load artifacts identical to active power artifacts."""
    injected["P_net_gamma_0_0_clean"] = injected["P_kW_clean"].astype(float).to_numpy()
    injected["P_net_gamma_0_0_obs"] = injected["P_kW_obs"].astype(float).to_numpy()


def _mirror_p_kw_to_p_net_zero(target_variables: list[str]) -> list[str]:
    """Mirror P_kW anomaly labels onto P_net_gamma_0_0."""
    mirrored = list(target_variables)
    if "P_kW" in mirrored and "P_net_gamma_0_0" not in mirrored:
        mirrored.append("P_net_gamma_0_0")
    return mirrored


def _group_sigma_lookup(train: pd.DataFrame) -> dict[str, dict[tuple[str, int], float]]:
    lookup: dict[str, dict[tuple[str, int], float]] = {variable: {} for variable in CORE_TARGETS}
    grouped = train.groupby(["Load_Type", "hour_of_day"], dropna=False)
    for (load_type, hour), group in grouped:
        for variable in CORE_TARGETS:
            if len(group) >= MIN_GROUP_SIZE:
                sigma = _mad_sigma(group[variable])
                if sigma > EPSILON:
                    lookup[variable][(str(load_type), int(hour))] = sigma
    return lookup


def _sigma_for_row(
    train: pd.DataFrame,
    row: pd.Series,
    variable: str,
    sigma_lookup: dict[str, dict[tuple[str, int], float]],
) -> float:
    key = (str(row["Load_Type"]), int(row["hour_of_day"]))
    sigma = sigma_lookup.get(variable, {}).get(key, 0.0)
    if sigma > EPSILON:
        return sigma
    return _global_sigma(train[variable])


def _global_sigma(series: pd.Series) -> float:
    sigma = _mad_sigma(series)
    if sigma > EPSILON:
        return sigma
    fallback = float(series.astype(float).std())
    return fallback if fallback > EPSILON else 1.0


def _mad_sigma(series: pd.Series) -> float:
    values = series.astype(float).dropna()
    if values.empty:
        return 0.0
    median = float(values.median())
    mad = float((values - median).abs().median())
    return 1.4826 * mad


def _sample_context_replacement(
    train: pd.DataFrame,
    load_type: str,
    hour: int,
    rng: np.random.Generator,
) -> pd.Series:
    candidates = train[(train["Load_Type"] == load_type) & (train["hour_of_day"] == hour)]
    if candidates.empty:
        candidates = train[train["Load_Type"] == load_type]
    if candidates.empty:
        candidates = train
    return candidates.iloc[int(rng.integers(0, len(candidates)))]


def _sample_available_rows(
    n_rows: int,
    count: int,
    occupied_rows: set[int],
    rng: np.random.Generator,
) -> list[int]:
    available = np.array([row for row in range(n_rows) if row not in occupied_rows], dtype=int)
    if len(available) < count:
        msg = f"Not enough available rows: requested {count}, available {len(available)}."
        raise ValueError(msg)
    return sorted(rng.choice(available, size=count, replace=False).tolist())


def _sample_contiguous_rows(
    n_rows: int,
    length: int,
    occupied_rows: set[int],
    rng: np.random.Generator,
) -> list[int]:
    starts = []
    for start in range(0, n_rows - length + 1):
        rows = range(start, start + length)
        if all(row not in occupied_rows for row in rows):
            starts.append(start)
    if not starts:
        msg = f"No available contiguous block of length {length}."
        raise ValueError(msg)
    start = int(rng.choice(starts))
    return list(range(start, start + length))


def _mark_rows(
    occupied: dict[str, set[int]],
    variables: tuple[str, ...] | list[str],
    rows: list[int],
) -> None:
    for variable in variables:
        occupied[variable].update(rows)


def _random_sign(rng: np.random.Generator) -> float:
    return float(rng.choice(np.array([-1.0, 1.0])))


def _safe_p_net_name(gamma: float) -> str:
    return f"P_net_gamma_{gamma:.1f}".replace(".", "_")


def _event_intervals_match_labels(events: pd.DataFrame, anomaly_labels: pd.DataFrame) -> bool:
    if events.empty:
        return False
    for event in events.to_dict("records"):
        labels = anomaly_labels[anomaly_labels["event_id"] == event["event_id"]]
        if int(labels.shape[0]) != int(event["n_points"]):
            return False
        if labels["timestamp"].min() != event["start_time"]:
            return False
        if labels["timestamp"].max() != event["end_time"]:
            return False
    return True


def _block_intervals_match_labels(events: pd.DataFrame, anomaly_labels: pd.DataFrame) -> bool:
    block_events = events[events["anomaly_type"] == "block"]
    if block_events.empty:
        return False
    return _event_intervals_match_labels(block_events, anomaly_labels)
