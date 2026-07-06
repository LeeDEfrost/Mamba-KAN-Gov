from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.audit_mkd_gov_kan_explanations import (
    audit_summary,
    enrich_explanations_with_root_causes,
    recompute_explainacc,
)
from steelpark_data_quality.mkd_gov.kan_residual import (
    explain_correct,
    parse_root_cause_feature_set,
)


def test_root_cause_parser_supports_list_string_and_numpy_array():
    assert parse_root_cause_feature_set(["Load_Type", "hour_of_day"]) == [
        "Load_Type",
        "hour_of_day",
    ]
    assert parse_root_cause_feature_set('["PF", "P_kW"]') == ["PF", "P_kW"]
    assert parse_root_cause_feature_set(np.array(["PV_proxy", "solar_radiation_wh_m2"])) == [
        "PV_proxy",
        "solar_radiation_wh_m2",
    ]
    assert parse_root_cause_feature_set("[]") == []


def test_load_type_one_hot_group_matches_load_type_root_cause():
    top_features = ["Load_Type", "mamba_pred_target", "hour_of_day"]

    assert explain_correct(top_features, ["Load_Type", "hour_of_day"], k=1)


def test_audit_recovers_missing_root_cause_from_labels():
    explanations = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2018-11-01")],
            "gamma": [0.0],
            "target_variable": ["P_kW"],
            "anomaly_type": ["load_type_context"],
            "top1_feature": ["Load_Type"],
            "top2_feature": ["hour_of_day"],
            "top3_feature": ["month"],
            "root_cause_feature_set": ["[]"],
            "score_mamba": [1.0],
            "score_kan": [1.0],
            "dominant_variable": ["P_kW"],
            "explanation_type": ["kan_additive_contribution"],
            "explain_correct_at1": [False],
            "explain_correct_at3": [False],
        },
    )
    labels = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2018-11-01")],
            "target_variable": ["P_kW"],
            "is_anomaly": [True],
            "root_cause_feature_set": [["Load_Type", "hour_of_day"]],
        },
    )

    audited = recompute_explainacc(enrich_explanations_with_root_causes(explanations, labels))

    assert audited["root_cause_coverage"].iloc[0]
    assert audited["explain_correct_at1"].iloc[0]
    assert audited["explain_correct_at3"].iloc[0]


def test_pf_anomaly_exclusion_and_renewable_gamma_check():
    explanations = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2018-11-01"), pd.Timestamp("2018-11-02")],
            "gamma": [0.0, 0.6],
            "target_variable": ["PF", "P_net_gamma_0_6"],
            "anomaly_type": ["pf_electrical_inconsistency", "renewable_proxy_coupling"],
            "top1_feature": ["mamba_pred_target", "PV_proxy"],
            "top2_feature": ["Load_Type", "solar_radiation_wh_m2"],
            "top3_feature": ["hour_of_day", "Wind_proxy"],
            "root_cause_feature_set": [["PF", "P_kW", "Q_eff_kVar"], ["PV_proxy"]],
            "score_mamba": [1.0, 1.0],
            "score_kan": [1.0, 1.0],
            "dominant_variable": ["PF", "P_net_gamma_0_6"],
            "explanation_type": ["kan_additive_contribution", "kan_additive_contribution"],
            "explain_correct_at1": [False, True],
            "explain_correct_at3": [False, True],
        },
    )
    audited = recompute_explainacc(explanations)
    summary = audit_summary(
        audited,
        pd.DataFrame({"score_kan": [1.0]}),
        pd.DataFrame({"anomaly_type": ["pf_electrical_inconsistency"]}),
    )

    assert summary["pf_forbidden_physics_topk_count"] == 0
    assert summary["renewable_gamma_positive_only"]
