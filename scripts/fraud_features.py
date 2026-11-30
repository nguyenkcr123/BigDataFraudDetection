"""Features and scoring shared by offline experiments and Spark inference."""

import numpy as np
import pandas as pd

PAYSIM_TYPES = ("TRANSFER", "CASH_OUT")
PAYSIM_INPUTS = (
    "amount", "type", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
)
PAYSIM_PRE_INPUTS = ("amount", "type", "oldbalanceOrg", "oldbalanceDest")
ECOMMERCE_INPUTS = (
    "amount", "account_age_seconds", "device_previous_purchases", "traffic_source", "browser",
)
CATEGORICAL = {
    "paysim": ("type",),
    "ecommerce": ("traffic_source", "browser"),
}
FEATURE_INPUTS = {"paysim": PAYSIM_INPUTS, "paysim_pre": PAYSIM_PRE_INPUTS,
                  "ecommerce": ECOMMERCE_INPUTS}


def full_drain_rule(rows):
    old = rows["oldbalanceOrg"]
    return rows["type"].isin(PAYSIM_TYPES) & old.gt(0) & (rows["amount"] - old).abs().lt(0.005)


def paysim_rule(rows):
    old = rows["oldbalanceOrg"]
    ratio = rows["amount"] / old.where(old > 0)
    return (rows["type"].isin(PAYSIM_TYPES) & rows["newbalanceOrig"].eq(0)
            & ratio.between(0.95, 1.05))


def features(rows, source):
    if source in {"paysim", "paysim_pre"}:
        frame = rows[list(FEATURE_INPUTS[source])].copy()
        frame["drain_ratio"] = (
            frame["amount"] / frame["oldbalanceOrg"].where(frame["oldbalanceOrg"] > 0)
        ).fillna(0).clip(upper=100)
        if source == "paysim":
            for name, before, after in (
                ("origin_gap", "oldbalanceOrg", "newbalanceOrig"),
                ("destination_gap", "oldbalanceDest", "newbalanceDest"),
            ):
                difference = frame[before] - frame[after]
                frame[name] = np.sign(difference) * np.log1p(abs(difference))
        for name in FEATURE_INPUTS[source]:
            if name != "type":
                frame[name] = np.log1p(frame[name].clip(lower=0))
        return frame

    frame = rows[list(ECOMMERCE_INPUTS)].copy()
    for name in ("amount", "account_age_seconds", "device_previous_purchases"):
        frame[name] = np.log1p(frame[name].clip(lower=0))
    return frame


def scores(bundle, rows):
    profile = bundle.get("feature_profile", bundle["source"])
    matrix = bundle["preprocessing"].transform(features(rows, profile))
    return {
        "random_forest": bundle["random_forest"].predict_proba(matrix)[:, 1],
        "autoencoder": np.mean((bundle["autoencoder"].predict(matrix) - matrix) ** 2, axis=1),
    }
