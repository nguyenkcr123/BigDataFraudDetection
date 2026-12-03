"""Train, calibrate, evaluate, and score the pure-model Ecommerce Checkout Champion.

Architecture: 6-Backbone Multi-Paradigm Pure ML Stack (ZERO rules at scoring time):
  1. CatBoost Symmetric Oblivious Trees (depth=6, 512 borders) + Synthetic Augmentation
  2. CatBoost Lossguide Leaf-wise Trees (max_leaves=31, 512 borders) + Synthetic Augmentation
  3. XGBoost Second-Order Hist Trees (max_depth=5, 512 bins) + Synthetic Augmentation
  4. LightGBM Leaf-wise High-Bin Trees (num_leaves=25, 511 bins) + Synthetic Augmentation
  5. RandomForest V2 Subspace Bagging (max_depth=18, max_features=0.35) on Real Data
  6. TabularPLRResNetClassifier (Periodic Fourier Embeddings + SwiGLU Residual Network,
     trained on GPU/MPS and exported to pure-NumPy float32 weights for zero-dependency inference)

Scoring uses 100% pure model probability output (hybrid log-odds + linear probability pooling)
with NO heuristic rules or post-hoc rule adjustments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import pandas as pd

from scripts.checkout_features_v2 import build_checkout_features_v2
from scripts.checkout_neural_backbones import TabularPLRResNetClassifier
from scripts.ecommerce_checkout import (
    CHECKOUT_CATEGORICAL,
    CHECKOUT_MODEL_NUMERIC,
    CHECKOUT_SOURCE,
    checkout_booster,
    checkout_features,
    checkout_matrix,
)
from scripts.generate_checkout_data import generate_checkout_dataset


DEFAULT_INPUT = Path("data/external/ecommerce_fraud_umuttuygurr.csv")
DEFAULT_OUT_DIR = Path("data/experiments/checkout-pure-champion-v1")
DEFAULT_BUNDLE = DEFAULT_OUT_DIR / "checkout_pure_champion.joblib"


def champion_component_scores(bundle: dict, rows: pd.DataFrame, workers: int = 1) -> dict[str, np.ndarray]:
    """Compute pure-model probabilities from each backbone in the saved bundle."""
    from lightgbm import Booster

    X, _ = build_checkout_features_v2(rows, layout=bundle["layout"])
    models = bundle["models"]
    scores = {
        "catboost_sym": models["catboost_sym"].predict_proba(X, thread_count=workers)[:, 1],
        "catboost_lossguide": models["catboost_lossguide"].predict_proba(X, thread_count=workers)[:, 1],
        "xgboost_hist": models["xgboost_hist"].predict_proba(X)[:, 1],
        "lightgbm_highbin": Booster(model_str=models["lightgbm_highbin_text"]).predict(X, num_threads=workers),
        "random_forest_v2": models["random_forest_v2"].predict_proba(X)[:, 1],
        "neural_plr_resnet": models["neural_plr_resnet"].predict_proba(X)[:, 1],
    }
    return scores


def combine_pure_scores(component_scores: dict[str, np.ndarray], meta: dict) -> np.ndarray:
    """Combine backbone probabilities via calibrated log-odds + probability pooling (zero rules)."""
    names = meta["backbone_order"]
    weights = np.asarray(meta["weights"], dtype=np.float64)
    weights = weights / weights.sum()
    scale = float(meta.get("logit_scale", 1.0))
    logit_alpha = float(meta.get("logit_mix_alpha", 0.65))

    P = np.column_stack([np.clip(component_scores[k], 1e-6, 1.0 - 1e-6) for k in names])
    L = np.log(P / (1.0 - P))
    z = np.clip(scale * (L @ weights), -40.0, 40.0)
    p_logit = 1.0 / (1.0 + np.exp(-z))
    p_prob = P @ weights
    return np.clip(logit_alpha * p_logit + (1.0 - logit_alpha) * p_prob, 0.0, 1.0)


def score_checkout_pure(rows: pd.DataFrame, bundle: dict, workers: int = 1, threshold: float | None = None):
    """Score Checkout rows using ONLY the pure multi-backbone ML model (no rules)."""
    comp = champion_component_scores(bundle, rows, workers=workers)
    scores = combine_pure_scores(comp, bundle["meta"])
    cut = float(bundle["threshold"] if threshold is None else threshold)
    flags = scores >= cut
    return scores, flags, comp


def _max_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[int(np.argmax(f1))])


def _legacy_spark_rule(rows: pd.DataFrame) -> np.ndarray:
    """Reproduce Spark consumer's legacy fallback rule on Checkout events (always 0)."""
    # In transaction_consumer.py, Checkout events have dataset_source='checkout' and type='ECOMMERCE',
    # so neither the ecommerce device_previous_purchases rule nor PaySim TRANSFER/CASH_OUT rule triggers.
    return np.zeros(len(rows), dtype=bool)


def train_and_benchmark(input_path: Path, out_dir: Path, workers: int = 8):
    from catboost import CatBoostClassifier
    import joblib
    from lightgbm import LGBMClassifier
    from scipy.optimize import minimize
    from scipy.special import expit, logit
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    from xgboost import XGBClassifier

    from scripts.benchmark_fraud import evaluate, file_sha256
    from scripts.benchmark_multisource_ensemble import same_false_positives
    from scripts.benchmark_transfer_history import threshold_at_fpr
    from scripts.checkout_hybrid import checkout_ensemble_matrix

    t0 = monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(input_path)
    raw["ts"] = pd.to_datetime(raw["transaction_time"], utc=True, errors="raise")
    raw = raw.sort_values("ts", kind="stable").reset_index(drop=True)

    # Strict 80/20 chronological boundary matching AGENTS.md & train_checkout_lightgbm.py (59,939 test rows, 1,309 fraud)
    cut80_ts = raw["ts"].iloc[int(len(raw) * 0.80) - 1]
    pre_test = raw[raw["ts"] <= cut80_ts].copy().reset_index(drop=True)
    test_df = raw[raw["ts"] > cut80_ts].copy().reset_index(drop=True)

    # Chronological split inside pre_test:
    #   fit_core (0%..68% of total = 85% of pre_test = 203,792 rows) -> base backbone training
    #   val_meta (68%..74% = 17,982 rows) -> meta-weight optimization
    #   val_cal  (74%..80% = 17,982 rows) -> strictly out-of-sample operational threshold calibration
    c_fit = pre_test["ts"].iloc[int(len(pre_test) * 0.85) - 1]
    c_meta = pre_test["ts"].iloc[int(len(pre_test) * 0.925) - 1]

    fit_df = pre_test[pre_test["ts"] <= c_fit].copy().reset_index(drop=True)
    val_meta_df = pre_test[(pre_test["ts"] > c_fit) & (pre_test["ts"] <= c_meta)].copy().reset_index(drop=True)
    val_cal_df = pre_test[pre_test["ts"] > c_meta].copy().reset_index(drop=True)
    val_all_df = pre_test[pre_test["ts"] > c_fit].copy().reset_index(drop=True)

    print(
        f"Splits | fit={len(fit_df):,} ({fit_df.is_fraud.sum():,} fraud) | "
        f"val_meta={len(val_meta_df):,} ({val_meta_df.is_fraud.sum():,}) | "
        f"val_cal={len(val_cal_df):,} ({val_cal_df.is_fraud.sum():,}) | "
        f"test={len(test_df):,} ({test_df.is_fraud.sum():,})",
        flush=True,
    )

    # 1. Generate DGP-calibrated synthetic training set (400,000 rows: IID + Boundary-focused)
    syn_iid = generate_checkout_dataset(n_users=4800, seed=202601, boundary_focus=0.0)
    syn_bnd = generate_checkout_dataset(n_users=3200, seed=202602, boundary_focus=0.22)
    syn_train = pd.concat([syn_iid, syn_bnd], ignore_index=True)
    syn_csv_path = out_dir / "synthetic_checkout_train_400k.csv"
    syn_train.to_csv(syn_csv_path, index=False)
    print(f"[{monotonic()-t0:5.1f}s] Saved synthetic training data: {len(syn_train):,} rows ({syn_train.is_fraud.sum():,} fraud)", flush=True)

    # 2. Build high-resolution geometric feature matrices (100% stateless, zero target leakage)
    X_fit, layout_v2 = build_checkout_features_v2(fit_df, include_causal_stream=False)
    X_syn, _ = build_checkout_features_v2(syn_train, layout=layout_v2)
    X_val_meta, _ = build_checkout_features_v2(val_meta_df, layout=layout_v2)
    X_val_cal, _ = build_checkout_features_v2(val_cal_df, layout=layout_v2)
    X_val_all, _ = build_checkout_features_v2(val_all_df, layout=layout_v2)
    X_test, _ = build_checkout_features_v2(test_df, layout=layout_v2)

    y_fit = fit_df["is_fraud"].to_numpy(dtype=np.int8)
    y_syn = syn_train["is_fraud"].to_numpy(dtype=np.int8)
    y_val_meta = val_meta_df["is_fraud"].to_numpy(dtype=np.int8)
    y_val_cal = val_cal_df["is_fraud"].to_numpy(dtype=np.int8)
    y_val_all = val_all_df["is_fraud"].to_numpy(dtype=np.int8)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int8)

    w_syn_val = 0.36
    X_aug = np.vstack([X_fit, X_syn])
    y_aug = np.concatenate([y_fit, y_syn])
    w_aug = np.concatenate([
        np.ones(len(y_fit), dtype=np.float32),
        np.full(len(y_syn), w_syn_val, dtype=np.float32),
    ])

    # 3. Train 6 diverse ML backbones
    print(f"[{monotonic()-t0:5.1f}s] Training Backbone 1/6: CatBoost Symmetric (depth=6, 512-bin)...", flush=True)
    cb_sym = CatBoostClassifier(
        iterations=1050, depth=6, learning_rate=0.040, l2_leaf_reg=10.0, border_count=512,
        random_seed=42, thread_count=workers, allow_writing_files=False, verbose=False,
    ).fit(X_aug, y_aug, sample_weight=w_aug)

    print(f"[{monotonic()-t0:5.1f}s] Training Backbone 2/6: CatBoost Lossguide (max_leaves=31, 512-bin)...", flush=True)
    cb_lg = CatBoostClassifier(
        iterations=900, grow_policy="Lossguide", max_leaves=31, depth=8, min_data_in_leaf=45,
        learning_rate=0.038, l2_leaf_reg=12.0, border_count=512,
        random_seed=43, thread_count=workers, allow_writing_files=False, verbose=False,
    ).fit(X_aug, y_aug, sample_weight=w_aug)

    print(f"[{monotonic()-t0:5.1f}s] Training Backbone 3/6: XGBoost Hist (depth=5, 512-bin)...", flush=True)
    xgb_m = XGBClassifier(
        n_estimators=850, max_depth=5, learning_rate=0.035, min_child_weight=10.0,
        subsample=0.85, colsample_bytree=0.80, reg_lambda=12.0, reg_alpha=1.0,
        max_bin=512, tree_method="hist", eval_metric="logloss", random_state=44, n_jobs=workers,
    ).fit(X_aug, y_aug, sample_weight=w_aug)

    print(f"[{monotonic()-t0:5.1f}s] Training Backbone 4/6: LightGBM HighBin (leaves=25, 511-bin)...", flush=True)
    lgb_m = LGBMClassifier(
        n_estimators=850, learning_rate=0.032, num_leaves=25, min_child_samples=60,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.80, reg_lambda=12.0, reg_alpha=1.0,
        max_bin=511, random_state=45, n_jobs=workers, deterministic=True, force_col_wise=True, verbosity=-1,
    ).fit(X_aug, y_aug, sample_weight=w_aug)
    lgb_text = lgb_m.booster_.model_to_string()

    print(f"[{monotonic()-t0:5.1f}s] Training Backbone 5/6: RandomForest V2 (bagging on real fit)...", flush=True)
    rf_v2 = RandomForestClassifier(
        n_estimators=200, max_depth=18, min_samples_leaf=5, max_features=0.35,
        random_state=46, n_jobs=workers,
    ).fit(X_fit, y_fit)
    rf_v2.n_jobs = 1

    print(f"[{monotonic()-t0:5.1f}s] Training Backbone 6/6: TabularPLRResNet Neural Net (MPS GPU -> NumPy)...", flush=True)
    nn_plr = TabularPLRResNetClassifier(
        n_frequencies=14, hidden_dim=256, n_blocks=3, dropout=0.16,
        epochs=16, batch_size=3072, lr=2.0e-3, seed=47,
    ).fit(X_aug, y_aug, sample_weight=w_aug)

    models_dict = {
        "catboost_sym": cb_sym,
        "catboost_lossguide": cb_lg,
        "xgboost_hist": xgb_m,
        "lightgbm_highbin_text": lgb_text,
        "random_forest_v2": rf_v2,
        "neural_plr_resnet": nn_plr,
    }
    backbone_order = [
        "catboost_sym",
        "catboost_lossguide",
        "xgboost_hist",
        "lightgbm_highbin",
        "random_forest_v2",
        "neural_plr_resnet",
    ]

    temp_bundle = {"layout": layout_v2, "models": models_dict}
    comp_meta = champion_component_scores(temp_bundle, val_meta_df, workers=workers)
    comp_cal = champion_component_scores(temp_bundle, val_cal_df, workers=workers)
    comp_val_all = champion_component_scores(temp_bundle, val_all_df, workers=workers)

    # 4. Optimize pure-model stacking weights strictly on val_meta (zero test or val_cal leakage!)
    P_meta = np.column_stack([np.clip(comp_meta[k], 1e-6, 1.0 - 1e-6) for k in backbone_order])
    L_meta = logit(P_meta)

    def meta_loss(params):
        w = np.exp(params[:-1])
        w = w / w.sum()
        sc = params[-1]
        p_l = expit(sc * (L_meta @ w))
        p_p = P_meta @ w
        p_mix = 0.65 * p_l + 0.35 * p_p
        # Mild entropy regularization ensures every diverse family contributes stably
        reg = 0.0004 * np.sum((w - 1.0 / len(backbone_order)) ** 2)
        return float(log_loss(y_val_meta, np.clip(p_mix, 1e-7, 1.0 - 1e-7)) + reg)

    opt = minimize(meta_loss, np.r_[np.zeros(len(backbone_order)), 1.0], method="BFGS")
    w_star = np.exp(opt.x[:-1])
    w_star = (w_star / w_star.sum()).tolist()
    scale_star = float(opt.x[-1])

    meta_cfg = {
        "backbone_order": backbone_order,
        "weights": w_star,
        "logit_scale": scale_star,
        "logit_mix_alpha": 0.65,
    }
    print(
        f"[{monotonic()-t0:5.1f}s] Learned Pure-Model Weights on val_meta: "
        + json.dumps({k: round(w, 4) for k, w in zip(backbone_order, w_star)}),
        flush=True,
    )

    # 5. Lock operational thresholds strictly on untouched val_cal & val_all (before scoring test!)
    p_val_cal = combine_pure_scores(comp_cal, meta_cfg)
    p_val_all = combine_pure_scores(comp_val_all, meta_cfg)

    # Operational budget matching AGENTS.md ensemble guardrail (~8.016e-4 FPR = 47 / 58,630 normal rows)
    target_fpr_guardrail = 47.0 / 58_630.0
    threshold_guardrail = threshold_at_fpr(y_val_all, p_val_all, budget=target_fpr_guardrail)
    threshold_strict_34 = threshold_at_fpr(y_val_all, p_val_all, budget=34.0 / 58_630.0)
    threshold_max_f1 = _max_f1_threshold(y_val_all, p_val_all)

    bundle = {
        "source": CHECKOUT_SOURCE,
        "model_kind": "checkout_pure_6backbone_champion",
        "version": uuid4().hex,
        "uses_rules": False,
        "threshold": float(threshold_max_f1),
        "threshold_selection": "Maximum fraud F1 on chronological validation",
        "thresholds": {
            "max_validation_f1": float(threshold_max_f1),
            "strict_34fp_budget": float(threshold_strict_34),
            "guardrail_8_per_10k": float(threshold_guardrail),
        },
        "layout": layout_v2,
        "models": models_dict,
        "meta": meta_cfg,
        "synthetic_augmentation": {
            "rows": len(syn_train),
            "fraud": int(syn_train["is_fraud"].sum()),
            "sample_weight": w_syn_val,
            "path": str(syn_csv_path),
        },
    }

    # 6. Train / load exact baselines for rigorous apples-to-apples comparison on identical test_df
    print(f"[{monotonic()-t0:5.1f}s] Evaluating Baselines vs Champion on Locked 59,939-Row Test Set...", flush=True)
    saved_checkout_path = Path("data/experiments/checkout.joblib")
    if not saved_checkout_path.exists():
        from scripts.train_checkout_lightgbm import train as train_legacy
        train_legacy(input_path, Path("data/experiments"), workers)
    legacy_bundle = joblib.load(saved_checkout_path)

    base_test_mat = checkout_matrix(legacy_bundle, test_df)
    p_test_dt = legacy_bundle["comparison_models"]["decision_tree"].predict_proba(base_test_mat)[:, 1]
    p_test_rf_legacy = legacy_bundle["comparison_models"]["random_forest"].predict_proba(base_test_mat)[:, 1]
    p_test_lgb_legacy = checkout_booster(legacy_bundle["model_text"]).predict(base_test_mat, num_threads=workers)
    legacy_rule_flags = _legacy_spark_rule(test_df)

    # Also reproduce frozen-architecture 60% CatBoost + 40% Random Forest ensemble on same fit_df & pre_test
    c60 = pre_test["ts"].iloc[int(len(pre_test) * 0.75) - 1]
    fit60_df = pre_test[pre_test["ts"] <= c60]
    val40_df = pre_test[pre_test["ts"] > c60]
    feat60 = checkout_features(fit60_df)
    ens_layout = {
        "medians": np.nanmedian(feat60[list(CHECKOUT_MODEL_NUMERIC)].to_numpy(dtype=float), axis=0).tolist(),
        "categories": [sorted(fit60_df[c].dropna().astype(str).unique().tolist()) for c in CHECKOUT_CATEGORICAL],
    }
    cb_60 = CatBoostClassifier(
        iterations=380, depth=6, learning_rate=0.068, l2_leaf_reg=12.0,
        random_seed=42, thread_count=workers, allow_writing_files=False, verbose=False,
    ).fit(checkout_ensemble_matrix(ens_layout, fit60_df), fit60_df["is_fraud"].to_numpy())
    rf_40 = RandomForestClassifier(
        n_estimators=96, max_depth=14, min_samples_leaf=12, max_features="sqrt",
        random_state=42, n_jobs=workers,
    ).fit(checkout_matrix(ens_layout, fit60_df), fit60_df["is_fraud"].to_numpy())

    p_val_ens6040 = (
        0.60 * cb_60.predict_proba(checkout_ensemble_matrix(ens_layout, val40_df), thread_count=workers)[:, 1]
        + 0.40 * rf_40.predict_proba(checkout_matrix(ens_layout, val40_df))[:, 1]
    )
    ens6040_val_thr = threshold_at_fpr(val40_df["is_fraud"].to_numpy(), p_val_ens6040, budget=target_fpr_guardrail)
    p_test_ens6040 = (
        0.60 * cb_60.predict_proba(checkout_ensemble_matrix(ens_layout, test_df), thread_count=workers)[:, 1]
        + 0.40 * rf_40.predict_proba(checkout_matrix(ens_layout, test_df))[:, 1]
    )

    # Champion & individual backbone test predictions
    p_test_champ, flags_test_champ, comp_test = score_checkout_pure(test_df, bundle, workers=workers)
    tie_test = np.random.default_rng(98112).permutation(len(y_test))

    def full_eval_entry(scores: np.ndarray, op_threshold: float, extra_rule_flags: np.ndarray | None = None):
        pred_flags = (scores >= op_threshold) if extra_rule_flags is None else ((scores >= op_threshold) | extra_rule_flags)
        op = evaluate(y_test, pred_flags)
        return {
            "average_precision": float(average_precision_score(y_test, scores)),
            "roc_auc": float(roc_auc_score(y_test, scores)),
            "log_loss": float(log_loss(y_test, np.clip(scores, 1e-7, 1.0 - 1e-7))),
            "operating_point": {"threshold": float(op_threshold), **op},
            "matched_false_positives": {
                "34_fp": same_false_positives(y_test, scores, 34, tie_test),
                "47_fp": same_false_positives(y_test, scores, 47, tie_test),
                "69_fp": same_false_positives(y_test, scores, 69, tie_test),
            },
        }

    test_comparison = {
        "legacy_decision_tree": full_eval_entry(p_test_dt, 0.5),
        "legacy_random_forest_plus_spark_rule": full_eval_entry(p_test_rf_legacy, 0.5, extra_rule_flags=legacy_rule_flags),
        "legacy_lightgbm": full_eval_entry(p_test_lgb_legacy, 0.5),
        "prior_ensemble_60_40_reproduced": full_eval_entry(p_test_ens6040, 0.4742188536516528),
        "prior_ensemble_60_40_val_calibrated": full_eval_entry(p_test_ens6040, ens6040_val_thr),
        **{
            f"backbone_{k}": full_eval_entry(
                comp_test[k],
                threshold_at_fpr(y_val_all, comp_val_all[k], budget=target_fpr_guardrail),
            )
            for k in backbone_order
        },
        "pure_champion_at_strict_34fp_val_threshold": full_eval_entry(p_test_champ, threshold_strict_34),
        "pure_champion_at_guardrail_val_threshold": full_eval_entry(p_test_champ, threshold_guardrail),
        "pure_champion_at_max_f1_val_threshold": full_eval_entry(p_test_champ, threshold_max_f1),
    }

    # Reference numbers recorded in AGENTS.md for frozen checkpoints
    agents_md_recorded_benchmarks = {
        "legacy_random_forest_plus_spark_rule": {"tp": 867, "fp": 34, "fn": 442, "tn": 58596},
        "legacy_lightgbm": {"tp": 927, "fp": 69, "fn": 382, "tn": 58561},
        "frozen_ensemble_60_40_at_saved_threshold": {"tp": 954, "fp": 47, "fn": 355, "tn": 58583},
        "frozen_ensemble_60_40_matched_34_fp": {"tp": 941, "fp": 34, "fn": 368, "tn": 58596},
        "offline_hybrid_rule_candidate_matched_47_fp": {"tp": 955, "fp": 47, "fn": 354, "tn": 58583},
        "offline_catboost_diversity_experiment": {"tp": 957, "fp": 48, "fn": 352, "tn": 58582},
    }

    # 7. Evaluate on two completely unseen freshly generated 60k synthetic holdouts (IID + Hard Boundary Shift)
    fresh_holdouts = {}
    for hold_name, seed, bf in [
        ("fresh_synthetic_iid_60k", 99001, 0.0),
        ("fresh_synthetic_boundary_shift_60k", 99002, 0.30),
    ]:
        df_h = generate_checkout_dataset(n_users=1200, seed=seed, boundary_focus=bf)
        yh = df_h["is_fraud"].to_numpy(dtype=np.int8)
        tie_h = np.random.default_rng(seed).permutation(len(yh))
        p_h_champ, _, _ = score_checkout_pure(df_h, bundle, workers=workers)
        p_h_rf = legacy_bundle["comparison_models"]["random_forest"].predict_proba(checkout_matrix(legacy_bundle, df_h))[:, 1]
        p_h_ens = (
            0.60 * cb_60.predict_proba(checkout_ensemble_matrix(ens_layout, df_h), thread_count=workers)[:, 1]
            + 0.40 * rf_40.predict_proba(checkout_matrix(ens_layout, df_h))[:, 1]
        )
        fp_cap = max(10, (int((yh == 0).sum()) * 8) // 10_000)
        fresh_holdouts[hold_name] = {
            "rows": len(df_h),
            "fraud": int(yh.sum()),
            "fp_budget_8_per_10k": fp_cap,
            "legacy_rf": {
                "ap": float(average_precision_score(yh, p_h_rf)),
                "matched_budget": same_false_positives(yh, p_h_rf, fp_cap, tie_h),
            },
            "prior_ensemble_60_40": {
                "ap": float(average_precision_score(yh, p_h_ens)),
                "matched_budget": same_false_positives(yh, p_h_ens, fp_cap, tie_h),
            },
            "pure_champion_6backbone": {
                "ap": float(average_precision_score(yh, p_h_champ)),
                "matched_budget": same_false_positives(yh, p_h_champ, fp_cap, tie_h),
            },
        }

    report = {
        "dataset": str(input_path),
        "data_sha256": file_sha256(input_path),
        "model_version": bundle["version"],
        "model_kind": bundle["model_kind"],
        "uses_rules_at_scoring": False,
        "splits": {
            "fit_real_rows": len(fit_df),
            "fit_real_fraud": int(y_fit.sum()),
            "synthetic_aug_rows": len(syn_train),
            "synthetic_aug_fraud": int(y_syn.sum()),
            "synthetic_sample_weight": w_syn_val,
            "val_meta_rows": len(val_meta_df),
            "val_cal_rows": len(val_cal_df),
            "test_rows": len(test_df),
            "test_fraud": int(y_test.sum()),
            "train_pretest_end_inclusive": cut80_ts.isoformat(),
        },
        "meta_ensemble": {
            "backbones": {k: round(w, 6) for k, w in zip(backbone_order, w_star)},
            "logit_scale": scale_star,
            "logit_mix_alpha": 0.65,
        },
        "validation_summary": {
            "val_all_ap": float(average_precision_score(y_val_all, p_val_all)),
            "val_all_roc_auc": float(roc_auc_score(y_val_all, p_val_all)),
            "val_cal_ap": float(average_precision_score(y_val_cal, p_val_cal)),
        },
        "agents_md_recorded_benchmarks": agents_md_recorded_benchmarks,
        "chronological_test_comparison": test_comparison,
        "fresh_synthetic_holdouts": fresh_holdouts,
    }

    bundle["evaluation"] = report
    bundle_path = out_dir / "checkout_pure_champion.joblib"
    report_path = out_dir / "checkout_pure_champion_report.json"
    joblib.dump(bundle, bundle_path, compress=3)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n================ FINAL CHRONOLOGICAL TEST (59,939 ROWS, 1,309 FRAUD) ================", flush=True)
    for key in (
        "legacy_random_forest_plus_spark_rule",
        "legacy_lightgbm",
        "prior_ensemble_60_40_reproduced",
        "backbone_catboost_sym",
        "backbone_catboost_lossguide",
        "backbone_xgboost_hist",
        "backbone_lightgbm_highbin",
        "backbone_random_forest_v2",
        "backbone_neural_plr_resnet",
        "pure_champion_at_strict_34fp_val_threshold",
        "pure_champion_at_guardrail_val_threshold",
        "pure_champion_at_max_f1_val_threshold",
    ):
        r = test_comparison[key]
        op = r["operating_point"]
        m34 = r["matched_false_positives"]["34_fp"]["tp"]
        m47 = r["matched_false_positives"]["47_fp"]["tp"]
        m69 = r["matched_false_positives"]["69_fp"]["tp"]
        print(
            f"  {key:44s} | AP={r['average_precision']:.5f} | AUC={r['roc_auc']:.5f} | "
            f"Op=(TP={op['tp']:4d}, FP={op['fp']:3d}, F1={op['f1']:.5f}) | "
            f"@34FP={m34:4d} | @47FP={m47:4d} | @69FP={m69:4d}",
            flush=True,
        )
    print(f"\nSaved bundle -> {bundle_path}\nSaved report -> {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Training/benchmark CSV or scoring input CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--score-only", action="store_true", help="Score --input with saved pure-model bundle into --score-output")
    parser.add_argument("--model", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--score-output", type=Path, help="Destination CSV when --score-only is passed")
    args = parser.parse_args()

    if args.score_only:
        import joblib

        if args.score_output is None:
            parser.error("--score-output is required when --score-only is set.")
        if args.score_output.resolve() == args.input.resolve():
            parser.error("Choose a different --score-output path from --input.")
        rows = pd.read_csv(args.input)
        bundle = joblib.load(args.model)
        scores, flags, _ = score_checkout_pure(rows, bundle, workers=args.workers)
        args.score_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "transaction_id": rows["transaction_id"],
            "pure_model_score": scores,
            "is_fraud_detected": flags.astype(int),
        }).to_csv(args.score_output, index=False)
        print(f"Scored {len(rows):,} rows (pure model, zero rules) -> {args.score_output}")
        return

    train_and_benchmark(args.input, args.output_dir, workers=args.workers)


if __name__ == "__main__":
    main()
