"""High-resolution stateless and causal feature engineering for Ecommerce Checkout.

All features are strictly pre-decision inputs derived without rules or target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_NUMERIC


COUNTRIES_FIXED = ("DE", "ES", "FR", "GB", "IT", "NL", "PL", "RO", "TR", "US")
CHANNELS_FIXED = ("app", "web")
MERCHANTS_FIXED = ("electronics", "fashion", "gaming", "grocery", "travel")


def compute_causal_user_stream_features(rows: pd.DataFrame) -> np.ndarray:
    """Compute strictly prior (t' < t, excluding tied seconds) unsupervised user trajectory features.

    Uses ZERO ground-truth labels. Gracefully returns neutral/zeroed features with
    has_prior=0 when `user_id` is absent or for a user's first observed transaction.
    """
    n = len(rows)
    out = np.zeros((n, 8), dtype=np.float32)
    if n <= 1 or "user_id" not in rows.columns or "transaction_time" not in rows.columns:
        return out

    ts = pd.to_datetime(rows["transaction_time"], utc=True, errors="coerce")
    valid = rows["user_id"].notna().to_numpy() & ts.notna().to_numpy()
    idx = np.flatnonzero(valid)
    if len(idx) <= 1:
        return out

    t_sec = ts.dt.as_unit("ns").astype("int64").to_numpy()[idx] // 1_000_000_000
    t_sec = t_sec - t_sec.min()
    u_codes = pd.factorize(rows["user_id"].iloc[idx], sort=False)[0].astype(np.int64)

    order = np.lexsort((t_sec, u_codes))
    idx_o = idx[order]
    u_o = u_codes[order]
    t_o = t_sec[order]

    pos = np.arange(len(order))
    new_u = np.r_[True, u_o[1:] != u_o[:-1]]
    new_t = new_u | np.r_[True, t_o[1:] != t_o[:-1]]
    start = np.maximum.accumulate(np.where(new_u, pos, 0))
    stop = np.maximum.accumulate(np.where(new_t, pos, 0))
    cnt = stop - start  # strictly prior count (excluding tied timestamps)

    amt = pd.to_numeric(rows["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[idx_o]
    avg_u = pd.to_numeric(rows["avg_amount_user"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    dist = pd.to_numeric(rows["shipping_distance_km"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[idx_o]
    avs = pd.to_numeric(rows["avs_match"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    cvv = pd.to_numeric(rows["cvv_result"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    tds = pd.to_numeric(rows["three_ds_flag"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    cm = (rows["country"].iloc[idx_o].astype("string") == rows["bin_country"].iloc[idx_o].astype("string")).fillna(False).to_numpy(dtype=np.float64)

    # Unsupervised observable anomaly signal on prior events (uses NO labels!)
    ar = amt / np.maximum(avg_u, 0.01)
    obs_extreme = (
        (amt < 5.0)
        | ((cm > 0.5) & (dist > 500.0))
        | ((cm < 0.5) & (dist > 2500.0))
        | (ar > 8.5)
    ).astype(np.float64)
    obs_soft_risk = ((1.0 - avs) + (1.0 - cvv) + (1.0 - tds) + (1.0 - cm)) / 4.0
    dist_norm = dist / np.where(cm > 0.5, 500.0, 2500.0)

    def prior_sum(arr):
        cs = np.r_[0.0, np.cumsum(arr)]
        return cs[stop] - cs[start]

    denom = np.maximum(cnt, 1).astype(np.float64)
    has_prior = (cnt > 0).astype(np.float32)
    prior_ext_sum = prior_sum(obs_extreme)
    # Empirical-Bayes smoothed rates so small & large windows stay on comparable scales!
    prior_ext_rate = (prior_ext_sum + 0.02 * 5.0) / (cnt + 5.0)
    prior_soft_rate = (prior_sum(obs_soft_risk) + 0.13 * 5.0) / (cnt + 5.0)
    prior_dist_norm_mean = (prior_sum(dist_norm) + 0.50 * 5.0) / (cnt + 5.0)
    prior_cm_rate = (prior_sum(cm) + 0.92 * 5.0) / (cnt + 5.0)

    feats_o = np.column_stack([
        has_prior,
        np.log1p(cnt),
        np.minimum(prior_ext_sum, 4.0),
        (prior_ext_sum >= 1.0) & (prior_ext_sum <= 2.0),
        (prior_ext_sum >= 3.0),
        prior_ext_rate,
        prior_soft_rate,
        prior_dist_norm_mean - 0.50,
    ]).astype(np.float32)
    # Incorporate prior_cm_rate into soft deviation if prior exists
    feats_o[:, 6] = np.where(cnt > 0, feats_o[:, 6] + 0.25 * (1.0 - prior_cm_rate), feats_o[:, 6])
    out[idx_o] = feats_o
    return out


def build_checkout_features_v2(
    rows: pd.DataFrame,
    layout: dict | None = None,
    include_causal_stream: bool = False,
) -> tuple[np.ndarray, dict]:
    """Transform raw Checkout DataFrame into a dense float32 feature matrix.

    Returns (X, layout) where `layout` stores training medians for imputation
    so single-row or batch inference is 100% deterministic and self-contained.
    """
    n = len(rows)
    ts = pd.to_datetime(rows["transaction_time"], utc=True, errors="coerce")
    hour = ts.dt.hour.fillna(12).to_numpy(dtype=np.float64)
    dow = ts.dt.day_of_week.fillna(3).to_numpy(dtype=np.float64)

    num_raw = {}
    missing_flags = []
    for col in CHECKOUT_NUMERIC:
        s = pd.to_numeric(rows[col], errors="coerce").to_numpy(dtype=np.float64)
        missing_flags.append(np.isnan(s).astype(np.float32))
        num_raw[col] = s

    if layout is None:
        medians = {
            col: float(np.nanmedian(num_raw[col])) if np.isfinite(num_raw[col]).any() else 0.0
            for col in CHECKOUT_NUMERIC
        }
        layout = {
            "medians": medians,
            "countries": list(COUNTRIES_FIXED),
            "channels": list(CHANNELS_FIXED),
            "merchants": list(MERCHANTS_FIXED),
            "include_causal_stream": bool(include_causal_stream),
        }
    else:
        medians = layout["medians"]
        include_causal_stream = bool(layout.get("include_causal_stream", include_causal_stream))

    v = {col: np.where(np.isnan(num_raw[col]), medians[col], num_raw[col]) for col in CHECKOUT_NUMERIC}

    age = np.clip(v["account_age_days"], 0.0, 10_000.0)
    tot_tx = np.clip(v["total_transactions_user"], 0.0, 10_000.0)
    avg_amt = np.clip(v["avg_amount_user"], 0.01, 1e6)
    amt = np.clip(v["amount"], 0.0, 1e7)
    dist = np.clip(v["shipping_distance_km"], 0.0, 50_000.0)
    promo = np.clip(v["promo_used"], 0.0, 1.0)
    avs = np.clip(v["avs_match"], 0.0, 1.0)
    cvv = np.clip(v["cvv_result"], 0.0, 1.0)
    tds = np.clip(v["three_ds_flag"], 0.0, 1.0)

    country_s = rows["country"].astype("string")
    bin_s = rows["bin_country"].astype("string")
    channel_s = rows["channel"].astype("string")
    merch_s = rows["merchant_category"].astype("string")

    country_present = (country_s.notna() & bin_s.notna()).to_numpy(dtype=np.float64)
    country_match = country_s.eq(bin_s).fillna(False).to_numpy(dtype=np.float64)
    is_web = channel_s.eq("web").fillna(False).to_numpy(dtype=np.float64)

    # Smooth & multi-resolution continuous transformations around latent physical scales
    log_age = np.log1p(age)
    age_rel_90 = (age - 90.0) / 90.0
    age_zoom_90_sharp = np.tanh((age - 89.5) / 2.0)
    age_zoom_90_wide = np.tanh((age - 90.0) / 15.0)
    tx_rate_per_day = tot_tx / np.maximum(age, 1.0)

    log_amt = np.log1p(amt)
    log_avg_amt = np.log1p(avg_amt)
    amt_ratio = amt / avg_amt
    log_amt_ratio = np.log(np.maximum(amt, 0.01)) - np.log(avg_amt)
    abs_log_amt_ratio = np.abs(log_amt_ratio)
    amt_diff = amt - avg_amt
    signed_log_amt_diff = np.sign(amt_diff) * np.log1p(np.abs(amt_diff))

    # High-resolution continuous lens near micro-probe ($5) and high-ticket ($1000) regimes
    amt_zoom_5_sharp = np.tanh((amt - 4.995) / 0.05)
    amt_zoom_5_med = np.tanh((amt - 5.0) / 1.0)
    amt_zoom_1000 = np.tanh((amt - 1000.0) / 150.0)
    amt_ratio_zoom_4 = np.tanh((amt_ratio - 4.5) / 1.5)

    # Shipping distance normalized to domestic (500 km) & cross-border (500..2500 km) geometry
    log_dist = np.log1p(dist)
    exp_max_dist = np.where(country_match > 0.5, 500.0, 2500.0)
    exp_min_dist = np.where(country_match > 0.5, 0.0, 500.0)
    dist_norm_max = dist / exp_max_dist
    dist_norm_span = (dist - exp_min_dist) / (exp_max_dist - exp_min_dist)
    dist_excess_km = dist - exp_max_dist
    dist_zoom_max_sharp = np.tanh((dist - exp_max_dist) / 5.0)
    dist_zoom_max_med = np.tanh((dist - exp_max_dist) / 50.0)
    dist_intl_zoom_750 = (1.0 - country_match) * np.tanh((dist - 750.0) / 15.0)

    # Verification & risk synergy coordinates
    checks_passed = avs + cvv + tds
    checks_failed = 3.0 - checks_passed
    promo_young_synergy = promo * (1.0 - 0.5 * (1.0 + age_zoom_90_sharp))
    web_failed_synergy = is_web * checks_failed
    foreign_failed_synergy = (1.0 - country_match) * checks_failed
    total_risk_factors = checks_failed + (1.0 - country_match) + is_web + promo
    amt_dist_synergy = np.maximum(log_amt_ratio, 0.0) * dist_norm_max

    # Cyclical time encodings
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    dow_sin = np.sin(2.0 * np.pi * dow / 7.0)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0)

    continuous = np.column_stack([
        age, log_age, age_rel_90, age_zoom_90_sharp, age_zoom_90_wide,
        tot_tx, tx_rate_per_day,
        avg_amt, log_avg_amt,
        amt, log_amt, amt_ratio, log_amt_ratio, abs_log_amt_ratio, signed_log_amt_diff,
        amt_zoom_5_sharp, amt_zoom_5_med, amt_zoom_1000, amt_ratio_zoom_4,
        dist, log_dist, dist_norm_max, dist_norm_span, dist_excess_km,
        dist_zoom_max_sharp, dist_zoom_max_med, dist_intl_zoom_750,
        promo, avs, cvv, tds,
        country_present, country_match, is_web,
        checks_passed, checks_failed,
        promo_young_synergy, web_failed_synergy, foreign_failed_synergy,
        total_risk_factors, amt_dist_synergy,
        hour, dow, hour_sin, hour_cos, dow_sin, dow_cos,
    ]).astype(np.float32)

    # Exact 8-state verification one-hot (captures non-additive 3-way (avs, cvv, 3ds) structure)
    avs_b = (avs >= 0.5).astype(np.int32)
    cvv_b = (cvv >= 0.5).astype(np.int32)
    tds_b = (tds >= 0.5).astype(np.int32)
    v_code = 4 * avs_b + 2 * cvv_b + tds_b
    verif_onehot = (v_code[:, None] == np.arange(8)[None, :]).astype(np.float32)

    # Categorical one-hot blocks with explicit unknown handling
    cat_blocks = []
    for s, vocab in (
        (country_s, layout["countries"]),
        (bin_s, layout["countries"]),
        (channel_s, layout["channels"]),
        (merch_s, layout["merchants"]),
    ):
        cols = [s.eq(val).fillna(False).to_numpy(dtype=np.float32) for val in vocab]
        cols.append((~s.isin(vocab) | s.isna()).to_numpy(dtype=np.float32))
        cat_blocks.append(np.column_stack(cols))

    any_missing = np.maximum.reduce(missing_flags)[:, None]

    parts = [continuous, verif_onehot, *cat_blocks, any_missing]
    if include_causal_stream:
        parts.append(compute_causal_user_stream_features(rows))

    X = np.concatenate(parts, axis=1).astype(np.float32)
    return X, layout
