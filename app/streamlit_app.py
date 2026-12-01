"""Dashboard điều tra giao dịch và trình diễn hệ thống phát hiện gian lận."""

import csv
from datetime import datetime, timezone
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
import re
import smtplib
from time import monotonic

import pandas as pd
import joblib
import plotly.graph_objects as go
import redis
import requests
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from app.alert_email import send_alert_email

from app.monitoring import MIN_FRAUD, MIN_SCORED, PSI_REVIEW, observation_windows, recall_has_dropped, score_psi
from app.review_store import DECISIONS, LATEST_REVIEW, ReviewConflict, initialize_reviews, record_review
from scripts.ecommerce_checkout import (
    CHECKOUT_CATEGORICAL, CHECKOUT_MODEL_NAMES, CHECKOUT_SOURCE, checkout_comparison_scores, utc_timestamp,
)
from scripts.fraud_explain import ExplanationUnavailable, explain_score, load_explainer, model_paths
from scripts.fraud_features import ECOMMERCE_INPUTS, features
from scripts.paysim_upload import MAX_UPLOAD_ROWS, SAMPLE_CSV, parse_csv, upload_batch_id

st.set_page_config(page_title="Giám sát giao dịch", layout="wide", initial_sidebar_state="auto")
st.markdown("<style>" + Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)

DB_URL = os.getenv("DATABASE_URL", "postgresql://fraud_user:fraud_pass@postgres:5432/fraud_db")
MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
API_URL = os.getenv("FASTAPI_URL", "http://fastapi:8000").rstrip("/")
API_KEY = os.getenv("FRAUD_API_KEY", "")
REPORT_DIR = Path(os.getenv("FRAUD_REPORT_DIR", "data/experiments"))
MODEL_DIR = Path(os.getenv("FRAUD_MODEL_DIR", str(REPORT_DIR)))
TIME_ZONE = "Asia/Ho_Chi_Minh"
SOURCES = {"paysim": "PaySim", "ecommerce": "Fraud Ecommerce", CHECKOUT_SOURCE: "Ecommerce Checkout",
           "synthetic": "Dữ liệu tự sinh",
           "api": "API", "unknown": "Chưa xác định"}
TYPES = {"TRANSFER": "Chuyển khoản", "CASH_OUT": "Rút tiền", "CASH_IN": "Nạp tiền",
         "PAYMENT": "Thanh toán", "DEBIT": "Ghi nợ", "ECOMMERCE": "Mua hàng trực tuyến"}
REASONS = {"model": "Mô hình chấm điểm", "rule": "Luật giao dịch", "blacklist": "Sổ đen",
           "unknown": "Chưa phân loại", "none": "—"}
METHODS = {"full_drain_rule": "Luật rút hết số dư", "device_reuse_rule": "Luật tái sử dụng thiết bị",
           "random_forest": "Random Forest", "xgboost": "XGBoost", "autoencoder": "Autoencoder",
           "isolation_forest": "Isolation Forest", "logistic_regression": "Logistic Regression",
           "random_forest_amount_type": "Random Forest chỉ dùng số tiền và loại", "balance_rule": "Luật số dư"}
PAGE_SIZE = 25
FEATURE_LABELS = {"amount": "Số tiền", "type": "Loại giao dịch", "oldbalanceOrg": "Số dư trước của bên gửi",
                  "oldbalanceDest": "Số dư trước của bên nhận", "newbalanceOrig": "Số dư sau của bên gửi",
                  "newbalanceDest": "Số dư sau của bên nhận", "drain_ratio": "Tỷ lệ tiền gửi trên số dư ban đầu",
                  "origin_gap": "Thay đổi số dư bên gửi", "destination_gap": "Thay đổi số dư bên nhận",
                  "account_age_seconds": "Tuổi tài khoản lúc mua", "device_previous_purchases": "Lượt mua trước trên thiết bị",
                  "traffic_source": "Nguồn truy cập", "browser": "Trình duyệt"}


@st.cache_resource
def engine():
    return create_engine(DB_URL, pool_pre_ping=True, pool_recycle=300, connect_args={"connect_timeout": 4})


def query(sql, **params):
    with engine().connect() as connection:
        return pd.read_sql_query(text(sql), connection, params=params)


@st.cache_data(ttl=60, show_spinner=False)
def available_fields():
    return frozenset(query(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'shop' AND table_name = 'transactions'"
    )["column_name"])


def source_column():
    return "COALESCE(t.dataset_source, 'unknown')" if "dataset_source" in available_fields() else "'unknown'::text"


def optional_column(name, kind):
    return f"t.{name}" if name in available_fields() else f"NULL::{kind}"


def reason_column():
    model = optional_column("model_fraud_flag", "integer")
    return (
        "CASE WHEN t.is_fraud_detected <> 1 THEN 'none' "
        "WHEN t.blacklist_flag = 1 THEN 'blacklist' "
        f"WHEN {model} = 1 THEN 'model' "
        "WHEN t.rule_fraud_flag = 1 THEN 'rule' ELSE 'unknown' END"
    )


def select_transactions(extra="", joins=""):
    return (
        'SELECT t.id, t.ingested_at, t."nameOrig" AS sender, t."nameDest" AS recipient, '
        't.type, t.amount, t.is_fraud_detected AS alert, t."isFraud" AS label, '
        f"{source_column()} AS source, {reason_column()} AS reason, "
        f"{optional_column('model_score', 'double precision')} AS score, "
        f"{optional_column('autoencoder_score', 'double precision')} AS ae_score, "
        f"{optional_column('model_version', 'text')} AS version, "
        f"{optional_column('replay_id', 'text')} AS replay_id, "
        't."oldbalanceOrg", t."oldbalanceDest", t."newbalanceOrig", t."newbalanceDest", '
        f"{optional_column('account_age_seconds', 'double precision')} AS account_age_seconds, "
        f"{optional_column('device_previous_purchases', 'bigint')} AS device_previous_purchases, "
        f"{optional_column('traffic_source', 'text')} AS traffic_source, "
        f"{optional_column('browser', 'text')} AS browser, "
        f"{optional_column('checkout_transaction_id', 'text')} AS checkout_transaction_id, "
        f"{optional_column('shipping_distance_km', 'double precision')} AS shipping_distance_km, "
        f"{optional_column('avs_match', 'double precision')} AS avs_match, "
        f"{optional_column('cvv_result', 'double precision')} AS cvv_result, "
        f"{optional_column('three_ds_flag', 'double precision')} AS three_ds_flag {extra} FROM shop.transactions t {joins}"
    )


def source_filter(source):
    return f"{source_column()} = :source" if source else "TRUE"


@st.cache_data(ttl=7, show_spinner=False)
def overview_data(source, minutes):
    clause = source_filter(source)
    groups = query(
        f"SELECT {source_column()} AS source, count(*) AS total, "
        "count(*) FILTER (WHERE t.is_fraud_detected = 1) AS alerts, max(t.ingested_at) AS latest "
        f"FROM shop.transactions t WHERE {clause} GROUP BY 1 ORDER BY total DESC", source=source,
    )
    latest = None if groups.empty else groups["latest"].max()
    if pd.isna(latest):
        return groups, pd.DataFrame(), pd.DataFrame()
    trend = query(
        "SELECT date_trunc('hour',t.ingested_at) + "
        "floor(extract(minute from t.ingested_at)/5)*interval '5 minutes' AS bucket, "
        f"count(*) AS total FROM shop.transactions t WHERE {clause} "
        "AND t.ingested_at > :start AND t.ingested_at <= :latest GROUP BY 1 ORDER BY 1",
        source=source, start=latest - pd.Timedelta(minutes=minutes), latest=latest,
    )
    recent = query(f"{select_transactions()} WHERE t.is_fraud_detected = 1 AND {clause} "
                   "ORDER BY t.ingested_at DESC, t.id DESC LIMIT 6", source=source)
    return groups, trend, recent


def masked(account):
    if pd.isna(account):
        return "—"
    value = str(account)
    return value if len(value) <= 5 else value[:5] + "…"


def local_time(value, fmt="%d/%m %H:%M"):
    if pd.isna(value):
        return "—"
    return pd.to_datetime(value, utc=True).tz_convert(TIME_ZONE).strftime(fmt)


def integer(value):
    return f"{int(value):,}".replace(",", ".")


def decimal(value, places=2):
    return f"{value:,.{places}f}".translate(str.maketrans({",": ".", ".": ","}))


def metric_score(value, places=6):
    return "—" if pd.isna(value) else decimal(float(value), places)


def percent(value):
    return metric_score(value * 100, 2) + "%" if not pd.isna(value) else "—"


def source_label(source):
    return SOURCES.get(source, SOURCES["unknown"])


def scoring_model(source):
    return "LightGBM" if source == CHECKOUT_SOURCE else "Random Forest"


def source_picker(key, on_change=None):
    source = st.selectbox("Nguồn dữ liệu", ["all", *SOURCES], key=key, on_change=on_change,
                          format_func=lambda value: "Tất cả nguồn" if value == "all" else source_label(value))
    return None if source == "all" else source


def header(title, description):
    st.markdown(f'<div class="page-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
                unsafe_allow_html=True)


def section(title, description=""):
    st.markdown(f'<div class="surface-heading"><h2>{escape(title)}</h2><p>{escape(description)}</p></div>',
                unsafe_allow_html=True)


def metric_grid(cards):
    items = [f'<div class="metric-box {style}"><span>{escape(label)}</span><strong>{escape(value)}</strong>'
             f'<small>{escape(note)}</small></div>' for label, value, note, style in cards]
    st.markdown('<div class="metric-grid">' + "".join(items) + "</div>", unsafe_allow_html=True)


def go_to_transactions(source=None, alerts=False):
    st.session_state["dashboard_page"] = "Giao dịch"
    st.session_state["transaction_source"] = source or "all"
    st.session_state["transaction_scope"] = "Có cảnh báo" if alerts else "Tất cả"
    st.session_state["transaction_search"] = ""
    st.session_state["transaction_page"] = 0
    st.session_state.update(transaction_types=[], transaction_reasons=[], transaction_order="Mới nhất")


def open_transaction(source, transaction_id):
    go_to_transactions(source)
    st.session_state["transaction_search"] = f"#{transaction_id}"


def go_to_reviews(source=None, transaction_id=None):
    st.session_state.update(dashboard_page="Duyệt cảnh báo", review_source=source or "all",
                            review_status="all" if transaction_id else "pending",
                            review_search=str(transaction_id) if transaction_id else "", review_page=0)


def overview_chart(trend, latest, minutes):
    end = latest.floor("5min")
    buckets = pd.date_range(end=end, periods=minutes // 5 + 1, freq="5min")
    counts = trend.set_index("bucket")["total"].reindex(buckets, fill_value=0)
    labels = buckets.tz_localize("UTC").tz_convert(TIME_ZONE).strftime("%H:%M")
    figure = go.Figure(go.Scatter(x=labels, y=counts, mode="lines+markers", line={"color": "#4776ce", "width": 2.3},
                                  marker={"size": 4}, fill="tozeroy", fillcolor="rgba(71,118,206,.10)",
                                  hovertemplate="%{x} · %{y:,} giao dịch<extra></extra>"))
    figure.update_layout(height=248, margin={"l": 42, "r": 14, "t": 12, "b": 26},
                         paper_bgcolor="white", plot_bgcolor="white", font={"color": "#596a7e", "size": 12},
                         separators=",.", xaxis={"nticks": 7, "showgrid": False, "fixedrange": True},
                         yaxis={"gridcolor": "#e7edf5", "rangemode": "tozero", "fixedrange": True, "automargin": True})
    st.plotly_chart(figure, theme=None, use_container_width=True,
                    config={"displayModeBar": False, "displaylogo": False})


def alert_table(rows):
    if rows.empty:
        st.info("Chưa có cảnh báo trong nguồn đã chọn.")
        return
    lines = []
    for row in rows.itertuples():
        lines.append(
            f"<tr><td>{local_time(row.ingested_at)}</td><td>{escape(source_label(row.source))}</td>"
            f"<td>{escape(TYPES.get(row.type, str(row.type)))}</td><td>{escape(masked(row.sender))}</td>"
            f'<td class="amount">{decimal(row.amount)}</td><td><span class="reason-tag {row.reason}">'
            f"{escape(REASONS[row.reason])}</span></td></tr>"
        )
    headings = ("Thời gian", "Nguồn", "Loại giao dịch", "Tài khoản gửi", "Số tiền", "Lý do cảnh báo")
    st.markdown('<div class="data-table"><table><thead><tr>' +
                "".join(f'<th scope="col">{name}</th>' for name in headings) +
                "</tr></thead><tbody>" + "".join(lines) + "</tbody></table></div>", unsafe_allow_html=True)


@st.fragment(run_every=10)
def live_overview(source, minutes):
    try:
        groups, trend, recent = overview_data(source, minutes)
    except SQLAlchemyError:
        st.info("Đang chờ dữ liệu từ PostgreSQL. Bảng tổng quan sẽ thử lại sau 10 giây.")
        st.button("Xem kết quả mô hình đã lưu", on_click=st.session_state.update,
                  args=({"dashboard_page": "Kết quả mô hình"},))
        return
    total = groups["total"].sum()
    alerts = groups["alerts"].sum()
    latest = groups["latest"].max() if not groups.empty else pd.NaT
    metric_grid([
        ("Giao dịch đã xử lý", integer(total), "Tích lũy theo nguồn", ""),
        ("Cảnh báo đã phát", integer(alerts), "Giao dịch hệ thống gắn cờ", "alert"),
        ("Tỷ lệ cảnh báo", percent(alerts / total) if total else "—", "Cảnh báo / giao dịch", "accent"),
        ("Giao dịch gần nhất", local_time(latest, "%H:%M:%S"),
         local_time(latest, "%d/%m/%Y") + " · GMT+7" if total else "Chờ dữ liệu", ""),
    ])
    traffic, distribution = st.columns([2.15, 1], gap="medium")
    with traffic:
        with st.container(border=True):
            section("Lưu lượng giao dịch", f"{minutes} phút đến giao dịch gần nhất · mỗi điểm là 5 phút")
            if trend.empty:
                st.info("Chưa có dữ liệu để vẽ lưu lượng.")
            else:
                overview_chart(trend, latest, minutes)
    with distribution:
        with st.container(border=True):
            section("Cảnh báo theo nguồn", "Số cảnh báo tích lũy")
            if groups.empty:
                st.info("Chờ giao dịch đầu tiên.")
            else:
                groups = groups.sort_values("alerts", ascending=False)
                blocks = []
                for row in groups.itertuples():
                    share = row.alerts / alerts * 100 if alerts else 0
                    blocks.append(f'<div class="source-row"><div class="source-label"><span>{escape(source_label(row.source))}'
                                  f'</span><span>{integer(row.alerts)}</span></div><div class="source-meter">'
                                  f'<i style="width:{share:.1f}%"></i></div></div>')
                st.markdown('<div class="source-list">' + "".join(blocks) + "</div>", unsafe_allow_html=True)
    with st.container(border=True):
        section("Cảnh báo gần đây", "Số tiền theo đơn vị gốc của từng nguồn.")
        alert_table(recent)


def overview():
    header("Tổng quan giao dịch", "Theo dõi dữ liệu đã xử lý và các giao dịch cần xem lại.")
    c1, c2 = st.columns(2)
    with c1:
        source = source_picker("overview_source")
    minutes = c2.selectbox("Khoảng thời gian biểu đồ", [60, 180, 720],
                           format_func=lambda value: {60: "1 giờ", 180: "3 giờ", 720: "12 giờ"}[value])
    review, lookup, sample = st.columns(3)
    review.button("Duyệt cảnh báo đang chờ", type="primary", on_click=go_to_reviews,
                  kwargs={"source": source}, use_container_width=True)
    lookup.button("Tra cứu giao dịch", on_click=go_to_transactions, kwargs={"source": source},
                  use_container_width=True)
    sample.button("Thử với giao dịch mẫu", on_click=st.session_state.update,
                  args=({"dashboard_page": "Trình diễn"},), use_container_width=True)
    live_overview(source, minutes)
    with st.expander("Phân tích theo loại và thời điểm"):
        mode = st.selectbox("Chỉ số phân tích", ["Chọn chỉ số", "Cảnh báo theo loại", "Cảnh báo theo giờ",
                                                "Lý do cảnh báo", "Phân vị số tiền", "Tài khoản xuất hiện nhiều"])
        if mode != "Chọn chỉ số":
            advanced_analysis(mode, source)


def advanced_analysis(mode, source):
    where = source_filter(source)
    queries = {
        "Cảnh báo theo loại": f"SELECT type AS nhóm, count(*) AS cảnh_báo FROM shop.transactions t "
                              f"WHERE {where} AND is_fraud_detected = 1 GROUP BY 1 ORDER BY 2 DESC",
        "Cảnh báo theo giờ": "SELECT extract(hour from (t.ingested_at AT TIME ZONE 'UTC') "
                             f"AT TIME ZONE 'Asia/Ho_Chi_Minh')::int AS giờ, count(*) AS cảnh_báo FROM shop.transactions t "
                             f"WHERE {where} AND is_fraud_detected = 1 GROUP BY 1 ORDER BY 1",
        "Lý do cảnh báo": f"SELECT {reason_column()} AS nhóm, count(*) AS cảnh_báo FROM shop.transactions t "
                          f"WHERE {where} AND is_fraud_detected = 1 GROUP BY 1 ORDER BY 2 DESC",
        "Phân vị số tiền": f"SELECT {source_column()} AS nguồn, is_fraud_detected AS cảnh_báo, "
                           "percentile_cont(0.5) WITHIN GROUP (ORDER BY amount) AS trung_vị, "
                           "percentile_cont(0.95) WITHIN GROUP (ORDER BY amount) AS p95 "
                           f"FROM shop.transactions t WHERE {where} GROUP BY 1,2",
        "Tài khoản xuất hiện nhiều": 'SELECT "nameOrig" AS tài_khoản, count(*) AS cảnh_báo '
                                     f"FROM shop.transactions t WHERE {where} AND is_fraud_detected = 1 "
                                     "GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
    }
    rows = query(queries[mode], source=source)
    if "nhóm" in rows:
        labels = TYPES if mode == "Cảnh báo theo loại" else REASONS
        rows["nhóm"] = rows["nhóm"].map(lambda value: labels.get(value, value))
    if "tài_khoản" in rows:
        rows["tài_khoản"] = rows["tài_khoản"].map(masked)
    if "nguồn" in rows:
        rows["nguồn"] = rows["nguồn"].map(source_label)
    if rows.empty:
        st.info("Chưa có dữ liệu cho chỉ số này.")
    else:
        st.dataframe(rows.rename(columns=lambda label: label.replace("_", " ").capitalize()),
                     hide_index=True, use_container_width=True)


def reset_page():
    st.session_state["transaction_page"] = 0


def page_delta(step):
    st.session_state["transaction_page"] = max(0, st.session_state.get("transaction_page", 0) + step)


@st.cache_data(ttl=8, show_spinner=False)
def transaction_page(source, scope, search, kinds, reasons, order, page):
    params = {"source": source, "limit": PAGE_SIZE, "offset": page * PAGE_SIZE}
    filters = [source_filter(source)]
    if scope != "Tất cả":
        params["alert"] = 1 if scope == "Có cảnh báo" else 0
        filters.append("t.is_fraud_detected = :alert")
    if search.startswith("#"):
        exact_id = search[1:]
        if exact_id.isascii() and exact_id.isdecimal() and int(exact_id) < 2**63:
            filters.append("t.id = :exact_id")
            params["exact_id"] = int(exact_id)
        else:
            filters.append("FALSE")
    elif search:
        params["search"] = search.lower()
        params["exact_id"] = search.removeprefix("#")
        filters.append(f'(t.id::text = :exact_id OR strpos(lower(t."nameOrig"), :search) > 0 OR strpos(lower(t."nameDest"), :search) > 0 '
                       f"OR strpos(lower({optional_column('replay_id', 'text')}), :search) > 0)")
    if kinds:
        filters.append("t.type = ANY(:types)")
        params["types"] = list(kinds)
    if reasons:
        filters.append(f"{reason_column()} = ANY(:reasons)")
        params["reasons"] = list(reasons)
    where = " AND ".join(filters)
    sort = {"Mới nhất": "t.ingested_at DESC", "Cũ nhất": "t.ingested_at ASC",
            "Số tiền cao nhất": "t.amount DESC", "Số tiền thấp nhất": "t.amount ASC",
            "Step tăng dần": "t.step ASC"}[order]
    total = int(query(f"SELECT count(*) AS total FROM shop.transactions t WHERE {where}", **params).iloc[0]["total"])
    rows = query(f"{select_transactions()} WHERE {where} ORDER BY {sort}, t.id DESC LIMIT :limit OFFSET :offset",
                 **params)
    return total, rows


@st.cache_resource(show_spinner=False, max_entries=12)
def cached_explainer(path, version, modified):
    return load_explainer(path, version)


def explanation_evidence(row):
    if pd.isna(row.score):
        raise ExplanationUnavailable("Giao dịch này chưa có điểm Random Forest để giải thích.")
    for path in model_paths(MODEL_DIR, row.source, row.version):
        if path.is_file() and (loaded := cached_explainer(path, row.version, path.stat().st_mtime_ns)):
            break
    else:
        raise ExplanationUnavailable("Chưa có tệp Random Forest đúng phiên bản đã chấm giao dịch này.")
    bundle, explainer = loaded
    baseline, effects = explain_score(bundle, explainer, row, row.score)
    return baseline, effects, bundle["thresholds"]["random_forest"]


def render_explanation(row, key):
    if pd.isna(row.score):
        st.caption("Giao dịch này chưa có điểm Random Forest để giải thích.")
        return
    if not st.checkbox("Hiện giải thích điểm Random Forest (SHAP)", key=f"shap-{key}-{row.id}"):
        return
    try:
        baseline, effects, threshold = explanation_evidence(row)
    except ExplanationUnavailable as exc:
        st.info(str(exc))
        return
    st.caption(f"Điểm nền {percent(baseline)} · Điểm giao dịch {percent(row.score)} · "
               f"Ngưỡng cảnh báo {percent(threshold)}")
    labels = [FEATURE_LABELS.get(name, name) for name, _ in reversed(effects)]
    values = [effect * 100 for _, effect in reversed(effects)]
    chart = go.Figure(go.Bar(x=values, y=labels, orientation="h",
                            marker_color=["#a74321" if value > 0 else "#245cc2" for value in values],
                            hovertemplate="%{y}<br>%{x:+.2f} điểm phần trăm<extra></extra>"))
    chart.update_layout(height=68 + len(values) * 35, margin=dict(l=8, r=20, t=4, b=42),
                        xaxis_title="Đóng góp vào điểm giao dịch (điểm phần trăm)",
                        yaxis=dict(automargin=True), showlegend=False)
    st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    st.caption("Thanh sang phải làm tăng điểm, thanh sang trái làm giảm điểm. Tổng đóng góp cộng điểm nền cho ra điểm giao dịch.")


def case_facts(row):
    method = scoring_model(row.source) if row.reason == "model" else REASONS[row.reason]
    status = (f"Hệ thống đã phát cảnh báo cho giao dịch này theo {method}."
              if row.alert else "Hệ thống chưa phát cảnh báo cho giao dịch này.")
    facts = {"trạng thái và lý do": status,
             "thông tin giao dịch": f"{source_label(row.source)} · {TYPES.get(row.type, row.type)} · số tiền {decimal(row.amount)} theo đơn vị gốc.",
             "kiểm tra trước khi kết luận": "Đối chiếu số tiền và thông tin giao dịch với chứng từ, rồi ghi bằng chứng trong hồ sơ duyệt.",
             "thiếu thông tin": "Hồ sơ hiện chưa đủ bằng chứng để trả lời câu hỏi này."}
    if pd.notna(row.score):
        facts["điểm mô hình"] = f"Điểm {scoring_model(row.source)} của giao dịch là {percent(row.score)}."
    if row.source == CHECKOUT_SOURCE:
        return facts
    try:
        baseline, effects, threshold = explanation_evidence(row)
    except ExplanationUnavailable as exc:
        facts["tình trạng SHAP"] = str(exc)
        return facts
    comparison = "đạt hoặc vượt" if row.score >= threshold else "thấp hơn"
    facts["điểm mô hình"] = f"Điểm Random Forest {percent(row.score)} {comparison} ngưỡng {percent(threshold)}."
    facts["điểm nền"] = f"Điểm nền của mô hình là {percent(baseline)}."
    positive = [(name, value) for name, value in effects if value > 0]
    if positive:
        name, value = max(positive, key=lambda item: item[1])
        facts["yếu tố tăng mạnh nhất"] = (f"{FEATURE_LABELS.get(name, name)} làm tăng điểm nhiều nhất, "
                                        f"đóng góp {decimal(value * 100)} điểm phần trăm.")
    for name, value in effects:
        label = FEATURE_LABELS.get(name, name)
        facts[f"SHAP {label}"] = f"Đóng góp SHAP của {label.lower()} là {decimal(value * 100)} điểm phần trăm."
    return facts


def ask_qwen(question, facts):
    prompt = ("Chọn từ một đến ba khóa bằng chứng trả lời trực tiếp câu hỏi. "
              "Hỏi vì sao cảnh báo: chọn trạng thái và lý do, điểm mô hình. "
              "Hỏi yếu tố đẩy điểm lên cao nhất: chọn yếu tố tăng mạnh nhất hoặc tình trạng SHAP. "
              "Nếu thiếu bằng chứng, chọn thiếu thông tin.")
    schema = {"type": "object", "properties": {"keys": {"type": "array", "minItems": 1, "maxItems": 3,
              "items": {"type": "string", "enum": list(facts)}}}, "required": ["keys"]}
    payload = {"model": "qwen2.5:3b", "stream": False, "format": schema,
               "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 220},
               "messages": [{"role": "system", "content": prompt},
                            {"role": "user", "content": question + "\n" + json.dumps(facts, ensure_ascii=False)}]}
    host = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
    response = requests.post(f"{host}/api/chat", json=payload, timeout=(4, 180))
    response.raise_for_status()
    keys = json.loads(response.json()["message"]["content"])["keys"]
    if not isinstance(keys, list) or not 1 <= len(keys) <= 3:
        raise ValueError("Invalid evidence selection")
    required = {
        "Vì sao giao dịch có trạng thái này?": ["trạng thái và lý do", "điểm mô hình"],
        "Yếu tố nào đẩy điểm lên cao nhất?": ["yếu tố tăng mạnh nhất", "tình trạng SHAP"],
        "Tôi nên kiểm tra gì trước khi kết luận?": ["kiểm tra trước khi kết luận"],
    }.get(question, [])
    ordered = list(dict.fromkeys([key for key in required if key in facts] + keys))
    return " ".join(facts[key] for key in ordered[:3])


def review_assistant(row, key):
    questions = ["Vì sao giao dịch có trạng thái này?", "Yếu tố nào đẩy điểm lên cao nhất?",
                 "Tôi nên kiểm tra gì trước khi kết luận?", "Tự nhập câu hỏi"]
    with st.expander("Hỏi trợ lý AI về giao dịch"):
        question = st.selectbox("Bạn muốn tìm hiểu gì?", questions, key=f"ask-{key}-{row.id}")
        if question == "Tự nhập câu hỏi":
            question = st.text_input("Câu hỏi về hồ sơ này", max_chars=350,
                                     key=f"ask-text-{key}-{row.id}").strip()
        identity = (int(row.id), str(row.version), question)
        if st.button("Giải thích bằng Qwen", disabled=not question, key=f"explain-{key}-{row.id}"):
            st.session_state.pop("qwen_answer", None)
            with st.spinner("Qwen đang đọc bằng chứng của giao dịch…"):
                facts = case_facts(row)
                try:
                    st.session_state["qwen_answer"] = identity, ask_qwen(question, facts)
                except (requests.RequestException, KeyError, TypeError, ValueError):
                    st.warning("Qwen chưa trả lời được. Nếu vừa khởi động demo, hãy chờ tải mô hình rồi thử lại.")
                    st.caption("Bằng chứng đã đọc từ hồ sơ")
                    st.json(facts)
        saved = st.session_state.get("qwen_answer")
        if saved and saved[0] == identity:
            st.caption("Diễn giải của Qwen · đối chiếu với điểm và biểu đồ SHAP trước khi lưu kết luận.")
            st.markdown(f'<p style="white-space:pre-wrap">{escape(saved[1])}</p>', unsafe_allow_html=True)


@st.cache_resource(max_entries=1, show_spinner=False)
def load_challenger(path, modified):
    return joblib.load(path)


def ecommerce_challenger():
    path = MODEL_DIR / "ecommerce_xgboost.joblib"
    return load_challenger(path, path.stat().st_mtime_ns) if path.is_file() else None


def related_transactions(row, key):
    with st.expander("Giao dịch liên quan"):
        if not st.checkbox("Tra lịch sử tài khoản gửi hoặc nhận", key=f"related-{key}-{row.id}"):
            return
        # Ecommerce uses a shared destination label and its synthetic balance fields are not identities.
        accounts = [value for value in (row.sender, row.recipient)
                    if isinstance(value, str) and value and value != "ECOMMERCE"]
        if not accounts:
            st.info("Hồ sơ chưa có mã tài khoản để đối chiếu.")
            return
        rows = query(f'''
            SELECT t.id, t.ingested_at, t.type, t.amount, t.is_fraud_detected AS alert
            FROM shop.transactions t
            WHERE {source_column()} = :source AND (t.ingested_at, t.id) < (:at, :id)
              AND (t."nameOrig" = ANY(:accounts) OR t."nameDest" = ANY(:accounts))
            ORDER BY t.ingested_at DESC, t.id DESC LIMIT 10
        ''', source=row.source, at=row.ingested_at.to_pydatetime(), id=int(row.id), accounts=accounts)
        if rows.empty:
            st.info("Chưa có giao dịch trước đó của tài khoản này trong cùng nguồn.")
            return
        view = pd.DataFrame({"Mã GD": rows.id, "Thời gian": rows.ingested_at.map(local_time),
                             "Loại": rows.type.map(lambda value: TYPES.get(value, value)),
                             "Số tiền": rows.amount.map(decimal), "Cảnh báo": rows.alert.map({0: "Không", 1: "Có"})})
        selected = case_picker(view, "Chọn giao dịch liên quan")
        if selected is not None:
            st.button("Mở hồ sơ liên quan", on_click=open_transaction, args=(row.source, selected))


def transaction_details(row, show_label=True, key="transaction"):
    with st.container(border=True):
        section(f"Giao dịch #{int(row.id)}", f"{source_label(row.source)} · {local_time(row.ingested_at)} GMT+7")
        a, b, c = st.columns(3)
        a.write(f"**Số tiền**  {decimal(row.amount)}")
        a.write(f"**Tài khoản gửi**  {masked(row.sender)}")
        a.write(f"**Tài khoản nhận**  {masked(row.recipient)}")
        b.write("**Trạng thái**  " + ("Có cảnh báo" if row.alert == 1 else "Không cảnh báo"))
        method = scoring_model(row.source) if row.reason == "model" else REASONS[row.reason]
        b.write(f"**Lý do cảnh báo**  {method}")
        if show_label:
            label = {1: "Gian lận", 0: "Bình thường"}.get(row.label, "Chưa có nhãn")
            if row.source in {"api", "unknown"} or pd.isna(row.replay_id):
                label = "Chưa có nhãn xác minh"
            b.write(f"**Nhãn tập dữ liệu**  {label}")
        c.write(f"**Điểm {scoring_model(row.source)}**  {percent(row.score)}")
        if row.source == CHECKOUT_SOURCE:
            c.write(f"**Khoảng cách giao hàng (km)**  {metric_score(row.shipping_distance_km, 2)}")
            for label, value, options in (
                ("AVS", row.avs_match, {0: "Không khớp", 1: "Khớp"}),
                ("CVV", row.cvv_result, {0: "Không đạt", 1: "Đạt"}),
                ("3D Secure", row.three_ds_flag, {0: "Không dùng", 1: "Có dùng"}),
            ):
                c.write(f"**{label}**  {options.get(value, '—')}")
        else:
            c.write(f"**Sai số Autoencoder**  {metric_score(row.ae_score)}")
        with st.expander("Phiên bản mô hình và lượt phát lại"):
            st.text("Phiên bản  " + (str(row.version) if pd.notna(row.version) else "—"))
            st.text("Mã lượt phát  " + (str(row.replay_id) if pd.notna(row.replay_id) else "—"))
            if row.source == CHECKOUT_SOURCE and pd.notna(row.checkout_transaction_id):
                st.text(f"Mã giao dịch nguồn  {row.checkout_transaction_id}")
        if row.reason == "rule":
            st.caption("Luật cảnh báo: thiết bị đã xuất hiện ở lượt mua trước." if row.source == "ecommerce" else
                       "Luật cảnh báo: giao dịch chuyển khoản hoặc rút tiền làm cạn số dư ban đầu.")
        if row.source != CHECKOUT_SOURCE:
            render_explanation(row, key)
        if row.source == "ecommerce" and (candidate := ecommerce_challenger()):
            if row[list(ECOMMERCE_INPUTS)].notna().all():
                matrix = candidate["preprocessing"].transform(features(row.to_frame().T.infer_objects(), "ecommerce"))
                value = candidate["model"].predict_proba(matrix)[0, 1]
                st.caption(f"Điểm XGBoost đối chiếu · {percent(value)} · tính khi mở hồ sơ.")
        review_assistant(row, key)
        related_transactions(row, key)
        if show_label and row.alert == 1:
            st.button("Duyệt cảnh báo này", on_click=go_to_reviews, args=(row.source, int(row.id)))


def case_picker(view, label, first=False):
    # Use a scrollable HTML table so case selection does not depend on the JS data grid.
    table = view.to_html(index=False, border=0, escape=True)
    st.markdown(f'<div class="data-table case-table" tabindex="0">{table}</div>', unsafe_allow_html=True)
    ids = view["Mã GD"].tolist()
    return st.selectbox(label, ids, index=0 if first or len(ids) == 1 else None,
                        format_func=lambda value: f"#{value}", placeholder="Chọn hoặc nhập mã trong trang này")


def download_page(view, name, page):
    def safe_cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(view.columns)
    writer.writerows([safe_cell(value) for value in row] for row in view.itertuples(index=False, name=None))
    st.download_button("Tải CSV trang hiện tại", output.getvalue().encode("utf-8-sig"),
                       file_name=f"{name}-trang-{page + 1}.csv", mime="text/csv")


def transactions():
    header("Giao dịch", "Tra cứu theo mã giao dịch, tài khoản gửi, tài khoản nhận hoặc mã lượt phát.")
    a, b, c = st.columns([1.1, 1, 1.6])
    with a:
        source = source_picker("transaction_source", on_change=reset_page)
    scope = b.selectbox("Trạng thái", ["Tất cả", "Có cảnh báo", "Không có cảnh báo"],
                        key="transaction_scope", on_change=reset_page)
    value = c.text_input("Tìm giao dịch", placeholder="Ví dụ: #284259, C123 hoặc paysim-pre-02",
                         max_chars=64, key="transaction_search", on_change=reset_page)
    search = value.strip()
    with st.expander("Bộ lọc nâng cao"):
        left, middle, right = st.columns(3)
        kinds = left.multiselect("Loại giao dịch", list(TYPES), key="transaction_types", format_func=TYPES.get, on_change=reset_page)
        reasons = middle.multiselect("Lý do cảnh báo", ["model", "rule", "blacklist", "unknown"],
                                     format_func=REASONS.get, key="transaction_reasons", on_change=reset_page)
        order = right.selectbox("Sắp xếp", ["Mới nhất", "Cũ nhất", "Số tiền cao nhất", "Số tiền thấp nhất",
                                          "Step tăng dần"], key="transaction_order", on_change=reset_page)
    if source or scope != "Tất cả" or search or kinds or reasons or order != "Mới nhất":
        st.button("Xóa bộ lọc giao dịch", on_click=go_to_transactions)
    page = st.session_state.get("transaction_page", 0)
    total, rows = transaction_page(source, scope, search, tuple(kinds), tuple(reasons), order, page)
    if rows.empty:
        st.info("Không tìm thấy giao dịch. Thử đổi nguồn, trạng thái hoặc từ khóa.")
        return
    with st.container(border=True):
        section("Danh sách giao dịch", f"{integer(page * PAGE_SIZE + 1)}–{integer(page * PAGE_SIZE + len(rows))}"
                f" trên {integer(total)} kết quả · Chọn mã dưới bảng để mở hồ sơ.")
        view = pd.DataFrame({"Mã GD": rows.id,
                             "Trạng thái": rows.alert.map(lambda x: "Có cảnh báo" if x == 1 else "Không cảnh báo"),
                             "Nguồn": rows.source.map(source_label), "Loại": rows.type.map(lambda x: TYPES.get(x, x)),
                             "Số tiền": rows.amount.map(decimal), "Thời gian": rows.ingested_at.map(local_time),
                             "Tài khoản gửi": rows.sender.map(masked),
                             "Lý do cảnh báo": rows.reason.map(REASONS)})
        selected = case_picker(view, "Mở giao dịch", first=source == "api")
        download_page(view, "giao-dich", page)
        previous, next_, refresh = st.columns(3)
        previous.button("Trang trước", disabled=page <= 0, on_click=page_delta, args=(-1,))
        next_.button("Trang sau", disabled=(page + 1) * PAGE_SIZE >= total, on_click=page_delta, args=(1,))
        refresh.button("Làm mới", on_click=transaction_page.clear)
    if selected is not None:
        transaction_details(rows.loc[rows.id == selected].iloc[0])


@st.cache_resource(show_spinner=False)
def review_schema():
    initialize_reviews(engine())
    return True


def reset_review_page():
    st.session_state["review_page"] = 0


def review_page_delta(step):
    st.session_state["review_page"] += step


def review_queue():
    header("Duyệt cảnh báo", "Chọn một cảnh báo, xem lý do và lưu kết luận của bạn.")
    review_schema()
    if warning := st.session_state.pop("review_warning", None):
        st.warning(warning)
    if last_review := st.session_state.get("last_review"):
        transaction_id, source, decision = last_review
        message, action = st.columns([2, 1])
        message.success(f"Đã lưu giao dịch #{transaction_id} · {DECISIONS[decision]}.")
        action.button("Mở hồ sơ vừa lưu", on_click=go_to_reviews, args=(source, transaction_id))
    left, middle, right = st.columns(3)
    with left:
        source = source_picker("review_source", on_change=reset_review_page)
    status = middle.selectbox("Kết luận duyệt", [*DECISIONS, "all"], key="review_status",
                              format_func=lambda value: DECISIONS.get(value, "Tất cả"), on_change=reset_review_page)
    search = right.text_input("Mã giao dịch", placeholder="Ví dụ 284259", max_chars=20,
                              key="review_search", on_change=reset_review_page).strip().removeprefix("#")
    if search and (not search.isascii() or not search.isdecimal() or int(search) >= 2**63):
        st.warning("Nhập mã giao dịch gồm chữ số, ví dụ 284259.")
        st.button("Về cảnh báo đang chờ", on_click=go_to_reviews)
        return
    filters, order_col, refresh = st.columns([2, 2, 1], vertical_alignment="bottom")
    distribution = filters.empty()
    order = order_col.selectbox("Thứ tự duyệt", ["Mới nhất", "Điểm mô hình cao nhất"] if source else ["Mới nhất"],
                                help="Chọn một nguồn dữ liệu để xếp theo điểm.", on_change=reset_review_page)
    refresh.button("Làm mới hàng đợi", on_click=reset_review_page)
    current = "COALESCE(r.decision, 'pending')"
    visible = f"t.is_fraud_detected = 1 AND {source_filter(source)}"
    common = f"FROM shop.transactions t {LATEST_REVIEW} WHERE {visible}"
    totals = query(f"SELECT {current} AS decision, count(*) AS total {common} GROUP BY 1", source=source)
    counts = totals.set_index("decision")["total"].to_dict()
    distribution.caption(" · ".join(f"{label} {integer(counts.get(key, 0))}" for key, label in DECISIONS.items()))
    where = visible + (f" AND {current} = :status" if status != "all" else "")
    if search:
        where += " AND t.id = :transaction_id"
    params = {"source": source, "status": status, "transaction_id": int(search) if search else None}
    total = int(query(f"SELECT count(*) AS total FROM shop.transactions t {LATEST_REVIEW} WHERE {where}",
                      **params).iloc[0]["total"])
    page = min(st.session_state.get("review_page", 0), max(0, (total - 1) // PAGE_SIZE))
    st.session_state["review_page"] = page
    sorter = "score DESC NULLS LAST, " if order != "Mới nhất" else ""
    select = select_transactions(f", {current} AS decision, r.id AS review_id, r.note", LATEST_REVIEW)
    rows = query(f"{select} WHERE {where} ORDER BY {sorter}t.ingested_at DESC, t.id DESC LIMIT :limit OFFSET :offset",
                 limit=PAGE_SIZE, offset=PAGE_SIZE * page, **params)
    if rows.empty:
        st.info("Chưa có cảnh báo khớp với lựa chọn hiện tại.")
        if source or search or status != "all":
            st.button("Xem mọi cảnh báo", on_click=st.session_state.update,
                      kwargs=dict(review_source="all", review_search="", review_status="all", review_page=0))
        return
    with st.container(border=True):
        section("Danh sách cần xem", f"{integer(page * PAGE_SIZE + 1)}–{integer(page * PAGE_SIZE + len(rows))} "
                f"trên {integer(total)} kết quả · Chọn mã dưới bảng để xem bằng chứng và ghi kết luận.")
        view = pd.DataFrame({"Mã GD": rows.id, "Nguồn": rows.source.map(source_label),
                             "Kết luận duyệt": rows.decision.map(DECISIONS), "Lý do hệ thống": rows.reason.map(REASONS),
                             "Điểm mô hình": rows.score.map(percent), "Thời gian": rows.ingested_at.map(local_time)})
        selected = case_picker(view, "Mở cảnh báo")
        download_page(view, "canh-bao", page)
        previous, next_ = st.columns(2)
        previous.button("Trang trước", disabled=page == 0, on_click=review_page_delta, args=(-1,))
        next_.button("Trang sau", disabled=(page + 1) * PAGE_SIZE >= total, on_click=review_page_delta, args=(1,))
    if selected is None:
        return
    row = rows.loc[rows.id == selected].iloc[0]
    transaction_details(row, show_label=False, key="review")
    review_form(row)


def review_form(row):
    transaction_id = int(row.id)
    history = query("""
        SELECT decision, note, recorded_at, reviewed_by FROM shop.alert_review_events
        WHERE transaction_id = :id ORDER BY id DESC
    """, id=transaction_id)
    with st.container(border=True):
        section("Kết luận của người duyệt", f"Trạng thái hiện tại · {DECISIONS[row.decision]}")
        revision = int(row.review_id) if pd.notna(row.review_id) else None
        form_key = f"review-{transaction_id}-{revision}"
        decision_key, note_key = f"{form_key}-decision", f"{form_key}-note"
        render_review_fields(row, form_key, decision_key, note_key, revision)
        if all(os.getenv(key) for key in ("FRAUD_SMTP_HOST", "FRAUD_SMTP_FROM", "FRAUD_SMTP_TO")):
            if st.button("Gửi cảnh báo qua email", key=f"email-{transaction_id}"):
                try:
                    send_alert_email(transaction_id, source_label(row.source), REASONS[row.reason])
                except (OSError, smtplib.SMTPException, ValueError, KeyError):
                    st.error("Chưa gửi được email. Kiểm tra cấu hình SMTP.")
                else:
                    st.success("Đã gửi cảnh báo đến hộp thư đã cấu hình.")
        with st.expander(f"Lịch sử duyệt ({integer(len(history))})", expanded=not history.empty):
            if history.empty:
                st.caption("Chưa có kết luận được lưu.")
            else:
                display = pd.DataFrame({"Thời gian GMT+7": history.recorded_at.map(local_time),
                                        "Người duyệt": history.reviewed_by.fillna("Chưa ghi nhận"),
                                        "Kết luận": history.decision.map(DECISIONS), "Ghi chú": history.note})
                st.table(display)


def render_review_fields(row, form_key, decision_key, note_key, revision):
    transaction_id = int(row.id)
    with st.form(form_key):
        choices = ["fraud", "false_positive"] if row.decision == "pending" else [*DECISIONS]
        st.selectbox("Chọn kết luận", choices,
                     format_func=lambda value: "Mở lại để duyệt" if value == "pending" else DECISIONS[value],
                     index=None, placeholder="Chọn kết luận cần lưu", key=decision_key)
        st.text_area("Lý do kết luận (bắt buộc)", placeholder="Ghi bằng chứng bạn dùng để kết luận hoặc lý do mở lại.",
                     max_chars=500, key=note_key)
        st.form_submit_button("Lưu kết luận", type="primary", on_click=submit_review,
                              args=(transaction_id, row.source, revision, decision_key, note_key))


def submit_review(transaction_id, source, revision, decision_key, note_key):
    decision = st.session_state[decision_key]
    try:
        record_review(engine(), transaction_id, revision, decision, st.session_state[note_key],
                      "Demo cục bộ")
    except (ValueError, ReviewConflict) as exc:
        st.session_state["review_warning"] = str(exc)
    except SQLAlchemyError:
        st.session_state["review_warning"] = "Chưa lưu được kết luận. Kiểm tra lại hồ sơ rồi thử lưu lại."
    else:
        st.session_state["last_review"] = (transaction_id, source, decision)


@st.cache_data(ttl=60, show_spinner=False)
def evaluation(source):
    try:
        exp = requests.get(f"{MLFLOW_URL}/api/2.0/mlflow/experiments/get-by-name",
                           params={"experiment_name": f"fraud-streaming-{source}"}, timeout=3)
        exp.raise_for_status()
        runs = requests.post(f"{MLFLOW_URL}/api/2.0/mlflow/runs/search",
                             json={"experiment_ids": [exp.json()["experiment"]["experiment_id"]],
                                   "max_results": 1, "order_by": ["start_time DESC"],
                                   "filter": "attributes.status = 'FINISHED'"}, timeout=3)
        runs.raise_for_status()
        run = next(iter(runs.json().get("runs", [])), None)
        if run:
            return {item["key"]: item["value"] for item in run["data"].get("metrics", [])}
    except (requests.RequestException, ValueError, KeyError):
        pass
    return {}


def load_report(name):
    try:
        return json.loads((REPORT_DIR / f"{name}.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def synthetic_results():
    report = load_report("synthetic-pre-01")
    phases = [report.get(f"phase_{index}") for index in (1, 2)]
    if not all(phases):
        st.info("Chưa có báo cáo lượt phát dữ liệu tự sinh.")
        return
    with st.container(border=True):
        section("Random Forest PaySim trên dữ liệu tự sinh", "Kiểm thử khi hành vi gian lận thay đổi giữa hai pha.")
        display = pd.DataFrame([
            {"Pha": f"Pha {index}", "Giao dịch": integer(phase["processed"]),
             "Ca phát hiện / ca gian lận": f"{integer(phase['tp'])} / {integer(phase['labeled_fraud'])}",
             "Bỏ sót": integer(phase["fn"]), "Recall": percent(phase["tp"] / phase["labeled_fraud"])
             if phase["labeled_fraud"] else "—"} for index, phase in enumerate(phases, 1)
        ])
        st.dataframe(display, hide_index=True, use_container_width=True)
        st.caption("Ở pha 2, giao dịch gian lận để lại nhiều số dư hơn. "
                   f"Mã lượt phát: {report['replay_id']}.")


@st.cache_data(ttl=15, show_spinner=False)
def model_observations(source, version, hours):
    return observation_windows(query, source, version, hours)


def reviewed_outcomes():
    review_schema()
    source = source_picker("outcome_source")
    rows = query(f"""
        SELECT (r.recorded_at AT TIME ZONE 'Asia/Ho_Chi_Minh')::date AS day,
               count(*) FILTER (WHERE r.decision = 'fraud') AS fraud,
               count(*) FILTER (WHERE r.decision = 'false_positive') AS false_positive
        FROM shop.transactions t {LATEST_REVIEW}
        WHERE {source_filter(source)} AND r.decision IN ('fraud', 'false_positive')
          AND r.recorded_at >= now() - interval '7 days'
        GROUP BY 1 ORDER BY 1 DESC
    """, source=source)
    with st.container(border=True):
        section("Kết quả người dùng đã duyệt", "Kết luận mới nhất của từng cảnh báo trong 7 ngày gần đây.")
        st.caption("Tỷ lệ xác nhận chỉ tính trên các cảnh báo đã được người dùng kết luận.")
        if rows.empty:
            st.info("Chưa có kết quả duyệt trong thời gian này.")
            return
        display = pd.DataFrame({"Ngày (GMT+7)": pd.to_datetime(rows.day).dt.strftime("%d/%m/%Y"),
                                "Xác nhận gian lận": rows.fraud, "Cảnh báo nhầm": rows.false_positive,
                                "Tỷ lệ xác nhận": (rows.fraud / (rows.fraud + rows.false_positive)).map(percent)})
        st.dataframe(display, hide_index=True, use_container_width=True)


def monitor_models():
    header("Theo dõi mô hình", "So sánh điểm và khả năng phát hiện giữa hai khoảng thời gian liền nhau.")
    mode = st.radio("Dữ liệu theo dõi", ["Giao dịch đã xử lý", "Kết quả người duyệt", "Thử nghiệm tự sinh hai pha"],
                    horizontal=True)
    if mode == "Kết quả người duyệt":
        reviewed_outcomes()
        return
    if mode == "Thử nghiệm tự sinh hai pha":
        synthetic_results()
        report = load_report("synthetic-pre-01")
        if "phase_1" in report and "phase_2" in report:
            phases = [report[key] for key in ("phase_1", "phase_2")]
            recall = [phase["tp"] / phase["labeled_fraud"] if phase["labeled_fraud"] else 0 for phase in phases]
            if recall_has_dropped(phases[0]["tp"], phases[0]["labeled_fraud"],
                                  phases[1]["tp"], phases[1]["labeled_fraud"]):
                st.warning(f"Recall giảm từ {percent(recall[0])} xuống {percent(recall[1])}. "
                           "Ưu tiên kiểm tra mẫu gian lận pha 2 trước khi huấn luyện ứng viên mới.")
        return
    if not {"dataset_source", "replay_id", "model_version", "model_fraud_flag", "model_score"} <= available_fields():
        st.info("Cần giao dịch đã được mô hình chấm để theo dõi.")
        return
    source_col, version_col, time_col = st.columns([1, 1.3, 1])
    source = source_col.selectbox("Nguồn dữ liệu", ["paysim", "ecommerce", CHECKOUT_SOURCE, "synthetic", "api"], format_func=source_label)
    versions = query("""
        SELECT model_version FROM shop.transactions WHERE dataset_source = :source AND model_score IS NOT NULL
        AND model_version IS NOT NULL GROUP BY model_version ORDER BY max(ingested_at) DESC
    """, source=source)["model_version"].tolist()
    if not versions:
        st.info("Nguồn này chưa có giao dịch được chấm bằng mô hình.")
        return
    model_name = scoring_model(source)
    version = version_col.selectbox(f"Phiên bản {model_name}", versions, format_func=lambda value: value[:12])
    hours = time_col.selectbox("Độ dài mỗi khoảng", [1, 6, 24, 72, 168], index=2, format_func=lambda value: f"{value} giờ")
    latest, windows = model_observations(source, version, hours)
    if pd.isna(latest):
        st.info("Chưa có điểm hợp lệ trong hai khoảng đã chọn.")
        return
    previous, recent = windows
    st.caption(f"Mốc cuối là {local_time(latest, '%d/%m/%Y %H:%M')} (GMT+7), theo lần hệ thống nhận giao dịch. "
               "Hai khoảng dùng cùng nguồn và phiên bản mô hình.")
    records = []
    for name, row in zip(("Khoảng trước", "Khoảng gần nhất"), windows):
        fraud = int(row["labeled_fraud"])
        records.append({"Khoảng quan sát": name, "Đã chấm điểm": integer(row["scored"]),
                        "Tỷ lệ mô hình gắn cờ": percent(row["flagged"] / row["scored"]) if row["scored"] else "—",
                        "Ca bắt được / ca có nhãn gian lận": f"{integer(row['hits'])} / {integer(fraud)}" if fraud else "—",
                        "Recall": percent(row["hits"] / fraud) if fraud else "—"})
    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True, height=108)
    st.caption(f"Recall tính trên giao dịch phát lại đã có nhãn gian lận và được {model_name} chấm. "
               "Giao dịch API theo dõi phân bố điểm, vì chưa có nhãn đối chứng toàn bộ luồng.")
    psi = score_psi(previous["histogram"], recent["histogram"])
    recall_warning = recall_has_dropped(*(int(row[field]) for row in windows for field in ("hits", "labeled_fraud")))
    if recall_warning:
        st.warning("Recall giảm đủ lớn để kiểm tra lại mô hình. Hãy xem các ca bỏ sót trong khoảng gần nhất.")
    if psi is None:
        st.info(f"Cần ít nhất {MIN_SCORED} giao dịch được chấm ở mỗi khoảng để so sánh phân bố điểm.")
    else:
        with st.container(border=True):
            section(f"Điểm {model_name} thay đổi ra sao", f"PSI {decimal(psi, 3)} · ngưỡng gợi ý xem lại {decimal(PSI_REVIEW)}")
            if psi >= PSI_REVIEW:
                st.warning("Phân bố điểm đã thay đổi. Đối chiếu dữ liệu và kết quả duyệt trước khi quyết định huấn luyện lại.")
            chart = go.Figure()
            bins = [f"{index * 10}–{(index + 1) * 10}" for index in range(10)]
            for label, row, color in zip(("Khoảng trước", "Khoảng gần nhất"), windows, ("#829bbb", "#245cc2")):
                chart.add_bar(name=label, x=bins, y=[count / row["scored"] for count in row["histogram"]], marker_color=color)
            chart.update_layout(height=280, xaxis_title=f"Điểm {model_name} trên thang 100",
                                yaxis=dict(tickformat=".0%", title="Tỷ lệ giao dịch"), margin=dict(l=55, r=12, t=15, b=52))
            st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    if min(previous["labeled_fraud"], recent["labeled_fraud"]) < MIN_FRAUD:
        st.caption(f"Cảnh báo giảm recall cần ít nhất {MIN_FRAUD} ca có nhãn gian lận trong mỗi khoảng.")


def ecommerce_history_results():
    candidate = ecommerce_challenger()
    if candidate:
        with st.container(border=True):
            section("XGBoost và Random Forest khi giới hạn lượt duyệt",
                    f"Xếp hạng riêng từng ngày trên {integer(candidate['test_size'])} giao dịch kiểm thử theo thời gian.")
            budget = st.selectbox("Số hồ sơ tối đa mỗi ngày", [10, 20, 50, 100], index=1)
            records = []
            for name, result in candidate["metrics"].items():
                counts = result["daily"][budget]
                records.append({"Mô hình": name, "Đã duyệt": counts["reviewed"], "Bắt đúng": counts["caught"],
                                "Tỷ lệ đúng khi duyệt": percent(counts["caught"] / counts["reviewed"]),
                                "Tỷ lệ phát hiện": percent(counts["caught"] / candidate["frauds"]),
                                "Average Precision": metric_score(result["ap"], 4)})
            st.table(pd.DataFrame(records).set_index("Mô hình"))
    report = load_report("ecommerce_history")
    if not report:
        return
    labels = {
        "catboost_base": "CatBoost với đặc trưng gốc",
        "catboost_history": "CatBoost bổ sung lịch sử thiết bị và IP",
    }
    budget = report["daily_review_budget"]
    with st.container(border=True):
        section("Thử nghiệm CatBoost", "So sánh ngoại tuyến trên cùng tập test và cùng ngân sách duyệt cảnh báo.")
        display = pd.DataFrame([
            {"Phương pháp": labels[name], "F1": percent(values["f1"]),
             "Average Precision": metric_score(values["average_precision"], 4),
             f"Precision top {budget}/ngày": percent(values["review_precision"]),
             "Ca đúng / đã duyệt": f"{integer(values['review_true_positives'])} / {integer(values['reviewed'])}"}
            for name, values in report["metrics"].items()
        ])
        st.dataframe(display, hide_index=True, use_container_width=True, height=108)
        st.caption(f"Mỗi ngày trong tập test, mô phỏng duyệt tối đa {budget} giao dịch có điểm cao nhất. "
                   "Các đặc trưng lịch sử chỉ dùng giao dịch có thời điểm sớm hơn.")


@st.cache_resource(max_entries=1, show_spinner=False)
def checkout_bundle(path, mtime_ns, size):
    return joblib.load(path)


def checkout_manual_input(bundle):
    defaults = bundle.get("examples", {}).get("normal", {})
    moment = utc_timestamp(defaults["transaction_time"]) if defaults else datetime.now(timezone.utc)
    with st.form("checkout-prediction"):
        a, b, c = st.columns(3)
        values = {
            "amount": a.number_input("Số tiền", min_value=0.0, value=float(defaults.get("amount") or 0), step=0.01),
            "account_age_days": b.number_input("Tuổi tài khoản (ngày)", min_value=0, value=int(defaults.get("account_age_days") or 0)),
            "total_transactions_user": c.number_input("Tổng số giao dịch của tài khoản", min_value=0,
                                                       value=int(defaults.get("total_transactions_user") or 0)),
            "shipping_distance_km": a.number_input("Khoảng cách giao hàng (km)", min_value=0.0,
                                                   value=float(defaults.get("shipping_distance_km") or 0), step=0.01),
            "avg_amount_user": b.number_input("Số tiền giao dịch trung bình", min_value=0.0,
                                               value=float(defaults.get("avg_amount_user") or 0), step=0.01),
        }
        day = c.date_input("Ngày giao dịch (UTC)", value=moment.date())
        time = c.time_input("Giờ giao dịch (UTC)", value=moment.time(), step=60)
        values["transaction_time"] = datetime.combine(day, time, tzinfo=timezone.utc).isoformat()

        categories = ("Quốc gia giao dịch", "Quốc gia phát hành thẻ", "Kênh giao dịch", "Danh mục người bán")
        for column, key, label, options in zip(st.columns(4), CHECKOUT_CATEGORICAL, categories, bundle["categories"]):
            index = options.index(defaults[key]) if key in defaults and defaults[key] in options else 0
            values[key] = column.selectbox(label, options, index=index,
                                           format_func=lambda value: value if value is not None else "Chưa rõ")
        for column, (key, label) in zip(st.columns(4), (
            ("promo_used", "Có dùng khuyến mãi"), ("avs_match", "AVS khớp"),
            ("cvv_result", "CVV đạt"), ("three_ds_flag", "Có dùng 3D Secure"),
        )):
            values[key] = int(column.checkbox(label, value=bool(defaults.get(key))))
        return values if st.form_submit_button("Chấm bằng cả 3 mô hình", type="primary") else None


def checkout_demo(bundle):
    examples = bundle.get("examples", {})
    mode = st.radio("Nguồn giao dịch thử", ["Mẫu kiểm thử", "Nhập giao dịch"] if examples else ["Nhập giao dịch"],
                    horizontal=True)
    if mode == "Mẫu kiểm thử":
        labels = {"fraud": "Giao dịch gian lận", "normal": "Giao dịch bình thường", "disagreement": "Các mô hình bất đồng"}
        sample = st.selectbox("Chọn mẫu", list(examples), format_func=labels.get)
        row = examples[sample]
        label = "Gian lận" if row["is_fraud"] else "Bình thường"
        st.caption(f"Mã giao dịch {row['transaction_id']} · Nhãn dataset {label} · Số tiền {decimal(row['amount'], 2)}")
        if not st.button("Chấm bằng cả 3 mô hình", type="primary"):
            return
    else:
        row = checkout_manual_input(bundle)
        if row is None:
            return
    try:
        scores = checkout_comparison_scores(bundle, pd.DataFrame([row]))
    except (ImportError, ValueError, RuntimeError):
        st.error("Không chấm được giao dịch. Kiểm tra dữ liệu đầu vào và môi trường chạy mô hình Checkout.")
        return
    for column, (key, label) in zip(st.columns(3), CHECKOUT_MODEL_NAMES.items()):
        score = float(scores[key][0])
        column.metric(label, percent(score))
        column.write("Có cảnh báo" if score >= bundle["threshold"] else "Không có cảnh báo")


def checkout_results():
    path = MODEL_DIR / "checkout.joblib"
    bundle = {}
    try:
        info = path.stat()
        bundle = checkout_bundle(path, info.st_mtime_ns, info.st_size)
    except FileNotFoundError:
        pass
    except (OSError, ImportError, ValueError):
        st.warning("Không mở được gói mô hình Ecommerce Checkout.")

    report = bundle.get("evaluation") or load_report("checkout_metrics")
    metrics = report.get("metrics", {})
    if not metrics:
        st.info("Chưa có báo cáo đánh giá cho Ecommerce Checkout.")
        return

    with st.container(border=True):
        train, test = (report["counts"][period] for period in ("train", "test"))
        section("Benchmark Ecommerce Checkout", f"{integer(train['transactions'])} giao dịch train · "
                f"{integer(test['transactions'])} giao dịch test theo thời gian · {integer(test['fraud'])} ca gian lận trong test")
        st.dataframe(pd.DataFrame([
            {"Mô hình": label, "Accuracy": percent(metrics[key]["accuracy"]),
             "Precision": percent(metrics[key]["precision"]), "Recall": percent(metrics[key]["recall"]),
             "F1": percent(metrics[key]["f1"]), "Bắt đúng": metrics[key]["tp"],
             "Báo nhầm": metrics[key]["fp"], "Bỏ sót": metrics[key]["fn"]}
            for key, label in CHECKOUT_MODEL_NAMES.items() if key in metrics
        ]), hide_index=True, use_container_width=True, height=35 * (1 + len(metrics)) + 3)
        st.caption(f"Ngưỡng cảnh báo {percent(report['threshold'])} · Phiên bản {report['model_version'][:12]}")

    with st.container(border=True):
        section("Chấm thử một giao dịch", "So sánh điểm rủi ro và quyết định của ba mô hình trên cùng đầu vào.")
        if set(bundle.get("comparison_models", {})) == {"decision_tree", "random_forest"}:
            checkout_demo(bundle)
        else:
            st.info("Hãy huấn luyện gói Checkout có đủ ba mô hình để chấm thử trên dashboard.")


def model_results():
    header("Kết quả mô hình", "So sánh trên tập test và xem mô hình phản ứng ra sao khi hành vi giao dịch thay đổi.")
    selector, _ = st.columns([1, 2])
    source = selector.selectbox("Tập đánh giá", ["paysim", "ecommerce", CHECKOUT_SOURCE, "synthetic"],
                                format_func=source_label, key="evaluation_source")
    if source == CHECKOUT_SOURCE:
        checkout_results()
        return
    if source == "synthetic":
        synthetic_results()
        return
    comparison = load_report(f"{source}_comparison")
    report = load_report(f"{source}_metrics")
    live = evaluation(source)
    record = report.get("metrics", {}).get("random_forest", {})
    if live and not record:
        record = {key.split(".", 1)[1]: value for key, value in live.items() if key.startswith("random_forest.")}
    if not record:
        st.info("Chưa có kết quả Random Forest cho nguồn này.")
        if source == "ecommerce":
            ecommerce_history_results()
        return
    high_recall = report.get("random_forest_high_recall") if source == "ecommerce" else None
    if high_recall:
        mode = st.radio("Chế độ đánh giá Random Forest", ["Mặc định", "Ưu tiên phát hiện"], horizontal=True,
                        help="Lựa chọn này chỉ áp dụng cho kết quả trên tập test Ecommerce.")
        if mode == "Ưu tiên phát hiện":
            default = record
            record = {**default, **high_recall}
            st.caption(f"Đặt mục tiêu recall 80% trên tập validation. Trên tập test, bắt thêm "
                       f"{integer(record['tp'] - default['tp'])} ca gian lận và có thêm "
                       f"{integer(record['fp'] - default['fp'])} cảnh báo nhầm so với mặc định.")
        st.caption(f"Ngưỡng cảnh báo Random Forest trên tập test: {metric_score(record['threshold'], 5)}.")
    metric_grid([
        ("F1 Random Forest", percent(record.get("f1")), "Kết hợp Precision và Recall", "accent"),
        ("Precision", percent(record.get("precision")), "Cảnh báo đúng / cảnh báo", ""),
        ("Recall", percent(record.get("recall")), "Ca bắt được / ca gian lận", ""),
        ("Average Precision", metric_score(record.get("average_precision")), "Chất lượng xếp hạng PR", ""),
    ])
    with st.container(border=True):
        section("So sánh phương pháp", "Cùng tập test, giữ ngưỡng đã chọn trên validation.")
        methods = dict((comparison or report).get("metrics", {}))
        if high_recall:
            methods["random_forest"] = record
        if not methods and live:
            methods = {
                name: {key: live[f"{name}.{key}"] for key in ("precision", "recall", "f1", "average_precision")
                       if f"{name}.{key}" in live}
                for name in METHODS if f"{name}.f1" in live
            }
        ordered = sorted(methods.items(), key=lambda item: item[1].get("f1", 0), reverse=True)
        if ordered:
            display = pd.DataFrame(
                [{"Phương pháp": METHODS.get(name, name), "Precision": percent(values.get("precision")),
                  "Recall": percent(values.get("recall")), "F1": percent(values.get("f1")),
                  "Average Precision": metric_score(values.get("average_precision"))}
                 for name, values in ordered]
            )
            st.dataframe(display, hide_index=True, use_container_width=True, height=min(350, 37 + len(display) * 35))
    if source == "ecommerce":
        ecommerce_history_results()
    with st.container(border=True):
        section("Kết quả phân loại Random Forest", "Số đếm trên tập test")
        rows = [(name, record.get(key)) for name, key in
                [("Bắt đúng", "tp"), ("Cảnh báo nhầm", "fp"), ("Bỏ sót", "fn"), ("Bình thường đúng", "tn")]]
        for column, (name, value) in zip(st.columns(4), rows):
            column.metric(name, integer(value) if value is not None else "—")
        sample = (comparison or report).get("counts", {}).get("test")
        if sample:
            st.caption(f"Tập test có {integer(sample['transactions'])} giao dịch và {integer(sample['fraud'])} ca gian lận.")
        if (comparison or report).get("feature_profile") == "paysim_pre":
            st.caption("PaySim sử dụng loại, số tiền và số dư có sẵn trước giao dịch.")


def api_call(path, action=False, payload=None):
    try:
        if action:
            headers = {"X-API-Key": API_KEY} if API_KEY else {}
            response = requests.post(f"{API_URL}/{path}", headers=headers, json=payload, timeout=(3, 22))
        else:
            response = requests.get(f"{API_URL}/{path}", timeout=3)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        if exc.response.status_code == 401:
            st.warning("API Key không hợp lệ.")
        elif exc.response.status_code == 429:
            st.warning("Dịch vụ đang nhận nhiều yêu cầu. Thử lại sau.")
        else:
            st.warning("Dịch vụ API đang tạm thời gián đoạn.")
    except (requests.RequestException, ValueError):
        st.warning("Chưa kết nối được dịch vụ API.")
    return {}


@st.fragment(run_every=3)
def upload_results(batch_id, expected):
    started = st.session_state.get("upload_started", 0)
    results = st.session_state["upload_results"]
    if results is None or (len(results) < expected and monotonic() - started < 120):
        try:
            results = query(f"""
                SELECT t.id, t.replay_sequence AS file_row, t.type, t.amount, t."isFraud" AS supplied_label,
                       t.is_fraud_detected AS alert, {reason_column()} AS reason,
                       {optional_column('model_score', 'double precision')} AS score
                FROM shop.transactions t WHERE t.replay_id = :batch
                ORDER BY t.replay_sequence
            """, batch=batch_id)
            st.session_state["upload_results"] = results
        except SQLAlchemyError:
            st.info("Đang chờ PostgreSQL để đọc tiến độ.")
            return
    st.caption(f"Mã lô {batch_id}")
    st.progress(min(len(results) / expected, 1.0), text=f"Đã lưu {integer(len(results))}/{integer(expected)} giao dịch")
    if len(results) == expected:
        st.success("Kiểm tra xong lô giao dịch.")
    elif monotonic() - started >= 120:
        st.warning("Lô chưa đủ kết quả. Bạn có thể gửi lại cùng file hoặc tiếp tục kiểm tra tiến độ.")
        if st.button("Kiểm tra lại tiến độ"):
            st.session_state["upload_started"] = monotonic()
            st.rerun()
    if results.empty:
        return
    st.caption(f"{integer(int(results.alert.sum()))} cảnh báo · "
               f"{integer(int(results.score.notna().sum()))}/{integer(len(results))} giao dịch có điểm Random Forest")
    if results.score.isna().any():
        st.caption("Dòng có điểm trống được xử lý theo luật dự phòng.")
    display = pd.DataFrame({"STT trong CSV": results.file_row, "Mã GD": results.id,
                            "Loại": results.type, "Số tiền": results.amount,
                            "Nhãn nộp kèm": results.supplied_label.map({0: "Bình thường", 1: "Gian lận"}).fillna("—"),
                            "Cảnh báo": results.alert.map({0: "Không", 1: "Có"}),
                            "Điểm Random Forest": results.score.map(percent),
                            "Lý do": results.reason.map(REASONS)})
    st.download_button("Tải CSV kết quả", display.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"ket-qua-{batch_id}.csv", mime="text/csv")
    if st.checkbox("Chỉ hiện giao dịch có cảnh báo", key=f"upload-alerts-{batch_id}"):
        display = display.loc[display["Cảnh báo"] == "Có"]
    if display.empty:
        st.info("Chưa có giao dịch cảnh báo trong lô này.")
        return
    pages = (len(display) + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.selectbox("Trang kết quả", list(range(1, pages + 1)), key=f"upload-page-{batch_id}")
    selected = case_picker(display.iloc[(page - 1) * PAGE_SIZE:page * PAGE_SIZE], "Chọn mã giao dịch đã kiểm tra")
    if selected is not None and st.button("Mở hồ sơ đã chọn", on_click=open_transaction, args=("paysim", int(selected))):
        st.rerun()


def check_upload():
    header("Kiểm tra giao dịch từ CSV", "Chấm điểm giao dịch chuyển khoản và rút tiền theo định dạng PaySim.")
    st.download_button("Tải file mẫu PaySim", SAMPLE_CSV.encode("utf-8"), file_name="giao-dich-paysim.csv",
                       mime="text/csv")
    uploaded = st.file_uploader("Tải CSV giao dịch", type=["csv"],
                                help=f"CSV UTF-8, tối đa {MAX_UPLOAD_ROWS} dòng và 1 MB. Cột isFraud là tùy chọn.")
    if uploaded is None:
        return
    try:
        rows, errors = parse_csv(uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    if errors:
        st.error(f"File có {integer(len(errors))} dòng lỗi. Sửa và tải lại file để gửi toàn bộ lô.")
        st.table(pd.DataFrame(errors[:20], columns=["Dòng CSV", "Lỗi"]))
        return
    st.success(f"File hợp lệ · {integer(len(rows))} giao dịch")
    with st.expander("Xem trước tối đa 10 giao dịch"):
        st.table(pd.DataFrame([{"Loại": TYPES[row["type"]], "Số tiền": decimal(row["amount"]),
                                "Gửi": masked(row["nameOrig"]), "Nhận": masked(row["nameDest"])} for row in rows[:10]]))
    batch_id = upload_batch_id(rows)
    if st.button("Kiểm tra giao dịch", type="primary"):
        st.session_state.update(upload_batch=batch_id, upload_started=monotonic(), upload_results=None)
        with st.spinner("Đang gửi lô giao dịch đến Kafka…"):
            accepted = api_call("transaction-batches", action=True, payload={"rows": rows})
        if accepted.get("batch_id") == batch_id and accepted.get("accepted") == len(rows):
            st.caption("Kafka đã nhận lô. Gửi lại cùng nội dung sẽ dùng chung mã lô.")
        else:
            st.warning("Chưa xác nhận Kafka nhận đủ lô. Bạn có thể bấm Kiểm tra giao dịch để gửi lại an toàn.")
    if st.session_state.get("upload_batch") == batch_id:
        upload_results(batch_id, len(rows))


@st.cache_data(ttl=10, show_spinner=False)
def blacklist_count():
    host = os.getenv("REDIS_HOST")
    if not host:
        return None
    try:
        with redis.Redis(host=host, port=int(os.getenv("REDIS_PORT", "6379")),
                         password=os.getenv("REDIS_PASSWORD") or None,
                         socket_connect_timeout=2, socket_timeout=2) as client:
            return client.scard("fraud:blacklist")
    except redis.RedisError:
        return None


@st.fragment(run_every=3)
def demo_delivery():
    if not (tracking := st.session_state.get("demo_tracking")):
        return
    tracking_id, started = tracking
    found = st.session_state.get("demo_result")
    if found is None and monotonic() - started < 120:
        try:
            stored = query("SELECT id, is_fraud_detected AS alert FROM shop.transactions "
                           "WHERE delivery_id = :tracking_id", tracking_id=tracking_id)
            if not stored.empty:
                found = int(stored.iloc[0].id), bool(stored.iloc[0].alert)
                st.session_state["demo_result"] = found
        except SQLAlchemyError:
            st.caption("Đang chờ kết nối PostgreSQL để đối chiếu mẫu.")
    st.caption(f"Mã theo dõi Kafka · {tracking_id[:12]}")
    if found:
        transaction_id, alert = found
        st.success(f"Đã xử lý #{transaction_id} · " + ("Có cảnh báo" if alert else "Không có cảnh báo"))
        if st.button("Mở hồ sơ vừa gửi", on_click=go_to_reviews if alert else open_transaction,
                     args=("api", transaction_id), use_container_width=True):
            st.rerun()
    elif monotonic() - started >= 120:
        st.warning("Kafka đã nhận mẫu. Sau 2 phút vẫn chưa thấy kết quả trong PostgreSQL.")
        if st.button("Kiểm tra lại mẫu này"):
            st.session_state["demo_tracking"] = tracking_id, monotonic()
            st.rerun()
    else:
        st.info("Kafka đã nhận mẫu · Đang chờ Spark xử lý.")


def demo():
    header("Trình diễn", "Gửi một giao dịch thử, tìm cảnh báo hệ thống tạo ra và ghi lại kết luận.")
    left, right = st.columns([1.08, 1], gap="medium")
    with left:
        with st.container(border=True):
            section("Gửi giao dịch mẫu", "Mô phỏng một giao dịch chuyển toàn bộ số dư.")
            if st.button("Gửi giao dịch mẫu", type="primary", use_container_width=True):
                outcome = api_call("demo-transaction", action=True)
                token = outcome.get("tracking_id", "")
                if re.fullmatch(r"[0-9a-f]{64}", token):
                    st.session_state.update(demo_tracking=(token, monotonic()), demo_result=None)
            demo_delivery()
            st.button("Mở cảnh báo đang chờ từ API", use_container_width=True, on_click=go_to_reviews,
                      kwargs={"source": "api"})
            st.button("Xem mọi giao dịch API", use_container_width=True, on_click=go_to_transactions, kwargs={"source": "api"})
        with st.container(border=True):
            section("Điều khiển lượt phát lại", "Áp dụng cho các lượt phát đang dùng Redis của hệ thống.")
            a, b = st.columns(2)
            pause = a.button("Tạm dừng", use_container_width=True)
            resume = b.button("Tiếp tục", use_container_width=True)
            if pause:
                api_call("producer/pause", action=True)
            if resume:
                api_call("producer/resume", action=True)
            state = api_call("producer/status")
            status = state.get("status")
            labels = {"running": "Đang phát giao dịch", "paused": "Đã tạm dừng",
                      "idle": "Đang chờ lượt phát lại mới"}
            if status in labels:
                st.markdown(f'<span class="run-state {status}">{labels[status]}</span>', unsafe_allow_html=True)
                if status == "paused" and not state.get("active_replays"):
                    st.caption("Lượt phát mới sẽ chờ nút Tiếp tục.")
            listed = blacklist_count()
            if listed is not None:
                st.caption(f"Sổ đen Redis hiện có {integer(listed)} tài khoản.")
    with right:
        with st.container(border=True):
            section("Cách kiểm tra mẫu vừa gửi")
            st.markdown("1. Gửi mẫu và đợi trạng thái **Đã xử lý**.\n"
                        "2. Bấm **Mở hồ sơ vừa gửi** để xem điểm và lý do cảnh báo.\n"
                        "3. Nếu có cảnh báo, chọn kết luận, ghi bằng chứng và bấm **Lưu kết luận**.")
            st.button("Mở theo dõi mô hình", on_click=st.session_state.update,
                      args=({"dashboard_page": "Theo dõi mô hình"},), use_container_width=True)
            st.button("Mở kết quả mô hình", on_click=st.session_state.update,
                      args=({"dashboard_page": "Kết quả mô hình"},), use_container_width=True)
            st.button("So sánh 3 mô hình Checkout", on_click=st.session_state.update,
                      args=({"dashboard_page": "Kết quả mô hình", "evaluation_source": CHECKOUT_SOURCE},),
                      use_container_width=True)
        proof = load_report("lakehouse_verification")
        if {"transactions", "alerts"} <= proof.keys():
            with st.container(border=True):
                section("Kiểm chứng ghi kép đã lưu")
                a, b = st.columns(2)
                a.metric("Giao dịch khớp", integer(proof["transactions"]))
                b.metric("Cảnh báo khớp", integer(proof["alerts"]))
                st.caption(f"Đối chiếu PostgreSQL với Delta Lake · Lượt phát {proof.get('replay_id', 'chưa ghi nhận')}.")


if "dashboard_page" not in st.session_state and st.query_params.get("view") == "checkout":
    st.session_state.update(dashboard_page="Kết quả mô hình", evaluation_source=CHECKOUT_SOURCE)

with st.sidebar:
    st.markdown('<div class="side-brand"><span class="side-mark" aria-hidden="true"></span>'
                '<div><b>Giám sát giao dịch</b><small>Phát hiện gian lận</small></div></div>',
                unsafe_allow_html=True)
    page = st.radio("Điều hướng", ["Tổng quan", "Giao dịch", "Kiểm tra từ CSV", "Duyệt cảnh báo", "Kết quả mô hình",
                                   "Theo dõi mô hình", "Trình diễn"],
                    key="dashboard_page", label_visibility="collapsed")
    st.markdown('<div class="side-meta"><strong>Đồ án tốt nghiệp</strong><span>Phạm Công Nguyên</span></div>',
                unsafe_allow_html=True)

try:
    {"Tổng quan": overview, "Giao dịch": transactions, "Kiểm tra từ CSV": check_upload, "Duyệt cảnh báo": review_queue,
     "Kết quả mô hình": model_results, "Theo dõi mô hình": monitor_models, "Trình diễn": demo}[page]()
except SQLAlchemyError:
    st.warning("Chưa đọc được dữ liệu từ PostgreSQL. Nếu vừa khởi động bản demo, hãy chờ dịch vụ sẵn sàng rồi thử lại.")
    retry, reports = st.columns(2)
    retry.button("Thử kết nối lại", use_container_width=True)
    reports.button("Xem kết quả mô hình", on_click=st.session_state.update,
                   args=({"dashboard_page": "Kết quả mô hình"},), use_container_width=True)
