import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =========================
# Config
# =========================
DATA_DIR = Path(__file__).parent
QUARTERS = ["Q1_2024", "Q2_2024", "Q1_2025", "Q2_2025", "Q1_2026"]
Q_LABEL = {
    "Q1_2024": "24Q1",
    "Q2_2024": "24Q2",
    "Q1_2025": "25Q1",
    "Q2_2025": "25Q2",
    "Q1_2026": "26Q1",
}
Q_ORDER = ["24Q1", "24Q2", "25Q1", "25Q2", "26Q1"]

LEVEL_SUFFIX = {
    "brand": "Brand_Learnings_withText.csv",
    "brand_subcategory": "Brand_SubCategory_Learnings_withText.csv",
    "brand_subcategory_pattern": "Brand_SubCategory_Pattern_Learnings_withText.csv",
}
LEVEL_KEYS = {
    "brand": ["Brand"],
    "brand_subcategory": ["Brand", "SubCategory"],
    "brand_subcategory_pattern": ["Brand", "SubCategory", "Pattern"],
}
LEVEL_LABELS = {
    "brand": "Brand",
    "brand_subcategory": "Brand_SubCategory",
    "brand_subcategory_pattern": "Brand_SubCategory_Pattern",
}

SKIP_OM = {"", "discontinued", "nan", "none", "null"}

DISPLAY_NAMES = {
    "pos_revenue": "POS销售",
    "fcst_amount": "Forecast",
    "attainment": "达成率",
    "ads_cost_total": "广告花费",
    "marketing_cost_vs_pos_ratio": "营销强度",
    "sp_roas": "SP ROAS",
    "sd_roas": "SD ROAS",
    "sb_roas": "SB ROAS",
    "sbv_roas": "SBV ROAS",
    "sp_ads_cost_share": "SP占比",
    "sd_ads_cost_share": "SD占比",
    "sb_ads_cost_share": "SB占比",
    "sbv_ads_cost_share": "SBV占比",
    "dsp_ads_cost_share": "DSP占比",
    "bestdeal_cost": "BestDeal费用",
    "coupon_cost": "Coupon费用",
    "pricediscount_cost": "PriceDiscount费用",
    "promo_cost_types_total": "促销费用",
    "sp_cost": "SP花费",
    "sd_cost": "SD花费",
    "sb_cost": "SB花费",
    "sbv_cost": "SBV花费",
    "dsp_cost": "DSP花费",
}

PERCENT_METRICS = {
    "attainment",
    "marketing_cost_vs_pos_ratio",
    "sp_ads_cost_share",
    "sd_ads_cost_share",
    "sb_ads_cost_share",
    "sbv_ads_cost_share",
    "dsp_ads_cost_share",
}

CURRENCY_METRICS = {
    "pos_revenue",
    "fcst_amount",
    "ads_cost_total",
    "bestdeal_cost",
    "coupon_cost",
    "pricediscount_cost",
    "promo_cost_types_total",
    "sp_cost",
    "sd_cost",
    "sb_cost",
    "sbv_cost",
    "dsp_cost",
}

DEFAULT_OVERVIEW_METRICS = [
    "pos_revenue",
    "attainment",
    "ads_cost_total",
    "marketing_cost_vs_pos_ratio",
]

MIX_METRICS = [
    "sp_ads_cost_share",
    "sd_ads_cost_share",
    "sb_ads_cost_share",
    "sbv_ads_cost_share",
    "dsp_ads_cost_share",
]

AD_COST_METRICS = [
    "sp_cost",
    "sd_cost",
    "sb_cost",
    "sbv_cost",
    "dsp_cost",
]

PROMO_COST_METRICS = [
    "coupon_cost",
    "pricediscount_cost",
    "bestdeal_cost",
]

DETAIL_COLUMNS = [
    "Quarter",
    "Brand",
    "SubCategory",
    "Pattern",
    "Division",
    "OM",
    "CM",
    "pos_revenue",
    "fcst_amount",
    "attainment",
    "ads_cost_total",
    "marketing_cost_vs_pos_ratio",
    "sp_roas",
    "sd_roas",
    "sb_roas",
    "sbv_roas",
    "sp_ads_cost_share",
    "sd_ads_cost_share",
    "sb_ads_cost_share",
    "sbv_ads_cost_share",
    "dsp_ads_cost_share",
    "bestdeal_cost",
    "coupon_cost",
    "pricediscount_cost",
    "promo_cost_types_total",
    "top_ads_channel",
    "top_promo_type",
    "tag_attainment",
    "tag_marketing_intensity",
    "tag_ads_mix",
]

# =========================
# Helpers
# =========================
def fmt_value(value, metric: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    if metric in CURRENCY_METRICS:
        return f"${value:,.0f}"
    if metric in PERCENT_METRICS:
        return f"{value:.2%}"
    return f"{value:,.2f}"


def fmt_delta_pp(current_value, compare_value) -> Optional[str]:
    if current_value is None or compare_value is None:
        return None
    if pd.isna(current_value) or pd.isna(compare_value):
        return None
    diff = current_value - compare_value
    return f"{diff:+.2%}"


def fmt_delta_ratio(current_value, compare_value) -> Optional[str]:
    if current_value is None or compare_value is None:
        return None
    if pd.isna(current_value) or pd.isna(compare_value):
        return None
    if compare_value == 0:
        return None
    diff_ratio = (current_value - compare_value) / compare_value
    return f"{diff_ratio:+.1%}"


def aggregate_metric(df: pd.DataFrame, metric: str):
    if metric not in df.columns or df.empty:
        return None
    if metric == "attainment":
        return df[metric].mean()
    return df[metric].sum()


def get_quarter_options(df: pd.DataFrame) -> List[str]:
    return [q for q in Q_ORDER if q in df["Quarter"].astype(str).unique()]


def split_current_compare(df: pd.DataFrame, current_q: Optional[str], compare_q: Optional[str]):
    current_df = df[df["Quarter"].astype(str) == current_q].copy() if current_q else df.head(0).copy()
    compare_df = df[df["Quarter"].astype(str) == compare_q].copy() if compare_q else df.head(0).copy()
    return current_df, compare_df


def discover_files(data_dir: Path) -> Dict[Tuple[str, str], Path]:
    found = {}
    for q in QUARTERS:
        for lvl, suffix in LEVEL_SUFFIX.items():
            path = data_dir / f"{q}_{suffix}"
            if path.exists():
                found[(q, lvl)] = path
    return found


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("")


def normalize_text(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def clean_pipe_set(series: pd.Series, skip_values: Optional[set] = None) -> str:
    skip_values = {str(x).strip().lower() for x in (skip_values or set())}
    vals = set()

    for raw in series.dropna():
        raw = normalize_text(raw)
        if not raw:
            continue
        for part in raw.replace(",", "|").split("|"):
            part = normalize_text(part)
            if not part:
                continue
            if part.lower() in skip_values:
                continue
            vals.add(part)

    return "|".join(sorted(vals))


def split_pipe_values(series: pd.Series, skip_values: Optional[set] = None) -> List[str]:
    skip_values = {str(x).strip().lower() for x in (skip_values or set())}
    vals = set()

    for raw in series.dropna():
        raw = normalize_text(raw)
        if not raw:
            continue
        for part in raw.replace(",", "|").split("|"):
            part = normalize_text(part)
            if not part:
                continue
            if part.lower() in skip_values:
                continue
            vals.add(part)

    return sorted(vals)


def filter_pipe_column(df: pd.DataFrame, col: str, selected_values: List[str]) -> pd.DataFrame:
    if not selected_values or col not in df.columns:
        return df

    selected_set = {normalize_text(x) for x in selected_values if normalize_text(x)}

    def has_any(x):
        parts = {
            normalize_text(p)
            for p in str(x).replace(",", "|").split("|")
            if normalize_text(p)
        }
        return len(parts & selected_set) > 0

    return df[df[col].apply(has_any)]


def standardize_map_columns(df_map: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for c in df_map.columns:
        c_norm = c.strip().lower().replace(" ", "").replace("_", "")
        if c_norm == "brand":
            rename_map[c] = "Brand"
        elif c_norm in {"subcategory", "subcat"}:
            rename_map[c] = "SubCategory"
        elif c_norm == "pattern":
            rename_map[c] = "Pattern"
        elif c_norm == "division":
            rename_map[c] = "division"
        elif c_norm == "om":
            rename_map[c] = "om"
        elif c_norm == "cm":
            rename_map[c] = "cm"
        elif c_norm in {"asin", "childasin"}:
            rename_map[c] = "ASIN"
        elif c_norm in {"parentasin", "parent"}:
            rename_map[c] = "ParentASIN"
    return df_map.rename(columns=rename_map)


def get_level_key_cols(level: str) -> List[str]:
    return LEVEL_KEYS.get(level, [])


def add_display_label(df: pd.DataFrame, level: str) -> pd.DataFrame:
    out = df.copy()
    if level == "brand":
        out["display_label"] = out["Brand"].astype(str)
    elif level == "brand_subcategory":
        out["display_label"] = out["Brand"].astype(str) + " | " + out["SubCategory"].astype(str)
    elif level == "brand_subcategory_pattern":
        out["display_label"] = (
            out["Brand"].astype(str)
            + " | "
            + out["SubCategory"].astype(str)
            + " | "
            + out["Pattern"].astype(str)
        )
    else:
        out["display_label"] = ""
    return out


def build_om_cm_tables(data_dir: Path):
    fpath = data_dir / "AMZ_OM_CM_MAP.csv"

    empty_bp = pd.DataFrame(columns=["Brand", "SubCategory", "Pattern", "om", "cm", "division"])
    empty_bsc = pd.DataFrame(columns=["Brand", "SubCategory", "om", "cm", "division"])
    empty_brand = pd.DataFrame(columns=["Brand", "om", "cm", "division"])

    if not fpath.exists():
        return empty_bp, empty_bsc, empty_brand

    df_map = load_csv(fpath).copy()
    df_map = standardize_map_columns(df_map)

    required_cols = ["Brand", "SubCategory", "Pattern", "om", "cm", "division"]
    missing = [c for c in required_cols if c not in df_map.columns]
    if missing:
        st.warning(f"AMZ_OM_CM_MAP.csv 缺少字段: {missing}，因此无法构建 OM/CM 映射")
        return empty_bp, empty_bsc, empty_brand

    for c in required_cols:
        df_map[c] = df_map[c].apply(normalize_text)

    df_base = df_map[
        (df_map["Brand"] != "") &
        (df_map["SubCategory"] != "") &
        (df_map["Pattern"] != "")
    ].copy()

    if df_base.empty:
        return empty_bp, empty_bsc, empty_brand

    bp_map = (
        df_base.groupby(["Brand", "SubCategory", "Pattern"], sort=False, dropna=False)
        .agg(
            om=("om", lambda s: clean_pipe_set(s, SKIP_OM)),
            cm=("cm", lambda s: clean_pipe_set(s, SKIP_OM)),
            division=("division", lambda s: clean_pipe_set(s)),
        )
        .reset_index()
    )

    bsc_map = (
        df_base.groupby(["Brand", "SubCategory"], sort=False, dropna=False)
        .agg(
            om=("om", lambda s: clean_pipe_set(s, SKIP_OM)),
            cm=("cm", lambda s: clean_pipe_set(s, SKIP_OM)),
            division=("division", lambda s: clean_pipe_set(s)),
        )
        .reset_index()
    )

    brand_map = (
        df_base.groupby(["Brand"], sort=False, dropna=False)
        .agg(
            om=("om", lambda s: clean_pipe_set(s, SKIP_OM)),
            cm=("cm", lambda s: clean_pipe_set(s, SKIP_OM)),
            division=("division", lambda s: clean_pipe_set(s)),
        )
        .reset_index()
    )

    return bp_map, bsc_map, brand_map


@st.cache_data(show_spinner=False)
def build_level_df(data_dir_str: str, level: str) -> pd.DataFrame:
    data_dir = Path(data_dir_str)
    files = discover_files(data_dir)

    bp_map, bsc_map, brand_map = build_om_cm_tables(data_dir)

    frames = []
    for q in QUARTERS:
        key = (q, level)
        if key not in files:
            continue
        df = load_csv(files[key]).copy()
        df["Quarter"] = Q_LABEL[q]
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    long_df = pd.concat(frames, ignore_index=True)

    if level == "brand_subcategory_pattern" and not bp_map.empty:
        if set(["Brand", "SubCategory", "Pattern"]).issubset(long_df.columns):
            long_df = long_df.merge(
                bp_map[["Brand", "SubCategory", "Pattern", "om", "cm", "division"]],
                on=["Brand", "SubCategory", "Pattern"],
                how="left",
            )
    elif level == "brand_subcategory" and not bsc_map.empty:
        if set(["Brand", "SubCategory"]).issubset(long_df.columns):
            long_df = long_df.merge(
                bsc_map[["Brand", "SubCategory", "om", "cm", "division"]],
                on=["Brand", "SubCategory"],
                how="left",
            )
    elif level == "brand" and not brand_map.empty:
        if "Brand" in long_df.columns:
            long_df = long_df.merge(
                brand_map[["Brand", "om", "cm", "division"]],
                on=["Brand"],
                how="left",
            )

    long_df = long_df.fillna("")
    long_df = long_df.rename(columns={"om": "OM", "cm": "CM", "division": "Division"})

    numeric_candidates = set(
        DEFAULT_OVERVIEW_METRICS
        + MIX_METRICS
        + AD_COST_METRICS
        + PROMO_COST_METRICS
        + [
            "sd_roas",
            "sb_roas",
            "sbv_roas",
            "bestdeal_cost",
            "coupon_cost",
            "pricediscount_cost",
            "promo_cost_types_total",
        ]
    )
    numeric_candidates |= {c for c in long_df.columns if c.endswith("_roas") or c.endswith("_share") or c.endswith("_cost")}
    numeric_candidates |= {"pos_revenue", "fcst_amount", "attainment", "marketing_cost_vs_pos_ratio"}

    for col in numeric_candidates:
        if col in long_df.columns:
            long_df[col] = pd.to_numeric(long_df[col], errors="coerce")

    quarter_cat = pd.CategoricalDtype(categories=Q_ORDER, ordered=True)
    long_df["Quarter"] = long_df["Quarter"].astype(quarter_cat)

    return long_df


def apply_filters(df: pd.DataFrame, level: str) -> pd.DataFrame:
    out = df.copy()
    st.sidebar.header("筛选")

    if "Brand" in out.columns:
        brand_options = sorted([x for x in out["Brand"].dropna().unique().tolist() if str(x).strip()])
        selected_brands = st.sidebar.multiselect(
            "Brand",
            brand_options,
            placeholder="搜索并选择 Brand",
        )
        if selected_brands:
            out = out[out["Brand"].isin(selected_brands)]

    if level in {"brand_subcategory", "brand_subcategory_pattern"} and "SubCategory" in out.columns:
        subcat_options = sorted([x for x in out["SubCategory"].dropna().unique().tolist() if str(x).strip()])
        selected_subcats = st.sidebar.multiselect(
            "SubCategory",
            subcat_options,
            placeholder="搜索并选择 SubCategory",
        )
        if selected_subcats:
            out = out[out["SubCategory"].isin(selected_subcats)]

    if level == "brand_subcategory_pattern" and "Pattern" in out.columns:
        pattern_options = sorted([x for x in out["Pattern"].dropna().unique().tolist() if str(x).strip()])
        selected_patterns = st.sidebar.multiselect(
            "Pattern",
            pattern_options,
            placeholder="搜索并选择 Pattern",
        )
        if selected_patterns:
            out = out[out["Pattern"].isin(selected_patterns)]

    if "Division" in out.columns:
        division_options = split_pipe_values(out["Division"])
        selected_divisions = st.sidebar.multiselect(
            "Division",
            division_options,
            placeholder="搜索并选择 Division",
        )
        if selected_divisions:
            out = filter_pipe_column(out, "Division", selected_divisions)

    if "OM" in out.columns:
        om_options = split_pipe_values(out["OM"], skip_values=SKIP_OM)
        selected_oms = st.sidebar.multiselect(
            "OM",
            om_options,
            placeholder="搜索并选择 OM",
        )
        if selected_oms:
            out = filter_pipe_column(out, "OM", selected_oms)

    if "CM" in out.columns:
        cm_options = split_pipe_values(out["CM"], skip_values=SKIP_OM)
        selected_cms = st.sidebar.multiselect(
            "CM",
            cm_options,
            placeholder="搜索并选择 CM",
        )
        if selected_cms:
            out = filter_pipe_column(out, "CM", selected_cms)

    return out


def render_custom_styles():
    st.markdown("""
    <style>
    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1rem;
        max-width: 96%;
    }

    .dashboard-title {
        background: #16385c;
        color: #ffffff;
        font-size: 30px;
        font-weight: 700;
        padding: 16px 20px;
        border-radius: 0px;
        margin-bottom: 0px;
    }

    .dashboard-subtitle {
        color: #7a7a7a;
        font-size: 14px;
        padding: 10px 2px 16px 2px;
    }

    .filter-head {
        background: #2f618f;
        color: white;
        text-align: center;
        font-weight: 700;
        padding: 8px 10px;
        margin-bottom: 0px;
    }

    .stSelectbox > div > div {
        border-radius: 0px !important;
    }

    div[data-testid="metric-container"] {
        padding: 12px 16px;
        border-radius: 0px;
        min-height: 120px;
        box-shadow: none;
        border: none;
    }

    div[data-testid="metric-container"] label {
        font-size: 16px;
        font-weight: 600;
    }

    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 700;
    }

    div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
        font-size: 14px;
    }
    </style>
    """, unsafe_allow_html=True)


def render_dashboard_header(df: pd.DataFrame):
    quarter_options = get_quarter_options(df)
    if not quarter_options:
        st.warning("没有可用季度")
        return None, None

    default_current = quarter_options[-1]
    default_compare = quarter_options[-2] if len(quarter_options) >= 2 else None

    st.markdown('<div class="dashboard-title">营销分析看板 · Brand Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-subtitle">数据来源：计算层-Brand · 季度筛选通过下方下拉框控制 · 同比/环比公式自动计算</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="filter-head">当前季度</div>', unsafe_allow_html=True)
        current_q = st.selectbox(
            "当前季度",
            options=quarter_options,
            index=quarter_options.index(default_current),
            label_visibility="collapsed",
            key="current_quarter_top",
        )

    with c2:
        st.markdown('<div class="filter-head">对比季度</div>', unsafe_allow_html=True)
        compare_options = ["无对比"] + [q for q in quarter_options if q != current_q]
        compare_default_idx = compare_options.index(default_compare) if default_compare in compare_options else 0

        compare_q_raw = st.selectbox(
            "对比季度",
            options=compare_options,
            index=compare_default_idx,
            label_visibility="collapsed",
            key="compare_quarter_top",
        )
        compare_q = None if compare_q_raw == "无对比" else compare_q_raw

    return current_q, compare_q


def calc_attainment_80_brand_count(df: pd.DataFrame) -> Optional[int]:
    if df.empty or "Brand" not in df.columns or "attainment" not in df.columns:
        return None
    tmp = df.groupby("Brand", observed=False)["attainment"].mean()
    return int(tmp.ge(0.8).sum())


def render_kpis(current_df: pd.DataFrame, compare_df: pd.DataFrame, current_q: str, compare_q: Optional[str]):
    k1, k2, k3, k4 = st.columns(4)

    current_pos = aggregate_metric(current_df, "pos_revenue")
    compare_pos = aggregate_metric(compare_df, "pos_revenue") if compare_q else None
    k1.metric(
        "总POS销售",
        fmt_value(current_pos, "pos_revenue"),
        delta=fmt_delta_ratio(current_pos, compare_pos),
        help=f"当前季度: {current_q}" + (f" | 对比季度: {compare_q} = {fmt_value(compare_pos, 'pos_revenue')}" if compare_q and compare_pos is not None else "")
    )

    current_ads = aggregate_metric(current_df, "ads_cost_total")
    compare_ads = aggregate_metric(compare_df, "ads_cost_total") if compare_q else None
    k2.metric(
        "总广告花费",
        fmt_value(current_ads, "ads_cost_total"),
        delta=fmt_delta_ratio(current_ads, compare_ads),
        help=f"当前季度: {current_q}" + (f" | 对比季度: {compare_q} = {fmt_value(compare_ads, 'ads_cost_total')}" if compare_q and compare_ads is not None else "")
    )

    current_cnt = calc_attainment_80_brand_count(current_df)
    compare_cnt = calc_attainment_80_brand_count(compare_df) if compare_q else None
    cnt_delta = None if compare_cnt is None else f"{current_cnt - compare_cnt:+d}"
    k3.metric(
        "达成80%品牌数",
        "—" if current_cnt is None else f"{current_cnt}",
        delta=cnt_delta,
        help=f"当前季度: {current_q}" + (f" | 对比季度: {compare_q} = {compare_cnt}" if compare_q and compare_cnt is not None else "")
    )

    current_mkt = aggregate_metric(current_df, "marketing_cost_vs_pos_ratio")
    compare_mkt = aggregate_metric(compare_df, "marketing_cost_vs_pos_ratio") if compare_q else None
    k4.metric(
        "营销强度均值",
        fmt_value(current_mkt, "marketing_cost_vs_pos_ratio"),
        delta=fmt_delta_pp(current_mkt, compare_mkt),
        help=f"当前季度: {current_q}" + (f" | 对比季度: {compare_q} = {fmt_value(compare_mkt, 'marketing_cost_vs_pos_ratio')}" if compare_q and compare_mkt is not None else "")
    )


# =========================
# Overview helpers
# =========================
def aggregate_for_topn(df: pd.DataFrame, level: str, metric: str) -> pd.DataFrame:
    key_cols = [c for c in get_level_key_cols(level) if c in df.columns]
    if df.empty or not key_cols or metric not in df.columns:
        return pd.DataFrame()

    work = df.copy()

    if metric == "attainment":
        agg = (
            work.groupby(key_cols, observed=False, as_index=False)[metric]
            .mean()
            .dropna(subset=[metric])
            .rename(columns={metric: "value"})
        )
    else:
        agg = (
            work.groupby(key_cols, observed=False, as_index=False)[metric]
            .sum()
            .dropna(subset=[metric])
            .rename(columns={metric: "value"})
        )

    agg = add_display_label(agg, level)
    return agg.sort_values("value", ascending=False)


def render_single_top15_and_drill(
    df_quarter: pd.DataFrame,
    level: str,
    quarter_label: str,
    metric: str,
    side_key: str,
):
    if df_quarter.empty:
        st.info(f"{quarter_label} 当前筛选下没有数据")
        return df_quarter.head(0).copy(), pd.DataFrame()

    topn_full = aggregate_for_topn(df_quarter, level, metric)
    topn = topn_full.head(15).copy()

    if topn.empty or "display_label" not in topn.columns:
        st.info(f"{quarter_label} 当前筛选下没有 Top15 数据")
        return df_quarter.head(0).copy(), pd.DataFrame()

    selected_label = None

    bar = px.bar(
        topn,
        x="value",
        y="display_label",
        orientation="h",
        title=f"{quarter_label} Top 15 · {DISPLAY_NAMES.get(metric, metric)}",
    )
    bar.update_layout(yaxis={"categoryorder": "total ascending"})

    event = st.plotly_chart(
        bar,
        use_container_width=True,
        key=f"top15_{side_key}_{level}_{quarter_label}_{metric}",
        on_select="rerun",
        selection_mode="points",
    )

    if event:
        points = event.get("selection", {}).get("points", [])
        if points:
            point = points[0]
            if "y" in point and point["y"] is not None:
                selected_label = str(point["y"])

    drill_df = add_display_label(df_quarter.copy(), level)
    if selected_label:
        drill_df = drill_df[drill_df["display_label"] == selected_label]
        st.caption(f"{quarter_label} 联动对象：{selected_label}")
    else:
        st.caption(f"{quarter_label} 联动对象：全部当前筛选范围")

    return drill_df, topn


def render_cost_breakdown(df: pd.DataFrame, metrics: List[str], title: str):
    available = [m for m in metrics if m in df.columns]
    if not available:
        st.info(f"{title} 无可展示字段")
        return

    breakdown = df[available].sum().reset_index()
    breakdown.columns = ["metric", "value"]
    breakdown = breakdown[breakdown["value"].notna()].copy()

    if breakdown.empty:
        st.info(f"{title} 当前无数据")
        return

    breakdown["metric"] = breakdown["metric"].map(lambda x: DISPLAY_NAMES.get(x, x))

    fig = px.bar(
        breakdown,
        x="metric",
        y="value",
        title=title,
    )
    st.plotly_chart(fig, use_container_width=True)


def build_compare_table_current_top15(
    current_df: pd.DataFrame,
    compare_df: pd.DataFrame,
    level: str,
    metric: str,
    current_q: str,
    compare_q: Optional[str],
) -> pd.DataFrame:
    if not compare_q:
        return pd.DataFrame()

    key_cols = get_level_key_cols(level)
    if not set(key_cols).issubset(current_df.columns):
        return pd.DataFrame()

    current_agg = aggregate_for_topn(current_df, level, metric).copy()
    compare_agg = aggregate_for_topn(compare_df, level, metric).copy()

    if current_agg.empty:
        return pd.DataFrame()

    current_top15 = current_agg.head(15).copy()

    current_value_col = f"{current_q}_value"
    compare_value_col = f"{compare_q}_value"

    current_top15 = current_top15.rename(columns={"value": current_value_col})
    compare_agg = compare_agg.rename(columns={"value": compare_value_col})

    keep_compare_cols = [c for c in key_cols + [compare_value_col] if c in compare_agg.columns]
    merged = current_top15.merge(compare_agg[keep_compare_cols], on=key_cols, how="left")

    if compare_value_col not in merged.columns:
        merged[compare_value_col] = pd.NA

    merged["status"] = merged[compare_value_col].apply(
        lambda x: "有对比值" if pd.notna(x) else f"{compare_q}无对应值"
    )

    merged["delta"] = merged.apply(
        lambda r: r[current_value_col] - r[compare_value_col]
        if pd.notna(r[compare_value_col]) else pd.NA,
        axis=1
    )

    sort_cols = [current_value_col]
    merged = merged.sort_values(by=sort_cols, ascending=False)

    ordered_cols = ["display_label", current_value_col, compare_value_col, "delta", "status"]
    existing_cols = [c for c in ordered_cols if c in merged.columns]
    return merged[existing_cols]


def render_compare_table(
    current_df: pd.DataFrame,
    compare_df: pd.DataFrame,
    level: str,
    metric: str,
    current_q: str,
    compare_q: Optional[str],
):
    if not compare_q:
        return

    st.markdown("#### Top15 对比表（按当前季度Top15取数）")
    compare_table = build_compare_table_current_top15(
        current_df=current_df,
        compare_df=compare_df,
        level=level,
        metric=metric,
        current_q=current_q,
        compare_q=compare_q,
    )

    if compare_table.empty:
        st.info("当前没有可展示的 Top15 对比表")
        return

    format_cols = {}
    for col in [f"{current_q}_value", f"{compare_q}_value", "delta"]:
        if col in compare_table.columns:
            if metric in PERCENT_METRICS:
                format_cols[col] = "{:.2%}"
            elif metric in CURRENCY_METRICS:
                format_cols[col] = "${:,.0f}"
            else:
                format_cols[col] = "{:,.2f}"

    st.dataframe(
        compare_table.style.format(format_cols, na_rep="—"),
        use_container_width=True,
        height=420,
    )


def render_overview_charts(df: pd.DataFrame, level: str, current_q: str, compare_q: Optional[str]):
    st.subheader("Overview")

    metric_options = [m for m in DEFAULT_OVERVIEW_METRICS if m in df.columns]
    if not metric_options:
        st.info("当前筛选下没有可展示的趋势指标")
        return

    metric = st.selectbox(
        "趋势指标",
        metric_options,
        format_func=lambda x: DISPLAY_NAMES.get(x, x),
        key=f"overview_metric_{level}",
    )

    if metric == "attainment":
        trend = (
            df[["Quarter", metric]]
            .dropna(subset=[metric])
            .groupby("Quarter", observed=False, as_index=False)[metric]
            .mean()
        )
    else:
        trend = (
            df[["Quarter", metric]]
            .dropna(subset=[metric])
            .groupby("Quarter", observed=False, as_index=False)[metric]
            .sum()
        )

    trend["Quarter"] = trend["Quarter"].astype(str)
    trend = trend[trend["Quarter"].isin(Q_ORDER)]

    fig = px.line(
        trend,
        x="Quarter",
        y=metric,
        markers=True,
        title=f"{DISPLAY_NAMES.get(metric, metric)} 趋势",
    )

    marker_qs = [q for q in [current_q, compare_q] if q]
    marker_df = trend[trend["Quarter"].isin(marker_qs)]
    if not marker_df.empty:
        fig.add_trace(go.Scatter(
            x=marker_df["Quarter"],
            y=marker_df[metric],
            mode="markers+text",
            text=marker_df["Quarter"],
            textposition="top center",
            marker=dict(size=11),
            name="Selected"
        ))

    st.plotly_chart(fig, use_container_width=True)

    current_df = df[df["Quarter"].astype(str) == current_q].copy()
    compare_df = df[df["Quarter"].astype(str) == compare_q].copy() if compare_q else df.head(0).copy()

    if current_df.empty:
        st.info("当前季度没有可展示的数据")
        return

    if compare_q:
        left_col, right_col = st.columns(2)

        with left_col:
            st.markdown(f"#### 当前季度 · {current_q}")
            current_drill_df, current_top15 = render_single_top15_and_drill(
                current_df,
                level,
                current_q,
                metric,
                side_key="current",
            )

            render_cost_breakdown(
                current_drill_df,
                AD_COST_METRICS,
                f"{current_q} 广告花费拆分",
            )
            render_cost_breakdown(
                current_drill_df,
                PROMO_COST_METRICS,
                f"{current_q} Promo花费拆分",
            )

        with right_col:
            st.markdown(f"#### 对比季度 · {compare_q}")
            compare_drill_df, compare_top15 = render_single_top15_and_drill(
                compare_df,
                level,
                compare_q,
                metric,
                side_key="compare",
            )

            render_cost_breakdown(
                compare_drill_df,
                AD_COST_METRICS,
                f"{compare_q} 广告花费拆分",
            )
            render_cost_breakdown(
                compare_drill_df,
                PROMO_COST_METRICS,
                f"{compare_q} Promo花费拆分",
            )

        render_compare_table(
            current_df=current_df,
            compare_df=compare_df,
            level=level,
            metric=metric,
            current_q=current_q,
            compare_q=compare_q,
        )

    else:
        st.markdown(f"#### 当前季度 · {current_q}")
        current_drill_df, current_top15 = render_single_top15_and_drill(
            current_df,
            level,
            current_q,
            metric,
            side_key="current_only",
        )

        render_cost_breakdown(
            current_drill_df,
            AD_COST_METRICS,
            f"{current_q} 广告花费拆分",
        )
        render_cost_breakdown(
            current_drill_df,
            PROMO_COST_METRICS,
            f"{current_q} Promo花费拆分",
        )


def render_mix_chart(df: pd.DataFrame, current_q: str):
    available_mix = [m for m in MIX_METRICS if m in df.columns]
    if not available_mix:
        return

    st.subheader("Ads Mix")
    current_df = df[df["Quarter"].astype(str) == current_q].copy()
    if current_df.empty:
        st.info("当前筛选下没有可展示的 mix 数据")
        return

    mix_avg = current_df[available_mix].mean().reset_index()
    mix_avg.columns = ["metric", "value"]
    mix_avg["metric"] = mix_avg["metric"].map(lambda x: DISPLAY_NAMES.get(x, x))

    fig = px.bar(
        mix_avg,
        x="metric",
        y="value",
        title=f"{current_q} 平均广告结构",
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)


def render_quarter_matrix(df: pd.DataFrame, level: str, metric: str):
    st.subheader("Quarter Matrix")

    df2 = add_display_label(df, level)
    if "display_label" not in df2.columns:
        return

    g = df2[["display_label", "Quarter", metric]].dropna(subset=[metric]).copy()

    if metric == "attainment":
        wide = g.pivot_table(index="display_label", columns="Quarter", values=metric, aggfunc="mean")
    else:
        wide = g.pivot_table(index="display_label", columns="Quarter", values=metric, aggfunc="sum")

    wide = wide.reindex(columns=[q for q in Q_ORDER if q in wide.columns])

    if wide.empty:
        st.info("当前筛选下没有可展示的季度矩阵")
        return

    fmt_map = {}
    for c in wide.columns:
        if metric in PERCENT_METRICS:
            fmt_map[c] = "{:.2%}"
        elif metric in CURRENCY_METRICS:
            fmt_map[c] = "${:,.0f}"
        else:
            fmt_map[c] = "{:,.2f}"

    st.dataframe(
        wide.style.format(fmt_map),
        use_container_width=True,
        height=520,
    )


def render_detail_table(df: pd.DataFrame):
    st.subheader("Detail Table")
    cols = [c for c in DETAIL_COLUMNS if c in df.columns]
    if not cols:
        st.info("没有可展示的明细字段")
        return
    detail = df[cols].copy()
    detail["Quarter"] = detail["Quarter"].astype(str)
    st.dataframe(detail, use_container_width=True, height=560)


def render_page(level: str, data_dir: Path):
    df = build_level_df(str(data_dir), level)
    if df.empty:
        st.warning(f"{level} 没有加载到数据")
        return

    filtered = apply_filters(df, level)
    if filtered.empty:
        st.warning("当前筛选下没有数据")
        return

    render_custom_styles()
    current_q, compare_q = render_dashboard_header(filtered)
    if not current_q:
        return

    current_df, compare_df = split_current_compare(filtered, current_q, compare_q)

    if current_df.empty:
        st.warning("当前季度筛选后没有数据")
        return

    st.caption(
        f"当前季度: {current_q}"
        + (f" · 对比季度: {compare_q}" if compare_q else " · 无对比")
        + f" · 当前筛选总行数: {len(filtered):,}"
    )

    render_kpis(current_df, compare_df, current_q, compare_q)

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Mix", "Quarter Matrix", "Detail"])

    with tab1:
        render_overview_charts(filtered, level, current_q, compare_q)

    with tab2:
        render_mix_chart(filtered, current_q)

    with tab3:
        metric_options = [m for m in DEFAULT_OVERVIEW_METRICS + MIX_METRICS if m in filtered.columns]
        if metric_options:
            metric = st.selectbox(
                "矩阵指标",
                metric_options,
                key=f"matrix_{level}",
                format_func=lambda x: DISPLAY_NAMES.get(x, x),
            )
            render_quarter_matrix(filtered, level, metric)
        else:
            st.info("没有可展示的矩阵指标")

    with tab4:
        render_detail_table(filtered)


def main():
    st.set_page_config(page_title="Marketing Dashboard", layout="wide")

    with st.sidebar:
        st.header("配置")
        data_dir_input = st.text_input("DATA_DIR", value=str(DATA_DIR.resolve()))
        level = st.radio(
            "层级",
            ["brand", "brand_subcategory", "brand_subcategory_pattern"],
            horizontal=False,
            format_func=lambda x: LEVEL_LABELS.get(x, x),
        )

    data_dir = Path(data_dir_input)
    if not data_dir.exists():
        st.error(f"DATA_DIR 不存在: {data_dir}")
        return

    files = discover_files(data_dir)
    st.caption(f"已发现 {len(files)} 个季度文件")

    render_page(level, data_dir)


if __name__ == "__main__":
    main()