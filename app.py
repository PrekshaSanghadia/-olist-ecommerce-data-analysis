from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Olist Logistics Dashboard · Shipping analytics",
    page_icon=":material/local_shipping:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"

CATEGORY_FALLBACKS: dict[str, str] = {
    "pc_gamer": "PC gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "Portable kitchen appliances",
    "unknown": "Unknown",
}

PAGES = [
    "Overview",
    "Cost intelligence",
    "Geography",
    "Delivery performance",
    "Cost simulator",
]

PAGE_CAPTIONS = [
    "Executive KPIs and trends",
    "Product freight drivers",
    "State and interstate routes",
    "Delays and review impact",
    "Savings scenario lab",
]


# =========================================================
# 2. DATA LOADING & ENRICHMENT
# =========================================================

def _format_category(raw: str) -> str:
    if raw in CATEGORY_FALLBACKS:
        return CATEGORY_FALLBACKS[raw]
    cleaned = raw.replace("_", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else "Unknown"


@st.cache_data(max_entries=1, show_spinner="Loading Olist logistics dataset...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(
        DATA_DIR / "olist_orders_dataset.csv",
        usecols=[
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = pd.read_csv(
        DATA_DIR / "olist_order_items_dataset.csv",
        usecols=["order_id", "product_id", "seller_id", "price", "freight_value"],
    )
    products = pd.read_csv(
        DATA_DIR / "olist_products_dataset.csv",
        usecols=["product_id", "product_category_name", "product_weight_g"],
    )
    customers = pd.read_csv(
        DATA_DIR / "olist_customers_dataset.csv",
        usecols=["customer_id", "customer_state", "customer_city"],
    )

    # Translate Portuguese category names to readable English
    translation_path = DATA_DIR / "product_category_name_translation.csv"
    if translation_path.exists():
        trans = pd.read_csv(translation_path)
        trans_map = dict(
            zip(trans["product_category_name"], trans["product_category_name_english"])
        )
    else:
        trans_map = {}

    products["category_raw"] = products["product_category_name"].fillna("unknown")
    products["category"] = products["category_raw"].map(
        lambda name: _format_category(trans_map.get(name, name))
    )

    for col in [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    items = items.merge(
        products[["product_id", "category", "product_weight_g"]],
        on="product_id",
        how="left",
    )
    items["category"] = items["category"].fillna("Unknown")

    # Optional enrichment: seller state for interstate shipment analysis
    sellers_path = DATA_DIR / "olist_sellers_dataset.csv"
    if sellers_path.exists():
        sellers = pd.read_csv(
            sellers_path, usecols=["seller_id", "seller_state"]
        )
        items = items.merge(sellers, on="seller_id", how="left")
    else:
        items["seller_state"] = pd.NA

    # Vectorized primary category per order (much faster than groupby lambda mode)
    cat_counts = (
        items.groupby(["order_id", "category"], as_index=False)
        .size()
        .sort_values(
            ["order_id", "size", "category"], ascending=[True, False, True]
        )
        .drop_duplicates("order_id")
        .rename(columns={"category": "primary_category"})
    )

    primary_seller = (
        items[["order_id", "seller_state"]]
        .dropna(subset=["seller_state"])
        .drop_duplicates("order_id")
    )

    item_summary = (
        items.groupby("order_id", as_index=False)
        .agg(
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            total_products=("product_id", "count"),
            avg_product_weight=("product_weight_g", "mean"),
            unique_categories=("category", "nunique"),
        )
        .merge(cat_counts[["order_id", "primary_category"]], on="order_id", how="left")
        .merge(primary_seller, on="order_id", how="left")
    )

    df = orders.merge(customers, on="customer_id", how="left").merge(
        item_summary, on="order_id", how="inner"
    )

    # Optional enrichment: customer review scores
    reviews_path = DATA_DIR / "olist_order_reviews_dataset.csv"
    if reviews_path.exists():
        reviews = pd.read_csv(
            reviews_path, usecols=["order_id", "review_score"]
        )
        review_summary = reviews.groupby("order_id", as_index=False)["review_score"].mean()
        df = df.merge(review_summary, on="order_id", how="left")
    else:
        df["review_score"] = np.nan

    # Add order purchase date and customer state onto items for consistent filtering
    items = items.merge(
        df[
            [
                "order_id",
                "order_status",
                "customer_state",
                "order_purchase_timestamp",
            ]
        ],
        on="order_id",
        how="inner",
    )

    # Derived time features
    df["purchase_year"] = df["order_purchase_timestamp"].dt.year.astype("Int64")
    df["month_label"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    items["purchase_year"] = items["order_purchase_timestamp"].dt.year.astype("Int64")

    # Delivery metrics
    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    df["promised_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    df["delay_days"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400
    df["is_delayed"] = (df["delay_days"] > 0).astype(int)

    df["is_interstate"] = (
        df["customer_state"] != df["seller_state"]
    ) & df["seller_state"].notna()

    df["shipping_burden_pct"] = np.where(
        df["total_price"] > 0,
        df["total_freight"] / df["total_price"] * 100,
        np.nan,
    )

    return df, items


# =========================================================
# 3. ANALYTICAL & UI HELPERS
# =========================================================

def money(value: float) -> str:
    return f"R$ {value:,.2f}"


def money_compact(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"R$ {value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"R$ {value / 1_000:.1f}K"
    return f"R$ {value:,.2f}"


def build_monthly_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    if orders_df.empty:
        return pd.DataFrame(
            columns=["month_label", "total_shipping", "total_orders", "avg_shipping"]
        )
    monthly = (
        orders_df.groupby("month_label", as_index=False)
        .agg(
            total_shipping=("total_freight", "sum"),
            total_orders=("order_id", "nunique"),
            avg_shipping=("total_freight", "mean"),
        )
        .sort_values("month_label")
    )
    monthly["month_label"] = monthly["month_label"].astype(str)
    return monthly


def build_category_summary(items_df: pd.DataFrame) -> pd.DataFrame:
    if items_df.empty:
        return pd.DataFrame(
            columns=[
                "category",
                "total_shipping",
                "total_price",
                "avg_shipping",
                "avg_weight_g",
                "total_orders",
                "total_items",
                "shipping_share_pct",
                "shipping_burden_pct",
            ]
        )
    cat = (
        items_df.groupby("category", as_index=False)
        .agg(
            total_shipping=("freight_value", "sum"),
            total_price=("price", "sum"),
            avg_shipping=("freight_value", "mean"),
            avg_weight_g=("product_weight_g", "mean"),
            total_orders=("order_id", "nunique"),
            total_items=("product_id", "count"),
        )
        .dropna(subset=["category"])
    )
    total_freight = cat["total_shipping"].sum()
    cat["shipping_share_pct"] = (
        cat["total_shipping"] / total_freight * 100 if total_freight > 0 else 0.0
    )
    cat["shipping_burden_pct"] = np.where(
        cat["total_price"] > 0,
        cat["total_shipping"] / cat["total_price"] * 100,
        0.0,
    )
    return cat


def build_state_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    if orders_df.empty:
        return pd.DataFrame(
            columns=[
                "customer_state",
                "total_shipping",
                "avg_shipping",
                "total_orders",
                "total_value",
                "shipping_burden_pct",
                "avg_delivery_days",
                "delay_rate_pct",
            ]
        )
    base = orders_df.groupby("customer_state", as_index=False).agg(
        total_shipping=("total_freight", "sum"),
        avg_shipping=("total_freight", "mean"),
        total_orders=("order_id", "nunique"),
        total_value=("total_price", "sum"),
    )
    base["shipping_burden_pct"] = np.where(
        base["total_value"] > 0,
        base["total_shipping"] / base["total_value"] * 100,
        0.0,
    )
    deliv = orders_df[
        (orders_df["order_status"] == "delivered") & orders_df["delivery_days"].notna()
    ]
    if not deliv.empty:
        deliv_state = deliv.groupby("customer_state", as_index=False).agg(
            avg_delivery_days=("delivery_days", "mean"),
            delay_rate_pct=("is_delayed", lambda s: float(s.mean() * 100)),
        )
        base = base.merge(deliv_state, on="customer_state", how="left")
    else:
        base["avg_delivery_days"] = np.nan
        base["delay_rate_pct"] = np.nan
    return base


def card_header(title: str, caption: str) -> None:
    st.markdown(f"**{title}**")
    st.caption(caption)


def page_header(title: str, description: str, context: str) -> None:
    st.html(
        f"""
        <style>
        @keyframes olist-intro {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes olist-sheen {{
            0%, 72% {{ transform: translateX(-130%) rotate(18deg); }}
            100% {{ transform: translateX(420%) rotate(18deg); }}
        }}
        @keyframes olist-pulse {{
            0%, 100% {{ box-shadow: 0 0 0 3px rgba(94, 234, 212, .10); }}
            50% {{ box-shadow: 0 0 0 6px rgba(94, 234, 212, .04); }}
        }}
        .olist-hero {{
            position: relative;
            isolation: isolate;
            overflow: hidden;
            margin: 0 0 1rem;
            padding: 1.1rem 1.35rem 1.05rem;
            border: 1px solid rgba(94, 234, 212, .2);
            border-radius: 1rem;
            background: linear-gradient(112deg, rgba(20, 184, 166, .15), rgba(99, 102, 241, .10) 58%, rgba(18, 28, 47, .36));
            animation: olist-intro .55s cubic-bezier(.2, .7, .25, 1) both;
        }}
        .olist-hero::before {{
            position: absolute;
            z-index: -1;
            top: -65%;
            left: 0;
            width: 28%;
            height: 230%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .075), transparent);
            content: "";
            pointer-events: none;
            animation: olist-sheen 10s ease-in-out infinite;
        }}
        .olist-hero__brand {{
            display: flex;
            align-items: center;
            gap: .55rem;
            color: #5eead4;
            font: 700 .76rem/1.2 'Inter', sans-serif;
            letter-spacing: .02em;
        }}
        .olist-hero__mark {{
            width: .5rem;
            height: .5rem;
            border-radius: 50%;
            background: #5eead4;
            animation: olist-pulse 2.2s ease-in-out infinite;
        }}
        .olist-hero__descriptor {{
            color: #a5b4fc;
            font-size: .65rem;
            font-weight: 600;
            letter-spacing: .12em;
        }}
        .olist-hero h1 {{
            margin: .5rem 0 .25rem;
            color: #eef2ff;
            font: 750 clamp(1.55rem, 2.5vw, 2.05rem)/1.2 'Plus Jakarta Sans', sans-serif;
            letter-spacing: -.035em;
        }}
        .olist-hero__description {{
            margin: 0;
            color: #cbd5e1;
            font: 400 .92rem/1.5 'Inter', sans-serif;
        }}
        .olist-hero__context {{
            display: inline-flex;
            flex-wrap: wrap;
            align-items: center;
            gap: .45rem;
            margin-top: .75rem;
            padding: .34rem .65rem;
            border: 1px solid rgba(148, 163, 184, .16);
            border-radius: 999px;
            background: rgba(10, 16, 32, .55);
            color: #dbe4f0;
            font: 400 .72rem/1.4 'Inter', sans-serif;
        }}
        .olist-hero__context-label {{
            color: #5eead4;
            font-size: .62rem;
            font-weight: 700;
            letter-spacing: .1em;
        }}
        @media (max-width: 600px) {{
            .olist-hero {{ padding: .95rem 1rem; }}
            .olist-hero__descriptor {{ display: none; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .olist-hero,
            .olist-hero::before,
            .olist-hero__mark {{
                animation: none !important;
            }}
        }}
        </style>
        <header class="olist-hero" aria-label="Olist Logistics Dashboard">
            <div class="olist-hero__brand">
                <span class="olist-hero__mark" aria-hidden="true"></span>
                <span>Olist Logistics Dashboard</span>
                <span class="olist-hero__descriptor">LOGISTICS INTELLIGENCE</span>
            </div>
            <h1>{escape(title)}</h1>
            <p class="olist-hero__description">{escape(description)}</p>
            <div class="olist-hero__context">
                <span class="olist-hero__context-label">VIEW</span>
                <span>{escape(context)}</span>
            </div>
        </header>
        """
    )


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


# =========================================================
# 4. LOAD DATA
# =========================================================

try:
    df_all, items_all = load_data()
except FileNotFoundError as exc:
    st.error(
        f"Missing file: `{exc.filename or exc}`. Place the Olist CSV files inside `dataset/`.",
        title="Dataset file not found",
        icon=":material/error:",
    )
    st.stop()
except Exception as exc:
    st.error(
        f"Could not read logistics data: {exc}",
        title="Data loading error",
        icon=":material/error:",
    )
    st.stop()

ALL_YEARS = sorted(df_all["purchase_year"].dropna().astype(int).unique().tolist())
ALL_STATES = sorted(df_all["customer_state"].dropna().unique().tolist())
ALL_STATUSES = df_all["order_status"].value_counts().index.tolist()
ALL_CATEGORIES = sorted(items_all["category"].dropna().unique().tolist())


def reset_filters() -> None:
    st.session_state["filter_years"] = []
    st.session_state["filter_states"] = []
    st.session_state["filter_statuses"] = []


# =========================================================
# 5. SIDEBAR NAVIGATION & GLOBAL FILTERS
# =========================================================

with st.sidebar:
    st.markdown("### :material/local_shipping: Olist Logistics")
    st.caption("Dashboard · shipping & cost intelligence")

    page = st.radio(
        "Navigation",
        PAGES,
        captions=PAGE_CAPTIONS,
        key="nav_page",
        bind="query-params",
    )

    st.space("small")

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Global filters**")
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            type="tertiary",
            on_click=reset_filters,
            help="Clear all active filters",
        )

    selected_years = st.pills(
        "Purchase year",
        ALL_YEARS,
        selection_mode="multi",
        key="filter_years",
        bind="query-params",
        format_func=str,
    )

    selected_states = st.multiselect(
        "Customer state",
        ALL_STATES,
        placeholder="All states",
        key="filter_states",
        bind="query-params",
    )

    selected_statuses = st.multiselect(
        "Order status",
        ALL_STATUSES,
        placeholder="All statuses",
        key="filter_statuses",
        bind="query-params",
    )

    st.space("small")
    st.badge("Historical analytics active", icon=":material/verified:", color="blue")
    st.caption("Source: Brazilian E-Commerce (Olist)")
    st.caption("Built with Streamlit · Pandas · Apache ECharts")


# =========================================================
# 6. APPLY GLOBAL FILTERS
# =========================================================

order_mask = pd.Series(True, index=df_all.index)
item_mask = pd.Series(True, index=items_all.index)

if selected_years:
    order_mask &= df_all["purchase_year"].isin(selected_years)
    item_mask &= items_all["purchase_year"].isin(selected_years)
if selected_states:
    order_mask &= df_all["customer_state"].isin(selected_states)
    item_mask &= items_all["customer_state"].isin(selected_states)
if selected_statuses:
    order_mask &= df_all["order_status"].isin(selected_statuses)
    item_mask &= items_all["order_status"].isin(selected_statuses)

df = df_all.loc[order_mask]
items = items_all.loc[item_mask]

active_filter_parts: list[str] = []
if selected_years:
    active_filter_parts.append("Years: " + ", ".join(str(y) for y in sorted(selected_years)))
if selected_states:
    active_filter_parts.append("States: " + ", ".join(sorted(selected_states)))
if selected_statuses:
    active_filter_parts.append("Statuses: " + ", ".join(selected_statuses))
filter_summary = (
    " · ".join(active_filter_parts)
    if active_filter_parts
    else f"All orders · {df_all['month_label'].min()} to {df_all['month_label'].max()}"
)

if df.empty:
    page_header(
        page,
        "Explore logistics performance, cost, and delivery outcomes.",
        filter_summary,
    )
    st.warning(
        "No orders match the current filter combination. Clear or broaden a filter in the sidebar.",
        title="No matching orders",
        icon=":material/filter_list_off:",
    )
    st.stop()

delivered = df[(df["order_status"] == "delivered") & df["delivery_days"].notna()]
monthly_data = build_monthly_summary(df)
category_data = build_category_summary(items)
state_data = build_state_summary(df)

total_orders = len(df)
total_shipping = float(df["total_freight"].sum())
total_product_value = float(df["total_price"].sum())
average_shipping = total_shipping / total_orders if total_orders else 0.0
overall_burden_pct = (
    total_shipping / total_product_value * 100 if total_product_value else 0.0
)
delay_rate_pct = float(delivered["is_delayed"].mean() * 100) if not delivered.empty else 0.0
avg_delivery_days = float(delivered["delivery_days"].mean()) if not delivered.empty else 0.0
median_delivery_days = (
    float(delivered["delivery_days"].median()) if not delivered.empty else 0.0
)


# =========================================================
# 7. PAGE: OVERVIEW
# =========================================================

if page == "Overview":
    page_header(
        "Logistics command center",
        "A focused view of shipping spend, order volume, and delivery health.",
        filter_summary,
    )

    freight_spark = monthly_data["total_shipping"].round(0).tolist()
    orders_spark = monthly_data["total_orders"].tolist()
    avg_spark = monthly_data["avg_shipping"].round(2).tolist()

    with st.grid(4, gap="medium"):
        st.metric(
            "Total freight",
            money_compact(total_shipping),
            icon=":material/payments:",
            help=f"Exact sum of recorded customer shipping charges: {money(total_shipping)}",
            chart_data=freight_spark if len(freight_spark) > 1 else None,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total orders",
            f"{total_orders:,}",
            icon=":material/inventory_2:",
            help="Unique orders containing at least one item matching active filters.",
            chart_data=orders_spark if len(orders_spark) > 1 else None,
            chart_type="bar",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg freight / order",
            money(average_shipping),
            icon=":material/local_shipping:",
            help="Total freight divided by total matching orders.",
            chart_data=avg_spark if len(avg_spark) > 1 else None,
            chart_type="line",
            border=True,
            height="stretch",
        )
        st.metric(
            "Shipping burden",
            f"{overall_burden_pct:.1f}%",
            icon=":material/trending_up:",
            help="Total freight charges as a percentage of total product value.",
            border=True,
            height="stretch",
        )

    left, right = st.columns([1.45, 1])

    with left:
        with st.container(border=True, height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                with st.container(gap=None):
                    card_header(
                        "Monthly shipping trend",
                        "Freight charges and order volume over time",
                    )
                trend_metric = st.segmented_control(
                    "Trend metric",
                    ["Freight", "Orders", "Avg freight"],
                    default="Freight",
                    required=True,
                    key="overview_trend_metric",
                    label_visibility="collapsed",
                )

            trend_col_map = {
                "Freight": ("total_shipping", "R$ %,.0f"),
                "Orders": ("total_orders", "%,d"),
                "Avg freight": ("avg_shipping", "R$ %.2f"),
            }
            y_col, y_fmt = trend_col_map[trend_metric]
            peak_row = monthly_data.loc[monthly_data[y_col].idxmax()]

            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": y_fmt},
                    "grid": {"left": 16, "right": 16, "top": 24, "bottom": 62, "containLabel": True},
                    "dataZoom": [
                        {"type": "inside"},
                        {"type": "slider", "height": 18, "bottom": 10},
                    ],
                    "dataset": {"source": monthly_data[["month_label", y_col]]},
                    "xAxis": {"type": "category", "boundaryGap": False},
                    "yAxis": {
                        "type": "value",
                        "axisLabel": {"formatter": "compact" if trend_metric != "Avg freight" else "R$ %.0f"},
                    },
                    "series": [
                        {
                            "type": "line",
                            "name": trend_metric,
                            "smooth": True,
                            "showSymbol": False,
                            "areaStyle": {"opacity": 0.16},
                            "encode": {"x": "month_label", "y": y_col},
                        }
                    ],
                },
                height=340,
                key="overview_trend_chart",
                alt=(
                    f"Monthly {trend_metric.lower()} trend across {len(monthly_data)} months, "
                    f"peaking in {peak_row['month_label']}"
                ),
            )

    with right:
        with st.container(border=True, height="stretch"):
            card_header(
                "Top categories by freight",
                "Highest total recorded shipping charges",
            )
            top_cats = (
                category_data.nlargest(8, "total_shipping")
                .sort_values("total_shipping", ascending=True)
                [["category", "total_shipping"]]
            )
            top_cat_name = top_cats.iloc[-1]["category"] if not top_cats.empty else "N/A"
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "R$ %,.0f"},
                    "grid": {"left": 12, "right": 24, "top": 12, "bottom": 20, "containLabel": True},
                    "dataset": {"source": top_cats},
                    "xAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Total freight",
                            "encode": {"x": "total_shipping", "y": "category"},
                        }
                    ],
                },
                height=340,
                key="overview_top_cats_chart",
                alt=f"Top 8 product categories by total freight, led by {top_cat_name}",
            )

    st.subheader("Delivery health", icon=":material/schedule:", anchor=False)
    has_reviews = df["review_score"].notna().any()
    with st.grid(4 if has_reviews else 3, gap="medium"):
        st.metric(
            "Delivered orders",
            f"{len(delivered):,}",
            delta=f"{len(delivered) / total_orders * 100:.1f}% of filtered",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Late delivery rate",
            f"{delay_rate_pct:.2f}%",
            delta=f"{int(delivered['is_delayed'].sum()):,} late" if not delivered.empty else "No data",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg delivery time",
            f"{avg_delivery_days:.1f} days" if not delivered.empty else "N/A",
            delta=f"Median {median_delivery_days:.1f} days" if not delivered.empty else None,
            delta_color="off",
            border=True,
            height="stretch",
        )
        if has_reviews:
            avg_rev = float(df["review_score"].mean())
            st.metric(
                "Avg review score",
                f"{avg_rev:.2f} / 5",
                icon=":material/star:",
                border=True,
                height="stretch",
            )

    st.subheader("Key observations", icon=":material/insights:", anchor=False)
    expensive_state = state_data.loc[state_data["total_shipping"].idxmax()]
    expensive_cat = category_data.loc[category_data["total_shipping"].idxmax()]
    highest_burden_state = state_data.loc[state_data["shipping_burden_pct"].idxmax()]

    obs1, obs2, obs3 = st.columns(3)
    with obs1:
        st.info(
            f"**{expensive_state['customer_state']}** accounts for "
            f"{money_compact(expensive_state['total_shipping'])} in freight "
            f"across {int(expensive_state['total_orders']):,} orders.",
            title="Top freight state",
            icon=":material/location_on:",
        )
    with obs2:
        st.info(
            f"**{expensive_cat['category']}** leads total freight at "
            f"{money_compact(expensive_cat['total_shipping'])} "
            f"({expensive_cat['shipping_share_pct']:.1f}% of all shipping).",
            title="Top freight category",
            icon=":material/category:",
        )
    with obs3:
        st.info(
            f"**{highest_burden_state['customer_state']}** pays the highest freight-to-price "
            f"ratio at **{highest_burden_state['shipping_burden_pct']:.1f}%** "
            f"(avg {money(highest_burden_state['avg_shipping'])}/order).",
            title="Highest burden state",
            icon=":material/warning:",
        )


# =========================================================
# 8. PAGE: COST INTELLIGENCE
# =========================================================

elif page == "Cost intelligence":
    page_header(
        "Shipping cost intelligence",
        "Product-level freight drivers and shipping burden.",
        filter_summary,
    )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            metric_choice = st.segmented_control(
                "Rank categories by",
                ["Total freight", "Avg freight", "Shipping burden (%)", "Order count"],
                default="Total freight",
                required=True,
                key="cost_metric",
            )
            top_n = st.slider(
                "Categories shown",
                min_value=5,
                max_value=min(30, max(5, len(category_data))),
                value=min(12, max(5, len(category_data))),
                key="cost_top_n",
            )

    metric_map = {
        "Total freight": ("total_shipping", "R$ %,.0f", "compact"),
        "Avg freight": ("avg_shipping", "R$ %.2f", "R$ %.0f"),
        "Shipping burden (%)": ("shipping_burden_pct", "%.1f%%", "%.0f%%"),
        "Order count": ("total_orders", "%,d", "compact"),
    }
    col_key, tooltip_fmt, axis_fmt = metric_map[metric_choice]

    top_cats = (
        category_data.nlargest(top_n, col_key)
        .sort_values(col_key, ascending=True)
        [["category", col_key]]
    )
    chart_height = max(320, 64 + 26 * len(top_cats))

    with st.container(border=True):
        card_header(
            f"Top {len(top_cats)} categories by {metric_choice.lower()}",
            "Shipping burden equals freight divided by product value (not share of freight).",
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": tooltip_fmt},
                "grid": {"left": 12, "right": 28, "top": 12, "bottom": 24, "containLabel": True},
                "dataset": {"source": top_cats},
                "xAxis": {"type": "value", "axisLabel": {"formatter": axis_fmt}},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": metric_choice,
                        "encode": {"x": col_key, "y": "category"},
                    }
                ],
            },
            height=chart_height,
            key="cost_rank_chart",
            alt=(
                f"Top {len(top_cats)} categories ranked by {metric_choice.lower()}, "
                f"highest is {top_cats.iloc[-1]['category']}"
            ),
        )

    left, right = st.columns(2)
    with left:
        with st.container(border=True, height="stretch"):
            card_header(
                "Share of total freight",
                "Top 8 categories plus all remaining categories",
            )
            top8 = category_data.nlargest(8, "total_shipping")[["category", "total_shipping"]]
            other_sum = max(0.0, category_data["total_shipping"].sum() - top8["total_shipping"].sum())
            pie_df = (
                pd.concat(
                    [top8, pd.DataFrame([{"category": "Other categories", "total_shipping": other_sum}])],
                    ignore_index=True,
                )
                if other_sum > 0
                else top8
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item", "valueFormatter": "R$ %,.0f"},
                    "legend": {"type": "scroll", "bottom": 0},
                    "dataset": {"source": pie_df},
                    "series": [
                        {
                            "type": "pie",
                            "name": "Total freight",
                            "radius": ["48%", "74%"],
                            "center": ["50%", "44%"],
                            "label": {"formatter": "{d}%"},
                            "encode": {"itemName": "category", "value": "total_shipping"},
                        }
                    ],
                },
                height=360,
                key="cost_share_donut",
                alt=f"Freight share across top 8 categories led by {top8.iloc[0]['category']}",
            )

    with right:
        with st.container(border=True, height="stretch"):
            card_header(
                "Product weight vs average freight",
                "Each point is a category with at least 30 items",
            )
            scatter_df = category_data[
                (category_data["total_items"] >= 30) & category_data["avg_weight_g"].notna()
            ].copy()
            scatter_df["avg_weight_kg"] = scatter_df["avg_weight_g"] / 1000.0
            if scatter_df.empty:
                st.info("Not enough items in the current filter to plot category weight.")
            else:
                st.echarts_chart(
                    {
                        "tooltip": {
                            "trigger": "item",
                            "formatter": "<b>{@category}</b><br/>Weight: {@avg_weight_kg} kg<br/>Avg freight: R$ {@avg_shipping}",
                        },
                        "grid": {"left": 16, "right": 20, "top": 20, "bottom": 36, "containLabel": True},
                        "dataset": {"source": scatter_df[["avg_weight_kg", "avg_shipping", "category", "total_orders"]]},
                        "xAxis": {"type": "value", "name": "Avg weight (kg)", "nameLocation": "middle", "nameGap": 24},
                        "yAxis": {"type": "value", "name": "Avg freight", "axisLabel": {"formatter": "R$ %.0f"}},
                        "series": [
                            {
                                "type": "scatter",
                                "name": "Category",
                                "symbolSize": 10,
                                "encode": {
                                    "x": "avg_weight_kg",
                                    "y": "avg_shipping",
                                    "tooltip": ["category", "avg_weight_kg", "avg_shipping"],
                                },
                            }
                        ],
                    },
                    height=360,
                    key="cost_weight_scatter",
                    alt="Category average weight versus average freight cost, trending upward for heavier goods",
                )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                card_header("Category freight ledger", "Complete metrics sorted by total freight")
            st.download_button(
                "Export CSV",
                data=lambda: csv_bytes(category_data.sort_values("total_shipping", ascending=False)),
                file_name="category_shipping_report.csv",
                mime="text/csv",
                icon=":material/download:",
            )
        st.dataframe(
            category_data.sort_values("total_shipping", ascending=False),
            hide_index=True,
            alt="Detailed shipping cost breakdown by English product category",
            column_config={
                "category": st.column_config.TextColumn("Category", pinned=True),
                "total_shipping": st.column_config.NumberColumn("Total freight", format="R$ %,.2f"),
                "total_price": st.column_config.NumberColumn("Product value", format="R$ %,.2f"),
                "avg_shipping": st.column_config.NumberColumn("Avg freight", format="R$ %.2f"),
                "avg_weight_g": st.column_config.NumberColumn("Avg weight (g)", format="%,.0f"),
                "total_orders": st.column_config.NumberColumn("Orders", format="%,d"),
                "total_items": st.column_config.NumberColumn("Items", format="%,d"),
                "shipping_share_pct": st.column_config.ProgressColumn(
                    "Freight share", format="%.1f%%", min_value=0, max_value=100
                ),
                "shipping_burden_pct": st.column_config.NumberColumn(
                    "Shipping burden", format="%.1f%%"
                ),
            },
        )


# =========================================================
# 9. PAGE: GEOGRAPHY
# =========================================================

elif page == "Geography":
    page_header(
        "Geographical intelligence",
        "State-level freight spend, burden, and interstate routing.",
        filter_summary,
    )

    if df["seller_state"].notna().any():
        interstate_summary = (
            df[df["seller_state"].notna()]
            .groupby("is_interstate", as_index=False)
            .agg(
                orders=("order_id", "nunique"),
                avg_freight=("total_freight", "mean"),
                total_freight=("total_freight", "sum"),
                avg_delivery=("delivery_days", "mean"),
                delay_rate=("is_delayed", lambda s: float(s.mean() * 100)),
            )
        )
        same_row = interstate_summary[~interstate_summary["is_interstate"]]
        inter_row = interstate_summary[interstate_summary["is_interstate"]]
        inter_share = (
            float(inter_row["orders"].iloc[0] / interstate_summary["orders"].sum() * 100)
            if not inter_row.empty
            else 0.0
        )
        with st.grid(3, gap="medium"):
            st.metric(
                "Interstate order share",
                f"{inter_share:.1f}%",
                delta=f"{int(inter_row['orders'].iloc[0]):,} orders" if not inter_row.empty else "0 orders",
                delta_color="off",
                icon=":material/swap_horiz:",
                border=True,
                height="stretch",
            )
            if not same_row.empty and not inter_row.empty:
                freight_diff = float(inter_row["avg_freight"].iloc[0] - same_row["avg_freight"].iloc[0])
                st.metric(
                    "Interstate avg freight",
                    money(float(inter_row["avg_freight"].iloc[0])),
                    delta=f"+R$ {freight_diff:.2f} vs same-state" if freight_diff >= 0 else f"-R$ {abs(freight_diff):.2f} vs same-state",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                delay_diff = float(inter_row["delay_rate"].iloc[0] - same_row["delay_rate"].iloc[0])
                st.metric(
                    "Interstate delay rate",
                    f"{float(inter_row['delay_rate'].iloc[0]):.2f}%",
                    delta=f"{delay_diff:+.2f} pp vs same-state",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )

    state_sorted = state_data.sort_values("total_shipping", ascending=False)
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True, height="stretch"):
            card_header("Total freight by customer state", "Sorted from highest to lowest total spend")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "R$ %,.0f"},
                    "grid": {"left": 14, "right": 14, "top": 18, "bottom": 32, "containLabel": True},
                    "dataset": {"source": state_sorted[["customer_state", "total_shipping"]]},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 45}},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Total freight",
                            "encode": {"x": "customer_state", "y": "total_shipping"},
                        }
                    ],
                },
                height=360,
                key="geo_state_freight_bar",
                alt=f"Total freight by state, led by {state_sorted.iloc[0]['customer_state']}",
            )

    with col2:
        with st.container(border=True, height="stretch"):
            card_header("Order volume vs avg freight", "States paying high freight per order despite lower volume")
            st.echarts_chart(
                {
                    "tooltip": {
                        "trigger": "item",
                        "formatter": "<b>{@customer_state}</b><br/>Orders: {@total_orders}<br/>Avg freight: R$ {@avg_shipping}<br/>Burden: {@shipping_burden_pct}%",
                    },
                    "grid": {"left": 16, "right": 20, "top": 20, "bottom": 36, "containLabel": True},
                    "dataset": {
                        "source": state_data[
                            ["total_orders", "avg_shipping", "customer_state", "shipping_burden_pct"]
                        ].round(2)
                    },
                    "xAxis": {"type": "value", "name": "Orders", "nameLocation": "middle", "nameGap": 24, "axisLabel": {"formatter": "compact"}},
                    "yAxis": {"type": "value", "name": "Avg freight", "axisLabel": {"formatter": "R$ %.0f"}},
                    "series": [
                        {
                            "type": "scatter",
                            "name": "State",
                            "symbolSize": 12,
                            "label": {"show": True, "formatter": "{@customer_state}", "position": "top", "fontSize": 10},
                            "encode": {
                                "x": "total_orders",
                                "y": "avg_shipping",
                                "tooltip": ["customer_state", "total_orders", "avg_shipping", "shipping_burden_pct"],
                            },
                        }
                    ],
                },
                height=360,
                key="geo_volume_scatter",
                alt="Order volume versus average freight cost across Brazilian states",
            )

    delay_state = state_data.dropna(subset=["delay_rate_pct"]).sort_values("delay_rate_pct", ascending=False).head(15)
    if not delay_state.empty:
        with st.container(border=True):
            card_header("Highest late-delivery states", "Top 15 states by percentage of delivered orders arriving late")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.1f%%"},
                    "grid": {"left": 14, "right": 14, "top": 18, "bottom": 32, "containLabel": True},
                    "dataset": {"source": delay_state[["customer_state", "delay_rate_pct"]].round(2)},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "%.0f%%"}},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Late delivery rate",
                            "encode": {"x": "customer_state", "y": "delay_rate_pct"},
                        }
                    ],
                },
                height=300,
                key="geo_delay_bar",
                alt=f"Top states by late delivery rate, highest in {delay_state.iloc[0]['customer_state']}",
            )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                card_header("State-level freight ledger", "Expenses, volume, burden, and delivery performance by state")
            st.download_button(
                "Export CSV",
                data=lambda: csv_bytes(state_sorted),
                file_name="state_shipping_report.csv",
                mime="text/csv",
                icon=":material/download:",
            )
        st.dataframe(
            state_sorted,
            hide_index=True,
            alt="State-wise shipping cost, order volume, burden, and delivery delay summary",
            column_config={
                "customer_state": st.column_config.TextColumn("State", pinned=True),
                "total_shipping": st.column_config.NumberColumn("Total freight", format="R$ %,.2f"),
                "avg_shipping": st.column_config.NumberColumn("Avg freight", format="R$ %.2f"),
                "total_orders": st.column_config.NumberColumn("Orders", format="%,d"),
                "total_value": st.column_config.NumberColumn("Product value", format="R$ %,.2f"),
                "shipping_burden_pct": st.column_config.NumberColumn("Shipping burden", format="%.1f%%"),
                "avg_delivery_days": st.column_config.NumberColumn("Avg delivery (days)", format="%.1f"),
                "delay_rate_pct": st.column_config.NumberColumn("Late rate", format="%.1f%%"),
            },
        )


# =========================================================
# 10. PAGE: DELIVERY PERFORMANCE
# =========================================================

elif page == "Delivery performance":
    page_header(
        "Delivery performance",
        "Delivery speed, late arrivals, and customer review impact.",
        filter_summary,
    )

    if delivered.empty:
        st.info(
            "No delivered orders match the active filters. Select the `delivered` status or clear filters.",
            icon=":material/info:",
        )
        st.stop()

    delayed_count = int(delivered["is_delayed"].sum())
    on_time_count = len(delivered) - delayed_count
    p90_days = float(delivered["delivery_days"].quantile(0.90))
    has_reviews = delivered["review_score"].notna().any()

    with st.grid(4, gap="medium"):
        st.metric(
            "On-time rate",
            f"{100 - delay_rate_pct:.2f}%",
            delta=f"{on_time_count:,} on time",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Delayed orders",
            f"{delayed_count:,}",
            delta=f"{delay_rate_pct:.2f}% late",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg delivery time",
            f"{avg_delivery_days:.1f} days",
            delta=f"Median {median_delivery_days:.1f} d",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "90th percentile",
            f"{p90_days:.1f} days",
            help="90% of delivered orders arrived within this many days.",
            border=True,
            height="stretch",
        )

    left, right = st.columns([1, 1.35])

    with left:
        with st.container(border=True, height="stretch"):
            card_header("On-time vs delayed", "Share of delivered orders meeting the estimated date")
            status_df = pd.DataFrame(
                {
                    "status": ["On time", "Delayed"],
                    "orders": [on_time_count, delayed_count],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item", "valueFormatter": "%,d"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": status_df},
                    "series": [
                        {
                            "type": "pie",
                            "name": "Orders",
                            "radius": ["50%", "76%"],
                            "center": ["50%", "44%"],
                            "label": {"formatter": "{b}: {d}%"},
                            "encode": {"itemName": "status", "value": "orders"},
                            "color": ["#34D399", "#F87171"],
                        }
                    ],
                },
                height=330,
                key="delivery_status_donut",
                alt=f"{100 - delay_rate_pct:.1f}% of delivered orders arrived on time and {delay_rate_pct:.1f}% arrived late",
            )

    with right:
        with st.container(border=True, height="stretch"):
            card_header("Delivery duration distribution", "Capped at 45 days for readability; final bucket includes longer")
            clipped = delivered["delivery_days"].clip(lower=0, upper=45)
            bins = np.arange(0, 48, 3)
            counts, edges = np.histogram(clipped, bins=bins)
            labels = [
                f"{int(edges[i])}–{int(edges[i + 1])}d" if i < len(counts) - 1 else "42+ d"
                for i in range(len(counts))
            ]
            hist_df = pd.DataFrame({"bucket": labels, "orders": counts})
            peak_bucket = hist_df.loc[hist_df["orders"].idxmax(), "bucket"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d"},
                    "grid": {"left": 14, "right": 14, "top": 18, "bottom": 36, "containLabel": True},
                    "dataset": {"source": hist_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 30}},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Orders",
                            "encode": {"x": "bucket", "y": "orders"},
                        }
                    ],
                },
                height=330,
                key="delivery_hist_chart",
                alt=f"Distribution of delivery times in 3-day buckets, peaking at {peak_bucket}",
            )

    monthly_delivery = (
        delivered.groupby("month_label", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            delayed_orders=("is_delayed", "sum"),
            avg_delivery_days=("delivery_days", "mean"),
        )
        .sort_values("month_label")
    )
    monthly_delivery["delay_rate_pct"] = (
        monthly_delivery["delayed_orders"] / monthly_delivery["total_orders"] * 100
    )
    monthly_delivery["month_label"] = monthly_delivery["month_label"].astype(str)

    if has_reviews:
        col_a, col_b = st.columns([1.45, 1])
    else:
        col_a = st.container()
        col_b = None
    with col_a:
        with st.container(border=True, height="stretch"):
            card_header("Monthly late-delivery rate", "Percentage of delivered orders arriving past the estimate")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
                    "grid": {"left": 16, "right": 24, "top": 24, "bottom": 58, "containLabel": True},
                    "dataZoom": [
                        {"type": "inside"},
                        {"type": "slider", "height": 18, "bottom": 8},
                    ],
                    "dataset": {"source": monthly_delivery[["month_label", "delay_rate_pct"]].round(2)},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "%.0f%%"}},
                    "series": [
                        {
                            "type": "line",
                            "name": "Late rate (%)",
                            "smooth": True,
                            "encode": {"x": "month_label", "y": "delay_rate_pct"},
                            "markLine": {
                                "symbol": "none",
                                "data": [{"yAxis": round(delay_rate_pct, 2), "name": "Overall avg"}],
                                "label": {"formatter": f"Avg {delay_rate_pct:.1f}%"},
                            },
                        }
                    ],
                },
                height=320,
                key="delivery_monthly_trend",
                alt=f"Monthly late delivery rate over time relative to {delay_rate_pct:.1f}% average",
            )

    if col_b is not None:
        with col_b:
            with st.container(border=True, height="stretch"):
                card_header("Customer review impact", "Average review rating (1–5) for on-time vs delayed orders")
                rev_cmp = (
                    delivered.dropna(subset=["review_score"])
                    .groupby("is_delayed", as_index=False)["review_score"]
                    .mean()
                )
                rev_cmp["status"] = rev_cmp["is_delayed"].map({0: "On time", 1: "Delayed"})
                rev_cmp["review_score"] = rev_cmp["review_score"].round(2)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.2f / 5"},
                        "grid": {"left": 14, "right": 14, "top": 24, "bottom": 28, "containLabel": True},
                        "dataset": {"source": rev_cmp[["status", "review_score"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 0, "max": 5},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Avg review",
                                "barMaxWidth": 72,
                                "label": {"show": True, "position": "top", "formatter": "{@review_score}"},
                                "encode": {"x": "status", "y": "review_score"},
                            }
                        ],
                    },
                    height=320,
                    key="delivery_review_impact",
                    alt="Average review score drops sharply on delayed orders compared to on-time orders",
                )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                card_header(
                    "Export delivered orders",
                    "This view displays historical Olist analytics; ML prediction models are not yet wired into this app.",
                )
            st.download_button(
                "Export CSV",
                data=lambda: csv_bytes(delivered),
                file_name="delivery_performance_report.csv",
                mime="text/csv",
                icon=":material/download:",
            )


# =========================================================
# 11. PAGE: COST SIMULATOR
# =========================================================

elif page == "Cost simulator":
    page_header(
        "Cost optimization simulator",
        "Model targeted freight reductions across states, categories, or high-burden shipments.",
        filter_summary,
    )

    with st.container(border=True):
        c_scope, c_red, c_burden = st.columns([1.2, 1, 1])
        with c_scope:
            scope = st.segmented_control(
                "Target scope",
                ["All orders", "Selected states", "Selected categories"],
                default="All orders",
                required=True,
                key="sim_scope",
            )
        with c_red:
            reduction = st.slider(
                "Target freight reduction (%)",
                min_value=0,
                max_value=50,
                value=10,
                step=1,
                key="sim_reduction",
            )
        with c_burden:
            min_burden = st.slider(
                "Min shipping burden (%)",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                help="Only apply the reduction to orders whose freight-to-price ratio meets or exceeds this threshold.",
                key="sim_min_burden",
            )

        scope_states: list[str] = []
        scope_cats: list[str] = []
        if scope == "Selected states":
            scope_states = st.multiselect(
                "States to optimize",
                sorted(df["customer_state"].dropna().unique().tolist()),
                default=state_data.nlargest(3, "total_shipping")["customer_state"].tolist(),
                key="sim_states",
            )
        elif scope == "Selected categories":
            scope_cats = st.multiselect(
                "Categories to optimize",
                sorted(df["primary_category"].dropna().unique().tolist()),
                default=category_data.nlargest(3, "total_shipping")["category"].tolist(),
                key="sim_cats",
            )

    target_mask = pd.Series(True, index=df.index)
    if scope == "Selected states":
        target_mask &= df["customer_state"].isin(scope_states)
    elif scope == "Selected categories":
        target_mask &= df["primary_category"].isin(scope_cats)
    if min_burden > 0:
        target_mask &= df["shipping_burden_pct"].fillna(0) >= min_burden

    targeted_df = df.loc[target_mask]
    targeted_freight = float(targeted_df["total_freight"].sum())
    targeted_orders = len(targeted_df)
    savings = targeted_freight * reduction / 100.0
    new_total_cost = total_shipping - savings
    effective_reduction_pct = (savings / total_shipping * 100) if total_shipping > 0 else 0.0
    months_covered = max(monthly_data["month_label"].nunique(), 1)
    annualized_savings = (savings / months_covered) * 12

    with st.grid(4, gap="medium"):
        st.metric(
            "Targeted freight",
            money_compact(targeted_freight),
            delta=f"{targeted_orders:,} orders ({targeted_orders / total_orders * 100:.1f}%)",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Potential savings",
            money_compact(savings),
            delta=f"{effective_reduction_pct:.1f}% of total freight",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "New total freight",
            money_compact(new_total_cost),
            delta=f"vs {money_compact(total_shipping)} current",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Annualized savings",
            money_compact(annualized_savings),
            help=f"Extrapolated from {months_covered} months of filtered history.",
            border=True,
            height="stretch",
        )

    left, right = st.columns([1.35, 1])

    with left:
        with st.container(border=True, height="stretch"):
            card_header("Savings sensitivity curve", "Projected savings across 0%–50% reduction targets")
            pcts = np.arange(0, 51, 5)
            curve_df = pd.DataFrame(
                {
                    "reduction_pct": [f"{int(p)}%" for p in pcts],
                    "savings": (targeted_freight * pcts / 100.0).round(2),
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "R$ %,.0f"},
                    "grid": {"left": 16, "right": 24, "top": 24, "bottom": 32, "containLabel": True},
                    "dataset": {"source": curve_df},
                    "xAxis": {"type": "category", "name": "Target reduction", "nameLocation": "middle", "nameGap": 22},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
                    "series": [
                        {
                            "type": "line",
                            "name": "Estimated savings",
                            "smooth": True,
                            "areaStyle": {"opacity": 0.16},
                            "encode": {"x": "reduction_pct", "y": "savings"},
                            "markLine": {
                                "symbol": "none",
                                "data": [
                                    {
                                        "yAxis": round(savings, 2),
                                        "name": f"Selected {reduction}%",
                                    }
                                ],
                                "label": {"formatter": f"Target: {money_compact(savings)}"},
                            },
                        }
                    ],
                },
                height=330,
                key="sim_curve_chart",
                alt=f"Potential savings rising linearly up to {money_compact(targeted_freight * 0.5)} at 50% reduction",
            )

    with right:
        with st.container(border=True, height="stretch"):
            card_header("Current vs optimized freight", "Total freight spend across all filtered orders")
            compare_df = pd.DataFrame(
                {
                    "scenario": ["Current freight", "Optimized freight"],
                    "cost": [round(total_shipping, 2), round(new_total_cost, 2)],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "R$ %,.0f"},
                    "grid": {"left": 16, "right": 16, "top": 24, "bottom": 28, "containLabel": True},
                    "dataset": {"source": compare_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Freight spend",
                            "barMaxWidth": 84,
                            "encode": {"x": "scenario", "y": "cost"},
                        }
                    ],
                },
                height=330,
                key="sim_compare_chart",
                alt=f"Comparison of current freight {money_compact(total_shipping)} versus optimized {money_compact(new_total_cost)}",
            )

    group_col = "customer_state" if scope != "Selected categories" else "primary_category"
    group_label = "State" if group_col == "customer_state" else "Category"
    if not targeted_df.empty:
        opportunities = (
            targeted_df.groupby(group_col, as_index=False)
            .agg(
                orders=("order_id", "nunique"),
                current_freight=("total_freight", "sum"),
            )
            .sort_values("current_freight", ascending=False)
            .head(10)
        )
        opportunities["estimated_savings"] = opportunities["current_freight"] * reduction / 100.0
        opportunities["optimized_freight"] = (
            opportunities["current_freight"] - opportunities["estimated_savings"]
        )

        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                with st.container(gap=None):
                    card_header(
                        f"Top savings opportunities by {group_label.lower()}",
                        "Highest-impact segments within your selected target scope",
                    )
                report_df = pd.DataFrame(
                    {
                        "Metric": [
                            "Scope",
                            "Minimum shipping burden (%)",
                            "Historical total freight (R$)",
                            "Targeted freight (R$)",
                            "Reduction target (%)",
                            "Estimated savings (R$)",
                            "Optimized total freight (R$)",
                            "Effective total reduction (%)",
                            "Annualized savings (R$)",
                        ],
                        "Value": [
                            scope,
                            min_burden,
                            round(total_shipping, 2),
                            round(targeted_freight, 2),
                            reduction,
                            round(savings, 2),
                            round(new_total_cost, 2),
                            round(effective_reduction_pct, 2),
                            round(annualized_savings, 2),
                        ],
                    }
                )
                st.download_button(
                    "Export scenario CSV",
                    data=lambda: csv_bytes(report_df),
                    file_name="clarifyui_savings_report.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

            st.dataframe(
                opportunities,
                hide_index=True,
                alt=f"Top 10 savings opportunities grouped by {group_label.lower()}",
                column_config={
                    group_col: st.column_config.TextColumn(group_label, pinned=True),
                    "orders": st.column_config.NumberColumn("Orders", format="%,d"),
                    "current_freight": st.column_config.NumberColumn("Current freight", format="R$ %,.2f"),
                    "estimated_savings": st.column_config.NumberColumn("Est. savings", format="R$ %,.2f"),
                    "optimized_freight": st.column_config.NumberColumn("Optimized freight", format="R$ %,.2f"),
                },
            )

    st.caption(
        "Estimates represent hypothetical reductions on recorded Olist customer freight charges, "
        "not verified carrier costs. Annualized figures extrapolate the historical monthly average."
    )
