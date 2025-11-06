# Phia Social & Search Dashboard
# Prototype built with synthetic data to demonstrate internal performance reporting
# Author: Andrew Talone

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime

st.set_page_config(
    page_title="Phia Social & Search Dashboard",
    layout="wide"
)

# ---------- CUSTOM CSS FOR PHIA BRANDING ---------- #
st.markdown("""
    <style>
    /* Import a clean, elegant font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styling */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Main title styling */
    h1 {
        color: #2c3e50;
        font-weight: 300;
        letter-spacing: 0.5px;
        font-size: 2.8rem !important;
        margin-bottom: 2rem !important;
    }
    
    /* Subheader styling */
    h2, h3 {
        color: #34495e;
        font-weight: 500;
        letter-spacing: 0.3px;
    }
    
    /* Metric containers */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        color: #2980b9;
        font-weight: 600;
    }
    
    [data-testid="stMetricLabel"] {
        color: #5d6d7e;
        font-weight: 500;
        font-size: 0.95rem;
    }
    
    /* Cards and containers */
    .stPlotlyChart {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 1rem 0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #34495e 0%, #2c3e50 100%);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label {
        color: #ecf0f1 !important;
    }
    
    [data-testid="stSidebar"] h1 {
        color: #ffffff !important;
        font-size: 1.5rem !important;
        font-weight: 500 !important;
    }
    
    /* Multiselect styling */
    .stMultiSelect [data-baseweb="tag"] {
        background-color: #3498db;
        border-radius: 6px;
    }
    
    /* Buttons */
    .stButton button {
        background-color: #3498db;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        background-color: #2980b9;
        box-shadow: 0 4px 12px rgba(52, 152, 219, 0.3);
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: white;
        border-radius: 8px;
        font-weight: 500;
        color: #34495e;
    }
    
    /* Warning/info boxes */
    .stAlert {
        border-radius: 8px;
        border-left: 4px solid #3498db;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- 1. DATA LOADERS ---------- #

@st.cache_data
def load_instagram(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    
    # Drop completely empty columns that cause Arrow serialization issues
    df = df.dropna(axis=1, how='all')
    
    # Drop problematic text columns that can't be serialized (like "Average Value")
    # These columns with descriptive text aren't needed for analysis
    text_columns_to_drop = [col for col in df.columns if df[col].dtype == 'object' 
                            and df[col].astype(str).str.contains('×|reached', case=False, na=False).any()]
    if text_columns_to_drop:
        df = df.drop(columns=text_columns_to_drop)
    
    df["publish_ts"] = pd.to_datetime(df["publish_ts"], errors="coerce")
    df["date"] = df["publish_ts"].dt.date

    # Avoid division by zero
    df["reach_safe"] = df["reach"].replace(0, np.nan)
    df["impressions_safe"] = df["impressions"].replace(0, np.nan)

    # KPIs
    df["engagement"] = df["likes"] + df["comments"] + df["shares"] + df["saves"]
    df["engagement_rate"] = (df["engagement"] / df["reach_safe"]) * 100
    df["interaction_rate_per_impression"] = (
        (df["likes"] + df["comments"] + df["shares"]) / df["impressions_safe"]
    ) * 100
    df["ctr"] = (df["link_clicks"] / df["reach_safe"]) * 100
    df["profile_visit_rate"] = (df["profile_visits"] / df["reach_safe"]) * 100
    df["impressions_to_reach_ratio"] = df["impressions_safe"] / df["reach_safe"]
    df["views_per_follower"] = df["views"] / df["followers_at_post"]
    df["follower_efficiency"] = df["reach_safe"] / df["followers_at_post"]

    # Normalize columns for unified schema
    df["platform"] = "Instagram"
    df["reach_unified"] = df["reach_safe"]
    df["views_unified"] = df["views"]
    df["completion_rate_pct"] = np.nan
    df["avg_watch_rate"] = np.nan

    return df


@st.cache_data
def load_tiktok(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    
    # Drop completely empty columns that cause Arrow serialization issues
    df = df.dropna(axis=1, how='all')
    
    # Drop problematic text columns that can't be serialized
    text_columns_to_drop = [col for col in df.columns if df[col].dtype == 'object' 
                            and df[col].astype(str).str.contains('×|reached', case=False, na=False).any()]
    if text_columns_to_drop:
        df = df.drop(columns=text_columns_to_drop)
    
    df["publish_ts"] = pd.to_datetime(df["publish_ts"], errors="coerce")
    df["date"] = df["publish_ts"].dt.date

    # Avoid division by zero
    df["unique_viewers_safe"] = df["unique_viewers"].replace(0, np.nan)
    df["views_safe"] = df["views"].replace(0, np.nan)

    # KPIs
    df["engagement"] = df["likes"] + df["comments"] + df["shares"] + df["saves"]
    df["engagement_rate"] = (df["engagement"] / df["unique_viewers_safe"]) * 100
    df["interaction_rate_per_impression"] = (
        (df["likes"] + df["comments"] + df["shares"]) / df["views_safe"]
    ) * 100
    df["ctr"] = (df["link_clicks"] / df["unique_viewers_safe"]) * 100
    df["profile_visit_rate"] = (df["profile_views"] / df["unique_viewers_safe"]) * 100
    df["views_per_follower"] = df["views_safe"] / df["followers_at_post"]
    df["follower_efficiency"] = df["unique_viewers_safe"] / df["followers_at_post"]

    # Watch/retention
    df["avg_watch_rate"] = (df["avg_watch_sec"] / df["duration_sec"]) * 100
    df["completion_rate_pct"] = df["completion_rate"] * 100

    # Normalize schema
    df["platform"] = "TikTok"
    df["reach_unified"] = df["unique_viewers_safe"]
    df["views_unified"] = df["views_safe"]
    df["impressions_to_reach_ratio"] = np.nan  # TikTok doesn't use impressions in your file

    return df


@st.cache_data
def load_google_trends(path: str) -> pd.DataFrame:
    # Read using a flexible encoding that works for most Excel-exported CSVs
    df = pd.read_csv(path, encoding="ISO-8859-1")

    # Standardize columns (Google Trends often labels them differently)
    # Rename the first column to 'date' and the second to 'search_interest'
    df = df.rename(columns={
        df.columns[0]: "date",
        df.columns[1]: "search_interest"
    })

    # Convert date column to datetime with explicit format to avoid warning
    df["date"] = pd.to_datetime(df["date"], format='mixed', errors="coerce")
    df["date"] = df["date"].dt.date  # Convert to date object to match social data

    # Ensure numeric search interest (drop blanks or non-numeric)
    df["search_interest"] = pd.to_numeric(df["search_interest"], errors="coerce").fillna(0)

    return df


# ---------- 2. LOAD ALL DATA ---------- #

instagram = load_instagram("instagram_metrics.xlsx")
tiktok = load_tiktok("tiktok_insights.xlsx")
trends = load_google_trends("seed_google_trends.csv")

# Unified social dataset (Instagram + TikTok only) - KEEP ALL ROWS BEFORE FILTERING
social_unfiltered = pd.concat([instagram, tiktok], ignore_index=True, sort=False)

# Some rows may not have dates (if publish_ts is NaT); drop those for time-based plots
social = social_unfiltered.dropna(subset=["date"])

# Daily social aggregates (all platforms combined)
social_daily = (
    social.groupby("date")
    .agg(
        total_views=("views_unified", "sum"),
        total_reach=("reach_unified", "sum"),
        avg_engagement_rate=("engagement_rate", "mean"),
        avg_ctr=("ctr", "mean"),
    )
    .reset_index()
)

social_daily = social_daily.merge(trends, on="date", how="left")

# ---------- 3. SIDEBAR FILTERS ---------- #

st.sidebar.title("Filters")

min_date = social["date"].min()
max_date = social["date"].max()

date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

# Generate platform options from the UNFILTERED social data
platform_options = sorted(social_unfiltered["platform"].dropna().unique().tolist())
selected_platforms = st.sidebar.multiselect(
    "Platforms",
    options=platform_options,
    default=platform_options,
)

# Generate campaign options from UNFILTERED social data as well
campaigns = sorted(social_unfiltered["campaign"].dropna().unique().tolist())
selected_campaigns = st.sidebar.multiselect(
    "Campaigns (Optional)",
    options=campaigns,
    default=campaigns,
)

# Apply filters
filtered = social[
    (social["date"] >= start_date)
    & (social["date"] <= end_date)
    & (social["platform"].isin(selected_platforms))
    & (social["campaign"].isin(selected_campaigns))
]

filtered_daily = (
    filtered.groupby("date")
    .agg(
        total_views=("views_unified", "sum"),
        total_reach=("reach_unified", "sum"),
        avg_engagement_rate=("engagement_rate", "mean"),
        avg_ctr=("ctr", "mean"),
    )
    .reset_index()
    .merge(trends, on="date", how="left")
)

# ---------- 4. TOP-LEVEL METRICS ---------- #

st.title("Phia Social & Search Dashboard")

col1, col2, col3, col4 = st.columns(4)

total_views = filtered["views_unified"].sum()
total_reach = filtered["reach_unified"].sum()
avg_engagement_rate = filtered["engagement_rate"].mean()
avg_completion_rate = filtered["completion_rate_pct"].mean()  # TikTok only; IG will be NaN
avg_search_interest = filtered_daily["search_interest"].mean()

col1.metric("Total Views", f"{int(total_views):,}")
col2.metric("Total Reach", f"{int(total_reach):,}")
col3.metric("Average Engagement Rate", f"{avg_engagement_rate:.2f}%")
col4.metric("Average Search Interest", f"{(avg_search_interest or 0):.1f}")

# ---------- 5. SOCIAL VS SEARCH TREND ---------- #

st.subheader("Social Performance vs Google Search Interest")

if not filtered_daily.empty:
    df_plot = filtered_daily.copy()

    if df_plot["total_views"].max() > 0:
        df_plot["Normalized Views"] = df_plot["total_views"] / df_plot["total_views"].max()
    else:
        df_plot["Normalized Views"] = 0

    df_plot["Normalized Search Interest"] = df_plot["search_interest"] / 100.0

    trend_fig = px.line(
        df_plot,
        x="date",
        y=["Normalized Views", "Normalized Search Interest"],
        labels={"value": "Normalized Value", "date": "Date", "variable": "Metric"},
        title="Normalized Views vs Normalized Search Interest",
        color_discrete_map={
            "Normalized Views": "#3498db",
            "Normalized Search Interest": "#95a5a6"
        }
    )
    trend_fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Normalized Value",
        legend_title="Metric",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Inter, sans-serif", color="#34495e")
    )
    st.plotly_chart(trend_fig, use_container_width=True)
else:
    st.info("No data available for the selected date range and filters.")

# ---------- 6. PLATFORM-SPECIFIC SECTION ---------- #

st.subheader("Platform Performance")

# For the detailed view, allow Google as well
platform_display_map = {
    "Instagram": "Instagram",
    "TikTok": "TikTok",
    "Google": "Google Search"
}
platform_tab_options = platform_options + ["Google"]

platform_tab = st.selectbox(
    "View Detailed Metrics For:",
    options=platform_tab_options,
    format_func=lambda x: platform_display_map.get(x, x.title())
)

# Branch: Google view uses trends data, others use social posts
if platform_tab == "Google":
    google_filtered = trends[
        (trends["date"] >= start_date) & (trends["date"] <= end_date)
    ]

    if google_filtered.empty:
        st.warning("No Google Search data available for the selected range.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        avg_interest = google_filtered["search_interest"].mean()
        peak_interest = google_filtered["search_interest"].max()
        zero_days = (google_filtered["search_interest"] == 0).sum()
        volatility = google_filtered["search_interest"].std()

        c1.metric("Average Search Interest", f"{avg_interest:.1f}")
        c2.metric("Peak Search Interest", f"{peak_interest:.0f}")
        c3.metric("Zero-Interest Days", f"{zero_days}")
        c4.metric("Interest Volatility", f"{volatility:.1f}")

        ts_google = google_filtered.sort_values("date")
        fig_google = px.line(
            ts_google,
            x="date",
            y="search_interest",
            title="Google Search Interest Over Time",
            labels={"date": "Date", "search_interest": "Search Interest"}
        )
        fig_google.update_traces(line_color='#3498db')
        fig_google.update_layout(
            xaxis_title="Date",
            yaxis_title="Search Interest",
            legend_title="Metric",
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Inter, sans-serif", color="#34495e")
        )
        st.plotly_chart(fig_google, use_container_width=True)

        st.markdown("### Daily Google Search Interest")
        st.dataframe(ts_google, use_container_width=True)

else:
    platform_data = filtered[filtered["platform"] == platform_tab]

    if platform_data.empty:
        st.warning(f"No posts for {platform_display_map.get(platform_tab, platform_tab)} in the selected date range.")
    else:
        display_name = platform_display_map.get(platform_tab, platform_tab)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            f"{display_name} Avg Engagement Rate",
            f"{platform_data['engagement_rate'].mean():.2f}%",
        )
        c2.metric(
            f"{display_name} Avg CTR",
            f"{platform_data['ctr'].mean():.3f}%",
        )
        c3.metric(
            f"{display_name} Views per Follower",
            f"{platform_data['views_per_follower'].mean():.2f}",
        )
        c4.metric(
            f"{display_name} Follower Efficiency",
            f"{platform_data['follower_efficiency'].mean():.2f}",
        )

        # Time-series engagement for this platform with clean labels
        ts_platform = (
            platform_data.groupby("date")
            .agg(
                **{
                    "Average Engagement Rate (%)": ("engagement_rate", "mean"),
                    "Total Views": ("views_unified", "sum"),
                }
            )
            .reset_index()
        )

        fig_platform = px.line(
            ts_platform,
            x="date",
            y=["Average Engagement Rate (%)", "Total Views"],
            labels={"value": "Metric Value", "date": "Date", "variable": "Metric"},
            title=f"{display_name} — Engagement & Views Over Time",
            color_discrete_map={
                "Average Engagement Rate (%)": "#3498db",
                "Total Views": "#95a5a6"
            }
        )
        fig_platform.update_layout(
            xaxis_title="Date",
            yaxis_title="Metric Value",
            legend_title="Metric",
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Inter, sans-serif", color="#34495e")
        )
        st.plotly_chart(fig_platform, use_container_width=True)

        # Top content table
        st.markdown("### Top Posts by Engagement Rate")
        top_posts = (
            platform_data.sort_values("engagement_rate", ascending=False)
            .loc[:, [
                "content_id",
                "publish_ts",
                "campaign",
                "theme",
                "views_unified",
                "reach_unified",
                "engagement_rate",
                "ctr",
                "profile_visit_rate",
            ]]
            .head(15)
        )

        # Rename columns for nicer display
        top_posts = top_posts.rename(columns={
            "content_id": "Content ID",
            "publish_ts": "Published",
            "campaign": "Campaign",
            "theme": "Theme",
            "views_unified": "Views",
            "reach_unified": "Reach",
            "engagement_rate": "Engagement Rate (%)",
            "ctr": "CTR (%)",
            "profile_visit_rate": "Profile Visit Rate (%)",
        })

        st.dataframe(top_posts, use_container_width=True)

# ---------- 7. RAW DATA (OPTIONAL) ---------- #

with st.expander("Show Raw Filtered Data"):
    st.dataframe(filtered, use_container_width=True)
