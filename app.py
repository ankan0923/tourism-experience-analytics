# app.py - Tourism Experience Analytics
import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CUSTOM DESIGN
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
.stApp {
    background:
      radial-gradient(circle at 5% 0%, rgba(0,214,160,.17), transparent 30%),
      radial-gradient(circle at 95% 10%, rgba(0,130,100,.12), transparent 28%),
      linear-gradient(135deg, #071411, #091a16 48%, #060d0c);
    color: #edf8f4;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10231e, #0a1714);
    border-right: 1px solid rgba(0,214,160,.2);
}
.block-container { padding-top: 1.5rem; max-width: 1600px; }
h1,h2,h3,h4 { color: #f1fbf7 !important; }
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #19362d, #0e221d);
    border: 1px solid rgba(0,214,160,.3);
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 0 18px rgba(0,214,160,.1);
}
div[data-testid="stMetric"]:hover {
    border-color: #00e0a8;
    box-shadow: 0 0 25px rgba(0,214,160,.2);
}
div[data-testid="stMetricLabel"] { color: #a9c4b9 !important; }
div[data-testid="stMetricValue"] { color: #f5fffb !important; font-weight: 800; }
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    border: 1px solid rgba(0,214,160,.4);
    border-radius: 10px;
    background: linear-gradient(110deg, rgba(0,160,120,.25), rgba(0,214,160,.08));
    color: #eafff7;
    font-weight: 650;
}
.hero {
    padding: 25px 28px;
    border-radius: 20px;
    background: linear-gradient(110deg, rgba(0,120,88,.36), #102620 55%, #081713);
    border: 1px solid rgba(0,214,160,.25);
    box-shadow: 0 0 35px rgba(0,214,160,.09);
    margin-bottom: 20px;
}
.hero-kicker { color: #00e0a8; font-size: .76rem; font-weight: 800; letter-spacing: 2px; }
.hero-title { color: #f2fff9; font-size: 2rem; font-weight: 800; margin: 7px 0; }
.hero-sub { color: #a9c4b9; }
.side-brand { padding: 10px 10px 20px; border-bottom: 1px solid rgba(0,214,160,.2); }
.side-brand .name { font-size: 1rem; font-weight: 800; color: #f1fff9; }
.side-brand .caption { color: #8fa99e; font-size: .72rem; }
div[data-testid="stRadio"] > label { display: none; }
div[data-testid="stRadio"] div[role="radiogroup"] { gap: 7px; }
div[data-testid="stRadio"] div[role="radiogroup"] label {
    background: rgba(255,255,255,.025);
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 8px 11px;
    width: 100%;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(0,214,160,.1);
    border-color: rgba(0,214,160,.25);
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(0,180,130,.27), rgba(0,214,160,.08));
    border-color: rgba(0,214,160,.4);
}
div[data-testid="stRadio"] div[role="radiogroup"] label p { color: #e4f4ed; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# 3. DATA PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Tourism Dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

REQUIRED_COLUMNS = [
    "TransactionId", "UserId", "AttractionId", "Rating", "VisitYear",
    "VisitMonth", "VisitMode", "UserContinent", "UserRegion", "UserCountry",
    "Attraction", "AttractionType", "AttractionArea"
]

EXCEL_FILES = [
    "City.xlsx", "Continent.xlsx", "Country.xlsx", "Mode.xlsx",
    "Region.xlsx", "Transaction.xlsx", "Type.xlsx",
    "Updated_Item.xlsx", "User.xlsx"
]

# 4. DATA PREPARATION
def clean_uploaded_csv(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def build_from_excel(files):
    """Join the nine original Excel tables into one transaction dataset."""
    tables = {}

    for file in files:
        if isinstance(file, (str, os.PathLike)):
            file_name = os.path.basename(file)
        else:
            file_name = file.name

        tables[os.path.splitext(file_name)[0].lower()] = pd.read_excel(file)

    required = {
        "city", "continent", "country", "mode", "region",
        "transaction", "type", "updated_item", "user"
    }
    missing = required - set(tables)
    if missing:
        raise ValueError("Missing Excel files: " + ", ".join(sorted(missing)))

    continent = tables["continent"].copy()
    region = tables["region"].copy()
    country = tables["country"].copy()
    city = tables["city"].copy()
    users = tables["user"].copy()
    items = tables["updated_item"].copy()
    types = tables["type"].copy()
    modes = tables["mode"].copy()
    tx = tables["transaction"].copy()

    # Clean lookup values.
    for frame, col in [
        (continent, "Continent"), (region, "Region"),
        (country, "Country"), (city, "CityName"),
        (types, "AttractionType"), (modes, "VisitMode")
    ]:
        frame[col] = (
            frame[col].astype("string").str.strip()
            .replace("-", "Unknown").fillna("Unknown")
        )

    # Add visitor location information.
    users = users.merge(
        continent[["ContinentId", "Continent"]], on="ContinentId", how="left"
    )
    users = users.merge(
        region[["RegionId", "Region"]], on="RegionId", how="left"
    )
    users = users.merge(
        country[["CountryId", "Country"]], on="CountryId", how="left"
    )
    users["CityId"] = pd.to_numeric(users["CityId"], errors="coerce")
    users = users.merge(
        city[["CityId", "CityName"]], on="CityId", how="left"
    )
    users = users.rename(columns={
        "Continent": "UserContinent",
        "Region": "UserRegion",
        "Country": "UserCountry",
        "CityName": "UserCity"
    })
    users = users[
        ["UserId", "UserContinent", "UserRegion", "UserCountry", "UserCity"]
    ]

    # Add attraction type and attraction area.
    items["AttractionTypeId"] = pd.to_numeric(
        items["AttractionTypeId"], errors="coerce"
    )
    items = items.dropna(subset=["AttractionTypeId"]).copy()
    items["AttractionTypeId"] = items["AttractionTypeId"].astype(int)
    items = items.merge(
        types[["AttractionTypeId", "AttractionType"]],
        on="AttractionTypeId", how="left"
    )

    if "AttractionCityId" in items.columns:
        city_lookup = city[["CityId", "CityName"]].drop_duplicates()
        items = items.merge(
            city_lookup, left_on="AttractionCityId",
            right_on="CityId", how="left"
        )
        items["AttractionArea"] = items["CityName"].fillna("Unknown")
        items = items.drop(columns=["CityId", "CityName"], errors="ignore")
    else:
        items["AttractionArea"] = "Unknown"

    items["AttractionCountry"] = "Indonesia"

    # Clean transaction table and add visit mode.
    tx = tx.drop_duplicates(subset="TransactionId").copy()
    for col in ["Rating", "VisitMonth", "VisitYear"]:
        tx[col] = pd.to_numeric(tx[col], errors="coerce")

    tx = tx[
        tx["Rating"].between(1, 5) & tx["VisitMonth"].between(1, 12)
    ].copy()

    tx = tx.rename(columns={"VisitMode": "VisitModeId"})
    tx = tx.merge(
        modes[["VisitModeId", "VisitMode"]],
        on="VisitModeId", how="left"
    )

    data = tx.merge(users, on="UserId", how="left")
    data = data.merge(items, on="AttractionId", how="left")
    data["VisitDate"] = pd.to_datetime(
        dict(year=data["VisitYear"], month=data["VisitMonth"], day=1),
        errors="coerce"
    )
    data["IsDomestic"] = (
        data["UserCountry"].astype(str)
        == data["AttractionCountry"].astype(str)
    ).astype(int)
    return data


def normalize_dataset(data):
    data = data.copy()
    data.columns = [str(c).strip() for c in data.columns]

    for col in REQUIRED_COLUMNS:
        if col not in data.columns:
            raise ValueError(f"Dataset is missing required column: {col}")

    for col in ["Rating", "VisitYear", "VisitMonth"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.drop_duplicates(subset=["TransactionId"])
    data = data[data["Rating"].between(1, 5)]
    data = data[data["VisitMonth"].between(1, 12)]
    data = data.dropna(subset=["UserId", "AttractionId", "VisitMode"])

    text_cols = [
        "UserContinent", "UserRegion", "UserCountry", "Attraction",
        "AttractionType", "AttractionArea", "VisitMode"
    ]
    for col in text_cols:
        data[col] = data[col].fillna("Unknown").astype(str).str.strip()

    if "AttractionCountry" not in data.columns:
        data["AttractionCountry"] = "Indonesia"

    if "IsDomestic" not in data.columns:
        data["IsDomestic"] = (
            data["UserCountry"] == data["AttractionCountry"]
        ).astype(int)

    data["VisitQuarter"] = ((data["VisitMonth"] - 1) // 3 + 1).astype(int)
    data["VisitDate"] = pd.to_datetime(
        dict(
            year=data["VisitYear"].fillna(2000).astype(int),
            month=data["VisitMonth"].fillna(1).astype(int),
            day=1
        ),
        errors="coerce"
    )
    return data.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_default_data():
    paths = [os.path.join(DATA_DIR, name) for name in EXCEL_FILES]
    if not all(os.path.exists(path) for path in paths):
        return None, None
    return normalize_dataset(build_from_excel(paths)), "Tourism Dataset"


@st.cache_data(show_spinner=False)
def make_attraction_summary(data):
    summary = data.groupby(
        ["AttractionId", "Attraction", "AttractionType", "AttractionArea"],
        dropna=False
    ).agg(
        Visits=("TransactionId", "count"),
        AverageRating=("Rating", "mean"),
        UniqueVisitors=("UserId", "nunique")
    ).reset_index()

    summary["PopularityScore"] = (
        0.6 * summary["Visits"] / max(summary["Visits"].max(), 1)
        + 0.4 * summary["AverageRating"] / 5
    )
    return summary.sort_values("PopularityScore", ascending=False)


# 5. MACHINE LEARNING
REG_CATS = [
    "UserContinent", "UserRegion", "UserCountry",
    "AttractionType", "AttractionArea", "VisitMode"
]
CLF_CATS = [
    "UserContinent", "UserRegion", "UserCountry",
    "AttractionType", "AttractionArea"
]
NUMS = ["VisitYear", "VisitMonth", "VisitQuarter", "IsDomestic"]


def make_pipeline(categorical_cols, model):
    transformer = ColumnTransformer([
        ("category", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUMS)
    ])
    return Pipeline([
        ("preprocessing", transformer),
        ("model", model)
    ])


@st.cache_resource(show_spinner="Training tourism prediction models...")
def train_models(data):
    columns = list(dict.fromkeys(REG_CATS + CLF_CATS + NUMS))
    # VisitMode is already in REG_CATS; do not select it twice.
    model_data = data[columns + ["Rating"]].copy()

    train, test = train_test_split(
        model_data, test_size=0.2, random_state=42
    )
    if len(train) < 10 or len(test) < 2:
        raise ValueError("Please provide at least 15 valid transaction rows.")

    reg_model = make_pipeline(
        REG_CATS,
        RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
    )
    reg_model.fit(train[REG_CATS + NUMS], train["Rating"])
    reg_pred = reg_model.predict(test[REG_CATS + NUMS])

    reg_metrics = {
        "MAE": mean_absolute_error(test["Rating"], reg_pred),
        "RMSE": np.sqrt(mean_squared_error(test["Rating"], reg_pred)),
        "R2": r2_score(test["Rating"], reg_pred)
    }

    clf_model = make_pipeline(
        CLF_CATS,
        RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    )
    clf_model.fit(train[CLF_CATS + NUMS], train["VisitMode"])
    clf_pred = clf_model.predict(test[CLF_CATS + NUMS])
    labels = list(clf_model.named_steps["model"].classes_)

    clf_metrics = {
        "Accuracy": accuracy_score(test["VisitMode"], clf_pred),
        "Macro F1": f1_score(
            test["VisitMode"], clf_pred, average="macro", zero_division=0
        ),
        "Matrix": confusion_matrix(test["VisitMode"], clf_pred, labels=labels),
        "Labels": labels,
        "Report": classification_report(
            test["VisitMode"], clf_pred,
            output_dict=True, zero_division=0
        )
    }
    return reg_model, clf_model, reg_metrics, clf_metrics


def build_input_row(
    continent, region, country, attraction_type, area,
    visit_mode, year, month, domestic
):
    return pd.DataFrame([{
        "UserContinent": continent,
        "UserRegion": region,
        "UserCountry": country,
        "AttractionType": attraction_type,
        "AttractionArea": area,
        "VisitMode": visit_mode,
        "VisitYear": year,
        "VisitMonth": month,
        "VisitQuarter": (month - 1) // 3 + 1,
        "IsDomestic": domestic
    }])


# 6. SIDEBAR
with st.sidebar:
    st.markdown("""
    <div class="side-brand">
        <div style="font-size:1.7rem">🌍</div>
        <div class="name">TOURISM INTELLIGENCE</div>
        <div class="caption">EXPERIENCE ANALYTICS PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### WORKSPACE")
    page = st.radio(
        "Navigation",
        [
            "🏠  Home", "📊  Tourism Overview", "🧭  Explore Attractions",
            "⭐  Recommendations", "🎯  Predict Rating",
            "👥  Predict Visit Mode", "🧪  Model Performance",
            "🗂️  Data Explorer"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("#### DATA SOURCE")
    uploaded_csv = st.file_uploader("Upload prepared tourism CSV", type=["csv"])
    uploaded_excels = st.file_uploader(
        "Or upload all 9 Excel files", type=["xlsx"],
        accept_multiple_files=True
    )
    st.caption("Default folder: Tourism Dataset/")
    st.markdown("---")
    st.caption("Tourism Experience Analytics · ML & Recommendations")


# 7. LOAD DATA
data = None
source_name = None

try:
    if uploaded_csv is not None:
        data = normalize_dataset(clean_uploaded_csv(uploaded_csv))
        source_name = uploaded_csv.name
    elif uploaded_excels:
        data = normalize_dataset(build_from_excel(uploaded_excels))
        source_name = "Uploaded Excel tables"
    else:
        data, source_name = load_default_data()
except Exception as error:
    st.error(f"Could not load data: {error}")

if data is None:
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">TOURISM EXPERIENCE ANALYTICS</div>
      <div class="hero-title">Turn visitor data into better travel experiences.</div>
      <div class="hero-sub">Explore destinations, understand visitor behaviour,
      predict satisfaction and discover attractions.</div>
    </div>
    """, unsafe_allow_html=True)
    st.warning("No dataset loaded. Upload a prepared CSV or all nine Excel files.")
    st.markdown("#### Required prepared CSV columns")
    st.code(", ".join(REQUIRED_COLUMNS))
    st.markdown("""
    **Project folder**
    ```text
    Tourism Experience Analytics/
    ├── app.py
    ├── Tourism Dataset/
    │   ├── City.xlsx
    │   ├── Continent.xlsx
    │   ├── Country.xlsx
    │   ├── Mode.xlsx
    │   ├── Region.xlsx
    │   ├── Transaction.xlsx
    │   ├── Type.xlsx
    │   ├── Updated_Item.xlsx
    │   └── User.xlsx
    └── outputs/
    ```
    """)
    st.stop()

# 8. COMMON METRICS AND HEADER
data = normalize_dataset(data)
attraction_summary = make_attraction_summary(data)

total_visits = len(data)
unique_visitors = data["UserId"].nunique()
unique_attractions = data["AttractionId"].nunique()
avg_rating = data["Rating"].mean()
domestic_share = data["IsDomestic"].mean() * 100

st.markdown(f"""
<div class="hero">
  <div class="hero-kicker">TOURISM EXPERIENCE ANALYTICS / {page.split('  ')[-1].upper()}</div>
  <div class="hero-title">Discover the story behind every journey.</div>
  <div class="hero-sub">A data-driven workspace for tourism trends,
  visitor satisfaction and attraction discovery.</div>
</div>
""", unsafe_allow_html=True)
st.caption(f"Data source: {source_name} · {len(data):,} validated visit records")


# 9. HOME DASHBOARD
if page.startswith("🏠"):
    st.subheader("Platform snapshot")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Visits", f"{total_visits:,}")
    k2.metric("Unique Visitors", f"{unique_visitors:,}")
    k3.metric("Attractions", f"{unique_attractions:,}")
    k4.metric("Average Rating", f"{avg_rating:.2f} / 5")
    k5.metric("Domestic Visitors", f"{domestic_share:.1f}%")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("### Visitor activity")
        monthly = data.groupby(["VisitYear", "VisitMonth"]).size().reset_index(name="Visits")
        monthly["Period"] = pd.to_datetime(
            monthly["VisitYear"].astype(int).astype(str) + "-"
            + monthly["VisitMonth"].astype(int).astype(str) + "-01",
            errors="coerce"
        )
        monthly = monthly.sort_values("Period")
        fig = px.line(
            monthly, x="Period", y="Visits", markers=True,
            template="plotly_dark", color_discrete_sequence=["#00d6a0"]
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=20, b=10), height=330
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Visit purpose")
        modes = data["VisitMode"].value_counts().reset_index()
        modes.columns = ["Visit Mode", "Visits"]
        fig = px.pie(
            modes, names="Visit Mode", values="Visits", hole=.62,
            template="plotly_dark", color_discrete_sequence=px.colors.sequential.Teal
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", height=330, legend_title=""
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Featured attractions")
    st.dataframe(
        attraction_summary[
            ["Attraction", "AttractionType", "AttractionArea",
             "Visits", "AverageRating", "PopularityScore"]
        ].head(8).style.format({
            "AverageRating": "{:.2f}", "PopularityScore": "{:.3f}"
        }),
        use_container_width=True, hide_index=True
    )

    st.markdown("### Platform features")
    a, b, c = st.columns(3)
    a.info("📊 **Tourism insights**\n\nExplore visitor demand and satisfaction.")
    b.info("🎯 **Machine learning**\n\nPredict ratings and likely visit modes.")
    c.info("⭐ **Recommendations**\n\nDiscover popular and similar attractions.")


# 10. TOURISM OVERVIEW
elif page.startswith("📊"):
    st.subheader("Tourism performance overview")
    f1, f2, f3 = st.columns(3)

    years = sorted(data["VisitYear"].dropna().astype(int).unique())
    modes = sorted(data["VisitMode"].dropna().unique())
    areas = sorted(data["AttractionArea"].dropna().unique())

    selected_years = f1.multiselect("Visit year", years, default=years)
    selected_modes = f2.multiselect("Visit mode", modes, default=modes)
    selected_areas = f3.multiselect("Attraction area", areas, default=areas)

    view = data[
        data["VisitYear"].isin(selected_years)
        & data["VisitMode"].isin(selected_modes)
        & data["AttractionArea"].isin(selected_areas)
    ]

    a, b, c, d = st.columns(4)
    a.metric("Filtered Visits", f"{len(view):,}")
    b.metric("Visitors", f"{view['UserId'].nunique():,}")
    c.metric("Average Rating", f"{view['Rating'].mean():.2f}" if len(view) else "—")
    d.metric("Attraction Types", f"{view['AttractionType'].nunique():,}")

    tab1, tab2 = st.tabs(["Visitor & demand", "Satisfaction & geography"])
    with tab1:
        left, right = st.columns(2)
        with left:
            by_month = view.groupby("VisitMonth").size().reindex(
                range(1, 13), fill_value=0
            ).reset_index(name="Visits")
            by_month.columns = ["Month", "Visits"]
            fig = px.bar(
                by_month, x="Month", y="Visits", template="plotly_dark",
                color="Visits", color_continuous_scale="Teal"
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            by_area = view["AttractionArea"].value_counts().reset_index()
            by_area.columns = ["Area", "Visits"]
            fig = px.bar(
                by_area, x="Area", y="Visits", template="plotly_dark",
                color="Visits", color_continuous_scale="Teal"
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        left, right = st.columns(2)
        with left:
            rating_area = view.groupby("AttractionArea")["Rating"].mean().reset_index()
            fig = px.bar(
                rating_area, x="AttractionArea", y="Rating",
                template="plotly_dark", color="Rating",
                color_continuous_scale="Viridis", range_y=[0, 5]
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            geo = view.groupby("UserCountry").agg(
                Visits=("TransactionId", "count"),
                Visitors=("UserId", "nunique")
            ).reset_index().sort_values("Visits", ascending=False).head(12)
            fig = px.bar(
                geo, x="Visits", y="UserCountry", orientation="h",
                template="plotly_dark", color="Visits",
                color_continuous_scale="Teal"
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                yaxis={"categoryorder": "total ascending"}
            )
            st.plotly_chart(fig, use_container_width=True)


# 11. ATTRACTION EXPLORER
elif page.startswith("🧭"):
    st.subheader("Explore attraction portfolio")
    c1, c2, c3 = st.columns(3)

    type_options = ["All"] + sorted(attraction_summary["AttractionType"].unique())
    area_options = ["All"] + sorted(attraction_summary["AttractionArea"].unique())
    chosen_type = c1.selectbox("Attraction type", type_options)
    chosen_area = c2.selectbox("Area", area_options)
    max_visits = int(max(1, attraction_summary["Visits"].max()))
    minimum_visits = c3.slider("Minimum visit count", 1, max_visits, 1)

    view = attraction_summary.copy()
    if chosen_type != "All":
        view = view[view["AttractionType"] == chosen_type]
    if chosen_area != "All":
        view = view[view["AttractionArea"] == chosen_area]
    view = view[view["Visits"] >= minimum_visits]

    st.metric("Matching attractions", f"{len(view):,}")
    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            view, x="Visits", y="AverageRating", size="UniqueVisitors",
            color="AttractionType", hover_name="Attraction",
            template="plotly_dark", size_max=35
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        top = view.sort_values("Visits", ascending=False).head(12)
        fig = px.bar(
            top.sort_values("Visits"), x="Visits", y="Attraction",
            orientation="h", color="AverageRating",
            template="plotly_dark", color_continuous_scale="Teal"
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        view.sort_values("PopularityScore", ascending=False),
        use_container_width=True, hide_index=True
    )


# 12. RECOMMENDATIONS
elif page.startswith("⭐"):
    st.subheader("Attraction recommendations")
    tab1, tab2 = st.tabs(["Popular attractions", "Similar attractions"])

    with tab1:
        c1, c2 = st.columns(2)
        rec_types = sorted(attraction_summary["AttractionType"].unique())
        rec_areas = sorted(attraction_summary["AttractionArea"].unique())
        rec_type = c1.selectbox("Preferred type", ["Any"] + rec_types)
        rec_area = c2.selectbox("Preferred area", ["Any"] + rec_areas)
        top_n = st.slider("Number of recommendations", 3, 20, 8)

        recs = attraction_summary.copy()
        if rec_type != "Any":
            recs = recs[recs["AttractionType"] == rec_type]
        if rec_area != "Any":
            recs = recs[recs["AttractionArea"] == rec_area]
        recs = recs.sort_values("PopularityScore", ascending=False).head(top_n)

        st.caption("Popularity score combines visit volume (60%) and rating (40%).")
        st.dataframe(
            recs[[
                "Attraction", "AttractionType", "AttractionArea",
                "Visits", "UniqueVisitors", "AverageRating", "PopularityScore"
            ]].style.format({
                "AverageRating": "{:.2f}", "PopularityScore": "{:.3f}"
            }),
            use_container_width=True, hide_index=True
        )
        st.download_button(
            "Download recommendations CSV",
            recs.to_csv(index=False).encode("utf-8"),
            "tourism_recommendations.csv", "text/csv"
        )

    with tab2:
        names = sorted(attraction_summary["Attraction"].unique())
        selected_name = st.selectbox("Choose an attraction you like", names)
        selected = attraction_summary[
            attraction_summary["Attraction"] == selected_name
        ].iloc[0]

        similar = attraction_summary[
            attraction_summary["AttractionId"] != selected["AttractionId"]
        ].copy()
        similar["TypeMatch"] = (
            similar["AttractionType"] == selected["AttractionType"]
        ).astype(int)
        similar["AreaMatch"] = (
            similar["AttractionArea"] == selected["AttractionArea"]
        ).astype(int)
        similar["SimilarityScore"] = (
            similar["TypeMatch"] * 2 + similar["AreaMatch"]
        )
        similar = similar.sort_values(
            ["SimilarityScore", "PopularityScore"], ascending=False
        ).head(top_n)

        st.write(
            f"Selected: **{selected_name}** · "
            f"{selected['AttractionType']} · {selected['AttractionArea']}"
        )
        st.dataframe(
            similar[[
                "Attraction", "AttractionType", "AttractionArea",
                "Visits", "AverageRating", "SimilarityScore", "PopularityScore"
            ]],
            use_container_width=True, hide_index=True
        )


# 13. MODEL PAGES
elif (
    page.startswith("🎯")
    or page.startswith("👥")
    or page.startswith("🧪")
):
    try:
        reg_model, clf_model, reg_metrics, clf_metrics = train_models(data)
    except Exception as error:
        st.error(f"Model training failed: {error}")
        st.info("Check dataset size and make sure VisitMode contains valid classes.")
        st.stop()

    continents = sorted(data["UserContinent"].unique())
    regions = sorted(data["UserRegion"].unique())
    countries = sorted(data["UserCountry"].unique())
    types = sorted(data["AttractionType"].unique())
    areas = sorted(data["AttractionArea"].unique())
    modes = sorted(data["VisitMode"].unique())

    if page.startswith("🎯"):
        st.subheader("Predict visitor rating")
        st.write("Estimate a visitor's attraction rating from the selected details.")

        with st.form("rating_form"):
            c1, c2, c3 = st.columns(3)
            continent = c1.selectbox("Visitor continent", continents)
            region = c2.selectbox("Visitor region", regions)
            country = c3.selectbox("Visitor country", countries)
            attraction_type = c1.selectbox("Attraction type", types)
            area = c2.selectbox("Attraction area", areas)
            visit_mode = c3.selectbox("Visit mode", modes)

            default_year = int(data["VisitYear"].median())
            year = c1.number_input(
                "Visit year", min_value=2000, max_value=2035,
                value=max(2000, min(2035, default_year))
            )
            month = c2.selectbox("Visit month", list(range(1, 13)))
            visitor_type = c3.selectbox(
                "Visitor type", ["International", "Domestic"]
            )
            submitted = st.form_submit_button("Predict visitor rating")

        if submitted:
            row = build_input_row(
                continent, region, country, attraction_type, area,
                visit_mode, int(year), int(month),
                int(visitor_type == "Domestic")
            )
            prediction = float(reg_model.predict(row[REG_CATS + NUMS])[0])
            prediction = float(np.clip(prediction, 1, 5))

            st.markdown("### Prediction result")
            st.metric("Estimated visitor rating", f"{prediction:.2f} / 5")
            st.progress(prediction / 5)
            st.caption("Model estimate only; actual satisfaction may differ.")

    elif page.startswith("👥"):
        st.subheader("Predict visitor visit mode")
        st.write("Predict the likely visit mode from visitor and attraction details.")

        with st.form("mode_form"):
            c1, c2, c3 = st.columns(3)
            continent = c1.selectbox("Visitor continent", continents)
            region = c2.selectbox("Visitor region", regions)
            country = c3.selectbox("Visitor country", countries)
            attraction_type = c1.selectbox("Attraction type", types)
            area = c2.selectbox("Attraction area", areas)

            default_year = int(data["VisitYear"].median())
            year = c3.number_input(
                "Visit year", min_value=2000, max_value=2035,
                value=max(2000, min(2035, default_year))
            )
            month = c1.selectbox("Visit month", list(range(1, 13)))
            visitor_type = c2.selectbox(
                "Visitor type", ["International", "Domestic"]
            )
            submitted = st.form_submit_button("Predict visit mode")

        if submitted:
            default_mode = str(data["VisitMode"].mode().iloc[0])
            row = build_input_row(
                continent, region, country, attraction_type, area,
                default_mode, int(year), int(month),
                int(visitor_type == "Domestic")
            )
            predicted = clf_model.predict(row[CLF_CATS + NUMS])[0]
            probabilities = clf_model.predict_proba(row[CLF_CATS + NUMS])[0]

            st.markdown("### Prediction result")
            st.metric("Most likely visit mode", str(predicted))

            probability_df = pd.DataFrame({
                "Visit Mode": clf_model.named_steps["model"].classes_,
                "Probability": probabilities
            }).sort_values("Probability", ascending=True)

            fig = px.bar(
                probability_df, x="Probability", y="Visit Mode",
                orientation="h", template="plotly_dark",
                color="Probability", color_continuous_scale="Teal",
                range_x=[0, 1]
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.subheader("Model performance and validation")
        st.markdown("#### Regression — rating prediction")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{reg_metrics['MAE']:.3f}")
        b.metric("RMSE", f"{reg_metrics['RMSE']:.3f}")
        c.metric("R²", f"{reg_metrics['R2']:.3f}")

        st.markdown("#### Classification — visit mode")
        a, b = st.columns(2)
        a.metric("Accuracy", f"{clf_metrics['Accuracy']:.2%}")
        b.metric("Macro F1", f"{clf_metrics['Macro F1']:.3f}")

        fig = px.imshow(
            clf_metrics["Matrix"],
            x=clf_metrics["Labels"], y=clf_metrics["Labels"],
            text_auto=True, color_continuous_scale="Teal",
            aspect="auto",
            labels={"x": "Predicted", "y": "Actual", "color": "Count"}
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Classification report")
        report = pd.DataFrame(clf_metrics["Report"]).T
        st.dataframe(report.round(3), use_container_width=True)
        st.caption("Metrics are measured on a held-out test dataset.")


# 14. DATA EXPLORER
elif page.startswith("🗂️"):
    st.subheader("Dataset explorer")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{data.shape[0]:,}")
    c2.metric("Columns", f"{data.shape[1]:,}")
    c3.metric("Duplicate rows", f"{data.duplicated().sum():,}")

    search = st.text_input("Search attraction, country, type or visit mode")
    view = data.copy()

    if search:
        mask = view.astype(str).apply(
            lambda col: col.str.contains(search, case=False, na=False)
        ).any(axis=1)
        view = view[mask]

    st.dataframe(view.head(2000), use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered data",
        view.to_csv(index=False).encode("utf-8"),
        "tourism_filtered_data.csv", "text/csv"
    )

    with st.expander("Data quality summary"):
        quality = pd.DataFrame({
            "Missing values": data.isna().sum(),
            "Missing %": (data.isna().mean() * 100).round(2),
            "Data type": data.dtypes.astype(str)
        }).sort_values("Missing %", ascending=False)
        st.dataframe(quality, use_container_width=True)

        st.markdown("#### Rating distribution")
        rating_counts = data["Rating"].value_counts().sort_index().reset_index()
        rating_counts.columns = ["Rating", "Count"]
        fig = px.bar(
            rating_counts, x="Rating", y="Count",
            template="plotly_dark", color="Count",
            color_continuous_scale="Teal"
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
