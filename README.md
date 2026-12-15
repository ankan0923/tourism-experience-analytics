# 🌍 Tourism Experience Analytics

Classification, rating prediction and attraction recommendations from tourist visit data, with an interactive Streamlit dashboard.

The project cleans and merges 9 related Excel tables into one visit-level dataset, explores tourism trends, trains machine-learning models to predict **how happy a visitor will be** (rating) and **how they travel** (visit mode), and suggests attractions to visit. Everything is available in a Jupyter notebook (analysis) and a Streamlit app (exploration and predictions).

---

## ✨ What it does

| Task | Goal | Approach |
|---|---|---|
| **Data cleaning** | One trustworthy table from 9 sources | Fix placeholders, missing values, wrong attraction areas, fake attraction rows |
| **EDA** | Understand visitors and attractions | Rating, visit mode, month/year trends, source markets, attraction types |
| **Regression** | Predict the rating (1-5) a visitor gives | Random Forest Regressor |
| **Classification** | Predict visit mode (Couples, Family, Friends, Solo, Business) | Random Forest Classifier (balanced class weights) |
| **Recommendation** | Suggest attractions | Popularity score + content-based similarity (type and area) |
| **App** | Let anyone explore and get predictions | Streamlit + Plotly |

---

## 📁 Project structure

```text
tourism-experience-analytics/
├── app.py                    # Streamlit application
├── Tourism_Analysis.ipynb    # Full analysis: cleaning, EDA, models, recommender
├── requirements.txt          # Python dependencies
├── README.md
├── .gitignore
├── Tourism Dataset/          # The 9 source Excel files
│   ├── City.xlsx
│   ├── Continent.xlsx
│   ├── Country.xlsx
│   ├── Mode.xlsx
│   ├── Region.xlsx
│   ├── Transaction.xlsx
│   ├── Type.xlsx
│   ├── Updated_Item.xlsx
│   └── User.xlsx
└── outputs/                  # Created by the notebook (models, recommendation tables)
```

---

## 📊 Dataset

| Table | Rows | What it holds |
|---|---:|---|
| Transaction | 52,930 | Each visit: user, year, month, visit mode, attraction, rating |
| User | 33,530 | Visitor continent, region, country, city |
| Updated_Item | 1,698 | Attractions (only 30 are real, see cleaning) |
| City / Country / Region / Continent | 9,143 / 165 / 22 / 6 | Location lookups |
| Type / Mode | 17 / 6 | Attraction types and visit modes |

After cleaning: **52,930 visits · 33,530 visitors · 30 attractions** in Bali, Malang and Yogyakarta (Indonesia). The average rating is **4.16** and 79% of visits are rated 4 or 5.

---

## 🧹 Data cleaning highlights

- Replaced the `-` placeholders and missing names in the lookup tables with `Unknown`.
- Fixed upper-case country names (`NIGERIA` becomes `Nigeria`) and "countries" that are really continent names.
- Filled 4 missing visitor city ids and corrected visitor regions using the country table.
- Dropped **1,668 placeholder attractions** (text types such as "Temple", generic addresses, zero visits) and kept the **30 real attractions**.
- Fixed attraction locations: the city table links them to Cameroon/Chad, but the names and addresses are in Indonesia. They are mapped to **Bali, Malang and Yogyakarta**.
- Built readable visitor city labels such as `Sydney (Australia)` and a single `VisitDate` (the data has no day, so the 1st of the month is used).
- Checked ratings (1-5), months (1-12) and duplicate transaction ids. No rows needed removing.

---

## 🤖 Modelling

**Honest evaluation setup:** the data is split **by user** (80/20), so no visitor appears in both train and test. Attraction statistics (visit count, average rating, domestic share) are calculated from training rows only to avoid target leakage.

**Features:** visitor continent/region/country, attraction type and area, visit mode (regression only), year, month, quarter, domestic or international visitor, and attraction history.

### Results (held-out test users)

| Model | Metric | Result |
|---|---|---|
| Rating prediction (Random Forest) | MAE / RMSE / R² | 0.729 / 0.929 / 0.053 |
| Visit mode (Random Forest, balanced) | Accuracy / Macro F1 | 33.9% / 0.267 |

### How to read these results

- **Ratings are hard to predict.** 79% of visits are rated 4-5, and the rating depends mainly on *which attraction* it is, not on who the visitor is. The model is a small step up from guessing the average, so use it to spot weaker attractions rather than to predict one person's exact score.
- **Visit mode is only partly predictable.** Business visits are about 1% of the data, so the classifier is balanced to recognise small groups. That lowers plain accuracy but raises macro F1. Treat it as a soft signal for marketing, not a hard label.

### Recommendation system

- **Popular attractions:** `0.6 × normalised visits + 0.4 × average rating / 5`, filterable by type and area.
- **Similar attractions:** content-based score (`2 × same type + 1 × same area`), ties broken by popularity.

---

## 🖥️ Streamlit app

| Page | What you can do |
|---|---|
| 🏠 Home | KPI cards, monthly activity, visit purpose, featured attractions |
| 📊 Tourism Overview | Filter by year, visit mode and area; demand and satisfaction charts; top source countries |
| 🧭 Explore Attractions | Filter by type, area and minimum visits; popularity vs rating |
| ⭐ Recommendations | Popular attractions and "similar to the one I like" lists, with CSV download |
| 🎯 Predict Rating | Estimate a visitor's rating from their details |
| 👥 Predict Visit Mode | Likely visit mode with a probability chart |
| 🧪 Model Performance | Metrics, confusion matrix and classification report |
| 🗂️ Data Explorer | Search the data, download it, and check data quality |

The app reads the Excel files from `Tourism Dataset/` by default. You can also upload a prepared CSV or all 9 Excel files from the sidebar. The models are trained when the app starts and cached, so the first load takes a few seconds.

---

## 🚀 Getting started

**1. Clone and install**

```bash
git clone https://github.com/<your-username>/tourism-experience-analytics.git
cd tourism-experience-analytics

python -m venv venv
# Windows: venv\Scripts\activate    |    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

**2. Run the notebook**

Open `Tourism_Analysis.ipynb` and set the data folder in the "Load the data" cell:

```python
data_folder = "Tourism Dataset"
```

Then choose *Run All*. The trained models and recommendation tables are saved to `outputs/`.

**3. Run the app**

```bash
streamlit run app.py
```

The app opens at **[Explore the live dashboard](https://iftjtngtfjbwr35ugpmqut.streamlit.app/)**
.

---

## 💡 Key insights

- **Hotspots:** Sacred Monkey Forest Sanctuary, Waterbom Bali and Tegalalang Rice Terrace take about half of all visits. **Bali receives 85%** of visits.
- **Fix first:** Kuta Beach (3.42 stars, 2,765 visits) and Seminyak Beach (3.80 stars) are busy but rated lowest.
- **Hidden gems:** Mount Semeru Volcano (4.70), Bromo Tengger Semeru National Park (4.61) and Khayangan Reflexology & Massage (4.57) are highly rated but rarely visited.
- **Source markets:** Australia (about 26% of visitors), the UK and the USA lead.
- **Targeting:** Water Parks are mostly Family visits (61%), National Parks over-index for Friends, and street markets for Solo travellers.
- **Trends:** visits peaked in 2016 and collapsed in 2020 (COVID). August and September are the busiest months.

---

## ⚠️ Limitations

- Only 30 attractions, and most users visited just one or two, so personalised collaborative filtering is not practical. The recommender is popularity and content based.
- The data has year and month only (no day), so weekday/weekend effects cannot be studied.
- Model scores are modest (see above). More signals, such as visitor age, trip length, budget or review text, would be needed to improve them.
- Almost all attractions are in Bali, so findings do not generalise to other destinations.

## 🔭 Possible improvements

- Collaborative filtering or a hybrid recommender (and ranking metrics such as MAP@K)
- Hyper-parameter tuning and gradient boosting models
- Time-based validation
- Deploy the app on Streamlit Community Cloud

---

## 🛠️ Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Plotly · Streamlit · joblib · Jupyter
