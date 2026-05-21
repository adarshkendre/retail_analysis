import streamlit as st
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Sales Analysis & Forecasting",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #0f172a; }
.stApp { background: #f0f4f8; color: #0f172a; }

.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px; padding: 36px 44px; margin-bottom: 28px; color: white;
    box-shadow: 0 8px 32px rgba(15,52,96,0.4);
}
.hero h1 { font-size: 2rem; font-weight: 700; margin: 0 0 8px 0; }
.hero p  { font-size: 1rem; opacity: 0.82; margin: 0; }

.kpi-card {
    background: white; border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-top: 3px solid #0f3460; margin-bottom: 10px; text-align: center;
}
.kpi-card .val { font-size: 1.6rem; font-weight: 700; color: #0f3460; }
.kpi-card .lbl { font-size: 0.75rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }

.sec { font-size: 1.05rem; font-weight: 600; color: #0f3460;
       border-left: 4px solid #e94560; padding-left: 12px; margin: 24px 0 14px 0; }

.win-box {
    border-radius: 10px; padding: 12px 20px; margin: 8px 0;
    border-left: 4px solid; font-weight: 600; font-size: 0.95rem;
}

.info { background:#eff6ff; border-color:#2563eb; color:#1e40af; 
        border-radius:8px; padding:10px 16px; margin:8px 0; font-size:0.88rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------
# import streamlit as st
# import pandas as pd
# import numpy as np
# import re
# import warnings
# warnings.filterwarnings("ignore")

# import plotly.express as px
# import plotly.graph_objects as go
# from plotly.subplots import make_subplots
# from scipy import stats

# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression, Ridge, Lasso
# from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# from sklearn.preprocessing import StandardScaler
# from xgboost import XGBRegressor
#-----------------------------------------------------------------------------

# ─── Helpers ──────────────────────────────────────────────────────────────────
def convert_to_pounds(text):
    if pd.isna(text): return None
    text = text.lower().strip()
    match = re.search(r'(\d+(?:\.\d+)?)', text)
    if not match: return None
    value = float(match.group(1))
    if 'kg' in text:               return value * 2.20462
    elif 'g' in text:              return value * 0.00220462
    elif 'lb' in text or 'pound' in text: return value
    elif 'oz' in text and 'fl' not in text: return value * 0.0625
    elif 'fl oz' in text or 'fl. oz' in text: return value * 0.0652
    elif 'gal' in text:            return value * 8.35
    elif 'l' in text or 'liter' in text: return value * 2.20462
    elif 'ml' in text:             return value * 0.00220462
    else:                          return value

def kpi(label, value):
    st.markdown(f'<div class="kpi-card"><div class="val">{value}</div><div class="lbl">{label}</div></div>', unsafe_allow_html=True)

def sec(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)

COLORS = ["#0f3460","#e94560","#16213e","#533483","#05c46b","#ffd32a","#0fbcf9","#ff5e57"]

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
    st.markdown("### 📂 Data")
    uploaded = st.file_uploader("Upload `data.csv`", type=["csv"])

    st.markdown("### 🤖 Modeling")
    test_pct = st.slider("Test split (%)", 10, 40, 20)
    run_all  = st.button("🚀 Run Full Analysis", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown("### 📋 Required Columns")
    st.markdown("""
`BASKET_ID` · `SALES_VALUE` · `QUANTITY`  
`RETAIL_DISC` · `COUPON_DISC` · `COUPON_MATCH_DISC`  
`STORE_ID` · `DAY` · `DEPARTMENT`  
`MANUFACTURER` · `BRAND` · `COMMODITY_DESC`  
`PRODUCT_ID` · `display` · `mailer`  
`mailer_freq` · `display_freq`  
`CURR_SIZE_OF_PRODUCT` *(optional)*
    """)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🛒 Enhanced Retail Sales Analysis & Forecasting</h1>
  <p>EDA · Time Series · Promotions · Basket Analysis · 6 ML Models · Business Intelligence Dashboard</p>
</div>
""", unsafe_allow_html=True)

if not uploaded:
    st.info("⬆️ Upload **data.csv** from the sidebar to begin.")
    st.stop()

# ─── Load Data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    if 'CURR_SIZE_OF_PRODUCT' in df.columns:
        df['PRODUCT_SIZE_LBS'] = df['CURR_SIZE_OF_PRODUCT'].apply(convert_to_pounds)
    return df

with st.spinner("Loading data..."):
    data = load_data(uploaded)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Overview & EDA",
    "📈 Time Series",
    "📣 Promotions",
    "🛍️ Basket Analysis",
    "🔗 Correlations",
    "🤖 ML Models",
    "📉 Residuals",
    "🌲 Feature Importance",
    "💼 BI Dashboard",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW & EDA
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    sec("Dataset Overview")
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: kpi("Total Rows",      f"{len(data):,}")
    with c2: kpi("Columns",         f"{data.shape[1]}")
    with c3: kpi("Unique Baskets",  f"{data['BASKET_ID'].nunique():,}")
    with c4: kpi("Unique Stores",   f"{data['STORE_ID'].nunique()}")
    with c5: kpi("Days Covered",    f"{data['DAY'].nunique()}")
    with c6: kpi("Total Revenue",   f"${data['SALES_VALUE'].sum():,.0f}")

    with st.expander("🔍 Raw Data Preview", expanded=False):
        st.dataframe(data.head(20), use_container_width=True)

    with st.expander("📋 Statistical Summary", expanded=False):
        st.dataframe(data.describe(), use_container_width=True)

    with st.expander("❓ Missing Values", expanded=False):
        miss = pd.DataFrame({
            'Column': data.columns,
            'Missing': data.isnull().sum(),
            'Missing %': (data.isnull().sum()/len(data)*100).round(2)
        }).query("Missing > 0").sort_values("Missing", ascending=False)
        if miss.empty:
            st.success("No missing values found!")
        else:
            st.dataframe(miss, use_container_width=True)

    sec("Sales Distribution Analysis")
    c1, c2 = st.columns(2)

    with c1:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=data['SALES_VALUE'], nbinsx=100,
            marker_color=COLORS[0], opacity=0.8, name="Sales"))
        fig.add_vline(x=data['SALES_VALUE'].mean(), line_dash="dash", line_color="red",
                      annotation_text=f"Mean: ${data['SALES_VALUE'].mean():.2f}")
        fig.add_vline(x=data['SALES_VALUE'].median(), line_dash="dash", line_color="green",
                      annotation_text=f"Median: ${data['SALES_VALUE'].median():.2f}")
        fig.update_layout(title="Sales Value Distribution", template="plotly_white", height=340,
                          xaxis_title="Sales ($)", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        qty_counts = data['QUANTITY'].value_counts().head(20).reset_index()
        qty_counts.columns = ['Quantity','Count']
        fig = px.bar(qty_counts, x='Quantity', y='Count', title="Quantity per Transaction (Top 20)",
                     color_discrete_sequence=[COLORS[1]], template="plotly_white")
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        store_sales = data.groupby('STORE_ID')['SALES_VALUE'].sum().sort_values(ascending=False).head(15).reset_index()
        store_sales.columns = ['Store','Sales']
        store_sales['Store'] = 'Store ' + store_sales['Store'].astype(str)
        fig = px.bar(store_sales, x='Sales', y='Store', orientation='h',
                     title="Top 15 Stores by Total Sales", template="plotly_white",
                     color='Sales', color_continuous_scale='Blues')
        fig.update_layout(height=400, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        dept_trans = data['DEPARTMENT'].value_counts().head(10).reset_index()
        dept_trans.columns = ['Department','Count']
        dept_trans['Department'] = 'Dept ' + dept_trans['Department'].astype(str)
        fig = px.bar(dept_trans, x='Department', y='Count', title="Top 10 Departments by Transactions",
                     template="plotly_white", color='Count', color_continuous_scale='Reds')
        fig.update_layout(height=400, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    # Retail discount dist
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=data['RETAIL_DISC'], nbinsx=80,
        marker_color=COLORS[4], opacity=0.8))
    fig.add_vline(x=0, line_color="black", line_width=2)
    fig.update_layout(title="Retail Discount Distribution", template="plotly_white", height=300,
                      xaxis_title="Discount ($)", yaxis_title="Frequency")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TIME SERIES
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    @st.cache_data
    def compute_daily(df):
        dm = df.groupby('DAY').agg(
            Total_Transactions=('BASKET_ID','count'),
            Total_Sales=('SALES_VALUE','sum'),
            Avg_Sales=('SALES_VALUE','mean'),
            Total_Quantity=('QUANTITY','sum'),
            Total_Retail_Disc=('RETAIL_DISC','sum'),
            Total_Coupon_Disc=('COUPON_DISC','sum'),
        ).reset_index()
        return dm

    daily = compute_daily(data)

    sec("Daily Metrics")
    c1,c2,c3 = st.columns(3)
    with c1: kpi("Avg Daily Revenue",      f"${daily['Total_Sales'].mean():,.0f}")
    with c2: kpi("Avg Daily Transactions", f"{daily['Total_Transactions'].mean():,.0f}")
    with c3: kpi("Avg Order Value",        f"${daily['Avg_Sales'].mean():.2f}")

    for title, col, color, fill in [
        ("Total Daily Sales ($)",       "Total_Sales",        "#0f3460", "rgba(15,52,96,0.15)"),
        ("Total Daily Transactions",    "Total_Transactions", "#e94560", "rgba(233,69,96,0.15)"),
        ("Average Transaction Value ($)","Avg_Sales",         "#533483", "rgba(83,52,131,0.15)"),
        ("Total Daily Quantity Sold",   "Total_Quantity",     "#05c46b", "rgba(5,196,107,0.15)"),
    ]:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily['DAY'], y=daily[col],
            fill='tozeroy', fillcolor=fill, line=dict(color=color, width=2),
            mode='lines+markers', marker=dict(size=3), name=title))
        fig.update_layout(title=title, template="plotly_white", height=280,
                          xaxis_title="Day", yaxis_title=title)
        st.plotly_chart(fig, use_container_width=True)

    sec("Discount Trends")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily['DAY'], y=daily['Total_Retail_Disc'].abs(),
        name='Retail Discount', line=dict(color='red', width=2), fill='tozeroy',
        fillcolor='rgba(255,0,0,0.08)'))
    fig.add_trace(go.Scatter(x=daily['DAY'], y=daily['Total_Coupon_Disc'].abs(),
        name='Coupon Discount', line=dict(color='blue', width=2), fill='tozeroy',
        fillcolor='rgba(0,0,255,0.08)'))
    fig.update_layout(title="Daily Discount Trends", template="plotly_white", height=300,
                      xaxis_title="Day", yaxis_title="Discount ($)", hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)

    sec("Sales vs Transactions Correlation")
    fig = px.scatter(daily, x='Total_Transactions', y='Total_Sales', color='DAY',
                     color_continuous_scale='Viridis', title="Sales vs Transactions (colored by Day)",
                     template="plotly_white", height=360)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PROMOTIONS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    sec("Display Promotion Impact")
    display_sales = data.groupby('display')['SALES_VALUE'].agg(['sum','mean','count']).reset_index()
    display_sales.columns = ['Display','Total_Sales','Avg_Sales','Count']

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(display_sales, x='Display', y='Total_Sales', title="Total Sales by Display Status",
                     color='Display', text='Total_Sales', template="plotly_white",
                     color_discrete_sequence=COLORS)
        fig.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(display_sales, x='Display', y='Avg_Sales', title="Avg Transaction Value by Display",
                     color='Display', text='Avg_Sales', template="plotly_white",
                     color_discrete_sequence=[COLORS[1], COLORS[4]])
        fig.update_traces(texttemplate='$%{text:.2f}', textposition='outside')
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    sec("Mailer Promotion Impact")
    mailer_sales = data.groupby('mailer')['SALES_VALUE'].agg(['sum','mean','count']).reset_index()
    mailer_sales.columns = ['Mailer','Total_Sales','Avg_Sales','Count']

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(mailer_sales, x='Mailer', y='Total_Sales', title="Total Sales by Mailer Status",
                     color='Mailer', text='Total_Sales', template="plotly_white",
                     color_discrete_sequence=[COLORS[2], COLORS[5]])
        fig.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(mailer_sales, x='Mailer', y='Count', title="Transaction Count by Mailer",
                     color='Mailer', text='Count', template="plotly_white",
                     color_discrete_sequence=[COLORS[3], COLORS[6]])
        fig.update_traces(texttemplate='%{text:,}', textposition='outside')
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    sec("Promotion Combination Analysis")
    promo_combo = data.groupby(['display','mailer']).size().reset_index(name='Count')
    promo_combo['Combo'] = promo_combo['display'].astype(str) + ' + ' + promo_combo['mailer'].astype(str)
    fig = px.bar(promo_combo, x='Count', y='Combo', orientation='h',
                 title="Transactions by Promotion Combination", template="plotly_white",
                 color='Count', color_continuous_scale='Purples')
    fig.update_layout(height=360, yaxis=dict(autorange='reversed'))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — BASKET ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    @st.cache_data
    def compute_baskets(df):
        ba = df.groupby('BASKET_ID').agg(
            Total_Sales=('SALES_VALUE','sum'),
            Total_Quantity=('QUANTITY','sum'),
            Unique_Products=('PRODUCT_ID','count'),
            Total_Retail_Disc=('RETAIL_DISC','sum'),
            Total_Coupon_Disc=('COUPON_DISC','sum'),
        ).reset_index()
        ba['Total_Discount'] = ba['Total_Retail_Disc'] + ba['Total_Coupon_Disc']
        ba['Size_Category'] = pd.cut(ba['Total_Sales'],
            bins=[0,20,50,100,float('inf')],
            labels=['Small (<$20)','Medium ($20-50)','Large ($50-100)','X-Large (>$100)'])
        return ba

    basket = compute_baskets(data)

    sec("Basket KPIs")
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Total Baskets",         f"{len(basket):,}")
    with c2: kpi("Avg Basket Value",      f"${basket['Total_Sales'].mean():.2f}")
    with c3: kpi("Median Basket Value",   f"${basket['Total_Sales'].median():.2f}")
    with c4: kpi("Avg Items / Basket",    f"{basket['Unique_Products'].mean():.2f}")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=basket['Total_Sales'], nbinsx=100,
            marker_color=COLORS[0], opacity=0.8))
        fig.add_vline(x=basket['Total_Sales'].mean(), line_dash="dash", line_color="red",
                      annotation_text=f"Mean: ${basket['Total_Sales'].mean():.2f}")
        fig.update_layout(title="Basket Value Distribution", template="plotly_white", height=320,
                          xaxis_title="Basket Total ($)", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=basket['Unique_Products'], nbinsx=50,
            marker_color=COLORS[1], opacity=0.8))
        fig.add_vline(x=basket['Unique_Products'].mean(), line_dash="dash", line_color="green",
                      annotation_text=f"Mean: {basket['Unique_Products'].mean():.1f}")
        fig.update_layout(title="Items per Basket Distribution", template="plotly_white", height=320,
                          xaxis_title="Unique Products", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        sample = basket.sample(min(8000, len(basket)), random_state=42)
        fig = px.scatter(sample, x='Unique_Products', y='Total_Sales', opacity=0.4,
                         title="Basket Value vs Number of Items",
                         template="plotly_white", color_discrete_sequence=[COLORS[3]])
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.scatter(sample, x='Total_Discount', y='Total_Sales', opacity=0.4,
                         title="Basket Value vs Total Discount",
                         template="plotly_white", color_discrete_sequence=[COLORS[0]])
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)

    sec("Basket Size Categories")
    size_counts = basket['Size_Category'].value_counts().sort_index().reset_index()
    size_counts.columns = ['Category','Count']
    fig = px.bar(size_counts, x='Category', y='Count', title="Basket Size Distribution",
                 color='Category', text='Count', template="plotly_white",
                 color_discrete_sequence=COLORS)
    fig.update_traces(texttemplate='%{text:,}', textposition='outside')
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — CORRELATIONS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    sec("Full Correlation Matrix")
    num_df = data.select_dtypes(include=[np.number])
    corr   = num_df.corr()

    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale='RdYlGn',
                    zmin=-1, zmax=1, title="Complete Correlation Matrix",
                    aspect="auto")
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    sec("Sales-Focused Correlations")
    sales_cols = [c for c in ['SALES_VALUE','QUANTITY','RETAIL_DISC','COUPON_DISC',
                               'COUPON_MATCH_DISC','display_freq','mailer_freq'] if c in data.columns]
    sales_corr = data[sales_cols].corr()
    fig = px.imshow(sales_corr, text_auto=".3f", color_continuous_scale='RdBu',
                    zmin=-1, zmax=1, title="Sales-Focused Correlations", aspect="auto")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    sec("Strongest Correlations with SALES_VALUE")
    sales_c = corr['SALES_VALUE'].drop('SALES_VALUE').sort_values(ascending=False).reset_index()
    sales_c.columns = ['Feature','Correlation']
    fig = px.bar(sales_c, x='Correlation', y='Feature', orientation='h',
                 color='Correlation', color_continuous_scale='RdBu', color_continuous_midpoint=0,
                 title="Feature Correlation with SALES_VALUE", template="plotly_white")
    fig.update_layout(height=400, yaxis=dict(autorange='reversed'))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — ML MODELS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    sec("Model Training")
    st.markdown('<div class="info">Click <b>🚀 Run Full Analysis</b> in the sidebar to train all 6 models.</div>', unsafe_allow_html=True)

    if run_all or "ml_results" in st.session_state:
        if run_all:
            with st.spinner("Preparing data & training 6 models — this may take ~30s..."):

                # Aggregate by day
                leak_cols = ['retail_disc','coupon_disc','coupon_match_disc',
                             'manufacturer','department','brand','commodity_desc','mailer_freq']
                df_agg = data.groupby('DAY').agg(
                    orders=('BASKET_ID','count'),
                    quantity=('QUANTITY','sum'),
                    sales_val=('SALES_VALUE','sum'),
                    retail_disc=('RETAIL_DISC','sum'),
                    coupon_disc=('COUPON_DISC','sum'),
                    coupon_match_disc=('COUPON_MATCH_DISC','sum'),
                    manufacturer=('MANUFACTURER','nunique'),
                    department=('DEPARTMENT','nunique'),
                    brand=('BRAND','nunique'),
                    commodity_desc=('COMMODITY_DESC','nunique'),
                    mailer_freq=('mailer_freq','sum'),
                ).reset_index()

                df_clean = df_agg.drop(columns=[c for c in leak_cols if c in df_agg.columns])

                X = df_clean.drop(['DAY','orders'], axis=1)
                y = df_clean['orders']

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_pct/100, shuffle=False)

                scaler = StandardScaler()
                X_tr_sc = scaler.fit_transform(X_train)
                X_te_sc = scaler.transform(X_test)

                model_defs = {
                    'Linear Regression':   (LinearRegression(), True),
                    'Ridge Regression':    (Ridge(alpha=1.0), True),
                    'Lasso Regression':    (Lasso(alpha=0.1), True),
                    'Random Forest':       (RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1), False),
                    'Gradient Boosting':   (GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42), False),
                    'XGBoost':             (XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                                                          subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0), False),
                }

                results = []
                trained_models = {}
                for name, (model, scaled) in model_defs.items():
                    Xtr = X_tr_sc if scaled else X_train
                    Xte = X_te_sc if scaled else X_test
                    model.fit(Xtr, y_train)
                    pred = model.predict(Xte)
                    trained_models[name] = model
                    results.append({
                        'Model': name,
                        'R²':    round(r2_score(y_test, pred), 4),
                        'RMSE':  round(np.sqrt(mean_squared_error(y_test, pred)), 2),
                        'MAE':   round(mean_absolute_error(y_test, pred), 2),
                        'MAPE':  round(np.mean(np.abs((y_test - pred)/y_test))*100, 2),
                        'predictions': pred,
                    })

                res_df = pd.DataFrame([{k:v for k,v in r.items() if k!='predictions'} for r in results])
                res_df = res_df.sort_values('R²', ascending=False).reset_index(drop=True)

                st.session_state['ml_results']      = results
                st.session_state['ml_res_df']       = res_df
                st.session_state['ml_y_test']       = y_test
                st.session_state['ml_X']            = X
                st.session_state['ml_trained']      = trained_models
                st.session_state['ml_feat_cols']    = list(X.columns)

        results       = st.session_state['ml_results']
        res_df        = st.session_state['ml_res_df']
        y_test        = st.session_state['ml_y_test']
        trained_models= st.session_state['ml_trained']
        feat_cols     = st.session_state['ml_feat_cols']

        sec("Model Comparison Table")
        st.dataframe(res_df.set_index('Model'), use_container_width=True)

        best = res_df.iloc[0]
        st.markdown(f"""<div class="win-box" style="background:#d1fae5;border-color:#059669;color:#065f46;">
            🏆 Best Model: <b>{best['Model']}</b> &nbsp;|&nbsp; R² = {best['R²']} &nbsp;|&nbsp;
            RMSE = {best['RMSE']} &nbsp;|&nbsp; MAE = {best['MAE']} &nbsp;|&nbsp; MAPE = {best['MAPE']}%
        </div>""", unsafe_allow_html=True)

        sec("R² Score Comparison")
        fig = px.bar(res_df, x='Model', y='R²', text='R²', color='R²',
                     color_continuous_scale='Greens', template="plotly_white",
                     title="R² Score — Higher is Better")
        fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig.add_hline(y=0.8, line_dash="dash", line_color="green",
                      annotation_text="Excellent (0.8)")
        fig.add_hline(y=0.6, line_dash="dash", line_color="orange",
                      annotation_text="Good (0.6)")
        fig.update_layout(height=380, xaxis_tickangle=-15)
        st.plotly_chart(fig, use_container_width=True)

        c1,c2,c3 = st.columns(3)
        for col, metric, title, cs in [
            (c1,'RMSE','RMSE — Lower is Better','Reds'),
            (c2,'MAE', 'MAE — Lower is Better', 'Oranges'),
            (c3,'MAPE','MAPE % — Lower is Better','Blues'),
        ]:
            with col:
                fig = px.bar(res_df.sort_values(metric), x=metric, y='Model', orientation='h',
                             text=metric, color=metric, color_continuous_scale=cs,
                             title=title, template="plotly_white")
                fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
                fig.update_layout(height=340)
                st.plotly_chart(fig, use_container_width=True)

        sec("Actual vs Predicted — Top 3 Models")
        top3 = res_df.head(3)
        cols = st.columns(3)
        for col, (_, row) in zip(cols, top3.iterrows()):
            with col:
                pred = [r['predictions'] for r in results if r['Model']==row['Model']][0]
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=y_test.values, name='Actual',
                    line=dict(color=COLORS[0], width=2), mode='lines+markers', marker=dict(size=4)))
                fig.add_trace(go.Scatter(y=pred, name='Predicted',
                    line=dict(color=COLORS[1], width=2, dash='dash'), mode='lines+markers', marker=dict(size=4)))
                fig.update_layout(title=f"{row['Model']}<br><sup>R²={row['R²']}</sup>",
                                  template="plotly_white", height=320,
                                  xaxis_title="Test Days", yaxis_title="Orders",
                                  legend=dict(orientation='h', y=1.1))
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Click **🚀 Run Full Analysis** in the sidebar.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — RESIDUALS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    if "ml_results" not in st.session_state:
        st.info("Run Full Analysis first (sidebar button).")
    else:
        results    = st.session_state['ml_results']
        res_df     = st.session_state['ml_res_df']
        y_test     = st.session_state['ml_y_test']

        best_name  = res_df.iloc[0]['Model']
        best_pred  = [r['predictions'] for r in results if r['Model']==best_name][0]
        residuals  = y_test.values - best_pred

        sec(f"Residual Analysis — {best_name}")
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("Mean Residual",   f"{residuals.mean():.3f}")
        with c2: kpi("Std Dev",         f"{residuals.std():.3f}")
        with c3: kpi("Min Residual",    f"{residuals.min():.2f}")
        with c4: kpi("Max Residual",    f"{residuals.max():.2f}")

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=residuals, mode='lines+markers',
                line=dict(color='red', width=1.5), marker=dict(size=4), name='Residual'))
            fig.add_hline(y=0, line_dash='dash', line_color='black', line_width=2)
            fig.update_layout(title="Residuals Over Time", template="plotly_white", height=320,
                              xaxis_title="Test Day Index", yaxis_title="Actual − Predicted")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=residuals, nbinsx=30,
                marker_color=COLORS[0], opacity=0.8, name='Residuals'))
            fig.add_vline(x=0,               line_dash='dash', line_color='red',   annotation_text='Zero')
            fig.add_vline(x=residuals.mean(),line_dash='dash', line_color='green', annotation_text=f'Mean')
            fig.update_layout(title="Residual Distribution", template="plotly_white", height=320)
            st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_test.values, y=best_pred, mode='markers',
                marker=dict(color=COLORS[3], size=8, opacity=0.6)))
            mn, mx = y_test.min(), y_test.max()
            fig.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode='lines',
                line=dict(color='red', dash='dash'), name='Perfect Fit'))
            fig.update_layout(title="Predicted vs Actual", template="plotly_white", height=320,
                              xaxis_title="Actual Orders", yaxis_title="Predicted Orders")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            qq = stats.probplot(residuals, dist="norm")
            theoretical, sample_ = qq[0]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=theoretical, y=sample_, mode='markers',
                marker=dict(color=COLORS[1], size=6, opacity=0.7), name='Sample'))
            fig.add_trace(go.Scatter(x=[theoretical[0], theoretical[-1]],
                y=[qq[1][1]+qq[1][0]*theoretical[0], qq[1][1]+qq[1][0]*theoretical[-1]],
                mode='lines', line=dict(color='red', dash='dash'), name='Normal Line'))
            fig.update_layout(title="Q-Q Plot (Normality Check)", template="plotly_white", height=320,
                              xaxis_title="Theoretical Quantiles", yaxis_title="Sample Quantiles")
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tabs[7]:
    if "ml_trained" not in st.session_state:
        st.info("Run Full Analysis first (sidebar button).")
    else:
        trained    = st.session_state['ml_trained']
        feat_cols  = st.session_state['ml_feat_cols']

        sec("Tree-Based Model Feature Importance")
        for model_name in ['Random Forest','Gradient Boosting','XGBoost']:
            if model_name not in trained: continue
            model = trained[model_name]
            if not hasattr(model,'feature_importances_'): continue
            fi = pd.DataFrame({'Feature':feat_cols, 'Importance':model.feature_importances_})
            fi = fi.sort_values('Importance', ascending=True)
            fig = go.Figure(go.Bar(
                x=fi['Importance'], y=fi['Feature'], orientation='h',
                marker=dict(color=fi['Importance'],
                            colorscale=[[0,'#dbeafe'],[0.5,COLORS[0]],[1,'#0a1628']],
                            showscale=True),
                text=fi['Importance'].round(3), textposition='outside'
            ))
            fig.update_layout(title=f"{model_name} — Feature Importance",
                              template="plotly_white", height=350,
                              xaxis_title="Importance Score")
            st.plotly_chart(fig, use_container_width=True)

        sec("Linear Model Coefficients")
        for model_name in ['Linear Regression','Ridge Regression','Lasso Regression']:
            if model_name not in trained: continue
            model = trained[model_name]
            coef = pd.DataFrame({'Feature':feat_cols, 'Coefficient':model.coef_})
            coef = coef.sort_values('Coefficient', key=abs, ascending=True)
            fig = go.Figure(go.Bar(
                x=coef['Coefficient'], y=coef['Feature'], orientation='h',
                marker=dict(color=coef['Coefficient'], colorscale='RdBu', cmid=0, showscale=True),
                text=coef['Coefficient'].round(3), textposition='outside'
            ))
            fig.update_layout(title=f"{model_name} — Coefficients",
                              template="plotly_white", height=320,
                              xaxis_title="Coefficient Value")
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 9 — BI DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tabs[8]:
    @st.cache_data
    def get_daily_cached(df):
        return df.groupby('DAY').agg(
            Total_Sales=('SALES_VALUE','sum'),
            Total_Transactions=('BASKET_ID','count'),
            Avg_Sales=('SALES_VALUE','mean'),
            Total_Retail_Disc=('RETAIL_DISC','sum'),
            Total_Coupon_Disc=('COUPON_DISC','sum'),
        ).reset_index()

    daily_bi = get_daily_cached(data)
    basket_bi = compute_baskets(data)

    sec("Key Performance Indicators")
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: kpi("Total Revenue",        f"${data['SALES_VALUE'].sum():,.0f}")
    with c2: kpi("Total Transactions",   f"{data['BASKET_ID'].nunique():,}")
    with c3: kpi("Items Sold",           f"{data['QUANTITY'].sum():,}")
    with c4: kpi("Avg Order Value",      f"${basket_bi['Total_Sales'].mean():.2f}")
    with c5: kpi("Active Stores",        f"{data['STORE_ID'].nunique()}")
    with c6: kpi("Analysis Days",        f"{data['DAY'].nunique()}")

    sec("Revenue & Traffic Trends")
    c1, c2 = st.columns(2)
    with c1:
        avg_s = daily_bi['Total_Sales'].mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_bi['DAY'], y=daily_bi['Total_Sales'],
            fill='tozeroy', fillcolor='rgba(15,52,96,0.15)',
            line=dict(color=COLORS[0], width=2.5), mode='lines+markers', marker=dict(size=3)))
        fig.add_hline(y=avg_s, line_dash='dash', line_color='red',
                      annotation_text=f'Avg ${avg_s:,.0f}')
        fig.update_layout(title="Daily Sales Revenue", template="plotly_white", height=300,
                          xaxis_title="Day", yaxis_title="Sales ($)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_bi['DAY'], y=daily_bi['Total_Transactions'],
            fill='tozeroy', fillcolor='rgba(233,69,96,0.15)',
            line=dict(color=COLORS[1], width=2.5), mode='lines+markers', marker=dict(size=3)))
        fig.update_layout(title="Daily Transaction Volume", template="plotly_white", height=300,
                          xaxis_title="Day", yaxis_title="Transactions")
        st.plotly_chart(fig, use_container_width=True)

    sec("Department & Product Performance")
    c1, c2 = st.columns(2)
    with c1:
        dept_sales = data.groupby('DEPARTMENT')['SALES_VALUE'].sum().sort_values(ascending=False).head(8).reset_index()
        dept_sales.columns = ['Department','Sales']
        dept_sales['Department'] = 'Dept ' + dept_sales['Department'].astype(str)
        fig = px.pie(dept_sales, names='Department', values='Sales',
                     title="Top 8 Departments — Revenue Share",
                     color_discrete_sequence=COLORS, hole=0.35)
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        top_prod = data.groupby('PRODUCT_ID')['SALES_VALUE'].sum().sort_values(ascending=False).head(10).reset_index()
        top_prod.columns = ['Product','Sales']
        top_prod['Product'] = 'Prod ' + top_prod['Product'].astype(str)
        fig = px.bar(top_prod, x='Sales', y='Product', orientation='h',
                     title="Top 10 Products by Revenue", template="plotly_white",
                     color='Sales', color_continuous_scale='Teal')
        fig.update_layout(height=360, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, use_container_width=True)

    sec("Store Performance & Discount Strategy")
    c1, c2 = st.columns(2)
    with c1:
        top_stores = data.groupby('STORE_ID')['SALES_VALUE'].sum().sort_values(ascending=False).head(10).reset_index()
        top_stores.columns = ['Store','Sales']
        top_stores['Store'] = 'Store ' + top_stores['Store'].astype(str)
        fig = px.bar(top_stores, x='Sales', y='Store', orientation='h',
                     title="Top 10 Stores by Revenue", template="plotly_white",
                     color='Sales', color_continuous_scale='Oranges')
        fig.update_layout(height=360, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_bi['DAY'], y=daily_bi['Total_Retail_Disc'].abs(),
            name='Retail Disc', line=dict(color='red', width=2),
            fill='tozeroy', fillcolor='rgba(255,0,0,0.08)'))
        fig.add_trace(go.Scatter(x=daily_bi['DAY'], y=daily_bi['Total_Coupon_Disc'].abs(),
            name='Coupon Disc', line=dict(color='blue', width=2),
            fill='tozeroy', fillcolor='rgba(0,0,255,0.08)'))
        fig.update_layout(title="Discount Strategy Over Time", template="plotly_white", height=360,
                          xaxis_title="Day", yaxis_title="Discount ($)", hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

    sec("Manufacturer & Brand Leaders")
    c1, c2 = st.columns(2)
    with c1:
        top_mfg = data.groupby('MANUFACTURER')['SALES_VALUE'].sum().sort_values(ascending=False).head(15).reset_index()
        top_mfg.columns = ['Manufacturer','Sales']
        top_mfg['Manufacturer'] = 'MFG ' + top_mfg['Manufacturer'].astype(str)
        fig = px.bar(top_mfg, x='Sales', y='Manufacturer', orientation='h',
                     title="Top 15 Manufacturers by Sales", template="plotly_white",
                     color='Sales', color_continuous_scale='Blues')
        fig.update_layout(height=420, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        top_brand = data.groupby('BRAND')['SALES_VALUE'].sum().sort_values(ascending=False).head(15).reset_index()
        top_brand.columns = ['Brand','Sales']
        top_brand['Brand'] = 'Brand ' + top_brand['Brand'].astype(str)
        fig = px.bar(top_brand, x='Sales', y='Brand', orientation='h',
                     title="Top 15 Brands by Sales", template="plotly_white",
                     color='Sales', color_continuous_scale='Reds')
        fig.update_layout(height=420, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, use_container_width=True)

    sec("Display Promotion Impact (Dual Axis)")
    promo_bi = data.groupby('display')['SALES_VALUE'].agg(['sum','mean']).reset_index()
    promo_bi.columns = ['Display','Total_Sales','Avg_Sale']
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=promo_bi['Display'], y=promo_bi['Total_Sales']/1e6,
        name='Total Sales ($M)', marker_color=COLORS[0], opacity=0.8), secondary_y=False)
    fig.add_trace(go.Bar(x=promo_bi['Display'], y=promo_bi['Avg_Sale'],
        name='Avg Sale ($)', marker_color=COLORS[1], opacity=0.8), secondary_y=True)
    fig.update_layout(title="Display Promotion Impact", template="plotly_white", height=360,
                      barmode='group')
    fig.update_yaxes(title_text="Total Sales ($M)", secondary_y=False)
    fig.update_yaxes(title_text="Avg Sale ($)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    if "ml_res_df" in st.session_state:
        res_df = st.session_state['ml_res_df']
        best   = res_df.iloc[0]
        sec("Business Recommendations")
        peak = daily_bi.loc[daily_bi['Total_Sales'].idxmax()]
        st.markdown(f"""
<div style="background:white;border-radius:12px;padding:24px 28px;box-shadow:0 2px 12px rgba(0,0,0,0.08);">
<h4 style="color:#0f3460;margin-top:0;">📊 Model Performance Summary</h4>
<ul>
  <li><b>Best Model:</b> {best['Model']}</li>
  <li><b>R² Score:</b> {best['R²']} &nbsp;|&nbsp; <b>RMSE:</b> {best['RMSE']} orders &nbsp;|&nbsp; <b>MAPE:</b> {best['MAPE']}%</li>
</ul>
<h4 style="color:#0f3460;">💡 Key Insights</h4>
<ul>
  <li>Average daily revenue: <b>${daily_bi['Total_Sales'].mean():,.2f}</b></li>
  <li>Average daily transactions: <b>{daily_bi['Total_Transactions'].mean():,.0f}</b></li>
  <li>Average order value: <b>${basket_bi['Total_Sales'].mean():.2f}</b></li>
  <li>Peak sales day: <b>Day {int(peak['DAY'])} (${peak['Total_Sales']:,.2f})</b></li>
  <li>Total discount given: <b>${(data['RETAIL_DISC'].sum() + data['COUPON_DISC'].sum()):,.2f}</b></li>
</ul>
<h4 style="color:#0f3460;">🎯 Business Recommendations</h4>
<ol>
  <li>Focus on high-performing stores and replicate their strategies across the network</li>
  <li>Optimize promotional display timing based on peak day patterns</li>
  <li>Increase inventory for top-selling products and departments pre-peak</li>
  <li>Review discount strategy to maximize ROI — track discount vs incremental revenue</li>
  <li>Implement predictive ordering using the {best['Model']} forecast pipeline</li>
</ol>
</div>
""", unsafe_allow_html=True)
        
        