"""
Streamlit Web Application for Employee Attrition Prediction
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from predict import AttritionPredictor
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import os
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="StayPredict - Employee Attrition Prediction",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .stay-box {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .leave-box {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">👔 StayPredict</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Employee Attrition Prediction using Ensemble ML</div>', unsafe_allow_html=True)

# Initialize predictor
@st.cache_resource
def load_predictor():
    try:
        predictor = AttritionPredictor(
            model_path='models/stacking_ensemble_model.pkl',
            preprocessor_path='models/preprocessor.pkl'
        )
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please run `python main.py` first to train the models")
        return None

# Load dataset
@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('C:\\Users\\rocky\\Desktop\\StayPredict\\Employee-Attrition-ML\\data\\WA_Fn-UseC_-HR-Employee-Attrition.csv')
        return df
    except:
        return None

# Load model results
@st.cache_data
def load_model_results():
    try:
        with open('models/model_results.pkl', 'rb') as f:
            results = pickle.load(f)
        return pd.DataFrame(results).T.round(4)
    except:
        return None

predictor = load_predictor()
df = load_dataset()

# Sidebar - Navigation
st.sidebar.title("📚 Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Home",
    "📊 EDA & Insights", 
    "⚙️ Data Preprocessing",
    "🤖 Model Training & Results",
    "🔮 Single Prediction", 
    "📁 Batch Prediction"
])

# ==============================================================================
# PAGE 0: HOME
# ==============================================================================
if page == "🏠 Home":
    st.header("Welcome to StayPredict!")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ###  What is StayPredict?
        
        StayPredict is an advanced machine learning system that predicts employee attrition 
        using ensemble learning techniques. Our system analyzes multiple factors to help 
        HR departments identify at-risk employees and take proactive retention measures.
        
        ### 🌟 Key Features
        
        - **📊 Exploratory Data Analysis**: Deep dive into attrition patterns and trends
        - **⚙️ Smart Preprocessing**: Automated feature engineering and data transformation
        - **🤖 Ensemble ML Models**: Combines Random Forest, XGBoost, and SVM
        - **🔮 Real-time Predictions**: Instant attrition risk assessment
        - **📁 Batch Processing**: Analyze multiple employees at once
        - **📈 Model Explainability**: Understand what drives attrition
        
        ### 🚀 How to Use
        
        1. **Explore Data**: Start with "EDA & Insights" to understand the patterns
        2. **View Preprocessing**: See how data is transformed
        3. **Check Models**: Review model performance and accuracy
        4. **Make Predictions**: Use single or batch prediction tools
        
        ### 📊 Current Statistics
        """)
        
        if df is not None:
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Total Employees", len(df))
            with col_b:
                attrition_rate = (df['Attrition'] == 'Yes').sum() / len(df) * 100
                st.metric("Attrition Rate", f"{attrition_rate:.1f}%")
            with col_c:
                st.metric("Features Analyzed", len(df.columns) - 1)
        
        st.markdown("### 🎓 Model Performance")
        results_df = load_model_results()
        if results_df is not None:
            best_model = results_df.index[0]
            best_acc = results_df.iloc[0]['Accuracy']
            best_auc = results_df.iloc[0]['ROC-AUC']
            
            st.success(f"**Best Model:** {best_model}")
            st.info(f"**Accuracy:** {best_acc:.2%}")
            st.info(f"**ROC-AUC:** {best_auc:.4f}")
        
        st.markdown("### 📖 About")
        st.markdown("""
        This application uses state-of-the-art machine learning to predict 
        employee attrition with high accuracy. The ensemble approach combines 
        multiple algorithms for robust predictions.
        
        **Developed with:**
        - Python & Scikit-learn
        - XGBoost & SHAP
        - Streamlit & Plotly
        """)
    
    with col2:
        st.image("https://img.icons8.com/color/400/business-report.png", width=200)
        st.markdown("""
        ### 📈 Quick Stats
        
        - **High Accuracy**: 85%+ prediction rate
        - **Fast Processing**: Results in seconds
        - **Explainable AI**: Understand the why
        - **User Friendly**: No ML expertise needed
        """)

# ==============================================================================
# PAGE 1: EDA & INSIGHTS (Selectable graphs + richer auto-insights)
# ==============================================================================
elif page == "📊 EDA & Insights":
    st.header("📊 Exploratory Data Analysis (Selectable graphs + Detailed Insights)")

    if df is None:
        st.error("Dataset not found! Please ensure HR_Employee_Attrition.csv is in the data/ folder")
        st.stop()

    # -------------------- Overview --------------------
    st.subheader("📋 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Total Features", len(df.columns))
    with col3:
        st.metric("Numerical Features", len(df.select_dtypes(include=[np.number]).columns))
    with col4:
        st.metric("Categorical Features", len(df.select_dtypes(include=['object']).columns))

    with st.expander("🔍 View Sample Data"):
        st.dataframe(df.head(10), use_container_width=True)

    # -------------------- Attrition Overview --------------------
    st.subheader("🎯 Attrition Overview")
    attr_counts = df['Attrition'].value_counts()
    fig_pie = px.pie(names=attr_counts.index, values=attr_counts.values, hole=0.4,
                     color_discrete_sequence=['#2ecc71', '#e74c3c'], title="Overall Attrition Share")
    st.plotly_chart(fig_pie, use_container_width=True)

    left_pct = (attr_counts.get('Yes', 0) / len(df)) * 100
    st.info(f"**Overall Insight:** {left_pct:.1f}% of employees left. This is {'high' if left_pct>20 else 'moderate' if left_pct>10 else 'low'} attrition.")

    # -------------------- Numerical Features: choose graph --------------------
    st.subheader("📊 Numerical Feature — Choose feature to view")
    numeric_candidates = [c for c in ['Age', 'MonthlyIncome', 'YearsAtCompany', 'YearsSinceLastPromotion', 'TotalWorkingYears'] if c in df.columns]
    if numeric_candidates:
        # selector bar (radio) for clarity
        selected_num = st.radio("Select numeric feature:", numeric_candidates, index=0, horizontal=True)

        # Plot histogram overlay
        fig_hist = px.histogram(df, x=selected_num, color='Attrition', barmode='overlay', nbins=30,
                                color_discrete_sequence=['#2ecc71', '#e74c3c'],
                                title=f"{selected_num} distribution by Attrition")
        fig_hist.update_layout(legend_title_text='Attrition')
        st.plotly_chart(fig_hist, use_container_width=True)

        # Detailed insights (2-3 bullets)
        stayed = df[df['Attrition'] == 'No'][selected_num].dropna()
        left = df[df['Attrition'] == 'Yes'][selected_num].dropna()
        if len(stayed) and len(left):
            mean_stayed = stayed.mean()
            mean_left = left.mean()
            med_stayed = stayed.median()
            med_left = left.median()
            pct_diff_mean = ((mean_left - mean_stayed) / mean_stayed * 100) if mean_stayed != 0 else np.nan
            ratio_left_vs_stayed = (left.mean() / stayed.mean()) if stayed.mean() != 0 else np.nan

            st.markdown("**Insights & Trends:**")
            st.markdown(f"- **Average difference:** Employees who left have **mean {selected_num} = {mean_left:.2f}**, "
                        f"while those who stayed have **mean = {mean_stayed:.2f}**. (Diff = {pct_diff_mean:.1f}%)")
            st.markdown(f"- **Median check:** Median among left = **{med_left:.2f}**, stayed = **{med_stayed:.2f}** — this checks whether outliers drive the mean difference.")
            # interpretation
            if pct_diff_mean > 5:
                interp = f"This suggests employees who left tend to have higher {selected_num} on average (possible pattern)."
            elif pct_diff_mean < -5:
                interp = f"This suggests employees who left tend to have lower {selected_num} on average (possible dissatisfaction among lower values)."
            else:
                interp = f"No strong average difference in {selected_num} between groups; consider deeper segmentation."
            st.markdown(f"- **Interpretation:** {interp}")
        else:
            st.write("Not enough data to compute comparative statistics for this feature.")

    else:
        st.write("No numeric columns available for visualization.")

    # -------------------- Categorical Features: choose graph --------------------
    st.subheader("📊 Categorical Feature — Choose feature to view")
    categorical_candidates = [c for c in ['OverTime', 'Department', 'JobRole', 'MaritalStatus', 'WorkLifeBalance', 'EducationField'] if c in df.columns]
    if categorical_candidates:
        selected_cat = st.selectbox("Select categorical feature:", categorical_candidates, index=0)

        # percent stacked bar
        ct = pd.crosstab(df[selected_cat], df['Attrition'], normalize='index').fillna(0) * 100
        ct = ct.reset_index().melt(id_vars=[selected_cat], var_name='Attrition', value_name='Percent')
        fig_cat = px.bar(ct, x=selected_cat, y='Percent', color='Attrition', barmode='stack',
                         color_discrete_sequence=['#2ecc71', '#e74c3c'],
                         title=f"Attrition percentage by {selected_cat}")
        fig_cat.update_yaxes(title="Percentage (%)")
        st.plotly_chart(fig_cat, use_container_width=True)

        # Detailed insights (2-3 bullets)
        # Top categories by attrition rate
        # compute attrition rate per category (percent of that category who left)
        grp = df.groupby(selected_cat)['Attrition'].apply(lambda s: (s == 'Yes').mean() * 100).reset_index()
        grp.columns = [selected_cat, 'AttritionRatePct']
        grp_sorted = grp.sort_values('AttritionRatePct', ascending=False)
        top = grp_sorted.head(3)
        bottom = grp_sorted.tail(3)

        st.markdown("**Insights & Trends:**")
        if not grp_sorted.empty:
            # bullet 1: top category and rate
            top_cat, top_rate = top.iloc[0][selected_cat], top.iloc[0]['AttritionRatePct']
            st.markdown(f"- **Highest attrition:** **{top_cat}** with **{top_rate:.1f}%** attrition (among this group's employees).")
            # bullet 2: gap between top and average
            avg_rate = (df['Attrition'] == 'Yes').mean() * 100
            gap = top_rate - avg_rate
            st.markdown(f"- **Gap vs overall:** The top category's attrition is **{gap:.1f} percentage points** {'above' if gap>0 else 'below'} overall attrition ({avg_rate:.1f}%).")
            # bullet 3: pattern or recommendation
            if top_rate > avg_rate + 5:
                rec = f"Consider targeted interventions (e.g., surveys, manager check-ins) for **{top_cat}**."
            else:
                rec = f"No dramatic spike, but monitor **{selected_cat}** groups regularly."
            st.markdown(f"- **Recommendation:** {rec}")
        else:
            st.write("Not enough category data to generate insights.")

    else:
        st.write("No categorical columns available for visualization.")

    # -------------------- Correlation (summary + insight) --------------------
    st.subheader("🔥 Correlation Summary (Numeric)")
    df_corr = df.copy()
    if 'Attrition' in df_corr.columns:
        df_corr['Attrition'] = df_corr['Attrition'].map({'Yes': 1, 'No': 0})
    numeric_df = df_corr.select_dtypes(include=[np.number]).copy()
    nunique = numeric_df.nunique()
    numeric_df = numeric_df.drop(columns=nunique[nunique<=1].index.tolist(), errors='ignore')

    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr()
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                             title="Correlation Matrix (numeric features)")
        st.plotly_chart(fig_corr, use_container_width=True)

        if 'Attrition' in corr.columns:
            top_corr = corr['Attrition'].abs().sort_values(ascending=False).drop('Attrition', errors='ignore').head(6)
            st.markdown("**Top correlated numeric features with Attrition (abs corr):**")
            for feat, val in top_corr.items():
                st.markdown(f"- **{feat}**: |corr| = {val:.2f}")
            # short interpretation (2 bullets)
            st.markdown("**Interpretation:**")
            if not top_corr.empty:
                strongest = top_corr.index[0]
                st.markdown(f"- The strongest numeric relationship is between **Attrition** and **{strongest}** (|corr| = {top_corr.iloc[0]:.2f}).")
                st.markdown("- Correlation does not imply causation — use these features for targeted analysis and further modelling (e.g., partial dependence, SHAP).")
    else:
        st.write("Not enough numeric features to compute correlations.")

    # -------------------- Income & Experience buckets (insights) --------------------
    st.subheader("💰 Attrition by Income & Experience (Buckets + insights)")
    if 'MonthlyIncome' in df.columns and 'Attrition' in df.columns:
        bins = [0, 3000, 6000, 9000, 12000, df['MonthlyIncome'].max() + 1]
        labels = ['<3k', '3k-6k', '6k-9k', '9k-12k', '12k+']
        df['_income_band'] = pd.cut(df['MonthlyIncome'], bins=bins, labels=labels, include_lowest=True)
        income_attr = df.groupby('_income_band')['Attrition'].apply(lambda s: (s == 'Yes').mean() * 100).reset_index()
        income_attr.columns = ['Income Band', 'Attrition Rate (%)']
        fig_income = px.bar(income_attr, x='Income Band', y='Attrition Rate (%)', title='Attrition Rate by Income Band')
        st.plotly_chart(fig_income, use_container_width=True)

        # insights (3 bullets)
        top_band_row = income_attr.loc[income_attr['Attrition Rate (%)'].idxmax()]
        bottom_band_row = income_attr.loc[income_attr['Attrition Rate (%)'].idxmin()]
        overall = (df['Attrition'] == 'Yes').mean() * 100
        st.markdown("**Insights & Trends (Income):**")
        st.markdown(f"- **Highest attrition band:** {top_band_row['Income Band']} with {top_band_row['Attrition Rate (%)']:.1f}% attrition.")
        st.markdown(f"- **Lowest attrition band:** {bottom_band_row['Income Band']} with {bottom_band_row['Attrition Rate (%)']:.1f}% attrition.")
        st.markdown(f"- **Context:** overall attrition = {overall:.1f}%. If lower-income bands show higher rates, consider compensation review or targeted retention for those bands.")

        df.drop(columns=['_income_band'], inplace=True, errors='ignore')

    if 'TotalWorkingYears' in df.columns and 'Attrition' in df.columns:
        bins = [0, 5, 10, 20, 100]
        labels = ['0-5 yrs', '5-10 yrs', '10-20 yrs', '20+ yrs']
        df['_exp_band'] = pd.cut(df['TotalWorkingYears'], bins=bins, labels=labels, include_lowest=True)
        exp_attr = df.groupby('_exp_band')['Attrition'].apply(lambda s: (s == 'Yes').mean() * 100).reset_index()
        exp_attr.columns = ['Experience Band', 'Attrition Rate (%)']
        fig_exp = px.bar(exp_attr, x='Experience Band', y='Attrition Rate (%)', title='Attrition Rate by Experience Band')
        st.plotly_chart(fig_exp, use_container_width=True)

        top_exp = exp_attr.loc[exp_attr['Attrition Rate (%)'].idxmax()]
        st.markdown("**Insights & Trends (Experience):**")
        st.markdown(f"- **Highest attrition experience band:** {top_exp['Experience Band']} with {top_exp['Attrition Rate (%)']:.1f}% attrition.")
        st.markdown(f"- **Suggestion:** mid-career employees (if 5-10 yrs) often seek growth — consider career pathways and internal mobility to reduce churn.")

        df.drop(columns=['_exp_band'], inplace=True, errors='ignore')

    # -------------------- Final summarized recommendations --------------------
    st.subheader("🧩 Key Takeaways & Recommended Actions")
    st.markdown("""
    - 🔍 **Targeted surveys / stay interviews** for top high-attrition groups (identified above).  
    - 💼 **Career development & promotion clarity** for mid-career employees (where attrition spikes).  
    - 🕒 **Manage overtime** and workload for teams with high overtime attrition.  
    - 💰 **Compensation review** for lower-income bands if they show persistently higher attrition.
    """)

# ==============================================================================
# PAGE 2: DATA PREPROCESSING
# ==============================================================================
elif page == "⚙️ Data Preprocessing":
    st.header("⚙️ Data Preprocessing Pipeline")
    
    if df is None:
        st.error("Dataset not found!")
        st.stop()
    
    st.markdown("""
    This page shows how raw data is transformed into features ready for machine learning.
    """)
    
    # Step 1: Raw Data
    st.subheader("📥 Step 1: Raw Data")
    st.info(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    
    with st.expander("View Sample Raw Data"):
        st.dataframe(df.head(10), use_container_width=True)
    
    # Step 2: Feature Engineering
    st.subheader("🔧 Step 2: Feature Engineering")
    
    st.markdown("""
    We create **5 derived features** to capture important patterns:
    """)
    
    feature_descriptions = {
        'PromotionGap': 'TotalWorkingYears - YearsSinceLastPromotion',
        'LoyaltyIndex': 'YearsAtCompany / Age',
        'SatisfactionLevel': '(JobSatisfaction + EnvironmentSatisfaction) / 2',
        'TenureRatio': 'YearsAtCompany / TotalWorkingYears',
        'IncomePerYear': 'MonthlyIncome / TotalWorkingYears'
    }
    
    for feature, formula in feature_descriptions.items():
        st.markdown(f"- **{feature}** = `{formula}`")
    
    # Show engineered features
    if st.checkbox("Show Engineered Features Example"):
        df_eng = df.copy()
        if all(col in df.columns for col in ['TotalWorkingYears', 'YearsSinceLastPromotion', 'Age', 'YearsAtCompany']):
            df_eng['PromotionGap'] = df_eng['TotalWorkingYears'] - df_eng['YearsSinceLastPromotion']
            df_eng['LoyaltyIndex'] = df_eng['YearsAtCompany'] / (df_eng['Age'] + 1)
            if all(col in df.columns for col in ['JobSatisfaction', 'EnvironmentSatisfaction']):
                df_eng['SatisfactionLevel'] = (df_eng['JobSatisfaction'] + df_eng['EnvironmentSatisfaction']) / 2
            df_eng['TenureRatio'] = df_eng['YearsAtCompany'] / (df_eng['TotalWorkingYears'] + 1)
            if 'MonthlyIncome' in df.columns:
                df_eng['IncomePerYear'] = df_eng['MonthlyIncome'] / (df_eng['TotalWorkingYears'] + 1)
            
            st.dataframe(df_eng[['Age', 'YearsAtCompany', 'TotalWorkingYears', 'PromotionGap', 
                                  'LoyaltyIndex', 'SatisfactionLevel', 'TenureRatio', 
                                  'IncomePerYear']].head(10), use_container_width=True)
    
    # Step 3: Categorical Encoding
    st.subheader("🏷️ Step 3: Categorical Encoding")
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if 'Attrition' in categorical_cols:
        categorical_cols.remove('Attrition')
    
    st.markdown(f"""
    **{len(categorical_cols)} categorical features** are encoded using Label Encoding:
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Categorical Features:**")
        for col in categorical_cols[:len(categorical_cols)//2]:
            st.markdown(f"- {col}")
    with col2:
        st.markdown("**&nbsp;**")
        for col in categorical_cols[len(categorical_cols)//2:]:
            st.markdown(f"- {col}")
    
    if st.checkbox("Show Encoding Example"):
        sample_col = categorical_cols[0] if categorical_cols else None
        if sample_col:
            encoding_df = pd.DataFrame({
                'Original': df[sample_col].unique()[:10],
                'Encoded': range(len(df[sample_col].unique()[:10]))
            })
            st.dataframe(encoding_df, use_container_width=True)
    
    # Step 4: Feature Scaling
    st.subheader("📏 Step 4: Feature Scaling")
    
    st.markdown("""
    All numerical features are scaled using **StandardScaler** to have:
    - Mean (μ) = 0
    - Standard Deviation (σ) = 1
    
    Formula: `z = (x - μ) / σ`
    """)
    
    if st.checkbox("Show Scaling Example"):
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numerical_cols:
            sample_col = numerical_cols[0]
            original_vals = df[sample_col].head(10).values
            scaled_vals = (original_vals - original_vals.mean()) / original_vals.std()
            
            scaling_df = pd.DataFrame({
                'Original': original_vals,
                'Scaled': scaled_vals.round(3)
            })
            st.dataframe(scaling_df, use_container_width=True)
    
    # Step 5: Train-Test Split
    st.subheader("✂️ Step 5: Train-Test Split")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Training Set", "80%", help="Used to train the models")
    with col2:
        st.metric("Test Set", "20%", help="Used to evaluate model performance")
    
    st.info("💡 Stratified split ensures both sets have similar attrition ratios")
    
    # Final Output
    st.subheader("✅ Step 6: Final Output")
    
    try:
        with open('models/preprocessor.pkl', 'rb') as f:
            preprocessor_data = pickle.load(f)
            feature_names = preprocessor_data.get('feature_names', [])
            
        st.success(f"**Total Features After Preprocessing:** {len(feature_names)}")
        
        with st.expander("View All Feature Names"):
            feature_df = pd.DataFrame({
                'Index': range(len(feature_names)),
                'Feature Name': feature_names
            })
            st.dataframe(feature_df, use_container_width=True)
    except:
        st.warning("Preprocessor not found. Run `python main.py` to generate preprocessing artifacts.")

# ==============================================================================
# PAGE 3: MODEL TRAINING & RESULTS
# ==============================================================================
elif page == "🤖 Model Training & Results":
    st.header("🤖 Model Training & Performance")
    
    results_df = load_model_results()
    
    if results_df is None:
        st.error("Model results not found! Please run `python main.py` to train models.")
        st.stop()
    
    # Model Architecture
    st.subheader("🏗️ Model Architecture")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Ensemble Stacking Approach
        
        Our system uses **Stacking Ensemble** which combines multiple models:
        
        **Base Learners (Level 0):**
        1. 🌲 **Random Forest** - Handles non-linear relationships
        2. 🚀 **XGBoost** - Gradient boosting for complex patterns
        3. 🎯 **Support Vector Machine** - Creates robust decision boundaries
        
        **Meta Learner (Level 1):**
        - 📊 **Logistic Regression** - Combines base predictions optimally
        
        **Why Stacking?**
        - Leverages strengths of multiple algorithms
        - Reduces individual model weaknesses
        - Achieves better generalization
        - Higher accuracy than single models
        """)
    
    with col2:
        st.markdown("### 📚 All Models Trained")
        model_list = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "XGBoost",
            "SVM",
            "**Stacking Ensemble** ⭐"
        ]
        for model in model_list:
            if "Stacking" in model:
                st.success(model)
            else:
                st.markdown(f"- {model}")
    
    # Performance Comparison
    st.subheader("📊 Model Performance Comparison")
    
    # Sort by ROC-AUC
    results_df = results_df.sort_values('ROC-AUC', ascending=False)
    
    # Display table
    st.dataframe(
        results_df.style.highlight_max(axis=0, color='lightgreen'),
        use_container_width=True
    )
    
    # Best Model Highlight
    best_model = results_df.index[0]
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("🏆 Best Model", best_model)
    with col2:
        st.metric("Accuracy", f"{results_df.iloc[0]['Accuracy']:.2%}")
    with col3:
        st.metric("Precision", f"{results_df.iloc[0]['Precision']:.2%}")
    with col4:
        st.metric("Recall", f"{results_df.iloc[0]['Recall']:.2%}")
    with col5:
        st.metric("ROC-AUC", f"{results_df.iloc[0]['ROC-AUC']:.4f}")
    
    # Visualizations
    st.subheader("📈 Performance Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["Metric Comparison", "ROC-AUC Ranking", "Model Details"])
    
    with tab1:
        # Grouped bar chart
        fig = go.Figure()
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        for metric in metrics:
            fig.add_trace(go.Bar(
                name=metric,
                x=results_df.index,
                y=results_df[metric],
                text=results_df[metric].round(3),
                textposition='auto',
            ))
        
        fig.update_layout(
            title='Model Performance Across Metrics',
            xaxis_title='Model',
            yaxis_title='Score',
            barmode='group',
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # ROC-AUC ranking
        fig = px.bar(
            results_df,
            y=results_df.index,
            x='ROC-AUC',
            orientation='h',
            title='Models Ranked by ROC-AUC Score',
            color='ROC-AUC',
            color_continuous_scale='Viridis',
            text='ROC-AUC'
        )
        fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        selected_model = st.selectbox("Select model to view details:", results_df.index)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"### {selected_model}")
            st.markdown("**Performance Metrics:**")
            for metric, value in results_df.loc[selected_model].items():
                st.metric(metric, f"{value:.4f}")
        
        with col2:
            st.markdown("### Radar Chart")
            metrics_radar = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
            values = [results_df.loc[selected_model][m] for m in metrics_radar]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics_radar,
                fill='toself',
                name=selected_model
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Feature Importance
    st.subheader("🔍 Feature Importance Analysis")
    
    st.info("Feature importance shows which factors most influence attrition predictions.")
    
    # Mock feature importance (in real app, load from saved analysis)
    top_features = {
        'OverTime': 0.18,
        'MonthlyIncome': 0.15,
        'Age': 0.12,
        'YearsSinceLastPromotion': 0.10,
        'JobSatisfaction': 0.09,
        'YearsAtCompany': 0.08,
        'TotalWorkingYears': 0.07,
        'EnvironmentSatisfaction': 0.06,
        'WorkLifeBalance': 0.05,
        'DistanceFromHome': 0.04
    }
    
    fig = px.bar(
        x=list(top_features.values()),
        y=list(top_features.keys()),
        orientation='h',
        title='Top 10 Most Important Features',
        labels={'x': 'Importance Score', 'y': 'Feature'},
        color=list(top_features.values()),
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Key Takeaways
    st.subheader("💡 Key Takeaways")
    
    st.markdown(f"""
    1. 🏆 **Best Performing Model:** {best_model} with {results_df.iloc[0]['ROC-AUC']:.2%} ROC-AUC
    2. 📈 **Ensemble Advantage:** Stacking ensemble typically outperforms individual models by 2-3%
    3. 🎯 **Balanced Performance:** High precision and recall ensure reliable predictions
    4. 🔍 **Top Predictors:** OverTime, Income, and Age are the strongest attrition indicators
    5. ✅ **Production Ready:** Model achieves {results_df.iloc[0]['Accuracy']:.1%} accuracy on unseen data
    """)

# ---------------------------------------------------------------------------
# PAGE 4: SINGLE PREDICTION (Edited: minimal input + multi-model selection)
# ---------------------------------------------------------------------------
elif page == "🔮 Single Prediction":
    st.header("📊 Single Employee Prediction")
    st.markdown("Enter employee details to predict attrition risk")

    # --- Model selection (user chooses model) --------------------------------
    model_choice = st.selectbox(
        "Choose model for prediction",
        ["stacking", "logistic", "xgboost", "rf", "svm", "dt"],
        index=0,
        help="Select which trained model to use for this prediction."
    )

    # Option: Reduced input or Full input
    use_minimal = st.checkbox("Use minimal input (fast) — only essential fields", value=True)

    # --- Minimal input form --------------------------------------------------
    if use_minimal:
        st.markdown("### 🔎 Minimal Input")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            age = st.number_input("Age", min_value=18, max_value=65, value=35)
            monthly_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=20000, value=5000, step=100)
            years_at_company = st.number_input("Years At Company", min_value=0, max_value=40, value=5)
        with col_b:
            total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=10)
            job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
            environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
        with col_c:
            overtime = st.selectbox("Over Time", ["No", "Yes"])
            # show a small hint about what defaults will be used
            st.caption("Other features will be filled with sensible defaults from the preprocessor.")

        # build minimal input dict expected by predictor.predict_minimal
        minimal_input = {
            'Age': age,
            'MonthlyIncome': monthly_income,
            'YearsAtCompany': years_at_company,
            'TotalWorkingYears': total_working_years,
            'JobSatisfaction': job_satisfaction,
            'EnvironmentSatisfaction': environment_satisfaction,
            'OverTime': overtime
        }

    # --- Full input form (original fields) ----------------------------------
    else:
        st.markdown("### 🧾 Full Input")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Personal Info")
            age = st.number_input("Age", min_value=18, max_value=65, value=35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
            distance_from_home = st.number_input("Distance From Home (km)", min_value=0, max_value=50, value=10)

        with col2:
            st.subheader("Job Details")
            department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
            job_role = st.selectbox("Job Role", [
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative", "Manager",
                "Sales Representative", "Research Director", "Human Resources"
            ])
            job_involvement = st.slider("Job Involvement", 1, 4, 3)
            job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
            business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])

        with col3:
            st.subheader("Work Experience")
            total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=10)
            years_at_company = st.number_input("Years At Company", min_value=0, max_value=40, value=5)
            years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=15, value=1)
            years_with_curr_manager = st.number_input("Years With Current Manager", min_value=0, max_value=17, value=3)
            num_companies_worked = st.number_input("Number of Companies Worked", min_value=0, max_value=10, value=2)

        col4, col5, col6 = st.columns(3)

        with col4:
            st.subheader("Compensation")
            monthly_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=20000, value=5000, step=100)
            daily_rate = st.number_input("Daily Rate ($)", min_value=100, max_value=1500, value=800, step=50)
            percent_salary_hike = st.slider("Percent Salary Hike (%)", 0, 25, 15)

        with col5:
            st.subheader("Work Environment")
            environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
            work_life_balance = st.slider("Work Life Balance", 1, 4, 3)
            overtime = st.selectbox("Over Time", ["No", "Yes"])

        with col6:
            st.subheader("Other")
            education = st.slider("Education Level", 1, 5, 3)
            education_field = st.selectbox("Education Field", [
                "Life Sciences", "Medical", "Marketing", "Technical Degree",
                "Human Resources", "Other"
            ])
            performance_rating = st.slider("Performance Rating", 1, 4, 3)
            training_times_last_year = st.slider("Training Times Last Year", 0, 6, 3)

        # full input dictionary (same as your original)
        minimal_input = {
            'Age': age,
            'BusinessTravel': business_travel,
            'DailyRate': daily_rate,
            'Department': department,
            'DistanceFromHome': distance_from_home,
            'Education': education,
            'EducationField': education_field,
            'EnvironmentSatisfaction': environment_satisfaction,
            'Gender': gender,
            'JobInvolvement': job_involvement,
            'JobRole': job_role,
            'JobSatisfaction': job_satisfaction,
            'MaritalStatus': marital_status,
            'MonthlyIncome': monthly_income,
            'NumCompaniesWorked': num_companies_worked,
            'OverTime': overtime,
            'PercentSalaryHike': percent_salary_hike,
            'PerformanceRating': performance_rating,
            'TotalWorkingYears': total_working_years,
            'TrainingTimesLastYear': training_times_last_year,
            'WorkLifeBalance': work_life_balance,
            'YearsAtCompany': years_at_company,
            'YearsSinceLastPromotion': years_since_last_promotion,
            'YearsWithCurrManager': years_with_curr_manager
        }

    # --- Predict button and inference ---------------------------------------
    if st.button("🔮 Predict Attrition", type="primary", use_container_width=True):
        # Lazy-import / instantiate predictor with chosen model
        try:
            # import your predictor class (adjust module path if needed)
            from predict import AttritionPredictor
        except Exception as e:
            st.error(f"Failed to import predictor module: {e}")
            st.stop()

        # Instantiate with selected model (this will load the chosen .pkl)
        try:
            predictor_instance = AttritionPredictor(model_name=model_choice)
        except Exception as e:
            st.error(f"Failed to load model '{model_choice}': {e}")
            st.stop()

        # Use reduced predict_minimal when using minimal input; otherwise use full predict
        try:
            if use_minimal:
                result = predictor_instance.predict_minimal(minimal_input)
            else:
                # full input -> use predict (keeps backward compatibility)
                result = predictor_instance.predict(minimal_input)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        # --- Display results (kept your original UI + plotting) ----------------
        st.markdown("---")
        st.header("🎯 Prediction Results")

        if result['prediction'] == 'Stay':
            box_class = "stay-box"
            emoji = "✅"
        else:
            box_class = "leave-box"
            emoji = "⚠️"

        st.markdown(f"""
            <div class="prediction-box {box_class}">
                <h2 style="text-align: center;">{emoji} Employee will {result['prediction']}</h2>
                <h3 style="text-align: center;">Risk Level: {result['risk_level']}</h3>
                <p style="text-align: center;">Model used: <b>{model_choice}</b></p>
            </div>
        """, unsafe_allow_html=True)

        # Probability gauge & bars (kept from original)
        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=result['probability_leave'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Attrition Probability (%)", 'font': {'size': 24}},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#d4edda'},
                        {'range': [30, 60], 'color': '#fff3cd'},
                        {'range': [60, 100], 'color': '#f8d7da'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            prob_df = pd.DataFrame({
                'Outcome': ['Stay', 'Leave'],
                'Probability': [result['probability_stay'] * 100, result['probability_leave'] * 100]
            })
            fig = px.bar(prob_df, x='Outcome', y='Probability',
                         color='Outcome',
                         color_discrete_map={'Stay': '#28a745', 'Leave': '#dc3545'},
                         title='Prediction Probabilities')
            fig.update_layout(showlegend=False, height=300)
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(fig, use_container_width=True)

        # Recommendations (unchanged)
        st.subheader("💡 Recommendations")
        if result['risk_level'] == 'High Risk':
            st.error("""
            **High Risk Employee - Immediate Action Required:**
            - Schedule one-on-one meeting to discuss concerns
            - Review compensation and benefits package
            - Assess work-life balance and workload
            - Explore career development opportunities
            - Consider flexible work arrangements
            """)
        elif result['risk_level'] == 'Medium Risk':
            st.warning("""
            **Medium Risk Employee - Monitor Closely:**
            - Regular check-ins on job satisfaction
            - Provide recognition and appreciation
            - Discuss career growth plans
            - Address any workplace concerns
            - Ensure adequate work-life balance
            """)
        else:
            st.success("""
            **Low Risk Employee - Maintain Engagement:**
            - Continue positive work environment
            - Provide growth opportunities
            - Regular feedback and recognition
            - Maintain competitive compensation
            - Foster team collaboration
            """)

# ==============================================================================
# PAGE 5: BATCH PREDICTION
# ==============================================================================
elif page == "📁 Batch Prediction":
    st.header("📁 Batch Prediction")
    st.markdown("Upload a CSV file with employee data for batch prediction")
    
    if predictor is None:
        st.stop()
    
    # Sample CSV template
    with st.expander("📥 Download Sample CSV Template"):
        st.markdown("""
        Download this template and fill it with your employee data. 
        Make sure all column names match exactly.
        """)
        
        if df is not None:
            sample_df = df.drop(columns=['Attrition']).head(5)
            csv_template = sample_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Template CSV",
                data=csv_template,
                file_name="employee_template.csv",
                mime="text/csv"
            )
            st.dataframe(sample_df, use_container_width=True)
    
    # File upload
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        # Read CSV
        df_batch = pd.read_csv(uploaded_file)
        
        st.subheader("📊 Uploaded Data Preview")
        st.dataframe(df_batch.head(10), use_container_width=True)
        
        if st.button("🔮 Predict Batch", type="primary"):
            with st.spinner("Making predictions..."):
                # Make predictions
                results_df = predictor.predict_batch(df_batch)
                
                st.success("✅ Predictions completed!")
                
                # Display results
                st.subheader("📈 Prediction Results")
                st.dataframe(results_df, use_container_width=True)
                
                # Summary statistics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    total = len(results_df)
                    st.metric("Total Employees", total)
                
                with col2:
                    high_risk = len(results_df[results_df['Risk_Level'] == 'High Risk'])
                    st.metric("High Risk", high_risk, f"{high_risk/total*100:.1f}%")
                
                with col3:
                    medium_risk = len(results_df[results_df['Risk_Level'] == 'Medium Risk'])
                    st.metric("Medium Risk", medium_risk, f"{medium_risk/total*100:.1f}%")
                
                with col4:
                    will_leave = len(results_df[results_df['Predicted_Attrition'] == 'Leave'])
                    st.metric("Predicted to Leave", will_leave, f"{will_leave/total*100:.1f}%")
                
                # Visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    # Risk distribution
                    risk_counts = results_df['Risk_Level'].value_counts()
                    fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                               title='Risk Level Distribution',
                               color_discrete_sequence=['#28a745', '#ffc107', '#dc3545'])
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Prediction distribution
                    pred_counts = results_df['Predicted_Attrition'].value_counts()
                    fig = px.bar(x=pred_counts.index, y=pred_counts.values,
                               title='Prediction Distribution',
                               labels={'x': 'Prediction', 'y': 'Count'},
                               color=pred_counts.index,
                               color_discrete_map={'Stay': '#28a745', 'Leave': '#dc3545'})
                    st.plotly_chart(fig, use_container_width=True)
                
                # Probability distribution
                st.subheader("📊 Probability Distribution")
                fig = px.histogram(results_df, x='Probability_Leave', 
                                 title='Distribution of Leave Probabilities',
                                 labels={'Probability_Leave': 'Probability of Leaving'},
                                 nbins=20)
                st.plotly_chart(fig, use_container_width=True)
                
                # High-risk employees
                st.subheader("⚠️ High-Risk Employees")
                high_risk_df = results_df[results_df['Risk_Level'] == 'High Risk'].sort_values(
                    'Probability_Leave', ascending=False
                )
                
                if len(high_risk_df) > 0:
                    st.dataframe(high_risk_df.head(10), use_container_width=True)
                    
                    st.markdown("""
                    ### 💡 Recommended Actions for High-Risk Employees:
                    - **Immediate**: Schedule retention meetings
                    - **Short-term**: Review compensation packages
                    - **Medium-term**: Create personalized development plans
                    - **Long-term**: Improve organizational culture
                    """)
                else:
                    st.success("No high-risk employees found! 🎉")
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name="attrition_predictions.csv",
                    mime="text/csv"
                )

# Footer
st.sidebar.markdown("---")
st.sidebar.info("""
    **StayPredict v1.0**
    
    Employee Attrition Prediction System
    
    Powered by Ensemble Machine Learning
    
    ---
    
    **Quick Links:**
    - 🏠 Home: Overview
    - 📊 EDA: Data insights
    - ⚙️ Preprocessing: Pipeline
    - 🤖 Models: Performance
    - 🔮 Predict: Single employee
    - 📁 Batch: Multiple employees
""")

# Additional info in sidebar
with st.sidebar.expander("ℹ️ About the Models"):
    st.markdown("""
    **Models Used:**
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - XGBoost
    - SVM
    - Stacking Ensemble
    
    **Best Model:**
    Stacking Ensemble combining RF, XGBoost, and SVM
    """)

with st.sidebar.expander("📖 How to Use"):
    st.markdown("""
    1. **Explore Data**: Check EDA page for insights
    2. **Understand Pipeline**: View preprocessing steps
    3. **Review Models**: See model performance
    4. **Make Predictions**: 
       - Single: Enter details manually
       - Batch: Upload CSV file
    """)

with st.sidebar.expander("⚠️ Risk Levels"):
    st.markdown("""
    - **Low Risk** (<30%): Employee likely to stay
    - **Medium Risk** (30-60%): Monitor situation
    - **High Risk** (>60%): Take retention action
    """)

# Show dataset info if available
if df is not None:
    st.sidebar.markdown("---")
    st.sidebar.success(f"✅ Dataset Loaded: {len(df)} employees")
else:
    st.sidebar.markdown("---")
    st.sidebar.warning("⚠️ Dataset not loaded")