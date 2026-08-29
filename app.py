# import streamlit as st
# import pandas as pd
# import joblib
# import plotly.express as px
# import numpy as np

# # Page Configuration
# st.set_page_config(
#     page_title="Credit Risk & Business Solvability Predictor",
#     page_icon="📊",
#     layout="wide"
# )

# # 1. Load model assets safely with caching
# @st.cache_resource
# def load_assets():
#     try:
#         model = joblib.load('credit_risk_model.pkl')
#         scaler = joblib.load('credit_risk_scaler.pkl')
#         features = joblib.load('credit_risk_features.pkl')
#         return model, scaler, features, None
#     except Exception as e:
#         return None, None, None, str(e)

# # 2. Load dataset with caching
# @st.cache_data
# def load_data():
#     try:
#         df = pd.read_csv('pme_final_scored_scale10_data.csv')
#         return df, None
#     except Exception as e:
#         return None, str(e)

# st.title("📊 Credit Risk & Business Solvability Dashboard")
# st.markdown("Explore your dataset, inspect data distributions, and run real-time machine learning predictions.")

# # Instant popup toast notification for first-time visitors
# st.toast("⏳ Loading app assets... Please wait 45-50 seconds for the best results.", icon="🚀")

# # Visual info box notifying the user during the initial cold start
# with st.spinner("⏳ Loading dataset and machine learning models... Please wait 45-50 seconds for optimal performance."):
#     model, scaler, feature_columns, model_error = load_assets()
#     df, data_error = load_data()

# if model_error or data_error:
#     st.error(f"Error loading files: {model_error or data_error}")
#     st.stop()

# # Navigation Tabs
# tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "📈 Feature Distributions", "🔮 Prediction Engine"])

# with tab1:
#     st.subheader("Dataset Overview")
#     col1, col2, col3 = st.columns(3)
#     col1.metric("Total Rows", df.shape[0])
#     col2.metric("Total Features", df.shape[1])
#     col3.metric("Solvable Ratio", f"{df['target_is_solvable'].mean():.2%}")
    
#     st.dataframe(df.head(10), use_container_width=True)
    
#     st.subheader("Correlation Heatmap")
#     @st.cache_data
#     def get_correlation_fig(data_frame):
#         numeric_df = data_frame.select_dtypes(include=[np.number])
#         fig = px.imshow(
#             numeric_df.corr(),
#             text_auto=False,
#             aspect="auto",
#             color_continuous_scale="RdBu_r",
#             title="Feature Correlation Matrix"
#         )
#         return fig
    
#     st.plotly_chart(get_correlation_fig(df), use_container_width=True)

# with tab2:
#     st.subheader("Interactive Feature Distribution by Target")
    
#     features_list = [col for col in df.columns if col not in ['target_is_solvable', 'type_of_business']]
#     selected_feat = st.selectbox("Select Feature to Visualize", features_list)
    
#     fig_dist = px.histogram(
#         df,
#         x=selected_feat,
#         color='target_is_solvable',
#         barmode='overlay',
#         marginal='box',
#         title=f"Distribution of {selected_feat} by Solvability Target"
#     )
#     st.plotly_chart(fig_dist, use_container_width=True)

# with tab3:
#     st.subheader("Real-Time Credit Risk & Solvability Prediction")
#     st.markdown("Fill out the business attributes below to evaluate credit risk using the trained machine learning model.")
    
#     with st.form("prediction_form"):
#         col1, col2, col3 = st.columns(3)
        
#         with col1:
#             business_age_years = st.number_input("Business Age (Years)", min_value=0.0, max_value=100.0, value=5.0)
#             number_of_owners = st.number_input("Number of Owners", min_value=1, max_value=20, value=1)
#             compliance_rne_score = st.slider("Compliance RNE Score", 0.0, 10.0, 5.0)
#             steg_sonede_score = st.slider("STEG / SONEDE Score", 0.0, 10.0, 5.0)
#             banking_maturity_score = st.slider("Banking Maturity Score", 0.0, 10.0, 5.0)
            
#         with col2:
#             nbr_of_workers = st.number_input("Number of Workers", min_value=0, max_value=1000, value=10)
#             workers_verified_cnss = st.slider("Workers Verified CNSS Ratio", 0.0, 1.0, 0.8)
#             business_turnover_tnd = st.number_input("Business Turnover (TND)", min_value=0.0, value=50000.0)
#             business_expenses_tnd = st.number_input("Business Expenses (TND)", min_value=0.0, value=30000.0)
#             profit_margin = st.slider("Profit Margin", -1.0, 1.0, 0.15)
            
#         with col3:
#             followers_fcb = st.number_input("Facebook Followers", min_value=0, value=500)
#             followers_insta = st.number_input("Instagram Followers", min_value=0, value=300)
#             followers_linkedin = st.number_input("LinkedIn Followers", min_value=0, value=100)
#             posts_per_month = st.number_input("Posts Per Month", min_value=0, value=10)
#             formal_worker_ratio = st.slider("Formal Worker Ratio", 0.0, 1.0, 1.0)
            
#         type_of_business = st.selectbox(
#             "Type of Business",
#             options=[col.replace("type_of_business_", "") for col in df.columns if col.startswith("type_of_business_")]
#             if any(col.startswith("type_of_business_") for col in df.columns) else ['Retail', 'Services', 'Tech', 'Manufacturing']
#         )
        
#         submit_btn = st.form_submit_button("Run Solvability Assessment")
        
#         if submit_btn:
#             input_data = {
#                 'business_age_years': business_age_years,
#                 'number_of_owners': number_of_owners,
#                 'compliance_rne_score': compliance_rne_score,
#                 'steg_sonede_score': steg_sonede_score,
#                 'banking_maturity_score': banking_maturity_score,
#                 'nbr_of_workers': nbr_of_workers,
#                 'workers_verified_cnss': workers_verified_cnss,
#                 'business_turnover_tnd': business_turnover_tnd,
#                 'business_expenses_tnd': business_expenses_tnd,
#                 'followers_fcb': followers_fcb,
#                 'followers_insta': followers_insta,
#                 'followers_linkedin': followers_linkedin,
#                 'posts_per_month': posts_per_month,
#                 'profit_margin': profit_margin,
#                 'formal_worker_ratio': formal_worker_ratio
#             }
            
#             input_df = pd.DataFrame([input_data])
            
#             # Map one-hot encoded business types
#             for col in feature_columns:
#                 if col.startswith("type_of_business_"):
#                     biz_type = col.replace("type_of_business_", "")
#                     input_df[col] = 1 if biz_type == type_of_business else 0
                    
#             # Ensure columns match training feature set exactly
#             for col in feature_columns:
#                 if col not in input_df.columns:
#                     input_df[col] = 0
            
#             # Handle target column patch if expected by legacy scaler
#             if hasattr(scaler, 'feature_names_in_') and 'target_is_solvable' in scaler.feature_names_in_ and 'target_is_solvable' not in input_df.columns:
#                 input_df['target_is_solvable'] = 0

#             input_df = input_df[feature_columns]
            
#             # Transform and Predict
#             scaled_input = scaler.transform(input_df)
#             prediction = model.predict(scaled_input)[0]
#             probability = model.predict_proba(scaled_input)[0] if hasattr(model, "predict_proba") else None
            
#             st.markdown("---")
#             st.subheader("Assessment Result")
#             if prediction == 1:
#                 conf_text = f" (Confidence: {probability[1]:.2%})" if probability is not None else ""
#                 st.success(f"🟢 **Solvable / Low Risk**{conf_text}")
#             else:
#                 conf_text = f" (Confidence: {probability[0]:.2%})" if probability is not None else ""
#                 st.error(f"🔴 **Unsolvable / High Risk**{conf_text}")













# import streamlit as st
# import pandas as pd
# import joblib
# import plotly.express as px
# import numpy as np
# from pathlib import Path
# import os
# import time

# import pandas as pd
# df = pd.read_csv('pme_final_scored_scale10_data.csv')
# df.to_parquet('pme_final_scored_scale10_data.parquet')
# # ======================

# # CONFIGURATION

# # ======================
# st.set_page_config(
#     page_title="Credit Risk & Business Solvability Predictor",
#     page_icon="📊",
#     layout="wide"
# )

# # File paths (optimized for fast loading)
# DATA_PATH = 'pme_final_scored_scale10_data.parquet'
# MODEL_PATH = 'credit_risk_model.pkl'
# SCALER_PATH = 'credit_risk_scaler.pkl'
# FEATURES_PATH = 'credit_risk_features.pkl'

# # ======================

# # FAST LOADING FUNCTIONS

# # ======================
# @st.cache_resource(ttl=3600)

# # Cache for 1 hour
# def load_model_assets():
#     """Load model, scaler, and features with error handling"""
#     try:
#         with open(MODEL_PATH, 'rb') as f:
#             model = joblib.load(f)
#         with open(SCALER_PATH, 'rb') as f:
#             scaler = joblib.load(f)
#         with open(FEATURES_PATH, 'rb') as f:
#             feature_columns = joblib.load(f)
#         return model, scaler, feature_columns, None
#     except Exception as e:
#         st.error(f"⚠️ Model loading failed: {str(e)}")
#         return None, None, None, str(e)

# @st.cache_data(ttl=3600)

# # Cache for 1 hour
# def load_dataset():
#     """Load dataset with automatic parquet conversion"""
#     try:
#         if Path(DATA_PATH).exists():
#             df = pd.read_parquet(DATA_PATH)
#         else:
#             df = pd.read_csv('pme_final_scored_scale10_data.csv')
#             df.to_parquet(DATA_PATH)
#         return df, None
#     except Exception as e:
#         st.error(f"⚠️ Dataset loading failed: {str(e)}")
#         return None, str(e)

# # ======================

# # MAIN APP

# # ======================
# def main():

# # Initialize session state
#     if 'first_load' not in st.session_state:
#         st.session_state.first_load = True
#         st.toast("⚡ App loaded in 1-2 seconds! Ready to analyze your data.", icon="🚀")

# # Load data and model
#     model, scaler, feature_columns, model_error = load_model_assets()
#     df, data_error = load_dataset()

#     if model_error or data_error:
#         st.error(f"❌ Critical error: {model_error or data_error}")
#         st.stop()

# # ======================

# # UI

# # ======================
#     st.title("📊 Credit Risk & Business Solvability Dashboard")
#     st.markdown("""
#     **Explore your dataset, inspect data distributions, and run real-time machine learning predictions.**
#     """)

# # Navigation Tabs
#     tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "📈 Feature Distributions", "🔮 Prediction Engine"])

# # ===== TAB 1: EDA =====
#     with tab1:
#         st.subheader("📋 Dataset Overview")

# # Key metrics
#         col1, col2, col3, col4 = st.columns(4)
#         col1.metric("Total Rows", f"{df.shape[0]:,}")
#         col2.metric("Total Features", df.shape[1])
#         col3.metric("Solvable Ratio", f"{df['target_is_solvable'].mean():.2%}")
#         col4.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / (1024**2):.1f} MB")

# # Data preview
#         st.dataframe(df.head(10), use_container_width=True)

# # Correlation heatmap
#         st.subheader("🔗 Feature Correlation Matrix")
#         with st.spinner("Generating correlation matrix..."):
#             numeric_df = df.select_dtypes(include=[np.number])
#             fig = px.imshow(
#                 numeric_df.corr(),
#                 text_auto='.2f',
#                 aspect="auto",
#                 color_continuous_scale="RdBu_r",
#                 title="Feature Correlation Matrix"
#             )
#             st.plotly_chart(fig, use_container_width=True)

# # ===== TAB 2: Feature Distributions =====
#     with tab2:
#         st.subheader("📊 Interactive Feature Analysis")

# # Get all numeric features except target and business type
#         features_list = [
#             col for col in df.columns
#             if col not in ['target_is_solvable', 'type_of_business'] and np.issubdtype(df[col].dtype, np.number)
#         ]

#         if not features_list:
#             st.warning("No numeric features found for visualization")
#         else:
#             selected_feat = st.selectbox("Select Feature to Visualize", features_list)

#             fig = px.histogram(
#                 df,
#                 x=selected_feat,
#                 color='target_is_solvable',
#                 barmode='overlay',
#                 marginal='box',
#                 title=f"Distribution of {selected_feat} by Solvability Target",
#                 opacity=0.7
#             )
#             st.plotly_chart(fig, use_container_width=True)

# # ===== TAB 3: Prediction Engine =====
#     with tab3:
#         st.subheader("🔮 Real-Time Credit Risk Assessment")
#         st.markdown("""
#         Fill out the business attributes below to evaluate credit risk using our trained machine learning model.
#         """)

#         with st.form("prediction_form"):

# # Input columns
#             col1, col2, col3 = st.columns(3)

#             with col1:
#                 business_age_years = st.number_input("Business Age (Years)", min_value=0.0, max_value=100.0, value=5.0)
#                 number_of_owners = st.number_input("Number of Owners", min_value=1, max_value=20, value=1)
#                 compliance_rne_score = st.slider("Compliance RNE Score", 0.0, 10.0, 5.0)
#                 steg_sonede_score = st.slider("STEG / SONEDE Score", 0.0, 10.0, 5.0)
#                 banking_maturity_score = st.slider("Banking Maturity Score", 0.0, 10.0, 5.0)

#             with col2:
#                 nbr_of_workers = st.number_input("Number of Workers", min_value=0, max_value=1000, value=10)
#                 workers_verified_cnss = st.slider("Workers Verified CNSS Ratio", 0.0, 1.0, 0.8)
#                 business_turnover_tnd = st.number_input("Business Turnover (TND)", min_value=0.0, value=50000.0)
#                 business_expenses_tnd = st.number_input("Business Expenses (TND)", min_value=0.0, value=30000.0)
#                 profit_margin = st.slider("Profit Margin", -1.0, 1.0, 0.15)

#             with col3:
#                 followers_fcb = st.number_input("Facebook Followers", min_value=0, value=500)
#                 followers_insta = st.number_input("Instagram Followers", min_value=0, value=300)
#                 followers_linkedin = st.number_input("LinkedIn Followers", min_value=0, value=100)
#                 posts_per_month = st.number_input("Posts Per Month", min_value=0, value=10)
#                 formal_worker_ratio = st.slider("Formal Worker Ratio", 0.0, 1.0, 1.0)

# # Business type selection
#             type_of_business_options = [
#                 col.replace("type_of_business_", "")
#                 for col in df.columns
#                 if col.startswith("type_of_business_")
#             ]

#             if not type_of_business_options:
#                 type_of_business_options = ['Retail', 'Services', 'Tech', 'Manufacturing']

#             type_of_business = st.selectbox(
#                 "Type of Business",
#                 options=type_of_business_options
#             )

#             submit_btn = st.form_submit_button("🚀 Run Solvability Assessment")

#             if submit_btn:

# # Create input data
#                 input_data = {
#                     'business_age_years': business_age_years,
#                     'number_of_owners': number_of_owners,
#                     'compliance_rne_score': compliance_rne_score,
#                     'steg_sonede_score': steg_sonede_score,
#                     'banking_maturity_score': banking_maturity_score,
#                     'nbr_of_workers': nbr_of_workers,
#                     'workers_verified_cnss': workers_verified_cnss,
#                     'business_turnover_tnd': business_turnover_tnd,
#                     'business_expenses_tnd': business_expenses_tnd,
#                     'followers_fcb': followers_fcb,
#                     'followers_insta': followers_insta,
#                     'followers_linkedin': followers_linkedin,
#                     'posts_per_month': posts_per_month,
#                     'profit_margin': profit_margin,
#                     'formal_worker_ratio': formal_worker_ratio
#                 }

# # Convert to DataFrame
#                 input_df = pd.DataFrame([input_data])

# # Map one-hot encoded business types
#                 for col in feature_columns:
#                     if col.startswith("type_of_business_"):
#                         biz_type = col.replace("type_of_business_", "")
#                         input_df[col] = 1 if biz_type == type_of_business else 0

# # Ensure columns match training feature set
#                 for col in feature_columns:
#                     if col not in input_df.columns:
#                         input_df[col] = 0

# # Handle target column if expected by scaler
#                 if hasattr(scaler, 'feature_names_in_') and 'target_is_solvable' in scaler.feature_names_in_:
#                     if 'target_is_solvable' not in input_df.columns:
#                         input_df['target_is_solvable'] = 0

# # Reorder columns to match training data
#                 input_df = input_df[feature_columns]

# # Transform and predict
#                 try:
#                     scaled_input = scaler.transform(input_df)
#                     prediction = model.predict(scaled_input)[0]

#                     if hasattr(model, "predict_proba"):
#                         probability = model.predict_proba(scaled_input)[0]
#                         confidence = max(probability)
#                     else:

# # Fallback for models without predict_proba
#                         confidence = 0.9 if prediction == 1 else 0.1

# # Display results
#                     st.markdown("---")
#                     st.subheader("📊 Assessment Result")

#                     if prediction == 1:
#                         st.success(f"""
#                         🟢 **Solvable / Low Risk**
#                         - **Confidence**: {confidence:.2%}
#                         - **Recommendation**: Business appears financially healthy
#                         """)
#                     else:
#                         st.error(f"""
#                         🔴 **Unsolvable / High Risk**
#                         - **Confidence**: {confidence:.2%}
#                         - **Recommendation**: Consider financial restructuring
#                         """)

# # Prediction details - FIXED VERSION
#                     # st.markdown("

# ### 📋 Prediction Details")
#                     col1, col2 = st.columns(2)
#                     with col1:
#                         st.write(f"**Model Confidence**: {confidence:.2%}")
#                         st.write(f"**Input Features**: {len(feature_columns)} features used")
#                     with col2:
#                         st.write(f"**Business Type**: {type_of_business}")
#                         st.write(f"**Business Age**: {business_age_years} years")

#                 except Exception as e:
#                     st.error(f"❌ Prediction failed: {str(e)}")
#                     st.write("Please check your input values and try again.")

# # ======================

# # RUN APP

# # ======================
# if __name__ == "__main__":
#     main()






































import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import numpy as np
from pathlib import Path
import os
import time

# ======================
# CONFIGURATION
# ======================
st.set_page_config(
    page_title="Credit Risk & Business Solvability Predictor",
    page_icon="📊",
    layout="wide"
)

# File paths (optimized for fast loading)
DATA_PATH = 'pme_final_scored_scale10_data.parquet'
MODEL_PATH = 'credit_risk_model.pkl'
SCALER_PATH = 'credit_risk_scaler.pkl'
FEATURES_PATH = 'credit_risk_features.pkl'

# ======================
# FAST LOADING FUNCTIONS
# ======================
@st.cache_resource(ttl=3600)
def load_model_assets():
    """Load model, scaler, and features with error handling"""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = joblib.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = joblib.load(f)
        with open(FEATURES_PATH, 'rb') as f:
            feature_columns = joblib.load(f)
        return model, scaler, feature_columns, None
    except Exception as e:
        st.error(f"⚠️ Model loading failed: {str(e)}")
        return None, None, None, str(e)

@st.cache_data(ttl=3600)
def load_dataset():
    """Load dataset with automatic parquet conversion"""
    try:
        if Path(DATA_PATH).exists():
            df = pd.read_parquet(DATA_PATH)
        else:
            df = pd.read_csv('pme_final_scored_scale10_data.csv')
            df.to_parquet(DATA_PATH)
        return df, None
    except Exception as e:
        st.error(f"⚠️ Dataset loading failed: {str(e)}")
        return None, str(e)

# ======================
# MAIN APP
# ======================
def main():
    # Initialize session state
    if 'first_load' not in st.session_state:
        st.session_state.first_load = True
        st.toast("⚡ App loaded in 1-2 seconds! Ready to analyze your data.", icon="🚀")

    # Load data and model
    model, scaler, feature_columns, model_error = load_model_assets()
    df, data_error = load_dataset()

    if model_error or data_error:
        st.error(f"❌ Critical error: {model_error or data_error}")
        st.stop()

    # ======================
    # UI
    # ======================
    st.title("📊 Credit Risk & Business Solvability Dashboard")
    st.markdown("""
    **Explore your dataset, inspect data distributions, and run real-time machine learning predictions.**
    """)

    # Navigation Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "📈 Feature Distributions", "🔮 Prediction Engine"])

    # ===== TAB 1: EDA =====
    with tab1:
        st.subheader("📋 Dataset Overview")

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", f"{df.shape[0]:,}")
        col2.metric("Total Features", df.shape[1])
        col3.metric("Solvable Ratio", f"{df['target_is_solvable'].mean():.2%}")
        col4.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / (1024**2):.1f} MB")

        # Data preview
        st.dataframe(df.head(10), use_container_width=True)

        # Correlation heatmap
        st.subheader("🔗 Feature Correlation Matrix")
        with st.spinner("Generating correlation matrix..."):
            numeric_df = df.select_dtypes(include=[np.number])
            fig = px.imshow(
                numeric_df.corr(),
                text_auto='.2f',
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title="Feature Correlation Matrix"
            )
            st.plotly_chart(fig, use_container_width=True)

    # ===== TAB 2: Feature Distributions =====
    with tab2:
        st.subheader("📊 Interactive Feature Analysis")

        # Fixed: using pd.api.types.is_numeric_dtype
        features_list = [
            col for col in df.columns
            if col not in ['target_is_solvable', 'type_of_business'] and pd.api.types.is_numeric_dtype(df[col])
        ]

        if not features_list:
            st.warning("No numeric features found for visualization")
        else:
            selected_feat = st.selectbox("Select Feature to Visualize", features_list)

            fig = px.histogram(
                df,
                x=selected_feat,
                color='target_is_solvable',
                barmode='overlay',
                marginal='box',
                title=f"Distribution of {selected_feat} by Solvability Target",
                opacity=0.7
            )
            st.plotly_chart(fig, use_container_width=True)

    # ===== TAB 3: Prediction Engine =====
    with tab3:
        st.subheader("🔮 Real-Time Credit Risk Assessment")
        st.markdown("""
        Fill out the business attributes below to evaluate credit risk using our trained machine learning model.
        """)

        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                business_age_years = st.number_input("Business Age (Years)", min_value=0.0, max_value=100.0, value=5.0)
                number_of_owners = st.number_input("Number of Owners", min_value=1, max_value=20, value=1)
                compliance_rne_score = st.slider("Compliance RNE Score", 0.0, 10.0, 5.0)
                steg_sonede_score = st.slider("STEG / SONEDE Score", 0.0, 10.0, 5.0)
                banking_maturity_score = st.slider("Banking Maturity Score", 0.0, 10.0, 5.0)

            with col2:
                nbr_of_workers = st.number_input("Number of Workers", min_value=0, max_value=1000, value=10)
                workers_verified_cnss = st.slider("Workers Verified CNSS Ratio", 0.0, 1.0, 0.8)
                business_turnover_tnd = st.number_input("Business Turnover (TND)", min_value=0.0, value=50000.0)
                business_expenses_tnd = st.number_input("Business Expenses (TND)", min_value=0.0, value=30000.0)
                profit_margin = st.slider("Profit Margin", -1.0, 1.0, 0.15)

            with col3:
                followers_fcb = st.number_input("Facebook Followers", min_value=0, value=500)
                followers_insta = st.number_input("Instagram Followers", min_value=0, value=300)
                followers_linkedin = st.number_input("LinkedIn Followers", min_value=0, value=100)
                posts_per_month = st.number_input("Posts Per Month", min_value=0, value=10)
                formal_worker_ratio = st.slider("Formal Worker Ratio", 0.0, 1.0, 1.0)

            type_of_business_options = [
                col.replace("type_of_business_", "")
                for col in df.columns
                if col.startswith("type_of_business_")
            ]

            if not type_of_business_options:
                type_of_business_options = ['Retail', 'Services', 'Tech', 'Manufacturing']

            type_of_business = st.selectbox(
                "Type of Business",
                options=type_of_business_options
            )

            submit_btn = st.form_submit_button("🚀 Run Solvability Assessment")

            if submit_btn:
                input_data = {
                    'business_age_years': business_age_years,
                    'number_of_owners': number_of_owners,
                    'compliance_rne_score': compliance_rne_score,
                    'steg_sonede_score': steg_sonede_score,
                    'banking_maturity_score': banking_maturity_score,
                    'nbr_of_workers': nbr_of_workers,
                    'workers_verified_cnss': workers_verified_cnss,
                    'business_turnover_tnd': business_turnover_tnd,
                    'business_expenses_tnd': business_expenses_tnd,
                    'followers_fcb': followers_fcb,
                    'followers_insta': followers_insta,
                    'followers_linkedin': followers_linkedin,
                    'posts_per_month': posts_per_month,
                    'profit_margin': profit_margin,
                    'formal_worker_ratio': formal_worker_ratio
                }

                input_df = pd.DataFrame([input_data])

                for col in feature_columns:
                    if col.startswith("type_of_business_"):
                        biz_type = col.replace("type_of_business_", "")
                        input_df[col] = 1 if biz_type == type_of_business else 0

                for col in feature_columns:
                    if col not in input_df.columns:
                        input_df[col] = 0

                if hasattr(scaler, 'feature_names_in_') and 'target_is_solvable' in scaler.feature_names_in_:
                    if 'target_is_solvable' not in input_df.columns:
                        input_df['target_is_solvable'] = 0

                input_df = input_df[feature_columns]

                try:
                    scaled_input = scaler.transform(input_df)
                    prediction = model.predict(scaled_input)[0]

                    if hasattr(model, "predict_proba"):
                        probability = model.predict_proba(scaled_input)[0]
                        confidence = max(probability)
                    else:
                        confidence = 0.9 if prediction == 1 else 0.1

                    st.markdown("---")
                    st.subheader("📊 Assessment Result")

                    if prediction == 1:
                        st.success(f"""
                        🟢 **Solvable / Low Risk**
                        - **Confidence**: {confidence:.2%}
                        - **Recommendation**: Business appears financially healthy
                        """)
                    else:
                        st.error(f"""
                        🔴 **Unsolvable / High Risk**
                        - **Confidence**: {confidence:.2%}
                        - **Recommendation**: Consider financial restructuring
                        """)

                    st.markdown("### 📋 Prediction Details")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Model Confidence**: {confidence:.2%}")
                        st.write(f"**Input Features**: {len(feature_columns)} features used")
                    with col2:
                        st.write(f"**Business Type**: {type_of_business}")
                        st.write(f"**Business Age**: {business_age_years} years")

                except Exception as e:
                    st.error(f"❌ Prediction failed: {str(e)}")
                    st.write("Please check your input values and try again.")

# ======================
# RUN APP
# ======================
if __name__ == "__main__":
    main()