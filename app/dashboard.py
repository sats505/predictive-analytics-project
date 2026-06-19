"""
Predictive Analytics Dashboard - Complete Working Version
Run: streamlit run app/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import sys
from datetime import datetime, timedelta
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import DataPreprocessor, generate_synthetic_data
from src.model_training import ModelTrainer

st.set_page_config(
    page_title="Predictive Analytics",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        font-weight: bold;
    }
    .stButton > button:active {
        transform: scale(0.95);
    }
    .model-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize
preprocessor = DataPreprocessor()

# ============================================================================
# SIDEBAR
# ============================================================================
st.sidebar.title("📊 Predictive Analytics")

# --- DATA SECTION ---
st.sidebar.subheader("📂 Data")

data_choice = st.sidebar.radio(
    "Data Source",
    ["Sample Data", "Upload CSV"],
    help="Sample: Auto-generated | Upload: Your own CSV"
)

# Generate/Regenerate Sample Data
if data_choice == "Sample Data":
    if st.sidebar.button("🔄 Regenerate Data", use_container_width=True):
        st.cache_data.clear()
        st.session_state['data'] = None
        st.sidebar.success("✅ New data will be generated!")
        st.rerun()

# Upload CSV
uploaded_file = None
if data_choice == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Choose CSV file",
        type=['csv'],
        help="Must have 'date' and 'value' columns"
    )
    if uploaded_file:
        st.sidebar.success("✅ File uploaded!")

# --- MODEL SECTION ---
st.sidebar.subheader("🤖 Models")

model_options = st.sidebar.multiselect(
    "Select Models to Train",
    ["Linear Regression", "Ridge Regression", "Random Forest", "ARIMA"],
    default=["Linear Regression", "Random Forest"],
    help="Choose which models to train and compare"
)

train_button = st.sidebar.button(
    "🚀 Train Selected Models",
    use_container_width=True,
    type="primary"
)

# --- FORECAST SECTION ---
st.sidebar.subheader("🔮 Forecast")

forecast_days = st.sidebar.slider(
    "Forecast Horizon (Days)",
    min_value=7,
    max_value=365,
    value=90,
    step=7
)

forecast_button = st.sidebar.button(
    "📈 Generate Forecast",
    use_container_width=True
)

# --- INFO ---
st.sidebar.divider()
st.sidebar.caption("💡 Tip: Regenerate data to test different patterns")

# ============================================================================
# MAIN CONTENT
# ============================================================================
st.title("📊 Predictive Analytics Dashboard")

# Load data
@st.cache_data
def load_data(choice, file, regen=False):
    """Load or generate data"""
    if choice == "Sample Data":
        return generate_synthetic_data(n_points=365*2, with_features=True)
    elif choice == "Upload CSV" and file is not None:
        try:
            df = pd.read_csv(file)
            if 'date' not in df.columns or 'value' not in df.columns:
                st.error("❌ CSV must have 'date' and 'value' columns")
                return None
            df['date'] = pd.to_datetime(df['date'])
            return df
        except Exception as e:
            st.error(f"❌ Error: {e}")
            return None
    return None

# Get data
if 'data' not in st.session_state or st.session_state.get('regen', False):
    st.session_state['data'] = load_data(data_choice, uploaded_file)
    st.session_state['regen'] = False

df = st.session_state['data']

if df is None:
    st.info("👈 Load data from the sidebar to get started")
    st.stop()

# ============================================================================
# DISPLAY DATA
# ============================================================================
st.subheader("📈 Data Overview")

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("📊 Records", len(df))
with col2:
    st.metric("📅 Start", df['date'].min().strftime('%Y-%m-%d'))
with col3:
    st.metric("📅 End", df['date'].max().strftime('%Y-%m-%d'))
with col4:
    st.metric("📈 Mean", f"{df['value'].mean():.2f}")
with col5:
    st.metric("📉 Std", f"{df['value'].std():.2f}")

# Data preview
with st.expander("📋 View Data", expanded=False):
    st.dataframe(df, use_container_width=True)

# Time series plot
st.subheader("📈 Time Series Visualization")

tab1, tab2 = st.tabs(["Line Chart", "Distribution"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['value'],
        mode='lines',
        name='Actual',
        line=dict(color='#2E86AB', width=2)
    ))
    fig.update_layout(
        title="Time Series Data",
        xaxis_title="Date",
        yaxis_title="Value",
        height=400,
        hovermode='x unified'
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(
        x=df['value'],
        nbinsx=30,
        marker_color='#2E86AB',
        name='Distribution'
    ))
    fig2.update_layout(
        title="Value Distribution",
        xaxis_title="Value",
        yaxis_title="Frequency",
        height=400
    )
    st.plotly_chart(fig2, use_container_width=True)

# ============================================================================
# TRAIN MODELS
# ============================================================================
if train_button:
    if not model_options:
        st.warning("⚠️ Please select at least one model to train!")
    else:
        with st.spinner("🔄 Training models... This may take a few seconds..."):
            try:
                # Prepare data
                df_processed = preprocessor.prepare_time_series_data(
                    df, 'date', 'value',
                    lags=[1, 2, 3, 7, 14, 30],
                    windows=[3, 7, 14, 30]
                )
                
                # Prepare features
                feature_cols = [col for col in df_processed.columns if col not in ['date', 'value']]
                X_train, X_test, y_train, y_test, feature_names = preprocessor.prepare_regression_data(
                    df_processed, 'value', feature_columns=feature_cols
                )
                
                # Scale
                X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
                
                # Map model names
                model_map = {
                    "Linear Regression": "linear",
                    "Ridge Regression": "ridge",
                    "Random Forest": "random_forest"
                }
                
                selected_models = [model_map[m] for m in model_options if m in model_map]
                
                # Train
                trainer = ModelTrainer()
                results = trainer.train_regression_models(
                    X_train_scaled, y_train,
                    X_test_scaled, y_test,
                    feature_names=feature_names,
                    model_names=selected_models
                )
                
                # Also train ARIMA if selected
                if "ARIMA" in model_options:
                    try:
                        # Use last 80% for training, 20% for testing
                        split_idx = int(len(df_processed['value']) * 0.8)
                        y_train_arima = df_processed['value'].iloc[:split_idx].values
                        y_test_arima = df_processed['value'].iloc[split_idx:].values
                        
                        arima_result = trainer.train_arima_model(
                            y_train_arima, y_test_arima, order=(2,1,1)
                        )
                        if arima_result:
                            results['ARIMA'] = {
                                'model': arima_result['model'],
                                'metrics': arima_result['metrics'],
                                'predictions': arima_result['predictions'],
                                'feature_names': ['ARIMA (time series)']
                            }
                    except Exception as e:
                        st.warning(f"⚠️ ARIMA training failed: {e}")
                
                # Get best model
                best_name, best_model = trainer.get_best_model(metric='r2')
                
                # Save
                os.makedirs('models', exist_ok=True)
                if best_model:
                    joblib.dump(best_model, 'models/best_model.pkl')
                    joblib.dump(preprocessor.scaler, 'models/scaler.pkl')
                    joblib.dump(feature_names, 'models/feature_names.pkl')
                
                # Store in session
                st.session_state['model'] = best_model
                st.session_state['scaler'] = preprocessor.scaler
                st.session_state['features'] = feature_names
                st.session_state['results'] = results
                st.session_state['best_name'] = best_name
                st.session_state['trainer'] = trainer
                
                st.success(f"✅ Models trained! Best: {best_name}")
                
            except Exception as e:
                st.error(f"❌ Training failed: {e}")
                st.stop()

# ============================================================================
# DISPLAY RESULTS
# ============================================================================
if 'results' in st.session_state:
    results = st.session_state['results']
    
    st.subheader("📊 Model Performance Comparison")
    
    # Create metrics table
    metrics_data = []
    for name, result in results.items():
        metrics_data.append({
            'Model': name,
            'R²': f"{result['metrics']['r2']:.4f}",
            'RMSE': f"{result['metrics']['rmse']:.2f}",
            'MAE': f"{result['metrics']['mae']:.2f}",
            'MAPE': f"{result['metrics']['mape']:.2f}%"
        })
    
    metrics_df = pd.DataFrame(metrics_data)
    
    # Highlight best
    st.dataframe(
        metrics_df.style.background_gradient(subset=['R²'], cmap='RdYlGn', vmin=0, vmax=1),
        use_container_width=True
    )
    
    # Best model highlight
    if 'best_name' in st.session_state:
        best = st.session_state['best_name']
        best_result = results[best]
        st.success(f"🏆 **Best Model: {best}**")
        st.metric("R² Score", f"{best_result['metrics']['r2']:.4f}")
    
    # Feature importance (if Random Forest was trained)
    if 'random_forest' in results:
        st.subheader("📊 Feature Importance")
        model = results['random_forest']['model']
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            features = results['random_forest']['feature_names']
            
            # Sort and take top 15
            sorted_idx = np.argsort(importances)[::-1][:15]
            
            fig_imp = go.Figure()
            fig_imp.add_trace(go.Bar(
                x=[importances[i] for i in sorted_idx],
                y=[features[i] for i in sorted_idx],
                orientation='h',
                marker_color='#2E86AB',
                text=[f"{importances[i]:.3f}" for i in sorted_idx],
                textposition='outside'
            ))
            fig_imp.update_layout(
                title="Top 15 Feature Importance",
                xaxis_title="Importance",
                yaxis_title="Feature",
                height=500,
                margin=dict(l=150)
            )
            st.plotly_chart(fig_imp, use_container_width=True)
    
    # Actual vs Predicted plot
    st.subheader("📈 Actual vs Predicted (Test Set)")
    
    # Get predictions from best model
    best_name = st.session_state.get('best_name', list(results.keys())[0])
    best_predictions = results[best_name]['predictions']
    
    # Get the test data (we need to reconstruct it)
    df_processed = preprocessor.prepare_time_series_data(
        df, 'date', 'value',
        lags=[1, 2, 3, 7, 14, 30],
        windows=[3, 7, 14, 30]
    )
    feature_cols = [col for col in df_processed.columns if col not in ['date', 'value']]
    _, X_test, _, y_test, _ = preprocessor.prepare_regression_data(
        df_processed, 'value', feature_columns=feature_cols
    )
    
    fig_actual = go.Figure()
    fig_actual.add_trace(go.Scatter(
        x=y_test.values,
        y=best_predictions,
        mode='markers',
        name='Predictions',
        marker=dict(color='#2E86AB', size=8)
    ))
    
    # Perfect prediction line
    min_val = min(y_test.min(), best_predictions.min())
    max_val = max(y_test.max(), best_predictions.max())
    fig_actual.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    fig_actual.update_layout(
        title=f"Actual vs Predicted - {best_name}",
        xaxis_title="Actual Values",
        yaxis_title="Predicted Values",
        height=400,
        showlegend=True
    )
    st.plotly_chart(fig_actual, use_container_width=True)

# ============================================================================
# GENERATE FORECAST
# ============================================================================
if forecast_button:
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train a model first!")
    else:
        with st.spinner("🔄 Generating forecast..."):
            try:
                model = st.session_state['model']
                scaler = st.session_state['scaler']
                features = st.session_state['features']
                
                # Get last date
                last_date = df['date'].iloc[-1]
                future_dates = pd.date_range(
                    start=last_date + timedelta(days=1),
                    periods=forecast_days,
                    freq='D'
                )
                
                # Create future features
                future_df = pd.DataFrame({'date': future_dates})
                future_df = preprocessor.create_time_features(future_df, 'date')
                
                # Add lagged and rolling features
                for feature in features:
                    if 'lag_' in feature:
                        lag = int(feature.split('_')[-1])
                        if f'value_lag_{lag}' in df.columns:
                            future_df[feature] = df[f'value_lag_{lag}'].iloc[-1]
                        else:
                            # Use last value
                            future_df[feature] = df['value'].iloc[-1]
                    elif 'rolling_mean_' in feature:
                        window = int(feature.split('_')[-1])
                        if f'value_rolling_mean_{window}' in df.columns:
                            future_df[feature] = df[f'value_rolling_mean_{window}'].iloc[-1]
                        else:
                            future_df[feature] = df['value'].mean()
                    elif 'rolling_std_' in feature:
                        window = int(feature.split('_')[-1])
                        if f'value_rolling_std_{window}' in df.columns:
                            future_df[feature] = df[f'value_rolling_std_{window}'].iloc[-1]
                        else:
                            future_df[feature] = df['value'].std()
                    elif feature in ['year', 'month', 'day', 'dayofweek', 'quarter', 
                                      'month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos']:
                        # Already in future_df
                        pass
                    else:
                        if feature in df.columns:
                            future_df[feature] = df[feature].iloc[-1]
                        else:
                            future_df[feature] = 0
                
                # Ensure all features exist
                for feature in features:
                    if feature not in future_df.columns:
                        future_df[feature] = 0
                
                # Keep only required features in correct order
                future_df = future_df[features]
                
                # Scale and predict
                future_scaled = scaler.transform(future_df)
                predictions = model.predict(future_scaled)
                
                # Store in session
                st.session_state['forecast_dates'] = future_dates
                st.session_state['forecast_values'] = predictions
                st.session_state['forecast_model'] = st.session_state.get('best_name', 'Model')
                
                st.success(f"✅ Forecast generated for {forecast_days} days!")
                
            except Exception as e:
                st.error(f"❌ Forecast failed: {e}")

# ============================================================================
# DISPLAY FORECAST
# ============================================================================
if 'forecast_dates' in st.session_state and 'forecast_values' in st.session_state:
    st.subheader("🔮 Forecast Results")
    
    forecast_df = pd.DataFrame({
        'Date': st.session_state['forecast_dates'],
        'Forecast': st.session_state['forecast_values']
    })
    
    with st.expander("📋 View Forecast Data", expanded=False):
        st.dataframe(forecast_df, use_container_width=True)
    
    # Plot forecast
    fig_forecast = go.Figure()
    
    # Historical (last 6 months)
    hist_days = min(180, len(df))
    fig_forecast.add_trace(go.Scatter(
        x=df['date'][-hist_days:],
        y=df['value'][-hist_days:],
        mode='lines',
        name='Historical',
        line=dict(color='#2E86AB', width=2)
    ))
    
    # Forecast
    fig_forecast.add_trace(go.Scatter(
        x=st.session_state['forecast_dates'],
        y=st.session_state['forecast_values'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#F18F01', width=2, dash='dash'),
        marker=dict(size=5, color='#F18F01')
    ))
    
    # Confidence interval
    std_dev = np.std(df['value']) * 0.15
    upper = st.session_state['forecast_values'] + 1.96 * std_dev
    lower = st.session_state['forecast_values'] - 1.96 * std_dev
    
    # Upper bound (invisible line for fill)
    fig_forecast.add_trace(go.Scatter(
        x=st.session_state['forecast_dates'],
        y=upper,
        mode='lines',
        name='Upper Bound (95% CI)',
        line=dict(width=0),
        showlegend=False
    ))
    
    # Lower bound with fill
    fig_forecast.add_trace(go.Scatter(
        x=st.session_state['forecast_dates'],
        y=lower,
        mode='lines',
        name='Lower Bound (95% CI)',
        fill='tonexty',
        fillcolor='rgba(241, 143, 1, 0.2)',
        line=dict(width=0),
        showlegend=True
    ))
    
    # Add vertical line at forecast start
    fig_forecast.add_vline(
        x=df['date'].iloc[-1],
        line_dash="dash",
        line_color="gray",
        annotation_text="Forecast Start",
        annotation_position="top left"
    )
    
    fig_forecast.update_layout(
        title=f"Forecast for Next {len(st.session_state['forecast_dates'])} Days",
        xaxis_title="Date",
        yaxis_title="Value",
        height=450,
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    st.plotly_chart(fig_forecast, use_container_width=True)
    
    # Forecast summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Average", f"{st.session_state['forecast_values'].mean():.2f}")
    with col2:
        st.metric("📈 Peak", f"{st.session_state['forecast_values'].max():.2f}")
    with col3:
        st.metric("📉 Trough", f"{st.session_state['forecast_values'].min():.2f}")
    with col4:
        change = st.session_state['forecast_values'][-1] - df['value'].iloc[-1]
        st.metric(
            "📊 Change",
            f"{change:+.2f}",
            delta=f"{change/df['value'].iloc[-1]*100:.1f}%"
        )

# ============================================================================
# FOOTER
# ============================================================================
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("📊 Predictive Analytics Dashboard")
with col2:
    st.caption("Built with Streamlit")
with col3:
    st.caption(f"Data: {len(df)} records")