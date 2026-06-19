import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def clean_data(self, df):
        df_clean = df.copy()
        df_clean = df_clean.drop_duplicates()
        df_clean = df_clean.ffill()
        df_clean = df_clean.bfill()
        df_clean = df_clean.dropna()
        return df_clean
    
    def create_time_features(self, df, date_column):
        df_copy = df.copy()
        df_copy[date_column] = pd.to_datetime(df_copy[date_column])
        df_copy['year'] = df_copy[date_column].dt.year
        df_copy['month'] = df_copy[date_column].dt.month
        df_copy['day'] = df_copy[date_column].dt.day
        df_copy['dayofweek'] = df_copy[date_column].dt.dayofweek
        df_copy['quarter'] = df_copy[date_column].dt.quarter
        df_copy['month_sin'] = np.sin(2 * np.pi * df_copy['month'] / 12)
        df_copy['month_cos'] = np.cos(2 * np.pi * df_copy['month'] / 12)
        df_copy['dayofweek_sin'] = np.sin(2 * np.pi * df_copy['dayofweek'] / 7)
        df_copy['dayofweek_cos'] = np.cos(2 * np.pi * df_copy['dayofweek'] / 7)
        return df_copy
    
    def create_lagged_features(self, df, target_column, lags=[1, 2, 3, 7, 14]):
        df_copy = df.copy()
        for lag in lags:
            df_copy[f'{target_column}_lag_{lag}'] = df_copy[target_column].shift(lag)
        return df_copy
    
    def create_rolling_features(self, df, target_column, windows=[3, 7, 14]):
        df_copy = df.copy()
        for window in windows:
            df_copy[f'{target_column}_rolling_mean_{window}'] = df_copy[target_column].rolling(window=window).mean()
            df_copy[f'{target_column}_rolling_std_{window}'] = df_copy[target_column].rolling(window=window).std()
        return df_copy
    
    def prepare_time_series_data(self, df, date_column, target_column, lags=[1, 2, 3], windows=[3, 6]):
        df_clean = self.clean_data(df)
        df_clean = df_clean.sort_values(date_column)
        df_clean = self.create_time_features(df_clean, date_column)
        df_clean = self.create_lagged_features(df_clean, target_column, lags)
        df_clean = self.create_rolling_features(df_clean, target_column, windows)
        df_clean = df_clean.dropna()
        return df_clean
    
    def prepare_regression_data(self, df, target_column, feature_columns=None):
        df_clean = self.clean_data(df)
        if feature_columns:
            X = df_clean[feature_columns]
        else:
            X = df_clean.drop(columns=[target_column])
        y = df_clean[target_column]
        
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
        
        X = X.fillna(X.mean())
        self.feature_names = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test, self.feature_names
    
    def scale_features(self, X_train, X_test):
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled

def generate_synthetic_data(n_points=200, with_features=True):
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', periods=n_points, freq='D')
    trend = np.linspace(100, 200, n_points)
    seasonal = 20 * np.sin(2 * np.pi * np.arange(n_points) / 365) + 10 * np.sin(2 * np.pi * np.arange(n_points) / 30)
    noise = np.random.normal(0, 5, n_points)
    value = trend + seasonal + noise
    
    if with_features:
        df = pd.DataFrame({
            'date': dates,
            'value': value,
            'temperature': 20 + 10 * np.sin(2 * np.pi * np.arange(n_points) / 365) + np.random.normal(0, 2, n_points),
            'marketing_spend': 50 + 10 * np.sin(2 * np.pi * np.arange(n_points) / 90) + np.random.normal(0, 5, n_points),
            'holiday': np.random.choice([0, 1], n_points, p=[0.95, 0.05])
        })
    else:
        df = pd.DataFrame({'date': dates, 'value': value})
    return df