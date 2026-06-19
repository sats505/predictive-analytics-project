"""
Model training module for predictive analytics
Includes regression and time-series models
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.feature_names = None
        
    def train_regression_models(self, X_train, y_train, X_test, y_test, feature_names=None, model_names=None):
        """Train multiple regression models and compare performance"""
        
        if model_names is None:
            model_names = ['linear', 'ridge', 'random_forest']
        
        # Store feature names
        self.feature_names = feature_names
        
        models = {
            'linear': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=0.1),
            'decision_tree': DecisionTreeRegressor(max_depth=10, random_state=42),
            'random_forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        }
        
        results = {}
        
        for name in model_names:
            if name in models:
                print(f"Training {name}...")
                try:
                    model = models[name]
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred_train = model.predict(X_train)
                    y_pred_test = model.predict(X_test)
                    
                    # Calculate metrics
                    metrics = self.calculate_metrics(y_test, y_pred_test)
                    metrics['train_r2'] = r2_score(y_train, y_pred_train)
                    metrics['train_rmse'] = np.sqrt(mean_squared_error(y_train, y_pred_train))
                    metrics['train_mae'] = mean_absolute_error(y_train, y_pred_train)
                    
                    results[name] = {
                        'model': model,
                        'metrics': metrics,
                        'predictions': y_pred_test,
                        'feature_names': feature_names
                    }
                    
                    self.models[name] = model
                    self.results[name] = results[name]
                except Exception as e:
                    print(f"⚠️ {name} training failed: {e}")
        
        return results
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # Handle MAPE (avoid division by zero)
        y_true_nonzero = y_true.copy()
        y_true_nonzero[y_true_nonzero == 0] = 1e-10
        mape = np.mean(np.abs((y_true - y_pred) / y_true_nonzero)) * 100
        
        # Handle R² (could be negative)
        r2 = r2_score(y_true, y_pred)
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'r2': r2
        }
    
    def train_arima_model(self, y_train, y_test, order=(1,1,1)):
        """Train ARIMA model for time series"""
        try:
            model = ARIMA(y_train, order=order)
            model_fit = model.fit()
            
            # Make predictions
            y_pred = model_fit.forecast(steps=len(y_test))
            
            # Calculate metrics
            metrics = self.calculate_metrics(y_test, y_pred)
            
            return {
                'model': model_fit,
                'metrics': metrics,
                'predictions': y_pred,
                'aic': model_fit.aic,
                'bic': model_fit.bic
            }
        except Exception as e:
            print(f"⚠️ ARIMA model failed: {e}")
            return None
    
    def get_best_model(self, metric='r2'):
        """Get the best performing model based on a metric"""
        best_name = None
        best_score = -np.inf if metric == 'r2' else np.inf
        
        for name, result in self.results.items():
            score = result['metrics'].get(metric)
            if score is not None:
                if metric == 'r2':
                    if score > best_score:
                        best_score = score
                        best_name = name
                else:
                    if score < best_score:
                        best_score = score
                        best_name = name
        
        if best_name:
            self.best_model = self.models[best_name]
            return best_name, self.best_model
        return None, None
    
    def get_feature_importance(self):
        """Get feature importance from tree-based models"""
        if 'random_forest' in self.models:
            return self.models['random_forest'].feature_importances_
        else:
            print("No tree-based model found for feature importance")
            return None

# Additional utility functions
def check_stationarity(series):
    """Check if time series is stationary using ADF test"""
    result = adfuller(series, autolag='AIC')
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')
    print(f'Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value:.4f}')
    return result[1] < 0.05

"""
Model training module for predictive analytics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.feature_names = None
        
    def train_regression_models(self, X_train, y_train, X_test, y_test, feature_names=None, model_names=None):
        """Train multiple regression models"""
        
        if model_names is None:
            model_names = ['linear', 'ridge', 'random_forest']
        
        self.feature_names = feature_names
        
        models = {
            'linear': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=0.1),
            'decision_tree': DecisionTreeRegressor(max_depth=10, random_state=42),
            'random_forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        }
        
        results = {}
        
        for name in model_names:
            if name in models:
                try:
                    model = models[name]
                    model.fit(X_train, y_train)
                    
                    y_pred_test = model.predict(X_test)
                    
                    metrics = self.calculate_metrics(y_test, y_pred_test)
                    
                    results[name] = {
                        'model': model,
                        'metrics': metrics,
                        'predictions': y_pred_test,
                        'feature_names': feature_names
                    }
                    
                    self.models[name] = model
                    self.results[name] = results[name]
                except Exception as e:
                    print(f"⚠️ {name} failed: {e}")
        
        return results
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # Handle MAPE
        y_true_nonzero = y_true.copy()
        y_true_nonzero[y_true_nonzero == 0] = 1e-10
        mape = np.mean(np.abs((y_true - y_pred) / y_true_nonzero)) * 100
        
        r2 = r2_score(y_true, y_pred)
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'r2': r2
        }
    
    def train_arima_model(self, y_train, y_test, order=(2,1,1)):
        """Train ARIMA model"""
        try:
            from statsmodels.tsa.arima.model import ARIMA
            model = ARIMA(y_train, order=order)
            model_fit = model.fit()
            
            y_pred = model_fit.forecast(steps=len(y_test))
            
            metrics = self.calculate_metrics(y_test, y_pred)
            
            return {
                'model': model_fit,
                'metrics': metrics,
                'predictions': y_pred,
                'aic': model_fit.aic,
                'bic': model_fit.bic
            }
        except Exception as e:
            print(f"⚠️ ARIMA failed: {e}")
            return None
    
    def get_best_model(self, metric='r2'):
        """Get best performing model"""
        best_name = None
        best_score = -np.inf if metric == 'r2' else np.inf
        
        for name, result in self.results.items():
            score = result['metrics'].get(metric)
            if score is not None:
                if metric == 'r2':
                    if score > best_score:
                        best_score = score
                        best_name = name
                else:
                    if score < best_score:
                        best_score = score
                        best_name = name
        
        if best_name:
            self.best_model = self.models[best_name]
            return best_name, self.best_model
        return None, None
    
    def get_feature_importance(self):
        """Get feature importance from Random Forest"""
        if 'random_forest' in self.models:
            return self.models['random_forest'].feature_importances_
        return None