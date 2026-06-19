"""
Visualization module for predictive analytics
Creates professional plots and dashboards
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class Visualizer:
    def __init__(self, style='seaborn'):
        """Initialize visualizer with style settings"""
        if style == 'seaborn':
            plt.style.use('seaborn-v0_8-darkgrid')
        elif style == 'ggplot':
            plt.style.use('ggplot')
        else:
            plt.style.use('default')
        
        # Color palettes
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'success': '#73A580',
            'warning': '#F18F01',
            'danger': '#C73E1D',
            'info': '#3F8EFC'
        }
        self.palette = [self.colors['primary'], self.colors['secondary'], 
                       self.colors['success'], self.colors['warning']]
    
    def plot_time_series(self, df, date_col, value_col, title='Time Series Plot', 
                         figsize=(12, 6), save_path=None):
        """Plot time series data"""
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(df[date_col], df[value_col], 
                color=self.colors['primary'], 
                linewidth=2, 
                label='Actual')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel(value_col, fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig
    
    def plot_actual_vs_predicted(self, y_true, y_pred, title='Actual vs Predicted',
                                 figsize=(10, 8), save_path=None):
        """Plot actual vs predicted values with perfect prediction line"""
        fig, ax = plt.subplots(figsize=figsize)
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.6, color=self.colors['primary'], s=50)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, label='Perfect Prediction', alpha=0.7)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Actual Values', fontsize=12)
        ax.set_ylabel('Predicted Values', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig
    
    def plot_residuals(self, y_true, y_pred, title='Residual Analysis',
                       figsize=(12, 6), save_path=None):
        """Plot residuals against predicted values"""
        residuals = y_true - y_pred
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Residuals vs Predicted
        ax1.scatter(y_pred, residuals, alpha=0.6, color=self.colors['primary'], s=50)
        ax1.axhline(y=0, color='red', linestyle='--', linewidth=2)
        ax1.set_title('Residuals vs Predicted', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted Values', fontsize=12)
        ax1.set_ylabel('Residuals', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Histogram of residuals
        ax2.hist(residuals, bins=30, color=self.colors['primary'], 
                alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax2.set_title('Histogram of Residuals', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Residuals', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig
    
    def plot_feature_importance(self, feature_names, importance_values, 
                                title='Feature Importance', figsize=(10, 6),
                                top_n=10, save_path=None):
        """Plot feature importance"""
        # Sort features by importance
        indices = np.argsort(importance_values)[::-1][:top_n]
        sorted_features = [feature_names[i] for i in indices]
        sorted_importance = [importance_values[i] for i in indices]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.barh(sorted_features, sorted_importance, 
                color=self.colors['primary'], alpha=0.7)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_ylabel('Features', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig
    
    def plot_forecast_with_confidence(self, forecast_df, actual_df=None,
                                      title='Forecast with Confidence Intervals',
                                      figsize=(14, 7), save_path=None):
        """Plot forecast with confidence intervals (for Prophet)"""
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot actual data if provided
        if actual_df is not None:
            ax.plot(actual_df['ds'], actual_df['y'], 
                    color='black', linewidth=2, label='Actual', alpha=0.8)
        
        # Plot forecast
        ax.plot(forecast_df['ds'], forecast_df['yhat'], 
                color=self.colors['primary'], linewidth=2, label='Forecast')
        
        # Confidence intervals
        ax.fill_between(forecast_df['ds'], 
                        forecast_df['yhat_lower'], 
                        forecast_df['yhat_upper'],
                        color=self.colors['primary'], alpha=0.2, 
                        label='Confidence Interval')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig
    
    def plot_model_comparison(self, results_dict, metric='r2', 
                              title='Model Comparison', figsize=(10, 6),
                              save_path=None):
        """Compare model performance metrics"""
        model_names = list(results_dict.keys())
        metric_values = [results_dict[name]['metrics'][metric] for name in model_names]
        
        # For R², higher is better. For error metrics, lower is better
        colors = []
        if metric in ['r2']:
            colors = ['green' if x == max(metric_values) else self.colors['primary'] 
                     for x in metric_values]
        else:
            colors = ['red' if x == min(metric_values) else self.colors['primary'] 
                     for x in metric_values]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bars = ax.bar(model_names, metric_values, color=colors, alpha=0.7)
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontsize=10)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel(metric.upper(), fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig
    
    def create_interactive_plotly(self, df, date_col, value_col, predictions=None,
                                  title='Interactive Time Series', show_pred=True):
        """Create interactive plot using Plotly"""
        fig = make_subplots(rows=1, cols=1)
        
        # Add actual data
        fig.add_trace(go.Scatter(
            x=df[date_col], y=df[value_col],
            mode='lines+markers',
            name='Actual',
            line=dict(color=self.colors['primary'], width=2),
            marker=dict(size=4)
        ))
        
        # Add predictions if available
        if predictions is not None and show_pred:
            fig.add_trace(go.Scatter(
                x=df[date_col], y=predictions,
                mode='lines+markers',
                name='Predicted',
                line=dict(color=self.colors['secondary'], width=2, dash='dash'),
                marker=dict(size=4)
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title=value_col,
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        return fig
    
    def create_dashboard_layout(self, df, results):
        """Create a comprehensive dashboard layout with Plotly"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Time Series Data', 'Actual vs Predicted'),
            specs=[[{'secondary_y': False}, {'secondary_y': False}],
                   [{'secondary_y': False}, {'secondary_y': False}]]
        )
        
        # Add time series
        fig.add_trace(
            go.Scatter(x=df['date'], y=df['value'], 
                      mode='lines', name='Actual'),
            row=1, col=1
        )
        
        # Add actual vs predicted scatter
        if 'predictions' in results:
            fig.add_trace(
                go.Scatter(x=df['value'], y=results['predictions'], 
                          mode='markers', name='Predictions'),
                row=1, col=2
            )
            
            # Add diagonal line
            min_val = min(df['value'].min(), results['predictions'].min())
            max_val = max(df['value'].max(), results['predictions'].max())
            fig.add_trace(
                go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                          mode='lines', name='Perfect Prediction',
                          line=dict(dash='dash', color='red')),
                row=1, col=2
            )
        
        # Add residuals
        if 'predictions' in results:
            residuals = df['value'] - results['predictions']
            fig.add_trace(
                go.Scatter(x=results['predictions'], y=residuals,
                          mode='markers', name='Residuals'),
                row=2, col=1
            )
            fig.add_hline(y=0, line_dash='dash', line_color='red', row=2, col=1)
        
        fig.update_layout(height=700, showlegend=True, title_text='Analytics Dashboard')
        
        return fig