"""
train_model.py - Train models programmatically
Run with: python train_model.py
"""

import sys
sys.path.append('src')

from src.data_preprocessing import DataPreprocessor, generate_synthetic_data
from src.model_training import ModelTrainer
from src.visualization import Visualizer
import joblib

def main():
    print("="*50)
    print("🚀 Starting Model Training")
    print("="*50)
    
    # 1. Generate/load data
    print("\n📊 Generating data...")
    data = generate_synthetic_data(n_points=500)
    print(f"Generated {len(data)} records")
    
    # 2. Preprocess data
    print("\n🔧 Preprocessing data...")
    preprocessor = DataPreprocessor()
    
    # Prepare time series data
    df_processed = preprocessor.prepare_time_series_data(
        data, 
        date_column='date', 
        target_column='value',
        lags=[1, 2, 3, 7, 14],
        windows=[3, 7, 14]
    )
    
    # Prepare features for regression
    feature_cols = [col for col in df_processed.columns if col not in ['date', 'value']]
    X_train, X_test, y_train, y_test, feature_names = preprocessor.prepare_regression_data(
        df_processed, 
        target_column='value',
        feature_columns=feature_cols
    )
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {len(feature_names)}")
    
    # 3. Train models
    print("\n🤖 Training models...")
    trainer = ModelTrainer()
    
    results = trainer.train_regression_models(
        X_train_scaled, y_train,
        X_test_scaled, y_test,
        model_names=['linear', 'ridge', 'random_forest', 'xgboost']
    )
    
    # 4. Get best model
    best_name, best_model = trainer.get_best_model(metric='r2')
    
    print("\n" + "="*50)
    print("📊 Results Summary")
    print("="*50)
    
    # Print all model results
    for model_name, result in results.items():
        metrics = result['metrics']
        print(f"\n🏆 {model_name.upper()}:")
        print(f"   R²:  {metrics['r2']:.4f}")
        print(f"   RMSE: {metrics['rmse']:.2f}")
        print(f"   MAE:  {metrics['mae']:.2f}")
        print(f"   MAPE: {metrics['mape']:.2f}%")
    
    print("\n" + "="*50)
    print(f"✅ Best Model: {best_name}")
    print(f"   R² Score: {trainer.results[best_name]['metrics']['r2']:.4f}")
    print("="*50)
    
    # 5. Save models
    print("\n💾 Saving models...")
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(preprocessor.scaler, 'models/scaler.pkl')
    
    # Save feature names
    import pandas as pd
    pd.DataFrame({'features': feature_names}).to_csv('models/feature_names.csv', index=False)
    
    print("✅ Models saved successfully!")
    print(f"   - models/best_model.pkl")
    print(f"   - models/scaler.pkl")
    print(f"   - models/feature_names.csv")
    
    # 6. Create visualizations
    print("\n📈 Creating visualizations...")
    viz = Visualizer()
    
    # Get predictions from best model
    best_predictions = trainer.results[best_name]['predictions']
    
    # Plot actual vs predicted
    viz.plot_actual_vs_predicted(
        y_test, 
        best_predictions,
        title=f'Actual vs Predicted - {best_name}',
        save_path='reports/actual_vs_predicted.png'
    )
    
    # Plot feature importance
    importance = trainer.get_feature_importance()
    if importance is not None:
        viz.plot_feature_importance(
            feature_names, 
            importance,
            title='Feature Importance',
            top_n=10,
            save_path='reports/feature_importance.png'
        )
    
    print("✅ Visualizations saved to reports/")
    print("\n🎯 Training complete!")

if __name__ == "__main__":
    main()