import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

def load_test_data(file_path):
    """Load test data with proper handling of different formats."""
    try:
        # Try reading with pandas first
        df = pd.read_csv(file_path)
        
        # Check for non-numeric columns
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
        
        # If first column is non-numeric, it might be an index
        if len(non_numeric_cols) > 0 and non_numeric_cols[0] == df.columns[0]:
            df = df.set_index(df.columns[0])
        
        # Convert to numpy array
        X = df.values
        print(f"Successfully loaded test data with shape: {X.shape}")
        return X
        
    except Exception as e:
        print(f"Error loading test data: {str(e)}")
        return None

def generate_shap_plots():
    # Set up paths
    results_dir = Path("results")
    models_dir = Path("models")
    
    # Create results directory if it doesn't exist
    results_dir.mkdir(exist_ok=True)
    
    # Load the test data
    test_data_path = results_dir / "X_test_processed.csv"
    if not test_data_path.exists():
        print(f"Error: Test data file not found at {test_data_path}")
        return
        
    X_test = load_test_data(test_data_path)
    if X_test is None:
        print("Failed to load test data. Please check the file format.")
        return
    
    # Load models
    try:
        print("Loading models...")
        rf_model = joblib.load(models_dir / "randomforest_model.joblib")
        xgb_model = joblib.load(models_dir / "xgboost_model.joblib")
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return
    
    # Use a smaller sample for SHAP analysis (faster computation)
    sample_size = min(100, len(X_test))
    X_sample = X_test[:sample_size]
    
    # Function to generate and save SHAP plots for a model
    def generate_model_shap(model, model_name, X):
        try:
            print(f"\nGenerating SHAP summary for {model_name}...")
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP values
            print("Calculating SHAP values (this may take a few minutes)...")
            shap_values = explainer.shap_values(X)
            
            # Generate SHAP summary plot (bar)
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values, 
                X,
                feature_names=[f"Feature {i+1}" for i in range(X.shape[1])],
                plot_type="bar",
                show=False
            )
            plt.title(f"SHAP Feature Importance - {model_name}")
            bar_path = results_dir / f"shap_summary_{model_name.lower()}.png"
            plt.tight_layout()
            plt.savefig(bar_path)
            plt.close()
            print(f"SHAP bar plot saved to: {bar_path}")
            
            # Generate SHAP summary plot (beeswarm)
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values, 
                X,
                feature_names=[f"Feature {i+1}" for i in range(X.shape[1])],
                show=False
            )
            plt.title(f"SHAP Values - {model_name}")
            beeswarm_path = results_dir / f"shap_beeswarm_{model_name.lower()}.png"
            plt.tight_layout()
            plt.savefig(beeswarm_path)
            plt.close()
            print(f"SHAP beeswarm plot saved to: {beeswarm_path}")
            
            return True
            
        except Exception as e:
            print(f"Error generating SHAP for {model_name}: {str(e)}")
            return False
    
    # Generate SHAP plots for both models
    rf_success = generate_model_shap(rf_model, "RandomForest", X_sample)
    xgb_success = generate_model_shap(xgb_model, "XGBoost", X_sample)
    
    if rf_success or xgb_success:
        print("\nSHAP analysis completed successfully!")
        print(f"Check the 'results' directory for output files: {results_dir}")
    else:
        print("\nFailed to generate SHAP plots. Please check the error messages above.")

if __name__ == "__main__":
    print("Starting SHAP analysis...")
    generate_shap_plots()
