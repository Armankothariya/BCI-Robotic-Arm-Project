"""
Hyperparameter Tuning Logger
Comprehensive logging of hyperparameter search results
"""

import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
import numpy as np


class HyperparameterLogger:
    """
    Log and analyze hyperparameter tuning results
    """
    
    def __init__(self, results_dir: str = "results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logs = []
    
    def log_grid_search(
        self,
        model_name: str,
        param_grid: Dict,
        cv_results: Dict,
        best_params: Dict,
        best_score: float,
        n_splits: int = 5
    ):
        """
        Log GridSearchCV results
        
        Args:
            model_name: Name of the model
            param_grid: Parameter grid used
            cv_results: Results from GridSearchCV.cv_results_
            best_params: Best parameters found
            best_score: Best cross-validation score
            n_splits: Number of CV splits
        """
        # Extract all combinations
        n_combinations = len(cv_results['params'])
        
        rows = []
        for i in range(n_combinations):
            row = {
                'model': model_name,
                'combination_id': i + 1,
                'mean_test_score': cv_results['mean_test_score'][i],
                'std_test_score': cv_results['std_test_score'][i],
                'rank': cv_results['rank_test_score'][i],
                'is_best': (i == np.argmin(cv_results['rank_test_score']))
            }
            
            # Add parameter values
            params = cv_results['params'][i]
            for param_name, param_value in params.items():
                row[param_name] = param_value
            
            # Add fold scores if available
            if 'split0_test_score' in cv_results:
                for fold in range(n_splits):
                    key = f'split{fold}_test_score'
                    if key in cv_results:
                        row[f'fold_{fold+1}_score'] = cv_results[key][i]
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Save as CSV
        csv_path = self.results_dir / f"hyperparameter_tuning_{model_name}_{self.timestamp}.csv"
        df.to_csv(csv_path, index=False)
        
        # Save summary
        summary = {
            'model_name': model_name,
            'timestamp': self.timestamp,
            'n_combinations': n_combinations,
            'n_splits': n_splits,
            'best_score': float(best_score),
            'best_params': best_params,
            'param_grid': param_grid,
            'top_5_combinations': df.nlargest(5, 'mean_test_score')[
                ['combination_id', 'mean_test_score', 'std_test_score'] + 
                list(param_grid.keys())
            ].to_dict('records')
        }
        
        json_path = self.results_dir / f"hyperparameter_summary_{model_name}_{self.timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Create formatted table
        self._create_formatted_table(df, model_name, summary)
        
        print(f"\n{'='*80}")
        print(f"HYPERPARAMETER TUNING RESULTS - {model_name}")
        print(f"{'='*80}")
        print(f"Total combinations tested: {n_combinations}")
        print(f"Best score: {best_score:.4f}")
        print(f"Best parameters: {best_params}")
        print(f"\nTop 5 combinations:")
        print(df.nlargest(5, 'mean_test_score')[
            ['combination_id', 'mean_test_score', 'std_test_score'] + 
            list(param_grid.keys())
        ].to_string(index=False))
        print(f"{'='*80}\n")
        
        return df, summary
    
    def _create_formatted_table(
        self,
        df: pd.DataFrame,
        model_name: str,
        summary: Dict
    ):
        """Create a nicely formatted table for reporting"""
        # Select relevant columns
        param_cols = [col for col in df.columns if col not in 
                     ['model', 'combination_id', 'mean_test_score', 'std_test_score', 
                      'rank', 'is_best'] and not col.startswith('fold_')]
        
        display_cols = ['combination_id', 'mean_test_score', 'std_test_score', 'rank'] + param_cols
        display_df = df[display_cols].copy()
        
        # Format scores
        display_df['mean_test_score'] = display_df['mean_test_score'].apply(lambda x: f"{x:.4f}")
        display_df['std_test_score'] = display_df['std_test_score'].apply(lambda x: f"{x:.4f}")
        
        # Save formatted table
        table_path = self.results_dir / f"hyperparameter_table_{model_name}_{self.timestamp}.txt"
        with open(table_path, 'w') as f:
            f.write(f"Hyperparameter Tuning Results - {model_name}\n")
            f.write("=" * 100 + "\n\n")
            f.write(f"Best Score: {summary['best_score']:.4f}\n")
            f.write(f"Best Parameters: {summary['best_params']}\n\n")
            f.write(display_df.to_string(index=False))
        
        print(f"Formatted table saved to: {table_path}")
    
    def compare_models(
        self,
        model_results: List[Dict],
        output_file: str = None
    ) -> pd.DataFrame:
        """
        Compare hyperparameter tuning results across multiple models
        
        Args:
            model_results: List of dictionaries with model results
            output_file: Output file path (optional)
            
        Returns:
            Comparison DataFrame
        """
        rows = []
        for result in model_results:
            rows.append({
                'model': result.get('model_name', 'unknown'),
                'best_score': result.get('best_score', 0),
                'n_combinations': result.get('n_combinations', 0),
                'best_params': str(result.get('best_params', {}))
            })
        
        df = pd.DataFrame(rows)
        df = df.sort_values('best_score', ascending=False)
        
        if output_file:
            df.to_csv(self.results_dir / output_file, index=False)
        
        return df

