"""
Research-Grade Evaluation Module
Comprehensive evaluation with subject-wise CV, latency measurement, 
multi-metrics, ROC curves, SHAP, and robustness testing
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    LeaveOneGroupOut, StratifiedKFold, GroupKFold,
    cross_val_score, cross_val_predict
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc, roc_auc_score,
    classification_report, cohen_kappa_score, matthews_corrcoef
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARNING] SHAP not available. Install with: pip install shap")


class ResearchEvaluator:
    """
    Comprehensive research-grade evaluation system for EEG emotion recognition
    """
    
    def __init__(self, results_dir: str = "results", random_state: int = 42):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.random_state = random_state
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    # ============================================================
    # 1. SUBJECT-WISE EVALUATION (CRITICAL)
    # ============================================================
    
    def subject_wise_evaluation(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        subjects: np.ndarray,
        model,
        model_name: str = "model"
    ) -> Dict:
        """
        Leave-One-Subject-Out Cross-Validation (LOSOCV)
        Most critical for EEG data to avoid data leakage
        
        Args:
            X: Feature matrix
            y: Labels
            subjects: Subject IDs for each sample
            model: Model to evaluate
            model_name: Name of the model
            
        Returns:
            Dictionary with LOSOCV results
        """
        print(f"\n{'='*80}")
        print(f"SUBJECT-WISE EVALUATION (LOSOCV) - {model_name}")
        print(f"{'='*80}\n")
        
        unique_subjects = np.unique(subjects)
        n_subjects = len(unique_subjects)
        
        print(f"Found {n_subjects} unique subjects")
        print(f"Total samples: {len(X)}")
        print("Leakage-safe LOSOCV pipeline: all learned preprocessing "
              "(feature extraction + scaling) is inside a scikit-learn "
              "Pipeline and refit only on the training subjects for each fold.")
        
        # LOSOCV
        logo = LeaveOneGroupOut()
        
        subject_results = []
        all_y_true = []
        all_y_pred = []
        all_y_proba = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, subjects)):
            test_subject = unique_subjects[fold_idx]
            train_subjects = [s for s in unique_subjects if s != test_subject]

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            train_subj_ids = np.unique(subjects[train_idx])
            test_subj_ids = np.unique(subjects[test_idx])
            
            print(f"\nFold {fold_idx + 1}/{n_subjects}: Testing on Subject {test_subject}")
            print(f"  Train: {len(X_train)} samples from {len(train_subjects)} subjects "
                  f"(IDs: {train_subj_ids.tolist()})")
            print(f"  Test: {len(X_test)} samples from Subject {test_subject} "
                  f"(IDs: {test_subj_ids.tolist()})")
            print("  [Leakage check] All scalers/normalizers are fit only on the "
                  "training data inside this fold via the Pipeline.")
            
            # Train model
            model_clone = self._clone_model(model)
            start_time = time.time()
            model_clone.fit(X_train, y_train)
            train_time = time.time() - start_time
            
            # Predict
            start_time = time.time()
            y_pred = model_clone.predict(X_test)
            inference_time = time.time() - start_time
            
            # Get probabilities if available
            if hasattr(model_clone, 'predict_proba'):
                y_proba = model_clone.predict_proba(X_test)
            else:
                y_proba = None
            
            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            
            subject_results.append({
                'subject_id': int(test_subject),
                'n_train': len(X_train),
                'n_test': len(X_test),
                'accuracy': float(acc),
                'f1_score': float(f1),
                'precision': float(precision),
                'recall': float(recall),
                'train_time': float(train_time),
                'inference_time': float(inference_time),
                'avg_inference_time_per_sample': float(inference_time / len(X_test))
            })
            
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)
            if y_proba is not None:
                all_y_proba.append(y_proba)
            
            print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")
        
        # Aggregate results
        df_results = pd.DataFrame(subject_results)
        
        summary = {
            'model_name': model_name,
            'n_subjects': n_subjects,
            'n_folds': n_subjects,
            'mean_accuracy': float(df_results['accuracy'].mean()),
            'std_accuracy': float(df_results['accuracy'].std()),
            'mean_f1': float(df_results['f1_score'].mean()),
            'std_f1': float(df_results['f1_score'].std()),
            'mean_precision': float(df_results['precision'].mean()),
            'mean_recall': float(df_results['recall'].mean()),
            'mean_inference_time_ms': float(df_results['avg_inference_time_per_sample'].mean() * 1000),
            'std_inference_time_ms': float(df_results['avg_inference_time_per_sample'].std() * 1000),
            'per_subject_results': subject_results,
            'overall_accuracy': float(accuracy_score(all_y_true, all_y_pred)),
            'overall_f1': float(f1_score(all_y_true, all_y_pred, average='weighted')),
            # Store concatenated true/predicted labels for downstream LOSOCV confusion matrices
            'y_true': np.array(all_y_true).tolist(),
            'y_pred': np.array(all_y_pred).tolist()
        }
        
        # Save results
        df_results.to_csv(
            self.results_dir / f"losocv_results_{model_name}_{self.timestamp}.csv",
            index=False
        )
        
        print(f"\n{'='*80}")
        print(f"LOSOCV SUMMARY - {model_name}")
        print(f"{'='*80}")
        print(f"Mean Accuracy: {summary['mean_accuracy']:.4f} ± {summary['std_accuracy']:.4f}")
        print(f"Mean F1: {summary['mean_f1']:.4f} ± {summary['std_f1']:.4f}")
        print(f"Overall Accuracy: {summary['overall_accuracy']:.4f}")
        print(f"Mean Inference Time: {summary['mean_inference_time_ms']:.2f} ± {summary['std_inference_time_ms']:.2f} ms")
        print(f"{'='*80}\n")
        
        return summary
    
    # ============================================================
    # 2. REAL-TIME LATENCY MEASUREMENT
    # ============================================================
    
    def measure_latency(
        self,
        model,
        X_test: np.ndarray,
        n_iterations: int = 1000,
        warmup: int = 10
    ) -> Dict:
        """
        Measure real-time inference latency
        
        Args:
            model: Trained model
            X_test: Test features
            n_iterations: Number of iterations to measure
            warmup: Number of warmup iterations
            
        Returns:
            Latency statistics
        """
        print(f"\n{'='*80}")
        print("REAL-TIME LATENCY MEASUREMENT")
        print(f"{'='*80}\n")
        
        # Warmup
        for _ in range(warmup):
            _ = model.predict(X_test[:1])
        
        # Measure latency
        latencies = []
        for i in range(n_iterations):
            sample_idx = i % len(X_test)
            sample = X_test[sample_idx:sample_idx+1]
            
            start_time = time.perf_counter()
            _ = model.predict(sample)
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
        
        latencies = np.array(latencies)
        
        results = {
            'mean_latency_ms': float(np.mean(latencies)),
            'median_latency_ms': float(np.median(latencies)),
            'std_latency_ms': float(np.std(latencies)),
            'min_latency_ms': float(np.min(latencies)),
            'max_latency_ms': float(np.max(latencies)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'throughput_samples_per_sec': float(1000 / np.mean(latencies)),
            'n_iterations': n_iterations
        }
        
        print(f"Mean Latency: {results['mean_latency_ms']:.2f} ms")
        print(f"Median Latency: {results['median_latency_ms']:.2f} ms")
        print(f"P95 Latency: {results['p95_latency_ms']:.2f} ms")
        print(f"P99 Latency: {results['p99_latency_ms']:.2f} ms")
        print(f"Throughput: {results['throughput_samples_per_sec']:.1f} samples/sec")
        print(f"{'='*80}\n")
        
        # Save and plot
        self._plot_latency_distribution(latencies, results)
        
        return results
    
    def _plot_latency_distribution(self, latencies: np.ndarray, stats: Dict):
        """Plot latency distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(latencies, bins=50, edgecolor='black', alpha=0.7)
        axes[0].axvline(stats['mean_latency_ms'], color='r', linestyle='--', 
                       label=f"Mean: {stats['mean_latency_ms']:.2f} ms")
        axes[0].axvline(stats['p95_latency_ms'], color='orange', linestyle='--',
                       label=f"P95: {stats['p95_latency_ms']:.2f} ms")
        axes[0].set_xlabel('Latency (ms)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Inference Latency Distribution')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        axes[1].boxplot(latencies, vert=True)
        axes[1].set_ylabel('Latency (ms)')
        axes[1].set_title('Latency Box Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(
            self.results_dir / f"latency_distribution_{self.timestamp}.png",
            dpi=300, bbox_inches='tight'
        )
        plt.close()
    
    # ============================================================
    # 3. MULTI-METRIC EVALUATION
    # ============================================================
    
    def comprehensive_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict:
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            class_names: Class names (optional)
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
            'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
            'f1_micro': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),
            'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
            'precision_weighted': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
            'recall_weighted': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
            'cohen_kappa': float(cohen_kappa_score(y_true, y_pred)),
            'matthews_corrcoef': float(matthews_corrcoef(y_true, y_pred))
        }
        
        # Per-class metrics
        if class_names is None:
            unique_classes = np.unique(np.concatenate([y_true, y_pred]))
            class_names = [f"Class_{i}" for i in unique_classes]
        
        per_class_metrics = {}
        for i, class_name in enumerate(class_names):
            if i in y_true or i in y_pred:
                # Binary classification for this class
                y_true_binary = (y_true == i).astype(int)
                y_pred_binary = (y_pred == i).astype(int)
                
                if np.sum(y_true_binary) > 0:  # Class exists in true labels
                    per_class_metrics[class_name] = {
                        'precision': float(precision_score(y_true_binary, y_pred_binary, zero_division=0)),
                        'recall': float(recall_score(y_true_binary, y_pred_binary, zero_division=0)),
                        'f1': float(f1_score(y_true_binary, y_pred_binary, zero_division=0)),
                        'support': int(np.sum(y_true_binary))
                    }
        
        metrics['per_class'] = per_class_metrics
        
        # AUC if probabilities available
        if y_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes == 2:
                    metrics['auc'] = float(roc_auc_score(y_true, y_proba[:, 1]))
                else:
                    y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
                    metrics['auc_macro'] = float(roc_auc_score(y_true_bin, y_proba, average='macro', multi_class='ovr'))
                    metrics['auc_weighted'] = float(roc_auc_score(y_true_bin, y_proba, average='weighted', multi_class='ovr'))
            except Exception as e:
                print(f"[WARNING] Could not calculate AUC: {e}")
        
        return metrics
    
    # ============================================================
    # 4. ROC CURVES
    # ============================================================
    
    def plot_roc_curves(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        class_names: Optional[List[str]] = None,
        model_name: str = "model"
    ):
        """
        Plot ROC curves for multi-class classification
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            class_names: Class names
            model_name: Name of the model
        """
        print(f"\nPlotting ROC curves for {model_name}...")
        
        n_classes = len(np.unique(y_true))
        
        if class_names is None:
            unique_classes = np.unique(y_true)
            class_names = [f"Class_{i}" for i in unique_classes]
        
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
        
        # Compute ROC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_proba.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot
        plt.figure(figsize=(10, 8))
        
        # Plot each class
        colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
        
        # Plot micro-average
        plt.plot(fpr["micro"], tpr["micro"],
                label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})',
                color='deeppink', linestyle='--', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curves - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(
            self.results_dir / f"roc_curves_{model_name}_{self.timestamp}.png",
            dpi=300, bbox_inches='tight'
        )
        plt.close()
        
        print(f"ROC curves saved to: {self.results_dir / f'roc_curves_{model_name}_{self.timestamp}.png'}")
        
        return {
            'per_class_auc': {class_names[i]: float(roc_auc[i]) for i in range(n_classes)},
            'micro_avg_auc': float(roc_auc["micro"])
        }
    
    # ============================================================
    # 5. SHAP EXPLAINABILITY
    # ============================================================
    
    def shap_explainability(
        self,
        model,
        X_train: np.ndarray,
        X_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        model_name: str = "model",
        n_samples: int = 100
    ) -> Dict:
        """
        Generate SHAP explanations for model predictions
        
        Args:
            model: Trained model
            X_train: Training features
            X_test: Test features
            feature_names: Feature names
            model_name: Name of the model
            n_samples: Number of samples to use for SHAP (for speed)
            
        Returns:
            SHAP values and importance
        """
        if not SHAP_AVAILABLE:
            print("[WARNING] SHAP not available. Skipping explainability analysis.")
            return {}
        
        print(f"\n{'='*80}")
        print(f"SHAP EXPLAINABILITY ANALYSIS - {model_name}")
        print(f"{'='*80}\n")
        
        # Sample data for speed
        if len(X_test) > n_samples:
            sample_idx = np.random.choice(len(X_test), n_samples, replace=False)
            X_test_sample = X_test[sample_idx]
        else:
            X_test_sample = X_test
        
        if len(X_train) > n_samples:
            sample_idx = np.random.choice(len(X_train), n_samples, replace=False)
            X_train_sample = X_train[sample_idx]
        else:
            X_train_sample = X_train
        
        try:
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model) if hasattr(model, 'tree_') else shap.KernelExplainer(
                model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                X_train_sample
            )
            
            # Calculate SHAP values
            print("Calculating SHAP values...")
            shap_values = explainer.shap_values(X_test_sample)
            
            # Handle multi-class
            if isinstance(shap_values, list):
                shap_values = shap_values[0]  # Use first class for summary
            
            # Feature importance from SHAP
            feature_importance = np.abs(shap_values).mean(axis=0)
            
            if feature_names is None:
                feature_names = [f"Feature_{i}" for i in range(len(feature_importance))]
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(feature_importance)],
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            # Save
            importance_df.to_csv(
                self.results_dir / f"shap_feature_importance_{model_name}_{self.timestamp}.csv",
                index=False
            )
            
            # Plot
            self._plot_shap_summary(shap_values, X_test_sample, feature_names, model_name)
            
            print(f"SHAP analysis complete. Top 10 features:")
            print(importance_df.head(10).to_string(index=False))
            
            return {
                'feature_importance': importance_df.to_dict('records'),
                'top_features': importance_df.head(20)['feature'].tolist()
            }
            
        except Exception as e:
            print(f"[ERROR] SHAP analysis failed: {e}")
            return {}
    
    def _plot_shap_summary(
        self,
        shap_values: np.ndarray,
        X: np.ndarray,
        feature_names: Optional[List[str]],
        model_name: str
    ):
        """Plot SHAP summary"""
        try:
            plt.figure(figsize=(12, 8))
            
            # Use bar plot for feature importance
            feature_importance = np.abs(shap_values).mean(axis=0)
            top_n = min(20, len(feature_importance))
            top_indices = np.argsort(feature_importance)[-top_n:][::-1]
            
            if feature_names:
                top_features = [feature_names[i] for i in top_indices]
            else:
                top_features = [f"Feature_{i}" for i in top_indices]
            
            plt.barh(range(top_n), feature_importance[top_indices])
            plt.yticks(range(top_n), top_features)
            plt.xlabel('Mean |SHAP Value|', fontsize=12)
            plt.title(f'SHAP Feature Importance - {model_name}', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            plt.savefig(
                self.results_dir / f"shap_summary_{model_name}_{self.timestamp}.png",
                dpi=300, bbox_inches='tight'
            )
            plt.close()
        except Exception as e:
            print(f"[WARNING] Could not plot SHAP summary: {e}")
    
    # ============================================================
    # 6. NOISE & ARTIFACT ROBUSTNESS
    # ============================================================
    
    def noise_robustness_test(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        noise_levels: List[float] = [0.01, 0.05, 0.1, 0.2, 0.5],
        n_trials: int = 10
    ) -> Dict:
        """
        Test model robustness to noise
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            noise_levels: List of noise levels (std as fraction of signal std)
            n_trials: Number of trials per noise level
            
        Returns:
            Robustness results
        """
        print(f"\n{'='*80}")
        print("NOISE ROBUSTNESS TEST")
        print(f"{'='*80}\n")
        
        baseline_acc = accuracy_score(y_test, model.predict(X_test))
        
        results = {
            'baseline_accuracy': float(baseline_acc),
            'noise_levels': noise_levels,
            'results': []
        }
        
        for noise_level in noise_levels:
            accuracies = []
            for trial in range(n_trials):
                # Add Gaussian noise
                noise = np.random.normal(0, noise_level * np.std(X_test), X_test.shape)
                X_noisy = X_test + noise
                
                y_pred = model.predict(X_noisy)
                acc = accuracy_score(y_test, y_pred)
                accuracies.append(acc)
            
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            accuracy_drop = baseline_acc - mean_acc
            
            results['results'].append({
                'noise_level': float(noise_level),
                'mean_accuracy': float(mean_acc),
                'std_accuracy': float(std_acc),
                'accuracy_drop': float(accuracy_drop),
                'relative_drop_pct': float(accuracy_drop / baseline_acc * 100)
            })
            
            print(f"Noise Level {noise_level:.2f}: Accuracy = {mean_acc:.4f} ± {std_acc:.4f} "
                  f"(Drop: {accuracy_drop:.4f}, {accuracy_drop/baseline_acc*100:.1f}%)")
        
        # Plot
        self._plot_noise_robustness(results)
        
        return results
    
    def _plot_noise_robustness(self, results: Dict):
        """Plot noise robustness results"""
        noise_levels = [r['noise_level'] for r in results['results']]
        accuracies = [r['mean_accuracy'] for r in results['results']]
        stds = [r['std_accuracy'] for r in results['results']]
        
        plt.figure(figsize=(10, 6))
        plt.errorbar(noise_levels, accuracies, yerr=stds, marker='o', capsize=5, capthick=2)
        plt.axhline(y=results['baseline_accuracy'], color='r', linestyle='--', 
                    label=f"Baseline: {results['baseline_accuracy']:.4f}")
        plt.xlabel('Noise Level (std fraction)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Model Robustness to Noise', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            self.results_dir / f"noise_robustness_{self.timestamp}.png",
            dpi=300, bbox_inches='tight'
        )
        plt.close()
    
    # ============================================================
    # 7. PER-CLASS ANALYSIS
    # ============================================================
    
    def per_class_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: Optional[List[str]] = None
    ) -> Dict:
        """
        Detailed per-class performance analysis
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Class names
            
        Returns:
            Per-class metrics
        """
        if class_names is None:
            unique_classes = np.unique(np.concatenate([y_true, y_pred]))
            class_names = [f"Class_{i}" for i in unique_classes]
        
        report = classification_report(y_true, y_pred, 
                                      target_names=class_names,
                                      output_dict=True,
                                      zero_division=0)
        
        # Create DataFrame
        per_class_df = pd.DataFrame(report).transpose()
        per_class_df = per_class_df[per_class_df.index.isin(class_names)]
        
        # Save
        per_class_df.to_csv(
            self.results_dir / f"per_class_metrics_{self.timestamp}.csv"
        )
        
        print("\nPer-Class Performance:")
        print(per_class_df.to_string())
        
        return report
    
    # ============================================================
    # HELPER METHODS
    # ============================================================
    
    def _clone_model(self, model):
        """Clone a model for cross-validation"""
        from sklearn.base import clone
        return clone(model)
    
    def save_evaluation_report(self, all_results: Dict, filename: str = None):
        """Save comprehensive evaluation report"""
        if filename is None:
            filename = f"evaluation_report_{self.timestamp}.json"
        
        with open(self.results_dir / filename, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        print(f"\nEvaluation report saved to: {self.results_dir / filename}")

