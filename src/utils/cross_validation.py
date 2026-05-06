import numpy as np
from typing import Dict, Any, List, Tuple, Union
from sklearn.model_selection import LeaveOneGroupOut, cross_validate
from sklearn.metrics import make_scorer, accuracy_score, f1_score, precision_score, recall_score
import tensorflow as tf
from tensorflow.keras.models import Model
import os

class LOSOCVEvaluator:
    """
    Leave-One-Subject-Out Cross-Validation evaluator for EEG models.
    Supports both scikit-learn and Keras models.
    """
    
    def __init__(self, 
                 model: Any,
                 metrics: Dict[str, callable] = None,
                 n_jobs: int = -1,
                 random_state: int = 42):
        """
        Initialize the LOSOCV evaluator
        
        Args:
            model: A scikit-learn or Keras model
            metrics: Dictionary of metric names and scoring functions
            n_jobs: Number of parallel jobs for scikit-learn models
            random_state: Random seed for reproducibility
        """
        self.model = model
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.results_ = None
        self.is_keras = isinstance(model, (tf.keras.Model, tf.keras.Sequential))
        
        # Default metrics if none provided
        if metrics is None:
            self.metrics = {
                'accuracy': accuracy_score,
                'f1_macro': lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro'),
                'precision_macro': lambda y_true, y_pred: precision_score(y_true, y_pred, average='macro'),
                'recall_macro': lambda y_true, y_pred: recall_score(y_true, y_pred, average='macro')
            }
        else:
            self.metrics = metrics
            
        # Set random seeds for reproducibility
        if random_state is not None:
            np.random.seed(random_state)
            tf.random.set_seed(random_state)
            os.environ['PYTHONHASHSEED'] = str(random_state)
    
    def evaluate(self, 
                X: np.ndarray, 
                y: np.ndarray, 
                groups: np.ndarray,
                batch_size: int = 32,
                epochs: int = 100,
                callbacks: list = None,
                verbose: int = 1) -> Dict[str, Any]:
        """
        Perform Leave-One-Subject-Out Cross-Validation
        
        Args:
            X: Feature matrix (n_samples, n_channels, n_times) or (n_samples, n_features)
            y: Target labels (n_samples,)
            groups: Subject IDs (n_samples,)
            batch_size: Batch size for Keras models
            epochs: Number of epochs for Keras models
            callbacks: List of Keras callbacks
            verbose: Verbosity level
            
        Returns:
            Dictionary containing evaluation results
        """
        if self.is_keras:
            return self._evaluate_keras(X, y, groups, batch_size, epochs, callbacks, verbose)
        else:
            return self._evaluate_sklearn(X, y, groups)
    
    def _evaluate_sklearn(self, X: np.ndarray, y: np.ndarray, 
                         groups: np.ndarray) -> Dict[str, Any]:
        """Evaluate scikit-learn compatible models"""
        cv = LeaveOneGroupOut()
        
        # Convert metrics to scorer dict
        scoring = {name: make_scorer(metric) for name, metric in self.metrics.items()}
        
        # Perform cross-validation
        results = cross_validate(
            self.model, X, y, 
            groups=groups,
            cv=cv,
            scoring=scoring,
            n_jobs=1,  # Force single-threaded execution to avoid Windows multiprocessing issues
            return_train_score=True,
            return_estimator=True
        )
        
        self.results_ = results
        return self._summarize_results()
    
    def _evaluate_keras(self, 
                       X: np.ndarray, 
                       y: np.ndarray, 
                       groups: np.ndarray,
                       batch_size: int,
                       epochs: int,
                       callbacks: list,
                       verbose: int) -> Dict[str, Any]:
        """Evaluate Keras models"""
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import LeaveOneGroupOut
        
        # Encode labels if needed
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        n_classes = len(le.classes_)
        
        # Initialize results storage
        results = {
            'train_scores': {name: [] for name in self.metrics.keys()},
            'val_scores': {name: [] for name in self.metrics.keys()},
            'models': []
        }
        
        # LOSOCV
        cv = LeaveOneGroupOut()
        
        # Verify input shapes match
        print(f"LOSOCV input shapes - X: {X.shape}, y: {y_encoded.shape}, groups: {groups.shape}")
        assert len(X) == len(y_encoded), f"X and y shape mismatch in LOSOCV: X={len(X)}, y={len(y_encoded)}"
        assert len(X) == len(groups), f"X and groups shape mismatch in LOSOCV: X={len(X)}, groups={len(groups)}"
        
        for train_idx, val_idx in cv.split(X, y_encoded, groups):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]
            
            # Re-initialize model for this fold to ensure independence
            model_clone = tf.keras.models.clone_model(self.model)
            model_clone.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Train model
            history = model_clone.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                batch_size=batch_size,
                epochs=epochs,
                callbacks=callbacks,
                verbose=verbose
            )
            
            # Store model
            results['models'].append(model_clone)
            
            # Evaluate on train and validation sets
            for name, metric in self.metrics.items():
                # Train scores
                y_pred_train = np.argmax(model_clone.predict(X_train), axis=1)
                train_score = metric(y_train, y_pred_train)
                results['train_scores'][name].append(train_score)
                
                # Validation scores
                y_pred_val = np.argmax(model_clone.predict(X_val), axis=1)
                val_score = metric(y_val, y_pred_val)
                results['val_scores'][name].append(val_score)
        
        self.results_ = results
        return self._summarize_keras_results()
    
    def _summarize_results(self) -> Dict[str, Dict[str, float]]:
        """Summarize scikit-learn CV results"""
        if self.results_ is None:
            raise ValueError("Run evaluate() first")
            
        summary = {}
        for metric in self.metrics.keys():
            test_key = f'test_{metric}'
            train_key = f'train_{metric}'
            
            summary[metric] = {
                'test_mean': np.mean(self.results_[test_key]),
                'test_std': np.std(self.results_[test_key]),
                'train_mean': np.mean(self.results_.get(train_key, [np.nan])),
                'train_std': np.std(self.results_.get(train_key, [np.nan]))
            }
        return summary
    
    def _summarize_keras_results(self) -> Dict[str, Dict[str, float]]:
        """Summarize Keras CV results"""
        if self.results_ is None:
            raise ValueError("Run evaluate() first")
            
        summary = {}
        for metric in self.metrics.keys():
            summary[metric] = {
                'test_mean': np.mean(self.results_['val_scores'][metric]),
                'test_std': np.std(self.results_['val_scores'][metric]),
                'train_mean': np.mean(self.results_['train_scores'][metric]),
                'train_std': np.std(self.results_['train_scores'][metric])
            }
        return summary
    
    def get_best_model(self) -> Any:
        """Get the best model based on validation accuracy"""
        if self.results_ is None:
            raise ValueError("No evaluation results available")
            
        if self.is_keras:
            # For Keras, return model with best validation accuracy
            val_acc = self.results_['val_scores']['accuracy']
            best_idx = np.argmax(val_acc)
            return self.results_['models'][best_idx]
        else:
            # For scikit-learn, return the first estimator (all should be similar)
            if 'estimator' in self.results_:
                return self.results_['estimator'][0]
            return self.model
