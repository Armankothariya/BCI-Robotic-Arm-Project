import os
import yaml
import joblib
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
from sklearn.metrics import f1_score

# Import custom modules
from src.preprocessing.denoising import EEGDenoiser
from src.preprocessing.augmentation import EEGAugmenter
from src.features.spectral import SpectralFeatureExtractor
from src.models.eegnet import EEGNet
from src.utils.cross_validation import LOSOCVEvaluator

class EmotionRecognitionPipeline:
    """
    End-to-end pipeline for EEG-based emotion recognition
    """
    
    def __init__(self, 
                 config_path: str = None,
                 sfreq: float = 250.0,
                 ch_names: list = None,
                 use_ica: bool = True,
                 ica_timeout: int = 60,
                 n_epochs: int = 50,
                 batch_size: int = 32,
                 random_state: int = 42):
        """
        Initialize the pipeline with configuration
        
        Args:
            config_path: Path to YAML configuration file
            sfreq: Sampling frequency in Hz
            ch_names: List of channel names
            use_ica: Whether to use ICA for denoising
            ica_timeout: Maximum time in seconds for ICA fitting
            n_epochs: Number of training epochs
            batch_size: Batch size for training
            random_state: Random seed for reproducibility
        """
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'config',
                'params.yaml'
            )
            
        self.config = self._load_config(config_path)
        
        # Override config with provided parameters
        self.config['denoising'].update({
            'sfreq': sfreq,
            'use_ica': use_ica,
            'ica_timeout': ica_timeout,
            'random_state': random_state
        })
        
        self.config['training'].update({
            'epochs': n_epochs,
            'batch_size': batch_size
        })
        
        self.ch_names = ch_names or [f'ch_{i}' for i in range(32)]  # Default channel names
        self._initialize_components()
        self.model = None
        self.results_ = None
        self.training_history_ = None  # Store training history for plotting
        self.random_state = random_state
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _initialize_components(self):
        """Initialize pipeline components from config"""
        # Preprocessing
        self.denoiser = EEGDenoiser(**self.config['denoising'])
        
        # Create a copy of the config to avoid modifying the original
        augmenter_config = self.config['augmentation'].copy()
        # Remove target_class from config as it's not an init parameter
        self.target_class = augmenter_config.pop('target_class', 1)
        self.augmenter = EEGAugmenter(**augmenter_config)
        
        # Feature extraction
        self.feature_extractor = SpectralFeatureExtractor(**self.config['features'])
        
        # Model
        self.model_config = self.config['model']
        
    def preprocess(self, X: np.ndarray, y: np.ndarray = None, groups: np.ndarray = None) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        """
        Apply preprocessing pipeline
        
        Args:
            X: Input data (n_samples, n_channels, n_times)
            y: Optional labels (n_samples,)
            groups: Optional group/participant IDs (n_samples,)
            
        Returns:
            - If y is None: preprocessed_X
            - If y is provided: (preprocessed_X, y_aug)
            - If y and groups are provided: (preprocessed_X, y_aug, groups_aug)
        """
        # Ensure input has the right shape
        if len(X.shape) == 2:  # (n_samples, n_times)
            X = X.reshape(X.shape[0], 1, X.shape[1])  # Add channel dimension
        
        # Denoising
        X_clean = self.denoiser.fit_transform(X)
        
        # Data augmentation if labels are provided
        if y is not None:
            X_aug, y_aug, aug_indices = self.augmenter.augment(
                X_clean, y,
                target_class=self.target_class,
                return_indices=True
            )
            
            # If groups are provided, expand them to match augmented data
            if groups is not None:
                # Create expanded groups array
                groups_aug = np.concatenate([
                    groups,  # Original groups
                    groups[aug_indices]  # Groups for augmented samples
                ])
                return X_aug, y_aug, groups_aug
                
            return X_aug, y_aug
            
        return X_clean
    
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        Extract features from preprocessed data
        
        Args:
            X: Preprocessed data (n_samples, n_channels, n_times)
            
        Returns:
            Feature matrix (n_samples, n_features)
        """
        return self.feature_extractor.fit_transform(X)
    
    def train(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray = None, model_type: str = 'eegnet', **kwargs) -> Dict[str, Any]:
        """
        Train the emotion recognition model
        
        Args:
            X: Input data (n_samples, n_channels, n_times)
            y: Labels (n_samples,)
            groups: Optional group/participant IDs for cross-validation
            model_type: Type of model to train ('eegnet' or 'rf')
            **kwargs: Additional arguments to override config
            
        Returns:
            Dictionary containing training results
        """
        # Update config with any provided kwargs
        if kwargs:
            for key, value in kwargs.items():
                if key in self.config['training']:
                    self.config['training'][key] = value
        
        # Preprocess data and handle groups
        print("Preprocessing data...")
        if groups is not None:
            X_processed, y_processed, groups_processed = self.preprocess(X, y, groups)
        else:
            X_processed, y_processed = self.preprocess(X, y)
            groups_processed = None
        
        # Extract features
        print("Extracting features...")
        X_features = self.extract_features(X_processed)
        
        # Initialize model
        if model_type.lower() == 'eegnet':
            print("Initializing EEGNet model...")
            n_classes = len(np.unique(y_processed))
            n_channels = X_processed.shape[1]
            n_times = X_processed.shape[2]
            
            # Verify shapes match after preprocessing
            print(f"Shape check - X_processed: {X_processed.shape}, y_processed: {y_processed.shape}, groups_processed: {groups_processed.shape if groups_processed is not None else None}")
            assert len(X_processed) == len(y_processed), f"X and y shape mismatch: X={len(X_processed)}, y={len(y_processed)}"
            if groups_processed is not None:
                assert len(X_processed) == len(groups_processed), f"X and groups shape mismatch: X={len(X_processed)}, groups={len(groups_processed)}"
            
            # Reshape for CNN (add channel dimension) - use X_processed, not X!
            X_reshaped = X_processed[..., np.newaxis]  # (n_samples, n_channels, n_times, 1)
            print(f"X_reshaped shape: {X_reshaped.shape}, should match y_processed: {y_processed.shape}")
            
            # Get model config with fallbacks
            model_config = self.model_config.copy()
            model_config.update({
                'n_classes': n_classes,
                'n_channels': n_channels,
                'n_samples': n_times,
                'dropout_rate': model_config.get('dropout_rate', 0.5),
                'kernel_length': model_config.get('kernel_length', 64),
                'F1': model_config.get('F1', 8),
                'D': model_config.get('D', 2),
                'F2': model_config.get('F2', 16)
            })
            
            try:
                model = EEGNet(**model_config)
                
                # Compile model
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(
                        learning_rate=float(self.config['training'].get('learning_rate', 0.001))
                    ),
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                # Add callbacks
                callbacks = [
                    tf.keras.callbacks.EarlyStopping(
                        patience=self.config['training'].get('patience', 10),
                        restore_best_weights=True,
                        monitor='val_loss',
                        verbose=1
                    ),
                    tf.keras.callbacks.ReduceLROnPlateau(
                        factor=0.5,
                        patience=self.config['training'].get('patience', 10) // 2,
                        min_lr=1e-6,
                        verbose=1
                    )
                ]
                
                # Determine validation strategy
                if groups_processed is not None and len(np.unique(groups_processed)) > 1:
                    print("Using LOSOCV evaluation...")
                    evaluator = LOSOCVEvaluator(
                        model,
                        metrics={
                            'accuracy': lambda y_true, y_pred: np.mean(y_true == y_pred),
                            'f1': lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro')
                        },
                        random_state=self.random_state
                    )
                    
                    results = evaluator.evaluate(
                        X_reshaped, 
                        y_processed, 
                        groups_processed,
                        batch_size=self.config['training'].get('batch_size', 32),
                        epochs=self.config['training'].get('epochs', 50),
                        callbacks=callbacks,
                        verbose=1
                    )
                    
                    # Get best model
                    self.model = evaluator.get_best_model()
                    
                    # Store training history if available
                    if hasattr(evaluator, 'history_'):
                        self.training_history_ = evaluator.history_
                else:
                    print("Not enough groups for LOSOCV, using simple train-test split...")
                    from sklearn.model_selection import train_test_split
                    
                    # Split data
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_reshaped, y_processed,
                        test_size=0.2,
                        random_state=self.random_state,
                        stratify=y_processed
                    )
                    
                    # Train model
                    history = model.fit(
                        X_train, y_train,
                        validation_data=(X_val, y_val),
                        batch_size=self.config['training'].get('batch_size', 32),
                        epochs=self.config['training'].get('epochs', 50),
                        callbacks=callbacks,
                        verbose=1
                    )
                    
                    # Store results
                    self.model = model
                    self.training_history_ = history.history
                    
                    # Evaluate on validation set
                    y_pred = np.argmax(model.predict(X_val), axis=1)
                    results = {
                        'train_accuracy': history.history['accuracy'][-1],
                        'val_accuracy': history.history['val_accuracy'][-1],
                        'train_loss': history.history['loss'][-1],
                        'val_loss': history.history['val_loss'][-1],
                        'f1': f1_score(y_val, y_pred, average='macro')
                    }
                
            except Exception as e:
                print(f"Error initializing/training EEGNet: {str(e)}")
                raise
            
        else:
            # For scikit-learn models
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import cross_validate
            
            print(f"Training {model_type} model...")
            
            # Extract features
            print("Extracting features...")
            X_features = self.extract_features(X_processed)
            
            # Verify shapes match
            assert len(X_features) == len(y_processed), f"X_features and y shape mismatch: X={len(X_features)}, y={len(y_processed)}"
            if groups_processed is not None:
                assert len(X_features) == len(groups_processed), f"X_features and groups shape mismatch: X={len(X_features)}, groups={len(groups_processed)}"
            
            model = RandomForestClassifier(
                n_estimators=100,
                random_state=self.config['denoising']['random_state'],
                n_jobs=-1
            )
            
            # If we have groups, use cross-validation with the same groups
            if groups_processed is not None:
                from sklearn.model_selection import GroupKFold
                
                print("Performing grouped cross-validation...")
                cv = GroupKFold(n_splits=len(np.unique(groups_processed)))
                
                # Perform cross-validation
                cv_results = cross_validate(
                    model, X_features, y_processed, 
                    groups=groups_processed,
                    cv=cv,
                    scoring=['accuracy', 'f1_macro'],
                    n_jobs=-1,
                    return_train_score=True
                )
                
                # Store results
                results = {
                    'train_accuracy': np.mean(cv_results['train_accuracy']),
                    'val_accuracy': np.mean(cv_results['test_accuracy']),
                    'train_f1': np.mean(cv_results['train_f1_macro']),
                    'val_f1': np.mean(cv_results['test_f1_macro'])
                }
                
                # Train final model on all data
                model.fit(X_features, y_processed)
                self.model = model
                
            else:
                # If no groups, just fit on all data
                model.fit(X_features, y_processed)
                self.model = model
                
                # Evaluate on training data
                y_pred = model.predict(X_features)
                results = {
                    'train_accuracy': np.mean(y_processed == y_pred),
                    'train_f1': f1_score(y_processed, y_pred, average='macro')
                }
        
        self.results_ = results
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X: Input data (n_samples, n_channels, n_times)
            
        Returns:
            Predicted class labels (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
            
        # Preprocess
        X_processed = self.preprocess(X)
        
        if isinstance(self.model, tf.keras.Model):
            # For EEGNet
            X_processed = X_processed[..., np.newaxis]  # Add channel dimension
            return np.argmax(self.model.predict(X_processed), axis=1)
        else:
            # For scikit-learn models
            X_features = self.extract_features(X_processed)
            return self.model.predict(X_features)
    
    def save(self, save_dir: str):
        """
        Save pipeline components
        
        Args:
            save_dir: Directory to save the pipeline
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save components
        joblib.dump(self.denoiser, save_path / 'denoiser.joblib')
        joblib.dump(self.augmenter, save_path / 'augmenter.joblib')
        joblib.dump(self.feature_extractor, save_path / 'feature_extractor.joblib')
        
        # Save model
        if self.model is not None:
            if isinstance(self.model, tf.keras.Model):
                self.model.save(save_path / 'model.keras')
            else:
                joblib.dump(self.model, save_path / 'model.joblib')
        
        # Save config
        with open(save_path / 'config.yaml', 'w') as f:
            yaml.dump(self.config, f)
    
    @classmethod
    def load(cls, load_dir: str) -> 'EmotionRecognitionPipeline':
        """
        Load pipeline from directory
        
        Args:
            load_dir: Directory containing saved pipeline
            
        Returns:
            Loaded EmotionRecognitionPipeline instance
        """
        load_path = Path(load_dir)
        
        # Load config
        with open(load_path / 'config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Initialize pipeline
        pipeline = cls()
        pipeline.config = config
        
        # Load components
        pipeline.denoiser = joblib.load(load_path / 'denoiser.joblib')
        pipeline.augmenter = joblib.load(load_path / 'augmenter.joblib')
        pipeline.feature_extractor = joblib.load(load_path / 'feature_extractor.joblib')
        
        # Load model
        model_path = load_path / 'model.keras'
        if model_path.exists():
            pipeline.model = tf.keras.models.load_model(model_path)
        else:
            pipeline.model = joblib.load(load_path / 'model.joblib')
        
        return pipeline

def main():
    """Example usage"""
    import numpy as np
    from sklearn.model_selection import train_test_split
    
    # Example data (replace with your actual data loading)
    n_samples = 100
    n_channels = 32
    n_times = 1000
    n_classes = 4
    
    X = np.random.randn(n_samples, n_channels, n_times)
    y = np.random.randint(0, n_classes, n_samples)
    groups = np.random.randint(0, 10, n_samples)  # 10 subjects
    
    # Initialize pipeline
    pipeline = EmotionRecognitionPipeline()
    
    # Train model
    results = pipeline.train(X, y, groups, model_type='eegnet')
    print("Training results:", results)
    
    # Make predictions
    X_test = np.random.randn(10, n_channels, n_times)  # 10 test samples
    predictions = pipeline.predict(X_test)
    print("Predictions:", predictions)
    
    # Save pipeline
    pipeline.save("saved_models/emotion_pipeline")

if __name__ == "__main__":
    main()
