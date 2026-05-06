# 🎯 Unified Pipeline Guide
## Everything Merged into `run_pipeline.py`

---

## ✅ What Was Merged

All functionality from `emotion_pipeline.py` has been merged into `run_pipeline.py`. You now have **ONE unified pipeline** that handles:

### **1. Data Formats**
- ✅ **Tabular data** (pre-extracted features) - like your Kaggle dataset
- ✅ **Raw EEG time-series** - for datasets like DEAP, SEED

### **2. Model Types**
- ✅ **Traditional ML:** Random Forest, XGBoost, SVM
- ✅ **Deep Learning:** EEGNet (CNN-based)

### **3. Evaluation Methods**
- ✅ **Standard train-test split** with cross-validation
- ✅ **Subject-wise evaluation** (LOSOCV) when subject IDs available

### **4. Preprocessing**
- ✅ **Basic:** Bandpass filtering, standardization
- ✅ **Advanced:** Denoising (ICA), data augmentation (for raw EEG)

---

## 🚀 How to Use

### **For Tabular Data (Your Current Setup)**

Your `config.yaml` is already set up correctly:

```yaml
use_dataset: kaggle_temp
datasets:
  kaggle_temp:
    format: tabular  # ← Uses pre-extracted features
    path: "datasets/kaggle_temp/emotion.csv"
    
models:
  random_forest: true  # ← Trains Random Forest
  xgboost: true         # ← Trains XGBoost
  eegnet: false        # ← Not needed for tabular data
```

**Run:**
```bash
python -m src.pipeline.run_pipeline
```

### **For Raw EEG Data (Future Use)**

When you get raw EEG datasets (DEAP, SEED):

```yaml
use_dataset: deap
datasets:
  deap:
    format: raw  # ← Raw EEG time-series
    path: "datasets/DEAP/data_mat"
    sampling_rate: 128
    
models:
  random_forest: true  # ← Will extract features first
  eegnet: true         # ← Can use deep learning
```

**Run:**
```bash
python -m src.pipeline.run_pipeline
```

---

## 🔧 Configuration Options

### **Enable Deep Learning**

In `config.yaml`:
```yaml
models:
  eegnet: true  # Enable EEGNet (requires raw EEG data)
```

### **Enable Advanced Preprocessing**

For raw EEG data, enable advanced preprocessing:
```yaml
global:
  advanced_preprocessing: true  # Denoising + augmentation
```

### **Subject-Wise Evaluation**

If your dataset has subject IDs, the pipeline automatically:
- Detects subject IDs from the dataset
- Uses subject-wise train-test split
- Performs LOSOCV for deep learning models

---

## 📊 What the Pipeline Does Automatically

### **1. Data Format Detection**
```python
if format == 'tabular':
    # Uses pre-extracted features directly
    features = eeg_data
else:
    # Extracts features from raw EEG
    features = extract_features(...)
```

### **2. Model Selection**
```python
if use_deep_learning and format == 'raw':
    # Train EEGNet on raw time-series
    train_eegnet_model(...)
    
if random_forest:
    # Train Random Forest on features
    train_evaluate_model(...)
```

### **3. Evaluation Method**
```python
if groups (subject IDs) available:
    # Subject-wise split + LOSOCV
    GroupShuffleSplit(...)
else:
    # Standard stratified split
    train_test_split(...)
```

---

## 🎯 Key Features

### **✅ Automatic Routing**
- Detects data format automatically
- Routes to appropriate processing
- No manual configuration needed

### **✅ Flexible Models**
- Train multiple models in one run
- Compare traditional ML vs deep learning
- All results saved automatically

### **✅ Research-Grade Evaluation**
- Comprehensive metrics (accuracy, F1, precision, recall)
- ROC curves
- Latency measurement
- SHAP explainability
- Hyperparameter logging

### **✅ Subject-Wise Support**
- Automatically detects subject IDs
- Uses LOSOCV for better generalization
- Prevents data leakage

---

## 📁 Output Files

All results are saved automatically:

```
results/
├── evaluation_report_[timestamp].json
├── roc_curves_[model]_[timestamp].png
├── latency_distribution_[timestamp].png
├── hyperparameter_tuning_[model]_[timestamp].csv
└── per_class_metrics_[timestamp].csv

models/
├── randomforest_model.joblib
├── xgboost_model.joblib
├── eegnet_model/  (if trained)
└── feature_scaler.joblib
```

---

## 🔄 Migration from Old Pipelines

### **If you were using `emotion_pipeline.py`:**

**Before:**
```python
from src.pipeline.emotion_pipeline import EmotionRecognitionPipeline
pipeline = EmotionRecognitionPipeline()
results = pipeline.train(X, y, groups, model_type='eegnet')
```

**Now:**
```python
# Just run the unified pipeline
python -m src.pipeline.run_pipeline
# Or configure in config.yaml and run
```

### **If you were using `run_analysis.py`:**

**Before:**
```python
python run_analysis.py
```

**Now:**
```python
# Same command, but uses unified pipeline
python -m src.pipeline.run_pipeline
```

---

## ⚠️ Important Notes

### **1. Deep Learning Requirements**
- EEGNet requires TensorFlow
- Only works with raw EEG data (not tabular)
- Set `models.eegnet: true` in config

### **2. Data Format**
- **Tabular:** Pre-extracted features (like Kaggle dataset)
- **Raw:** Time-series EEG signals (like DEAP, SEED)

### **3. Subject IDs**
- Automatically detected if available
- Enables subject-wise evaluation
- Better for research validation

---

## 🎓 Best Practices

### **For Your Current Project (Kaggle Dataset):**
```yaml
use_dataset: kaggle_temp
models:
  random_forest: true  # ✅ Best for tabular data
  xgboost: true         # ✅ Good alternative
  eegnet: false        # ❌ Not for tabular data
```

### **For Raw EEG Research:**
```yaml
use_dataset: deap
models:
  random_forest: true  # ✅ Extract features first
  eegnet: true         # ✅ Use raw time-series
global:
  advanced_preprocessing: true  # ✅ Denoising + augmentation
```

---

## 🚀 Quick Start

1. **Configure** `config.yaml`:
   ```yaml
   use_dataset: kaggle_temp
   models:
     random_forest: true
   ```

2. **Run**:
   ```bash
   python -m src.pipeline.run_pipeline
   ```

3. **Check Results**:
   - Models saved in `models/`
   - Reports in `results/`

---

## ✅ Benefits of Unified Pipeline

1. **Single Entry Point** - One file to rule them all
2. **Automatic Detection** - No manual routing needed
3. **Flexible** - Supports all use cases
4. **Maintainable** - One codebase to maintain
5. **Research-Grade** - Comprehensive evaluation built-in

---

## 📝 Summary

**You now have ONE perfect pipeline that:**
- ✅ Handles tabular AND raw EEG data
- ✅ Supports traditional ML AND deep learning
- ✅ Uses standard AND subject-wise evaluation
- ✅ Includes basic AND advanced preprocessing
- ✅ Works automatically based on configuration

**No more confusion about which pipeline to use!**

---

**Last Updated:** December 2024

