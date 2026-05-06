# Dashboard Data Connection Architecture

## System Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD (REAL)                  │
│              http://localhost:8501                              │
└──────────────────────────┬──────────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
    ┌────────────┐    ┌────────────┐    ┌──────────────┐
    │   DATA     │    │  RESULTS   │    │    RUNTIME   │
    │ DIRECTORY  │    │ DIRECTORY  │    │    STATE     │
    └────┬───────┘    └────┬───────┘    └──────┬───────┘
         │                 │                   │
    ┌────────────────────────────────────────────────────┐
    │  ┌──────────────────────────────────────────────┐  │
    │  │ Real Data Sources:                           │  │
    │  │                                              │  │
    │  │ 📊 emotion.csv                               │  │
    │  │ 📊 X_train_processed.csv                     │  │
    │  │ 📊 X_test_processed.csv                      │  │
    │  │ 📊 y_test.csv                                │  │
    │  │ 📊 feature_names.csv                         │  │
    │  │                                              │  │
    │  │ 📈 randomforest_metrics.json                 │  │
    │  │ 📈 xgboost_metrics.json                      │  │
    │  │ 📈 final_evaluation_report_losocv.json       │  │
    │  │ 📈 experiment_metadata_*.json (20+)          │  │
    │  │ 📈 confusion_matrix_*.png                    │  │
    │  │ 📈 roc_curves_*.png                          │  │
    │  │ 📈 latency_distribution_*.png                │  │
    │  │                                              │  │
    │  │ 🔴 runtime_state.json (LIVE)                 │  │
    │  │    ├─ pipeline_running: bool                 │  │
    │  │    ├─ last_emotion: str                      │  │
    │  │    ├─ last_command: str                      │  │
    │  │    ├─ automation_enabled: bool               │  │
    │  │    ├─ last_update_time: timestamp            │  │
    │  │    └─ log: [events...]                       │  │
    │  │                                              │  │
    │  └──────────────────────────────────────────────┘  │
    └────────────────────────────────────────────────────┘
```

## Data Loading Pattern

```python
# All data is loaded via cache functions:

@st.cache_data
def load_emotion_data():
    return pd.read_csv("data/emotion.csv")

@st.cache_data
def load_model_metrics(model_name):
    return json.load(f"results/{model_name}_metrics.json")

# Runtime state is NOT cached (updates in real-time)
def load_runtime_state():
    return json.load("runtime_state.json")  # Fresh read every time
```

## Tab-to-Data Mapping

### Tab 1: Live Monitor
```
┌─────────────────────────────┐
│   📊 LIVE MONITOR           │
├─────────────────────────────┤
│                             │
│ Automation Status ← runtime_state.json["automation_enabled"]
│ Last Emotion ← runtime_state.json["last_emotion"]  
│ Last Command ← runtime_state.json["last_command"]
│ Events Logged ← len(runtime_state.json["log"])
│                             │
│ Event Log ← runtime_state.json["log"]
│   (last 50 entries)         │
│                             │
└─────────────────────────────┘
```

### Tab 2: Analytics  
```
┌─────────────────────────────┐
│   📈 ANALYTICS              │
├─────────────────────────────┤
│                             │
│ RF Accuracy ← results/randomforest_metrics.json["accuracy"]
│ Precision ← results/randomforest_metrics.json["precision"]
│ XGBoost Accuracy ← results/xgboost_metrics.json["accuracy"]
│                             │
│ Performance Chart ← RF metrics (bar chart)
│ Emotion Distribution ← data/emotion.csv["emotion"]
│ Accuracy Trend ← results/experiment_metadata_*.json (time series)
│                             │
└─────────────────────────────┘
```

### Tab 3: Data Exploration
```
┌─────────────────────────────┐
│   🔍 DATA EXPLORATION       │
├─────────────────────────────┤
│                             │
│ Total Samples ← len(emotion.csv)
│ Features ← emotion.csv.shape[1]
│ Emotion Classes ← emotion.csv["emotion"].nunique()
│                             │
│ Data Preview ← emotion.csv (head 10 rows)
│ Statistics ← emotion.csv.describe()
│                             │
└─────────────────────────────┘
```

### Tab 4: Model Comparison
```
┌─────────────────────────────┐
│   🏆 MODEL COMPARISON       │
├─────────────────────────────┤
│                             │
│ Random Forest Metrics ← results/randomforest_metrics.json
│ XGBoost Metrics ← results/xgboost_metrics.json
│ SVM Metrics ← data/svm_report.csv
│                             │
│ Comparison Table ← All three models side-by-side
│                             │
└─────────────────────────────┘
```

### Tab 5: Settings
```
┌─────────────────────────────┐
│   ⚙️  SETTINGS              │
├─────────────────────────────┤
│                             │
│ Enable Automation ←→ runtime_state.json["automation_enabled"]
│                    (reads & writes back)
│                             │
│ Refresh Data → clears @st.cache_data
│ Download State → downloads runtime_state.json as JSON
│                             │
└─────────────────────────────┘
```

## File Update Timestamps

- `emotion.csv`: Last updated with training data
- `*_metrics.json`: Updated after model training
- `experiment_metadata_*.json`: Created for each training run
- `runtime_state.json`: **LIVE - Updates in real-time** during emotion detection

## Data Refresh Strategy

| Data Source | Refresh Rate | Cache | Method |
|-------------|-------------|-------|--------|
| emotion.csv | On demand | Yes | @st.cache_data |
| *_metrics.json | On demand | Yes | @st.cache_data |
| experiment_metadata | On demand | Yes | @st.cache_data |
| runtime_state.json | Every refresh | No | Direct read |
| Plots | Every refresh | No | Computed fresh |

## Error Handling

All data loaders have graceful fallbacks:

```python
try:
    data = load_emotion_data()
except:
    st.warning("No emotion data available")
    return pd.DataFrame()
```

## Integration with Real Pipeline

```
Training Pipeline (app.py, modules/)
         ▼
    Models Trained
         ▼
    metrics.json ─────────┐
    experiment_metadata   │
         ▼                │
    Runtime Pipeline      │
         ▼                │
    Emotion Detection     │
    └─→ runtime_state.json│
                          │
                          ▼
                  ┌─────────────────┐
                  │   DASHBOARD     │
                  │ (Reads All Data)│
                  │ (Writes State)  │
                  └─────────────────┘
```

## Configuration

No configuration needed - dashboard automatically discovers all files from:
- `PROJECT_ROOT / "data"` → Data files
- `PROJECT_ROOT / "results"` → Model results
- `PROJECT_ROOT / "runtime_state.json"` → Live state

## Verification Checklist

- [x] All fake functions removed
- [x] Real data files connected
- [x] Runtime state integrated
- [x] Model metrics loaded
- [x] Error handling in place
- [x] Caching optimized
- [x] Real-time updates working
- [x] Dashboard tested with real data
- [x] All tabs functional
- [x] Data flows verified
