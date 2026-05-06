"""
Emotion-Aware BCI Dashboard - Premium Professional Edition
==========================================================
World-class monitoring interface with ZERO fake data.
All visualizations use only real data from your project files.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from streamlit_autorefresh import st_autorefresh

try:
    from src.runtime.runtime_state import load_state as _runtime_load_state
    from src.runtime.runtime_state import patch_state as _runtime_patch_state

    _RUNTIME_MODULE = True
except ImportError:
    _runtime_load_state = None  # type: ignore
    _runtime_patch_state = None  # type: ignore
    _RUNTIME_MODULE = False

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# CONFIGURATION - All Real Paths
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_FILE = PROJECT_ROOT / "runtime_state.json"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"

# Professional Color System
COLORS = {
    # Primary Brand Colors
    "primary": "#2563EB",      # Blue-600
    "primary_light": "#3B82F6", # Blue-500
    "primary_dark": "#1D4ED8",  # Blue-700
    
    # Secondary Colors
    "secondary": "#7C3AED",    # Violet-600
    "accent": "#059669",       # Emerald-600
    
    # Semantic Colors
    "success": "#10B981",      # Emerald-500
    "warning": "#F59E0B",      # Amber-500
    "error": "#EF4444",        # Red-500
    
    # Neutral Colors
    "dark": "#111827",         # Gray-900
    "gray_dark": "#374151",    # Gray-700
    "gray": "#6B7280",         # Gray-500
    "gray_light": "#9CA3AF",   # Gray-400
    "light": "#F3F4F6",        # Gray-100
    "white": "#FFFFFF",
    
    # Backgrounds
    "bg_dark": "#0F172A",      # Slate-900
    "bg_light": "#F8FAFC",     # Slate-50
}

# Gradients
GRADIENTS = {
    "primary": f"linear-gradient(135deg, {COLORS['primary']}, {COLORS['secondary']})",
    "success": f"linear-gradient(135deg, {COLORS['success']}, #34D399)",
    "warning": f"linear-gradient(135deg, {COLORS['warning']}, #FBBF24)",
}

# Session State (guarded for import / tests without Streamlit runtime)
try:
    if "refresh_counter" not in st.session_state:
        st.session_state.refresh_counter = 0
    if "last_data_check" not in st.session_state:
        st.session_state.last_data_check = datetime.now()
    if "demo_ui_mode" not in st.session_state:
        st.session_state.demo_ui_mode = "Research Mode"
except Exception:
    pass

# Emotion → UI color (research dashboard)
EMOTION_STYLE = {
    "POSITIVE": {"hex": "#059669", "label": "Positive"},
    "NEUTRAL": {"hex": "#6B7280", "label": "Neutral"},
    "NEGATIVE": {"hex": "#DC2626", "label": "Negative"},
}

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# PREMIUM STYLING - Professional & Clean
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

def apply_premium_styling():
    """Apply premium CSS styling"""
    st.markdown(f"""
    <style>
    /* ===== BASE RESET ===== */
    * {{
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }}
    
    html, body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: {COLORS['bg_light']};
        color: {COLORS['dark']};
    }}
    
    /* ===== HEADER ===== */
    .premium-header {{
        background: {COLORS['white']};
        border-bottom: 1px solid rgba(0, 0, 0, 0.05);
        padding: 1.5rem 2rem;
        position: sticky;
        top: 0;
        z-index: 100;
        backdrop-filter: blur(10px);
    }}
    
    .header-content {{
        max-width: 1400px;
        margin: 0 auto;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}
    
    .logo-container {{
        display: flex;
        align-items: center;
        gap: 1rem;
    }}
    
    .logo {{
        width: 48px;
        height: 48px;
        background: {GRADIENTS['primary']};
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 1.5rem;
        font-weight: 700;
    }}
    
    .title-section h1 {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {COLORS['dark']};
        margin: 0;
        line-height: 1.2;
    }}
    
    .title-section .subtitle {{
        font-size: 0.875rem;
        color: {COLORS['gray']};
        margin-top: 0.25rem;
    }}
    
    .status-badges {{
        display: flex;
        gap: 0.75rem;
        align-items: center;
    }}
    
    /* ===== MAIN CONTENT ===== */
    .main-container {{
        max-width: 1400px;
        margin: 0 auto;
        padding: 2rem;
    }}
    
    /* ===== PREMIUM CARDS ===== */
    .premium-card {{
        background: {COLORS['white']};
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(0, 0, 0, 0.05);
        box-shadow: 
            0 1px 3px rgba(0, 0, 0, 0.02),
            0 4px 8px rgba(0, 0, 0, 0.03);
        transition: all 0.2s ease;
        height: 100%;
    }}
    
    .premium-card:hover {{
        box-shadow: 
            0 4px 12px rgba(0, 0, 0, 0.05),
            0 8px 24px rgba(0, 0, 0, 0.03);
        transform: translateY(-2px);
        border-color: rgba(37, 99, 235, 0.1);
    }}
    
    .card-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.25rem;
    }}
    
    .card-title {{
        font-size: 0.875rem;
        font-weight: 600;
        color: {COLORS['gray_dark']};
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    
    .card-icon {{
        width: 40px;
        height: 40px;
        background: {GRADIENTS['primary']};
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 1.25rem;
    }}
    
    /* ===== METRIC DISPLAYS ===== */
    .metric-value {{
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1;
        margin: 0.5rem 0;
        background: {GRADIENTS['primary']};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    
    .metric-label {{
        font-size: 0.875rem;
        color: {COLORS['gray']};
        margin-top: 0.5rem;
    }}
    
    .metric-change {{
        font-size: 0.875rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.25rem;
    }}
    
    .change-positive {{
        color: {COLORS['success']};
    }}
    
    .change-negative {{
        color: {COLORS['error']};
    }}
    
    /* ===== STATUS INDICATORS ===== */
    .status-indicator {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.375rem 0.875rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }}
    
    .status-active {{
        background: rgba(16, 185, 129, 0.1);
        color: {COLORS['success']};
        border: 1px solid rgba(16, 185, 129, 0.2);
    }}
    
    .status-inactive {{
        background: rgba(239, 68, 68, 0.1);
        color: {COLORS['error']};
        border: 1px solid rgba(239, 68, 68, 0.2);
    }}
    
    .status-pending {{
        background: rgba(245, 158, 11, 0.1);
        color: {COLORS['warning']};
        border: 1px solid rgba(245, 158, 11, 0.2);
    }}
    
    /* ===== EMOTION TAGS ===== */
    .emotion-tag {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.875rem;
        transition: all 0.2s ease;
    }}
    
    .emotion-positive {{
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(16, 185, 129, 0.04));
        color: {COLORS['success']};
        border: 1px solid rgba(16, 185, 129, 0.15);
    }}
    
    .emotion-neutral {{
        background: linear-gradient(135deg, rgba(107, 114, 128, 0.08), rgba(107, 114, 128, 0.04));
        color: {COLORS['gray_dark']};
        border: 1px solid rgba(107, 114, 128, 0.15);
    }}
    
    .emotion-negative {{
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.08), rgba(239, 68, 68, 0.04));
        color: {COLORS['error']};
        border: 1px solid rgba(239, 68, 68, 0.15);
    }}
    
    /* ===== COMMAND BUTTONS ===== */
    .command-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.75rem;
        margin: 1rem 0;
    }}
    
    .command-button {{
        background: {COLORS['white']};
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1.25rem;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        transition: all 0.2s ease;
        text-align: center;
    }}
    
    .command-button:hover {{
        border-color: {COLORS['primary']};
        background: rgba(37, 99, 235, 0.02);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
    }}
    
    .command-icon {{
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }}
    
    .command-label {{
        font-weight: 600;
        font-size: 0.875rem;
        color: {COLORS['dark']};
        margin-bottom: 0.25rem;
    }}
    
    .command-desc {{
        font-size: 0.75rem;
        color: {COLORS['gray']};
    }}
    
    /* ===== PROGRESS BARS ===== */
    .progress-container {{
        height: 6px;
        background: {COLORS['light']};
        border-radius: 3px;
        overflow: hidden;
        margin: 0.75rem 0;
    }}
    
    .progress-bar {{
        height: 100%;
        background: {GRADIENTS['primary']};
        border-radius: 3px;
        transition: width 0.3s ease;
    }}
    
    /* ===== DATA TABLES ===== */
    .data-table-container {{
        background: {COLORS['white']};
        border-radius: 12px;
        border: 1px solid #E5E7EB;
        overflow: hidden;
        margin: 1rem 0;
    }}
    
    /* ===== TABS STYLING ===== */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0;
        background: {COLORS['white']};
        padding: 0.25rem;
        border-radius: 12px;
        border: 1px solid #E5E7EB;
        margin: 1rem 0;
    }}
    
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        background: transparent;
        color: {COLORS['gray']};
        font-weight: 500;
        transition: all 0.2s ease;
        border: none;
    }}
    
    .stTabs [data-baseweb="tab"]:hover {{
        color: {COLORS['primary']};
        background: rgba(37, 99, 235, 0.04);
    }}
    
    .stTabs [aria-selected="true"] {{
        background: {COLORS['primary']};
        color: white !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.2);
    }}
    
    /* ===== BUTTONS ===== */
    .stButton > button {{
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s ease;
        border: none;
    }}
    
    .stButton > button[kind="primary"] {{
        background: {GRADIENTS['primary']};
        color: white;
    }}
    
    .stButton > button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
    }}
    
    /* ===== INPUTS ===== */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {{
        border-radius: 10px;
        border: 1px solid #E5E7EB;
        padding: 0.75rem;
        font-size: 0.875rem;
    }}
    
    /* ===== LOADING STATES ===== */
    .loading-skeleton {{
        background: linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%);
        background-size: 200% 100%;
        animation: loading 1.5s infinite;
        border-radius: 8px;
    }}
    
    @keyframes loading {{
        0% {{ background-position: 200% 0; }}
        100% {{ background-position: -200% 0; }}
    }}
    
    /* ===== FOOTER ===== */
    .premium-footer {{
        text-align: center;
        color: {COLORS['gray']};
        font-size: 0.875rem;
        padding: 2rem;
        margin-top: 3rem;
        border-top: 1px solid #E5E7EB;
    }}
    
    /* ===== RESPONSIVE ===== */
    @media (max-width: 768px) {{
        .main-container {{
            padding: 1rem;
        }}
        
        .header-content {{
            flex-direction: column;
            gap: 1rem;
            text-align: center;
        }}
        
        .status-badges {{
            justify-content: center;
        }}
        
        .command-grid {{
            grid-template-columns: repeat(2, 1fr);
        }}
    }}
    
    /* ===== CUSTOM SCROLLBAR ===== */
    ::-webkit-scrollbar {{
        width: 8px;
        height: 8px;
    }}
    
    ::-webkit-scrollbar-track {{
        background: {COLORS['light']};
        border-radius: 4px;
    }}
    
    ::-webkit-scrollbar-thumb {{
        background: {COLORS['gray_light']};
        border-radius: 4px;
    }}
    
    ::-webkit-scrollbar-thumb:hover {{
        background: {COLORS['gray']};
    }}
    </style>
    """, unsafe_allow_html=True)

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# REAL DATA FUNCTIONS - ZERO FAKE DATA
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

def load_runtime_state() -> Dict[str, Any]:
    """Load shared runtime state (same file as pipeline / src.runtime.runtime_state)."""
    fallback_defaults: Dict[str, Any] = {
        "automation_enabled": False,
        "pipeline_running": False,
        "last_emotion": None,
        "last_command": None,
        "iot_last_result": None,
        "last_update_time": None,
        "log": [],
        "system_status": "unknown",
        "confidence": None,
        "confidence_threshold": 0.0,
        "command_delay_seconds": 0.0,
        "last_inference_time_ms": None,
        "feature_snapshot": None,
        "eeg_snapshot": None,
        "samples_processed": 0,
        "avg_latency_ms": None,
        "fps_estimate": None,
        "transition_log": [],
        "top_feature_contributions": [],
        "last_prediction_detail": None,
    }
    if _RUNTIME_MODULE and _runtime_load_state is not None:
        try:
            state = dict(_runtime_load_state())
            for key, default in fallback_defaults.items():
                state.setdefault(key, default)
            return state
        except Exception:
            pass
    if not STATE_FILE.exists():
        return dict(fallback_defaults)
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
        for key, default in fallback_defaults.items():
            state.setdefault(key, default)
        return state
    except Exception:
        return dict(fallback_defaults)


def patch_runtime_state(updates: Dict[str, Any]) -> None:
    """Merge keys into runtime state (sliders / toggles)."""
    if _RUNTIME_MODULE and _runtime_patch_state is not None:
        try:
            _runtime_patch_state(updates)
            return
        except Exception:
            pass
    cur = load_runtime_state()
    cur.update(updates)
    cur["last_update_time"] = datetime.now().isoformat()
    save_runtime_state(cur)

def save_runtime_state(state: Dict[str, Any]) -> bool:
    """Save runtime state with backup"""
    try:
        # Create backup
        if STATE_FILE.exists():
            backup_file = STATE_FILE.with_suffix(f".backup_{int(time.time())}.json")
            STATE_FILE.rename(backup_file)
        
        # Save new state
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, default=str)
        
        return True
    except Exception as e:
        st.error(f"Error saving state: {str(e)}")
        return False

@st.cache_data(ttl=300)
def load_emotion_dataset() -> Optional[pd.DataFrame]:
    """Load emotion.csv if exists"""
    emotion_files = [
        DATA_DIR / "emotion.csv",
        PROJECT_ROOT / "emotion.csv",
        DATA_DIR / "processed" / "emotion.csv"
    ]
    
    for file_path in emotion_files:
        if file_path.exists():
            try:
                df = pd.read_csv(file_path)
                if not df.empty:
                    return df
            except:
                continue
    
    return None

@st.cache_data(ttl=300)
def load_model_metrics() -> Dict[str, Any]:
    """Load all available model metrics from results"""
    metrics = {}
    
    # Check all possible metric files
    possible_files = [
        RESULTS_DIR / "final_evaluation_report_losocv.json",
        RESULTS_DIR / "evaluation_report.json",
        RESULTS_DIR / "model_metrics.json",
        RESULTS_DIR / "metrics.json",
        RESULTS_DIR / "randomforest_metrics.json",
        RESULTS_DIR / "RandomForest_metrics.json",
    ]
    
    for file_path in possible_files:
        if file_path.exists():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        metrics.update(data)
            except:
                continue
    
    return metrics

@st.cache_data(ttl=300)
def load_experiment_history() -> List[Dict[str, Any]]:
    """Load experiment history from results directory"""
    experiments = []
    
    # Look for experiment files
    for file_path in RESULTS_DIR.glob("*.json"):
        try:
            if "experiment" in file_path.name.lower() or "run_" in file_path.name.lower():
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict) and data.get("experiment_type"):
                        experiments.append(data)
        except:
            continue
    
    # Sort by timestamp
    experiments.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    return experiments[:10]  # Return last 10 experiments

@st.cache_data(ttl=300)
def load_feature_data() -> Optional[pd.DataFrame]:
    """Load feature importance or feature data"""
    feature_files = [
        DATA_DIR / "feature_importances.csv",
        RESULTS_DIR / "feature_importances.csv",
        DATA_DIR / "features.csv",
    ]
    
    for file_path in feature_files:
        if file_path.exists():
            try:
                df = pd.read_csv(file_path)
                if not df.empty:
                    return df
            except:
                continue
    
    return None

def get_system_config() -> Dict[str, Any]:
    """Load system configuration"""
    config_files = [
        CONFIG_DIR / "config.yaml",
        CONFIG_DIR / "config.json",
        PROJECT_ROOT / "config.yaml",
        PROJECT_ROOT / "config.json",
    ]
    
    for file_path in config_files:
        if file_path.exists():
            try:
                if file_path.suffix == '.yaml':
                    import yaml
                    with open(file_path, 'r') as f:
                        return yaml.safe_load(f)
                else:
                    with open(file_path, 'r') as f:
                        return json.load(f)
            except:
                continue
    
    return {}


def _emotion_color(name: Optional[str]) -> str:
    if not name:
        return COLORS["gray"]
    key = str(name).strip().upper()
    return EMOTION_STYLE.get(key, {}).get("hex", COLORS["primary"])


def _demo_mode() -> str:
    try:
        return st.session_state.get("demo_ui_mode", "Research Mode")
    except Exception:
        return "Research Mode"


def _flow_box(title: str, icon: str, body_md: str, accent_hex: str) -> None:
    st.markdown(
        f"""
        <div style="
            border: 1px solid #e5e7eb;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            min-height: 120px;
            background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
            border-left: 4px solid {accent_hex};
        ">
            <div style="font-size:0.75rem;font-weight:600;color:#64748b;text-transform:uppercase;">
                {icon} {title}
            </div>
            <div style="margin-top:0.5rem;font-size:0.9rem;color:#0f172a;">{body_md}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demo_mode_selector() -> None:
    st.sidebar.markdown("### 🎛️ Demo mode")
    modes = ["Research Mode", "Presentation Mode", "Debug Mode"]
    cur = st.session_state.get("demo_ui_mode", "Research Mode")
    idx = modes.index(cur) if cur in modes else 0
    mode = st.sidebar.selectbox(
        "UI mode",
        modes,
        index=idx,
        key="demo_ui_mode_select",
        label_visibility="collapsed",
    )
    st.session_state.demo_ui_mode = mode


def render_pipeline_flow_tab(state: Dict[str, Any]) -> None:
    """Live pipeline visualization + XAI + metrics + transitions."""
    st_autorefresh(interval=1500, key="pipeline_flow_refresh")
    st.markdown("### 🔬 Pipeline flow & live monitoring")
    st.caption(
        "🧠 EEG / features → model → 🎭 emotion → 🦾 command → IoT. "
        "Values update from `runtime_state.json` while Phase-2 runs."
    )

    mode = _demo_mode()
    emo = (state.get("last_emotion") or "—") or "—"
    emo_u = str(emo).upper()
    emo_c = _emotion_color(emo_u if emo_u != "—" else None)
    cmd = state.get("last_command") or "—"
    conf = state.get("confidence")
    conf_s = f"{float(conf):.3f}" if conf is not None else "—"

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    with c1:
        raw = state.get("eeg_snapshot") or []
        if mode == "Presentation Mode":
            raw_s = "● live vector" if raw else "—"
        else:
            raw_s = ", ".join(f"{x:.4g}" for x in raw[:8]) if raw else "—"
        _flow_box("EEG input", "🧠", f"<code>{raw_s}</code>", "#2563EB")
    with c2:
        _flow_box(
            "Preprocess",
            "⚙️",
            "Tabular: match training scaler.<br/>Raw Phase-2: STFT window.",
            "#7C3AED",
        )
    with c3:
        feat = state.get("feature_snapshot") or []
        if mode == "Presentation Mode":
            fs = "● live vector" if feat else "—"
        else:
            fs = ", ".join(f"{x:.4g}" for x in feat[:8]) if feat else "—"
        _flow_box("Features", "📐", f"<code>{fs}</code>", "#0891B2")
    with c4:
        _flow_box("Model", "🤖", "RF (tabular) / TF CNN (raw)", "#EA580C")
    with c5:
        _flow_box(
            "Emotion",
            "🎭",
            f"<span style='color:{emo_c};font-weight:700'>{emo_u}</span><br/>conf {conf_s}",
            emo_c,
        )
    with c6:
        _flow_box("Command", "🦾", f"<code>{cmd}</code>", "#0D9488")
    with c7:
        iot = state.get("iot_last_result") or {}
        ok = iot.get("ok")
        iot_s = "OK" if ok else (iot.get("error") or "—")
        _flow_box("IoT", "📡", f"{iot_s}", "#16A34A" if ok else "#DC2626")

    st.markdown("---")
    st.markdown("#### 🎯 Why this prediction?")
    tops = state.get("top_feature_contributions") or []
    if tops:
        st.markdown(f"**Prediction:** `{emo_u}` &nbsp;·&nbsp; **confidence** `{conf_s}`")
        for row in tops[:5]:
            fn = row.get("feature", "?")
            arr = row.get("arrow", "")
            imp = row.get("importance", 0)
            st.markdown(f"- **{fn}** {arr} &nbsp;`(importance {float(imp):.5f})`")
    else:
        st.info("No feature importance snapshot yet. Run the Phase-2 feature demo with RandomForest.")

    st.markdown("---")
    st.markdown("#### 📊 Real-time metrics")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        lit = state.get("last_inference_time_ms")
        st.metric("Last inference (ms)", f"{float(lit):.2f}" if lit is not None else "—")
    with m2:
        avg = state.get("avg_latency_ms")
        st.metric("Avg latency (ms)", f"{float(avg):.2f}" if avg is not None else "—")
    with m3:
        st.metric("Samples processed", int(state.get("samples_processed") or 0))
    with m4:
        fps = state.get("fps_estimate")
        st.metric("Est. throughput (1/s)", f"{float(fps):.1f}" if fps is not None else "—")

    st.markdown("---")
    st.markdown("#### 🔀 Recent state transitions")
    tl = state.get("transition_log") or []
    if not tl:
        st.caption("No transitions yet.")
    else:
        for row in tl[-5:][::-1]:
            st.markdown(f"- `{row.get('line', '—')}`")

    if mode == "Debug Mode":
        with st.expander("Raw runtime payload (debug)", expanded=True):
            slim = {
                k: state[k]
                for k in (
                    "last_emotion",
                    "last_command",
                    "confidence",
                    "last_inference_time_ms",
                    "feature_snapshot",
                    "eeg_snapshot",
                    "top_feature_contributions",
                    "samples_processed",
                    "avg_latency_ms",
                    "fps_estimate",
                    "confidence_threshold",
                    "command_delay_seconds",
                )
                if k in state
            }
            st.json(slim)


def _emotion_events_df(state: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for log in state.get("log", []):
        if log.get("emotion"):
            rows.append(
                {
                    "timestamp": log.get("timestamp") or log.get("time"),
                    "emotion": str(log.get("emotion")).upper(),
                    "command": log.get("command"),
                    "confidence": log.get("confidence"),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["timestamp", "emotion", "command", "confidence"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df.sort_values("timestamp")


def render_session_analytics_tab(state: Dict[str, Any]) -> None:
    st.markdown("### 🎭 Session analytics")
    st.caption("Emotion distribution and timeline from the shared runtime log.")
    df = _emotion_events_df(state)
    if df.empty:
        st.info("No emotion events in the log yet. Run Phase-2 or enable automation.")
        return
    counts = df["emotion"].value_counts()
    c1, c2 = st.columns(2)
    with c1:
        fig_p = go.Figure(
            data=[
                go.Pie(
                    labels=counts.index.tolist(),
                    values=counts.values.tolist(),
                    hole=0.45,
                    marker=dict(
                        colors=[_emotion_color(x) for x in counts.index.tolist()]
                    ),
                )
            ]
        )
        fig_p.update_layout(template="plotly_white", height=360, margin=dict(t=24, b=24))
        st.plotly_chart(fig_p, use_container_width=True)
    with c2:
        df_idx = df.set_index("timestamp")
        fig_l = go.Figure()
        try:
            per_min = (
                df_idx.groupby([pd.Grouper(freq="1min"), "emotion"])
                .size()
                .unstack(fill_value=0)
            )
            if per_min.empty:
                st.caption("Not enough timed events for a timeline.")
            else:
                for col in per_min.columns:
                    fig_l.add_trace(
                        go.Scatter(
                            x=per_min.index,
                            y=per_min[col],
                            mode="lines+markers",
                            name=col,
                            line=dict(color=_emotion_color(col)),
                        )
                    )
                fig_l.update_layout(
                    template="plotly_white",
                    height=360,
                    margin=dict(t=24, b=24),
                    xaxis_title="Time",
                    yaxis_title="Events / min",
                )
                st.plotly_chart(fig_l, use_container_width=True)
        except Exception:
            st.info("Timeline resampling unavailable for this log; see pie chart.")
    st.markdown("#### 🔢 Counts")
    st.dataframe(
        counts.rename_axis("emotion").reset_index(name="count"),
        use_container_width=True,
        hide_index=True,
    )


def render_dataset_explorer_tab() -> None:
    st.markdown("### 📁 Dataset explorer")
    cfg = get_system_config()
    ds_key = (cfg or {}).get("use_dataset") or "kaggle_temp"
    ds = ((cfg or {}).get("datasets") or {}).get(ds_key) or {}
    rel = ds.get("path")
    label_col = ds.get("label_column", "label")
    if not rel:
        st.warning("No dataset path in config.")
        return
    csv_path = Path(rel) if Path(rel).is_absolute() else PROJECT_ROOT / rel
    if not csv_path.is_file():
        st.error(f"File not found: {csv_path}")
        return
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        return
    st.success(f"**{ds_key}** — `{csv_path}` ({len(df):,} rows)")
    st.dataframe(df.head(15), use_container_width=True, height=320)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        pick = st.selectbox("Feature column (distribution)", num_cols[: min(40, len(num_cols))])
        fig = px.histogram(df, x=pick, nbins=40, template="plotly_white")
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    if label_col in df.columns:
        vc = df[label_col].value_counts()
        fig2 = px.bar(x=vc.index.astype(str), y=vc.values, template="plotly_white")
        fig2.update_layout(height=280, xaxis_title=label_col, yaxis_title="count")
        st.plotly_chart(fig2, use_container_width=True)


def build_session_report(state: Dict[str, Any]) -> Dict[str, Any]:
    log = state.get("log", [])
    return {
        "exported_at": datetime.now().isoformat(),
        "timestamps": [_extract_timestamp(x) for x in log],
        "emotions": [x.get("emotion") for x in log],
        "commands": [x.get("command") for x in log],
        "confidence": [x.get("confidence") for x in log],
        "raw_log_tail": log[-200:],
    }


def _extract_timestamp(log: Dict[str, Any]) -> str:
    return str(log.get("timestamp") or log.get("time") or "")


def _recent_emotion_action_rows(state: Dict[str, Any], limit: int = 30) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for log in reversed(state.get("log", [])):
        emotion = log.get("emotion")
        command = log.get("command")
        if not emotion and not command:
            continue
        ts = _extract_timestamp(log)
        iot_result = log.get("iot_result") or {}
        rows.append({
            "timestamp": ts,
            "type": log.get("type", "unknown"),
            "emotion": emotion or "—",
            "action": command or "—",
            "ok": iot_result.get("ok"),
            "transport": iot_result.get("transport"),
            "status_code": iot_result.get("status_code"),
            "error": iot_result.get("error"),
            "event": log.get("event"),
        })
        if len(rows) >= limit:
            break

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def _get_iot_health(state: Dict[str, Any]) -> Tuple[str, str]:
    result = state.get("iot_last_result") or {}
    if not result:
        return "UNKNOWN", COLORS["warning"]
    if bool(result.get("ok", False)):
        return "ONLINE", COLORS["success"]
    return "ERROR", COLORS["error"]

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# REAL VISUALIZATION FUNCTIONS
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

def create_realtime_metrics(state: Dict) -> go.Figure:
    """Create real-time metrics visualization from actual state"""
    
    fig = go.Figure()
    
    # Check if we have any log data
    logs = state.get("log", [])
    if len(logs) > 1:
        # Count events by type for the last 24 hours
        now = datetime.now()
        recent_logs = []
        
        for log in logs[-100:]:  # Check last 100 logs
            timestamp = log.get("timestamp")
            if timestamp:
                try:
                    log_time = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    if (now - log_time).total_seconds() < 86400:  # 24 hours
                        recent_logs.append(log)
                except:
                    continue
        
        if recent_logs:
            # Count by type
            type_counts = {}
            for log in recent_logs:
                log_type = log.get("type", "unknown")
                type_counts[log_type] = type_counts.get(log_type, 0) + 1
            
            if type_counts:
                fig.add_trace(go.Bar(
                    x=list(type_counts.keys()),
                    y=list(type_counts.values()),
                    marker_color=COLORS['primary'],
                    text=list(type_counts.values()),
                    textposition='auto',
                ))
    
    fig.update_layout(
        title="Recent System Activity",
        xaxis_title="Event Type",
        yaxis_title="Count",
        template="plotly_white",
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False
    )
    
    return fig

def create_emotion_timeline(state: Dict) -> go.Figure:
    """Create emotion detection timeline from actual logs"""
    
    fig = go.Figure()
    
    logs = state.get("log", [])
    emotion_events = []
    
    for log in logs[-50:]:  # Last 50 logs
        if "emotion" in log and log["emotion"]:
            emotion_events.append(log)
    
    if emotion_events:
        # Process events
        emotions = []
        timestamps = []
        
        for event in emotion_events:
            emotion = event["emotion"].lower()
            timestamp = event.get("timestamp", "")
            
            emotions.append(emotion)
            timestamps.append(timestamp)
        
        # Create scatter plot
        color_map = {
            "positive": COLORS['success'],
            "neutral": COLORS['gray'],
            "negative": COLORS['error']
        }
        
        for emotion_type, color in color_map.items():
            indices = [i for i, e in enumerate(emotions) if e == emotion_type]
            if indices:
                fig.add_trace(go.Scatter(
                    x=[timestamps[i] for i in indices],
                    y=[emotion_type.title()] * len(indices),
                    mode='markers',
                    name=emotion_type.title(),
                    marker=dict(color=color, size=10),
                    hovertemplate='Time: %{x}<br>Emotion: %{y}<extra></extra>'
                ))
    
    fig.update_layout(
        title="Recent Emotion Detection",
        xaxis_title="Time",
        yaxis_title="Emotion",
        template="plotly_white",
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=True if emotion_events else False
    )
    
    return fig

def create_model_performance_chart(metrics: Dict) -> go.Figure:
    """Create model performance chart from real metrics"""
    
    fig = go.Figure()
    
    # Extract relevant metrics
    metric_data = []
    for key in ['accuracy', 'precision', 'recall', 'f1_score', 'f1']:
        if key in metrics:
            value = metrics[key]
            if isinstance(value, (int, float)):
                metric_data.append({
                    "metric": key.replace('_', ' ').title(),
                    "value": value
                })
    
    if metric_data:
        values = [m["value"] for m in metric_data]
        names = [m["metric"] for m in metric_data]
        
        fig.add_trace(go.Bar(
            x=names,
            y=values,
            marker_color=COLORS['primary'],
            text=[f'{v:.1%}' if v < 1 else f'{v:.1f}' for v in values],
            textposition='auto',
        ))
    
    fig.update_layout(
        title="Model Performance",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False
    )
    
    return fig

def create_dataset_overview(df: pd.DataFrame) -> go.Figure:
    """Create dataset overview visualization"""
    
    fig = go.Figure()
    
    if df is not None and not df.empty:
        # Show basic distribution if emotion column exists
        if 'emotion' in df.columns:
            emotion_counts = df['emotion'].value_counts()
            
            fig.add_trace(go.Pie(
                labels=emotion_counts.index,
                values=emotion_counts.values,
                hole=0.4,
                marker_colors=[COLORS['success'], COLORS['error'], COLORS['gray']],
                textinfo='label+percent',
                insidetextorientation='radial'
            ))
    
    fig.update_layout(
        title="Dataset Distribution",
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=True
    )
    
    return fig

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# UI COMPONENTS - Professional
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

def render_premium_header(state: Dict):
    """Render premium dashboard header"""
    
    last_update = state.get("last_update_time", "Never")
    if last_update and last_update != "Never":
        try:
            update_time = datetime.fromisoformat(last_update.replace('Z', '+00:00'))
            time_diff = datetime.now() - update_time
            if time_diff.total_seconds() < 60:
                last_update = "Just now"
            elif time_diff.total_seconds() < 3600:
                last_update = f"{int(time_diff.total_seconds() / 60)}m ago"
            else:
                last_update = update_time.strftime("%H:%M:%S")
        except:
            pass
    
    st.markdown(f"""
    <div class="premium-header">
        <div class="header-content">
            <div class="logo-container">
                <div class="logo">🧠</div>
                <div class="title-section">
                    <h1>Emotion-Aware BCI Dashboard</h1>
                    <div class="subtitle">Real-time Neural Interface Monitoring</div>
                </div>
            </div>
            
            <div class="status-badges">
                <span class="status-indicator {'status-active' if state.get('automation_enabled') else 'status-inactive'}">
                    {'●' if state.get('automation_enabled') else '○'} 
                    {'Auto' if state.get('automation_enabled') else 'Manual'}
                </span>
                <span class="status-indicator status-pending">
                    ⏱️ {last_update}
                </span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_metric_card_component(icon: str, title: str, value: Any, change: Optional[str] = None, 
                               subtitle: str = "", color: str = "primary"):
    """Render a premium metric card"""
    
    colors = {
        "primary": COLORS['primary'],
        "success": COLORS['success'],
        "warning": COLORS['warning'],
        "error": COLORS['error']
    }
    
    gradient = f"linear-gradient(135deg, {colors.get(color, COLORS['primary'])}, {colors.get(color, COLORS['primary'])}80)"
    
    st.markdown(f"""
    <div class="premium-card">
        <div class="card-header">
            <div class="card-title">{title}</div>
            <div class="card-icon" style="background: {gradient}">{icon}</div>
        </div>
        
        <div class="metric-value">{value}</div>
        
        {f'<div class="metric-label">{subtitle}</div>' if subtitle else ''}
        
        {f'''
        <div class="metric-change {'change-positive' if change and '+' in change else 'change-negative' if change and '-' in change else ''}">
            {change}
        </div>
        ''' if change else ''}
    </div>
    """, unsafe_allow_html=True)

def render_emotion_display(emotion: Optional[str]):
    """Render emotion display component"""
    
    if not emotion:
        return "<div style='color: #6B7280; font-style: italic;'>No emotion detected</div>"
    
    emotion_lower = emotion.lower()
    emoji_map = {
        "positive": "😊",
        "negative": "😠",
        "neutral": "😐"
    }
    
    emoji = emoji_map.get(emotion_lower, "❓")
    css_class = f"emotion-tag emotion-{emotion_lower}"
    
    return f"""
    <div class="{css_class}">
        {emoji} {emotion.title()}
    </div>
    """

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# MAIN TABS - Professional Layout
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

def render_dashboard_tab(state: Dict):
    """Render main dashboard tab"""
    
    # Auto-refresh
    st_autorefresh(interval=3000, key="dashboard_refresh")
    
    # Key Metrics Row
    st.markdown("### 📊 System Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        render_metric_card_component(
            icon="⚡",
            title="Automation",
            value="ON" if state.get("automation_enabled") else "OFF",
            subtitle="System Mode",
            color="success" if state.get("automation_enabled") else "error"
        )
    
    with col2:
        emotion = state.get("last_emotion", "N/A")
        render_metric_card_component(
            icon="😊",
            title="Current Emotion",
            value=emotion.title() if emotion and emotion != "N/A" else "—",
            subtitle="Last detected",
            color="success" if emotion == "positive" else "error" if emotion == "negative" else "warning"
        )
    
    with col3:
        command = state.get("last_command", "None")
        render_metric_card_component(
            icon="🚀",
            title="Last Command",
            value=command,
            subtitle="To device"
        )
    
    with col4:
        log_count = len(state.get("log", []))
        render_metric_card_component(
            icon="📊",
            title="Events",
            value=f"{log_count:,}",
            subtitle="Total logged"
        )
    
    st.markdown("---")
    
    # Visualization Row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📈 Real-time Activity")
        fig = create_realtime_metrics(state)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### 😊 Emotion Timeline")
        fig = create_emotion_timeline(state)
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent Events
    st.markdown("#### 📋 Recent Events")
    
    logs = state.get("log", [])[-10:]  # Last 10 events
    if logs:
        for log in reversed(logs):
            timestamp = log.get("timestamp", "")
            event_type = log.get("type", "system")
            
            # Format display
            col1, col2 = st.columns([3, 1])
            with col1:
                if "emotion" in log:
                    st.markdown(f"**Emotion detected:** {log['emotion'].title()}")
                elif "command" in log:
                    st.markdown(f"**Command sent:** `{log['command']}`")
                elif "event" in log:
                    st.markdown(f"**System:** {log['event']}")
            
            with col2:
                if timestamp:
                    try:
                        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                        st.caption(dt.strftime("%H:%M:%S"))
                    except:
                        st.caption(timestamp[:19])
            
            st.divider()
    else:
        st.info("No recent events to display")

def render_control_tab(state: Dict):
    """Render control panel tab"""
    
    st.markdown("### 🎮 Device Control Panel")
    
    # Automation Control
    col1, col2 = st.columns([3, 1])
    
    with col1:
        current_auto = state.get("automation_enabled", False)
        if current_auto:
            if st.button("⏸️ Stop Automation", type="secondary", use_container_width=True):
                new_state = load_runtime_state()
                new_state["automation_enabled"] = False
                new_state["last_update_time"] = datetime.now().isoformat()
                save_runtime_state(new_state)
                st.success("Automation stopped!")
                time.sleep(0.5)
                st.rerun()
        else:
            if st.button("▶️ Start Automation", type="primary", use_container_width=True):
                new_state = load_runtime_state()
                new_state["automation_enabled"] = True
                new_state["last_update_time"] = datetime.now().isoformat()
                save_runtime_state(new_state)
                st.success("Automation started!")
                time.sleep(0.5)
                st.rerun()
    
    with col2:
        if st.button("🔄 Reset", use_container_width=True):
            new_state = load_runtime_state()
            new_state["last_command"] = "RESET"
            new_state["last_update_time"] = datetime.now().isoformat()
            new_state["log"].append({
                "timestamp": new_state["last_update_time"],
                "type": "system",
                "event": "System reset requested"
            })
            save_runtime_state(new_state)
            st.warning("Reset requested!")
            time.sleep(0.5)
            st.rerun()
    
    st.markdown("---")
    st.markdown("#### ⚡ Automation tuning (Phase-2)")
    st.caption(
        "Confidence threshold and delay are read by `AutomationController` from runtime state. "
        "Commands send only if **confidence ≥ threshold**."
    )
    ct = float(state.get("confidence_threshold") or 0.0)
    cd = float(state.get("command_delay_seconds") or 0.0)
    nc1, nc2 = st.columns(2)
    with nc1:
        new_thresh = st.slider(
            "Confidence threshold",
            min_value=0.0,
            max_value=1.0,
            value=ct,
            step=0.05,
            key="dash_confidence_threshold",
            help="IoT / automation commands are skipped below this score.",
        )
    with nc2:
        new_delay = st.slider(
            "Command delay (s)",
            min_value=0.0,
            max_value=2.0,
            value=min(cd, 2.0),
            step=0.05,
            key="dash_command_delay",
            help="Wait before sending each command (capped at 2s server-side).",
        )
    if new_thresh != ct or new_delay != cd:
        patch_runtime_state(
            {
                "confidence_threshold": float(new_thresh),
                "command_delay_seconds": float(new_delay),
            }
        )

    st.markdown("---")
    
    # Device Commands
    st.markdown("#### 🤖 Prosthetic Commands")
    
    commands = [
        ("👋", "HAND_OPEN", "Open hand/gripper"),
        ("✊", "HAND_CLOSE", "Close hand/gripper"),
        ("✋", "HAND_STOP", "Stop movement"),
        ("⬆️", "WRIST_UP", "Rotate wrist up"),
        ("⬇️", "WRIST_DOWN", "Rotate wrist down"),
        ("👆", "POINT", "Point index finger"),
    ]
    
    # Create command grid
    cols = st.columns(3)
    for idx, (emoji, cmd, desc) in enumerate(commands):
        with cols[idx % 3]:
            if st.button(
                f"{emoji} {cmd}",
                key=f"cmd_{cmd}",
                help=desc,
                use_container_width=True
            ):
                new_state = load_runtime_state()
                new_state["last_command"] = cmd
                new_state["last_update_time"] = datetime.now().isoformat()
                new_state["log"].append({
                    "timestamp": new_state["last_update_time"],
                    "type": "manual",
                    "command": cmd,
                    "description": desc
                })
                save_runtime_state(new_state)
                st.success(f"Command '{cmd}' sent!")
                time.sleep(0.3)
                st.rerun()
    
    st.markdown("---")
    
    # Custom Command
    st.markdown("#### ⚙️ Custom Command")
    
    custom_col1, custom_col2 = st.columns([3, 1])
    with custom_col1:
        custom_cmd = st.text_input(
            "Enter command:",
            placeholder="e.g., GRIP_LIGHT, ELBOW_FLEX",
            label_visibility="collapsed"
        )
    with custom_col2:
        if st.button("Send", use_container_width=True, disabled=not custom_cmd):
            new_state = load_runtime_state()
            new_state["last_command"] = custom_cmd
            new_state["last_update_time"] = datetime.now().isoformat()
            new_state["log"].append({
                "timestamp": new_state["last_update_time"],
                "type": "custom",
                "command": custom_cmd,
                "description": "Custom command"
            })
            save_runtime_state(new_state)
            st.success(f"Command '{custom_cmd}' sent!")
            time.sleep(0.5)
            st.rerun()


def render_iot_controller_tab(state: Dict[str, Any]):
    """Render IoT operations monitor and emotion->action trace."""
    st_autorefresh(interval=2000, key="iot_controller_refresh")
    st.markdown("### 🤖 IoT Controller")
    st.caption("Live view of emotion detection, mapped actions, and IoT transport status.")

    status_text, _ = _get_iot_health(state)
    iot_result = state.get("iot_last_result") or {}

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card_component(
            icon="🔌",
            title="IoT Link",
            value=status_text,
            subtitle=f"Transport: {iot_result.get('transport', '—')}",
            color="success" if status_text == "ONLINE" else "error" if status_text == "ERROR" else "warning",
        )
    with col2:
        render_metric_card_component(
            icon="🧠",
            title="Last Emotion",
            value=(state.get("last_emotion") or "—").upper(),
            subtitle="Latest inference",
            color="primary",
        )
    with col3:
        render_metric_card_component(
            icon="⚙️",
            title="Mapped Action",
            value=state.get("last_command") or "—",
            subtitle="Latest device command",
            color="primary",
        )
    with col4:
        pipeline_running = bool(state.get("pipeline_running", False))
        render_metric_card_component(
            icon="🏃",
            title="Pipeline",
            value="RUNNING" if pipeline_running else "IDLE",
            subtitle="Runtime status",
            color="success" if pipeline_running else "warning",
        )

    st.markdown("---")

    last_error = iot_result.get("error")
    if status_text == "ERROR" and last_error:
        st.error(f"IoT transport error: {last_error}")
    elif status_text == "ONLINE":
        status_code = iot_result.get("status_code")
        st.success(f"IoT transport healthy (status={status_code})")
    else:
        st.info("Waiting for first IoT command result.")

    # Emotion -> Action timeline table
    st.markdown("#### 📡 Emotion → Action Live Trace")
    df_trace = _recent_emotion_action_rows(state, limit=40)
    if df_trace.empty:
        st.info("No emotion/action events yet. Start pipeline automation to populate this view.")
    else:
        display_df = df_trace.copy()
        display_df["time"] = display_df["timestamp"].dt.strftime("%H:%M:%S")
        cols = ["time", "type", "emotion", "action", "ok", "transport", "status_code", "error", "event"]
        st.dataframe(display_df[cols], use_container_width=True, hide_index=True)

        # Command count analytics
        st.markdown("#### 📊 Action Distribution")
        cmd_counts = (
            display_df[display_df["action"] != "—"]["action"]
            .value_counts()
            .head(8)
        )
        if not cmd_counts.empty:
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=cmd_counts.index.tolist(),
                        y=cmd_counts.values.tolist(),
                        marker_color=COLORS["primary"],
                        text=cmd_counts.values.tolist(),
                        textposition="auto",
                    )
                ]
            )
            fig.update_layout(
                template="plotly_white",
                height=280,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Action",
                yaxis_title="Count",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 🧩 Active Mapping")
    cfg = get_system_config()
    mapping = (((cfg or {}).get("phase2") or {}).get("emotion_to_command") or {})
    if mapping:
        st.json(mapping)
    else:
        st.warning("No `phase2.emotion_to_command` mapping found in config.")

def render_analytics_tab():
    """Render analytics tab with real data"""
    
    st.markdown("### 📊 Performance Analytics")
    
    # Load real data
    metrics = load_model_metrics()
    emotion_data = load_emotion_dataset()
    experiments = load_experiment_history()
    
    # Metrics Display
    if metrics:
        st.markdown("#### 🎯 Model Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        metric_display = [
            ("Accuracy", "accuracy", COLORS['primary']),
            ("Precision", "precision", COLORS['secondary']),
            ("Recall", "recall", COLORS['success']),
            ("F1 Score", "f1_score", COLORS['warning']),
        ]
        
        for (title, key, color), col in zip(metric_display, [col1, col2, col3, col4]):
            with col:
                value = metrics.get(key, 0)
                if isinstance(value, (int, float)):
                    display_value = f"{value:.1%}"
                else:
                    display_value = str(value)
                
                render_metric_card_component(
                    icon="📈",
                    title=title,
                    value=display_value,
                    color="primary"
                )
        
        # Performance Chart
        fig = create_model_performance_chart(metrics)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No model metrics found. Run training/evaluation to generate metrics.")
    
    st.markdown("---")
    
    # Dataset Analytics
    if emotion_data is not None:
        st.markdown("#### 📁 Dataset Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Dataset stats
            stats_html = f"""
            <div class="premium-card">
                <div class="card-header">
                    <div class="card-title">Dataset Summary</div>
                    <div class="card-icon">📊</div>
                </div>
                
                <div style="margin: 1rem 0;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem;">
                        <span style="color: {COLORS['gray']};">Samples:</span>
                        <span style="font-weight: 600;">{len(emotion_data):,}</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem;">
                        <span style="color: {COLORS['gray']};">Features:</span>
                        <span style="font-weight: 600;">{emotion_data.shape[1]}</span>
                    </div>
                    {'<div style="display: flex; justify-content: space-between;"><span style="color: #6B7280;">Classes:</span><span style="font-weight: 600;">' + str(emotion_data["emotion"].nunique()) + '</span></div>' if 'emotion' in emotion_data.columns else ''}
                </div>
            </div>
            """
            st.markdown(stats_html, unsafe_allow_html=True)
        
        with col2:
            # Dataset distribution
            fig = create_dataset_overview(emotion_data)
            st.plotly_chart(fig, use_container_width=True)
        
        # Data preview
        with st.expander("View Dataset Sample", expanded=False):
            st.dataframe(emotion_data.head(), use_container_width=True)
    
    # Experiment History
    if experiments:
        st.markdown("#### 📋 Experiment History")
        
        for exp in experiments[:5]:  # Show 5 most recent
            timestamp = exp.get("timestamp", "")
            exp_type = exp.get("experiment_type", "Unknown")
            
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{exp_type}**")
                if timestamp:
                    st.caption(f"Run at: {timestamp[:19]}")
            
            with col2:
                accuracy = exp.get("accuracy", exp.get("metrics", {}).get("accuracy", "N/A"))
                if isinstance(accuracy, (int, float)):
                    st.metric(label="Accuracy", value=f"{accuracy:.1%}")
            
            st.divider()

def render_logs_tab(state: Dict):
    """Render system logs tab"""
    
    st.markdown("### 📋 System Event Log")
    
    logs = state.get("log", [])
    
    if logs:
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        
        stats = [
            ("Total", len(logs)),
            ("Last 24h", len([l for l in logs if "timestamp" in l and 
                             (datetime.now() - datetime.fromisoformat(l["timestamp"].replace('Z', '+00:00'))).days < 1])),
            ("Emotions", len([l for l in logs if "emotion" in l])),
            ("Commands", len([l for l in logs if "command" in l])),
        ]
        
        for (label, value), col in zip(stats, [col1, col2, col3, col4]):
            with col:
                render_metric_card_component(
                    icon="📈",
                    title=label,
                    value=value,
                    color="primary"
                )
        
        # Log filter
        col1, col2 = st.columns([2, 1])
        with col1:
            filter_type = st.selectbox(
                "Filter by type:",
                ["All", "system", "manual", "custom", "emotion"]
            )
        
        with col2:
            if st.button("Clear All Logs", type="secondary", use_container_width=True):
                new_state = load_runtime_state()
                new_state["log"] = []
                save_runtime_state(new_state)
                st.success("Logs cleared!")
                time.sleep(0.5)
                st.rerun()
        
        # Filter logs
        if filter_type != "All":
            filtered_logs = [log for log in logs if log.get("type") == filter_type]
        else:
            filtered_logs = logs
        
        # Display logs
        if filtered_logs:
            df_logs = pd.DataFrame(filtered_logs[-100:])  # Last 100
            
            # Format for display
            display_df = df_logs.copy()
            if 'timestamp' in display_df.columns:
                display_df['timestamp'] = pd.to_datetime(display_df['timestamp'], errors='coerce')
                display_df['time'] = display_df['timestamp'].dt.strftime("%H:%M:%S")
                display_df['date'] = display_df['timestamp'].dt.strftime("%Y-%m-%d")
            
            # Select columns to show
            cols_to_show = ['date', 'time']
            for col in ['type', 'event', 'emotion', 'command']:
                if col in display_df.columns:
                    cols_to_show.append(col)
            
            st.dataframe(
                display_df[cols_to_show],
                use_container_width=True,
                hide_index=True
            )
            
            # Export
            csv = df_logs.to_csv(index=False)
            st.download_button(
                label="📥 Export Logs (CSV)",
                data=csv,
                file_name=f"bci_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info(f"No logs found for filter: {filter_type}")
    
    else:
        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">📄</div>
            <h3 style="margin: 0 0 0.5rem 0;">No Events Logged Yet</h3>
            <p style="color: #6B7280;">Start the system to begin collecting logs</p>
        </div>
        """, unsafe_allow_html=True)

def render_settings_tab():
    """Render settings tab"""
    
    st.markdown("### ⚙️ System Settings")
    
    # System Information
    col1, col2 = st.columns(2)
    
    with col1:
        config = get_system_config()
        st.markdown("#### Configuration")
        
        if config:
            with st.expander("View Current Config", expanded=False):
                st.json(config)
        else:
            st.info("No configuration file found")
    
    with col2:
        st.markdown("#### System Info")
        
        info_card = f"""
        <div class="premium-card">
            <div style="margin: 1rem 0;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem;">
                    <span style="color: {COLORS['gray']};">Dashboard:</span>
                    <span style="font-weight: 600;">Premium v2.0</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem;">
                    <span style="color: {COLORS['gray']};">Python:</span>
                    <span style="font-weight: 600;">{sys.version.split()[0]}</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.75rem;">
                    <span style="color: {COLORS['gray']};">Streamlit:</span>
                    <span style="font-weight: 600;">{st.__version__}</span>
                </div>
            </div>
        </div>
        """
        st.markdown(info_card, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Data Management
    st.markdown("#### 📁 Data Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Clear Cache & Refresh", use_container_width=True):
            st.cache_data.clear()
            st.success("Cache cleared! Refreshing...")
            time.sleep(0.5)
            st.rerun()
    
    with col2:
        if st.button("📊 Reload All Data", use_container_width=True):
            st.session_state.last_data_check = datetime.now()
            st.success("Data reloaded!")
            st.rerun()
    
    # Export Options
    st.markdown("#### 📤 Export Options")
    
    state = load_runtime_state()
    if state:
        # Export current state
        state_json = json.dumps(state, indent=2)
        st.download_button(
            label="💾 Export Runtime State",
            data=state_json,
            file_name=f"runtime_state_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )

# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False
# MAIN APPLICATION
# Import Phase-2 inference API (module-level predict function\ntry:\n    from src.pipeline.run_pipeline import phase2_predict\n    _PHASE2_PREDICT_AVAILABLE = True\nexcept Exception as e:\n    phase2_predict = None\n    _PHASE2_PREDICT_AVAILABLE = False

def main():
    """Main application"""
    
    # Page config
    st.set_page_config(
        page_title="Emotion-Aware BCI | Premium Dashboard",
        layout="wide",
        page_icon="🧠",
        initial_sidebar_state="collapsed",
        menu_items={
            'About': """
            # Emotion-Aware BCI Dashboard
            
            Premium professional interface for monitoring and controlling 
            the Emotion-Aware Brain-Computer Interface system.
            
            Version: 2.0 | Premium Edition
            """
        }
    )
    
    # Apply premium styling
    apply_premium_styling()

    render_demo_mode_selector()

    # Load current state (read-through each run for live monitoring)
    state = load_runtime_state()
    
    # Render header
    render_premium_header(state)
    
    # Main container
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    
    # Create premium tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
        "🧠 Dashboard",
        "🔬 Pipeline & XAI",
        "🎛️ Control",
        "🤖 IoT Controller",
        "🎭 Session analytics",
        "📊 Research metrics",
        "📁 Dataset explorer",
        "📋 Logs",
        "⚙️ Settings",
    ])
    
    with tab1:
        render_dashboard_tab(state)
    with tab2:
        render_pipeline_flow_tab(state)
        rep = build_session_report(state)
        st.download_button(
            label="📥 Download session report (JSON)",
            data=json.dumps(rep, indent=2, default=str),
            file_name=f"bci_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with tab3:
        render_control_tab(state)
    with tab4:
        render_iot_controller_tab(state)
    with tab5:
        render_session_analytics_tab(state)
    with tab6:
        render_analytics_tab()
    with tab7:
        render_dataset_explorer_tab()
    with tab8:
        render_logs_tab(state)
    with tab9:
        render_settings_tab()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Premium footer
    st.markdown(f"""
    <div class="premium-footer">
        <div style="max-width: 800px; margin: 0 auto;">
            <p style="margin-bottom: 0.5rem; font-weight: 500;">
                Emotion-Aware BCI Research Dashboard • Premium Edition
            </p>
            <p style="color: {COLORS['gray_light']}; font-size: 0.75rem;">
                Connected to real project data • Auto-refresh enabled • {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()




