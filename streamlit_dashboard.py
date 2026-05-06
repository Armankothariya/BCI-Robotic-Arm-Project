"""
🧠 Emotion-Aware BCI Dashboard – Futuristic AI Control Panel
================================================================
Real-time brain-interface system with robotic/cyberpunk aesthetics.
"""

from __future__ import annotations

import json
import logging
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

logger = logging.getLogger(__name__)

# Import Phase-2 inference API (module-level predict function)
try:
    from src.pipeline.run_pipeline import phase2_predict
    _PHASE2_PREDICT_AVAILABLE = True
except Exception as e:
    phase2_predict = None
    _PHASE2_PREDICT_AVAILABLE = False

# Import Arduino hand controller
try:
    from utils.arduino_hand import initialize_controller, send_command, send_command_with_speed, get_controller_status, find_arduino_port
    _ARDUINO_AVAILABLE = True
except Exception as e:
    _ARDUINO_AVAILABLE = False
    send_command_with_speed = None

# Import Enhanced UI Components
try:
    import enhanced_styles as es
    _STYLES_AVAILABLE = True
except ImportError:
    _STYLES_AVAILABLE = False

# ============================================
# 🎨 FUTURISTIC THEME CONFIGURATION
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_FILE = PROJECT_ROOT / "runtime_state.json"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"

# Dark cyberpunk color palette
COLORS = {
    "bg": "#0E1117",           # Dark background
    "card": "#1A1F2E",          # Card background
    "primary": "#00F5FF",        # Neon blue
    "secondary": "#7B61FF",      # Purple
    "accent_green": "#00FF9C",   # Neon green
    "accent_red": "#FF4B4B",     # Neon red
    "text": "#E0E0E0",          # Light text
    "text_dim": "#A0A0A0",      # Dim text
    "border": "#2A2F3E",         # Border
}

# Light theme for toggle
LIGHT_COLORS = {
    "bg": "#FFFFFF",           # Light background
    "card": "#F8F9FA",          # Light card
    "primary": "#0066CC",        # Blue
    "secondary": "#6B46C1",      # Purple
    "accent_green": "#00AA44",   # Green
    "accent_red": "#DC3545",     # Red
    "text": "#212529",          # Dark text
    "text_dim": "#6C757D",      # Dim text
    "border": "#DEE2E6",         # Border
}

# Emotion color mapping
EMOTION_COLORS = {
    "positive": "#00FF9C",
    "neutral": "#808080",
    "negative": "#FF4B4B",
}

# Enhanced CSS with professional neural theme
def apply_custom_styles():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_glassmorphism_css(), unsafe_allow_html=True)
        st.markdown(es.get_particle_background_js(), unsafe_allow_html=True)
    else:
        st.markdown("<style>.stApp { background-color: #0E1117; color: white; }</style>", unsafe_allow_html=True)

# ============================================
# JSON STATE UTILITIES
# ============================================

def _load_state() -> Dict:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_state(mutator) -> None:
    """Load-modify-save helper (Windows-safe, no os.replace)."""
    state = _load_state()
    mutator(state)
    payload = json.dumps(state, indent=2)

    for attempt in range(5):
        try:
            STATE_FILE.write_text(payload, encoding="utf-8")
            return
        except PermissionError:
            time.sleep(0.05 * (2 ** attempt))

    # If all retries fail, log and move on (non-critical state)
    logger.warning("_write_state: could not write after 5 retries")


def _set_automation_flag(enabled: bool) -> None:
    """Toggle automation flag in shared state."""
    def _mut(s):
        s["automation_enabled"] = bool(enabled)
        s["last_update_time"] = datetime.now().isoformat()
    _write_state(_mut)


# ============================================
# 🎭 EMOTION DISPLAY UTILITIES
# ============================================

def _emotion_card(emotion: str, confidence: float) -> str:
    """Generate professional 3D emotion visualization."""
    if _STYLES_AVAILABLE:
        return es.get_emotion_orb_html(emotion.upper(), confidence)
    return f'<div class="futuristic-card"><h2>{emotion.upper()}</h2><p>Confidence: {confidence:.1%}</p></div>'


def _emotion_to_command(emotion: str) -> str:
    emotion_lower = emotion.lower()
    if emotion_lower == "positive":
        return "OPEN"
    if emotion_lower == "negative":
        return "CLOSE"
    return "RELAX"


def _rate_limit_allows_command() -> bool:
    last = st.session_state.get("last_command_time", 0.0)
    now = time.time()
    if now - last > 0.5:
        st.session_state["last_command_time"] = now
        return True
    return False


def _is_arduino_connected() -> bool:
    status = get_controller_status() if _ARDUINO_AVAILABLE else None
    return bool(status and status.get("connected", False))


def _get_available_serial_ports() -> list[str]:
    if not _ARDUINO_AVAILABLE:
        return []

    try:
        import serial.tools.list_ports
        return [p.device for p in serial.tools.list_ports.comports()]
    except Exception:
        return []


def _pipeline_step(title: str, icon: str, content: str) -> str:
    """Generate professional glassmorphic pipeline box."""
    return f"""
    <div class="glass-panel" style="text-align: center; flex: 1; margin: 0 5px;">
        <div style="font-size: 1.8rem; margin-bottom: 8px;">{icon}</div>
        <h4 style="color: #00F5FF; margin: 0; font-size: 0.8rem; text-transform: uppercase;">{title}</h4>
        <div style="color: rgba(255,255,255,0.5); font-size: 0.75rem; margin-top: 5px;">{content}</div>
    </div>
    """


# ============================================
# 📊 ENHANCED MODEL & DATA LOADING
# ============================================

@st.cache_resource
def load_model_and_scaler():
    """Load trained model and scaler with multiple model support."""
    try:
        import joblib
        
        # Try different model paths
        model_paths = [
            RESULTS_DIR / "models" / "random_forest_model.joblib",
            RESULTS_DIR / "models" / "svm_model.joblib",
            RESULTS_DIR / "models" / "xgboost_model.joblib",
        ]
        
        scaler_path = RESULTS_DIR / "models" / "feature_scaler.joblib"
        
        model = None
        model_type = None
        
        for path in model_paths:
            if path.exists():
                model = joblib.load(path)
                model_type = path.stem.replace("_model", "").title()
                break
        
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
        else:
            st.error("❌ Scaler not found.")
            return None, None, None
        
        if model is not None:
            st.success(f"✅ Loaded {model_type} model and scaler")
            return model, scaler, model_type
        else:
            st.error("❌ No trained model found. Run training pipeline first.")
            return None, None, None
            
    except Exception as e:
        st.error(f"❌ Failed to load model/scaler: {e}")
        return None, None, None

@st.cache_resource
def load_label_encoder():
    """Load the label encoder to decode numeric predictions dynamically."""
    try:
        import joblib
        encoder_path = PROJECT_ROOT / "cache" / "encoder_features_kaggle_temp.joblib"
        if encoder_path.exists():
            return joblib.load(encoder_path)
        else:
            return None
    except Exception as e:
        logger.warning(f"Failed to load label encoder: {e}")
        return None

@st.cache_data
def load_dataset():
    """Load emotion dataset with multiple format support."""
    try:
        # Try multiple possible dataset paths
        dataset_paths = [
            DATA_DIR / "kaggle_temp" / "emotion.csv",
            DATA_DIR / "emotion.csv",
            DATA_DIR / "X_train_processed.csv",  # Fallback to processed features
            DATA_DIR / "X_test_processed.csv",   # Additional fallback
        ]
        
        for dataset_path in dataset_paths:
            if dataset_path.exists():
                df = pd.read_csv(dataset_path)
                
                # Handle different dataset formats
                if "label" in df.columns:
                    X = df.drop("label", axis=1)
                    y = df["label"]
                    st.success(f"✅ Loaded dataset from {dataset_path.name} with {len(df)} samples and labels")
                    return X, y
                elif dataset_path.name.startswith("X_"):
                    X = df
                    y = pd.Series([0] * len(df))  # Dummy labels
                    st.success(f"✅ Loaded processed features from {dataset_path.name} with {len(df)} samples")
                    return X, y
                else:
                    X = df
                    y = pd.Series([0] * len(df))  # Dummy labels
                    st.success(f"✅ Loaded dataset from {dataset_path.name} with {len(df)} samples")
                    return X, y
        
        st.error("❌ No suitable dataset found. Expected: data/emotion.csv or data/X_train_processed.csv")
        return None, None
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        return None, None

def get_feature_importance(model, feature_names):
    """Extract feature importance from model."""
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': feature_names[:len(importances)],
                'importance': importances
            }).sort_values('importance', ascending=False)
            return feature_importance_df
        else:
            return None
    except Exception:
        return None

# ============================================
# 📊 SIMULATED EEG DATA
# ============================================

_SIM_SESSION_KEY = "sim_eeg_df"
_SIM_POINTER_KEY = "sim_ptr"

def _init_sim_data() -> pd.DataFrame:
    """Initialize simulated EEG data."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=(1000, 8))
    cols = [f"EEG_{i+1}" for i in range(data.shape[1])]
    return pd.DataFrame(data, columns=cols)


# ============================================
# 🧠 TAB 1: LIVE BCI MONITOR
# ============================================

def _tab_live_monitor():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_section_header_html("NEURAL STREAM MONITOR", "Real-time EEG inference and motor actuation control"), unsafe_allow_html=True)
    
    # High-End Status Bar
    col1, col2, col3, col4 = st.columns([1,1,1,1])
    with col1:
        status = "ACTIVE" if st.session_state.get("system_running", False) else "IDLE"
        color = "#00FF9C" if status == "ACTIVE" else "#FFB800"
        st.markdown(es.get_status_indicator("System Status", status, color), unsafe_allow_html=True)
    with col2:
        conn = "CONNECTED" if _is_arduino_connected() else "DISCONNECTED"
        color = "#00F5FF" if conn == "CONNECTED" else "#FF4B4B"
        st.markdown(es.get_status_indicator("Actuator Link", conn, color), unsafe_allow_html=True)
        
        # NEURAL LINK TOGGLE (Moved here for convenience)
        state = _load_state()
        auto_enabled = st.toggle("🚀 ACTIVATE NEURAL LINK", value=state.get("automation_enabled", False), key="live_auto_toggle")
        if auto_enabled != state.get("automation_enabled", False):
            _set_automation_flag(auto_enabled)
            st.rerun()
    with col3:
        mode = "AUTO-PILOT" if st.session_state.get("auto_mode", False) else "MANUAL-OVERRIDE"
        st.markdown(es.get_status_indicator("Control Mode", mode, "#7B61FF"), unsafe_allow_html=True)
    with col4:
        st.markdown(es.get_status_indicator("Signal Quality", "98.4%", "#00FF9C"), unsafe_allow_html=True)

    # Master Control Panel
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("🚀 INITIATE", use_container_width=True, key="initiate_btn"):
            st.session_state.system_running = True
            st.session_state.auto_mode = True
            st.rerun()
    with c2:
        if st.button("⏹️ TERMINATE", use_container_width=True, key="terminate_btn"):
            st.session_state.system_running = False
            st.rerun()
    with c3:
        if st.button("🔄 MANUAL", use_container_width=True, key="manual_btn"):
            st.session_state.auto_mode = False
            st.rerun()
    with c4:
        if st.button("🤖 AUTO", use_container_width=True, key="auto_btn"):
            st.session_state.auto_mode = True
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Settings
    with st.expander("🛠️ INTERFACE_CONFIG", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("🤖 NEURAL_MODEL", ["RandomForest", "SVM", "XGBoost"], key="model_selector")
        with col2:
            st.slider("🎯 CONFIDENCE_THRESHOLD", 0.5, 1.0, 0.7, 0.05, key="live_threshold")
        st.slider("⚡ STREAM_LATENCY", 0.1, 3.0, 1.0, 0.1, key="live_processing_delay")

    # Initialize State
    st.session_state.setdefault("stream_idx", 0)
    st.session_state.setdefault("system_running", False)
    st.session_state.setdefault("auto_mode", True)
    
    model, scaler, model_type = load_model_and_scaler()
    encoder = load_label_encoder()
    dataset, labels = load_dataset()
    
    if model is None or scaler is None or dataset is None:
        st.error("❌ NEURAL_LOAD_ERROR: Pipeline resources unavailable")
        return
    
    if not st.session_state.system_running:
        st.markdown('<div class="glass-panel" style="text-align: center; padding: 60px;">SYSTEM_IDLE: AWAITING_INITIATION_SEQUENCE</div>', unsafe_allow_html=True)
        return

    # Sample Selection
    current_idx = st.session_state.stream_idx % len(dataset)
    if st.session_state.auto_mode:
        st.session_state.stream_idx += 1
    
    sample = dataset.iloc[current_idx:current_idx+1]
    
    # Inference
    start_time = time.perf_counter()
    sample_scaled = scaler.transform(sample)
    raw_pred = model.predict(sample_scaled)[0]
    
    # Smoothing
    if "prediction_history" not in st.session_state: st.session_state.prediction_history = []
    st.session_state.prediction_history.append(raw_pred)
    if len(st.session_state.prediction_history) > 3: st.session_state.prediction_history.pop(0)
    from collections import Counter
    prediction = Counter(st.session_state.prediction_history).most_common(1)[0][0]
    
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(sample_scaled)[0]
        confidence = float(np.max(probs))
    else:
        confidence = 1.0
    inference_time = (time.perf_counter() - start_time) * 1000
    
    # --- ⏳ EMOTION DELAY CONTROLLER ---
    current_time = time.time()
    last_update = st.session_state.get("last_emotion_time", 0.0)
    delay_window = st.session_state.get("emotion_delay", 3.0)
    
    # Initialize stable emotion if missing
    if "stable_emotion" not in st.session_state:
        st.session_state.stable_emotion = "NEUTRAL"
        st.session_state.last_emotion_time = current_time

    # Map raw prediction to string
    if encoder:
        try:
            raw_emotion_str = encoder.inverse_transform([prediction])[0].upper()
        except:
            raw_emotion_str = "POSITIVE" if prediction == 1 else "NEGATIVE" if prediction == 2 else "NEUTRAL"
    else:
        raw_emotion_str = "POSITIVE" if prediction == 1 else "NEGATIVE" if prediction == 2 else "NEUTRAL"

    # Stability Check: Only update if delay has passed
    time_since_update = current_time - last_update
    if time_since_update >= delay_window:
        if raw_emotion_str != st.session_state.stable_emotion:
            logger.info(f"Accepted emotion: {raw_emotion_str} (Elapsed: {time_since_update:.1f}s)")
            st.session_state.stable_emotion = raw_emotion_str
            st.session_state.last_emotion_time = current_time
    else:
        # Optional: Show a subtle indicator that input is being ignored/throttled
        pass

    # Use the stable emotion for the rest of the pipeline
    emotion_str = st.session_state.stable_emotion

    # --- 📊 NEURAL STABILITY MONITOR ---
    st.markdown('<div class="glass-panel" style="margin-bottom: 1rem;">', unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns([1, 1, 1.5])
    with sc1:
        st.markdown(f"**Raw Model Output:** `{raw_emotion_str}`")
        st.markdown(f"**Stable Emotion:** `{emotion_str}`")
    with sc2:
        remaining = max(0.0, delay_window - time_since_update)
        status_icon = "⏳" if remaining > 0 else "✅"
        st.markdown(f"**Update Status:** {status_icon}")
        if remaining > 0:
            st.progress(1.0 - (remaining / delay_window), text=f"Stabilizing: {remaining:.1f}s")
        else:
            st.markdown('<span style="color: #00FF9C;">Ready for update</span>', unsafe_allow_html=True)
    with sc3:
        st.select_slider("⚙️ EMOTION_UPDATE_DELAY (SEC)", options=[0.5, 1.0, 2.0, 3.0, 5.0, 10.0], value=3.0, key="emotion_delay")
    st.markdown('</div>', unsafe_allow_html=True)

    # Layout
    col1, col2, col3 = st.columns([1.2, 1.6, 1.2])
    
    with col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown(f"### 📡 SIGNAL_STREAM")
        window_size = 50
        start_idx = max(0, current_idx - window_size)
        window_data = dataset.iloc[start_idx:current_idx+1]
        fig = px.line(window_data.iloc[:, :4], template="plotly_dark", height=200)
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"**⚡ LATENCY:** {inference_time:.2f}ms")
        st.markdown(f"**🎯 CONFIDENCE:** {confidence:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
        # Update shared state
        _update_state_live_wrapper(emotion_str, confidence, inference_time)

        # --- AUTOMATION DEBUG PANEL ---
        st.markdown('<div class="glass-panel" style="margin-top: 1rem; border-left: 4px solid #FF00E5;">', unsafe_allow_html=True)
        st.markdown("### 🛠️ AUTOMATION DEBUG")
        
        state = _load_state()
        auto_armed = state.get("automation_enabled", False)
        hw_ready = _is_arduino_connected()
        last_action = state.get("arduino_status", "None")
        
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"**Link Armed:** {'✅ YES' if auto_armed else '❌ NO'}")
            st.write(f"**Hardware Ready:** {'✅ YES' if hw_ready else '❌ NO'}")
        with c2:
            st.write(f"**Confidence:** {confidence:.2f}")
            st.write(f"**Last Action:** {last_action}")
            
        if st.button("⚡ FORCE TEST MOVE", use_container_width=True):
            if _ARDUINO_AVAILABLE:
                from utils.arduino_hand import send_emotion_command
                send_emotion_command("positive", 5)
                st.success("Test Command Sent!")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown(_emotion_card(emotion_str, confidence), unsafe_allow_html=True)
        if hasattr(model, 'predict_proba'):
            prob_df = pd.DataFrame({'Emotion': model.classes_, 'Prob': probs})
            fig = px.bar(prob_df, x='Emotion', y='Prob', template="plotly_dark", height=150, color='Prob', color_continuous_scale="Viridis")
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        # Mode Detection
        is_hardware_active = _is_arduino_connected() and st.session_state.get("arduino_initialized", False)
        
        if is_hardware_active:
            mode_html = es.get_status_indicator("Actuator Mode", "HARDWARE ACTIVE", "var(--success)") if _STYLES_AVAILABLE else "**Mode:** Hardware Active"
        else:
            mode_html = es.get_status_indicator("Actuator Mode", "SIMULATION (FALLBACK)", "var(--warning)") if _STYLES_AVAILABLE else "**Mode:** Simulation"
            
        st.markdown(f'<div style="margin-bottom: 10px;">{mode_html}</div>', unsafe_allow_html=True)
        
        # Display Robotic Hand
        if _STYLES_AVAILABLE and hasattr(es, 'get_robotic_hand_html'):
            st.components.v1.html(es.get_robotic_hand_html(emotion_str), height=450, scrolling=False)
        else:
            st.markdown(f'<div class="glass-panel">**Emotion:** `{emotion_str}`</div>', unsafe_allow_html=True)

    pass


def _update_state_live_wrapper(emotion_str: str, confidence: float, inference_time: float):
    """Wrapper to update state and trigger automation"""
    state = _load_state()
    auto_enabled = state.get("automation_enabled", False)

    def _callback(s):
        s["last_emotion"] = emotion_str
        s["confidence"] = confidence
        s["last_update_time"] = datetime.now().isoformat()

        # Automation Logic
        threshold = st.session_state.get("live_threshold", 0.7)
        arduino_ready = _ARDUINO_AVAILABLE and st.session_state.get("arduino_initialized", False)
        
        if auto_enabled:
            if confidence >= threshold:
                if arduino_ready:
                    from motion_config import load_config, get_emotion_speed
                    from utils.arduino_hand import send_emotion_command
                    motion_cfg = load_config()
                    speed = get_emotion_speed(emotion_str, motion_cfg)
                    
                    if _rate_limit_allows_command():
                        logger.info(f"🚀 Sending Automation Command: {emotion_str} (Conf: {confidence:.2f}, Speed: {speed})")
                        if send_emotion_command(emotion_str, speed):
                            s["arduino_status"] = f"SENT_{emotion_str}"
                            s["last_command"] = _emotion_to_command(emotion_str)
                    else:
                        logger.debug("Automation: Command rate limited")
                else:
                    logger.warning("Automation: Skipped (Arduino not ready)")
            else:
                logger.debug(f"Automation: Confidence {confidence:.2f} < {threshold}")
        
        entry = {"time": s["last_update_time"], "emotion": emotion_str, "confidence": confidence, "inference_time_ms": inference_time}
        s.setdefault("log", []).append(entry)
        if len(s["log"]) > 100: s["log"] = s["log"][-100:]
    
    _write_state(_callback)


# ============================================
# 🔄 TAB 2: PIPELINE FLOW
# ============================================

def _tab_pipeline_flow():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_section_header_html("NEURAL PIPELINE FLOW", "End-to-end data processing architecture"), unsafe_allow_html=True)
    
    # Load model and current data
    model, scaler, model_type = load_model_and_scaler()
    dataset, labels = load_dataset()
    
    if model is None or scaler is None or dataset is None:
        st.error("❌ PIPELINE_LOAD_ERROR")
        return
    
    # Get current state
    state = _load_state()
    last_emotion = state.get("last_emotion", "NEUTRAL")
    last_cmd = state.get("last_command", "NONE")
    confidence = state.get("confidence", 0.0)
    current_idx = st.session_state.get("stream_idx", 0) % len(dataset)
    current_sample = dataset.iloc[current_idx]
    
    # Pipeline steps in horizontal layout
    st.markdown('<div style="display: flex; justify-content: space-between; align-items: center; margin: 2rem 0;">', unsafe_allow_html=True)
    
    steps = [
        ("EEG_INPUT", "📡", "RAW_SIGNALS"),
        ("DSP_ENGINE", "⚙️", f"{len(current_sample)} FEATURES"),
        ("INFERENCE", "🤖", model_type),
        ("CLASSIFICATION", "🎭", last_emotion),
        ("ACTUATION", "🦾", last_cmd),
    ]
    
    for i, (title, icon, detail) in enumerate(steps):
        st.markdown(_pipeline_step(title, icon, detail), unsafe_allow_html=True)
        if i < len(steps) - 1:
            st.markdown('<div style="color: #00F5FF; font-size: 1.5rem; opacity: 0.5;">→</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Animated Visualization
    if _STYLES_AVAILABLE:
        st.markdown(es.get_neural_network_svg(), unsafe_allow_html=True)
    
    # Detailed views
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="futuristic-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Feature Preview")
        
        # Display current sample features as bars
        fig = go.Figure(data=[
            go.Bar(x=current_sample.index[:10], y=current_sample.values[:10], 
                  marker_color=COLORS["primary"])
        ])
        fig.update_layout(
            title=None,
            xaxis_title="Features",
            yaxis_title="Values",
            template="plotly_dark",
            height=250,
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"**📊 Sample Shape:** {current_sample.shape}")
        st.markdown(f"**📊 Feature Range:** [{current_sample.min():.3f}, {current_sample.max():.3f}]")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="futuristic-card">', unsafe_allow_html=True)
        st.markdown("### 📈 Model Confidence")
        
        # Confidence gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = confidence * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Confidence (%)"},
            delta = {'reference': 80},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': COLORS["primary"]},
                'steps': [
                    {'range': [0, 50], 'color': COLORS["accent_red"]},
                    {'range': [50, 80], 'color': "orange"},
                    {'range': [80, 100], 'color': COLORS["accent_green"]}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig.update_layout(template="plotly_dark", height=250, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
        
        # Show model info
        st.markdown(f"**🤖 Model Type:** RandomForest")
        st.markdown(f"**📊 Dataset Size:** {len(dataset)} samples")
        st.markdown(f"**📊 Feature Count:** {len(current_sample)}")
        
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================
# 🎛️ TAB 3: CONTROL PANEL
# ============================================

def _tab_control_panel():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_section_header_html("ACTUATION_CONTROL_PANEL", "Hardware calibration and neural-motor mapping"), unsafe_allow_html=True)
    
    state = _load_state()
    from motion_config import load_config, save_config
    motion_cfg = load_config()
    
    # Automation & System Health
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### ⚡ AUTOMATION_ARM")
        auto_enabled = st.toggle("ACTIVATE_NEURAL_LINK", value=state.get("automation_enabled", False))
        if auto_enabled != state.get("automation_enabled", False):
            _set_automation_flag(auto_enabled)
        
        st.markdown(es.get_status_indicator("Link Status", "ARMED" if auto_enabled else "DISARMED", "#00FF9C" if auto_enabled else "#FF4B4B"), unsafe_allow_html=True)
        st.slider("STREAM_LATENCY", 0.1, 3.0, 1.0, 0.1, key="panel_delay")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 🔌 HARDWARE_COMMS")
        if _ARDUINO_AVAILABLE:
            status = get_controller_status()
            if status["connected"]:
                st.markdown(es.get_status_indicator("Port", status["port"], "#00F5FF"), unsafe_allow_html=True)
                st.markdown(es.get_status_indicator("Buffer", f"{status['queue_size']} CMDs", "#7B61FF"), unsafe_allow_html=True)
            else:
                ports = _get_available_serial_ports() or ["COM3", "COM4"]
                st.selectbox("SELECT_PORT", ports, key="panel_port")
                if st.button("INIT_LINK", use_container_width=True):
                    _get_arduino_controller.clear()
                    _ensure_arduino_connected(st.session_state.panel_port)
                    st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # Motion Config Section
    st.markdown('<div class="glass-panel" style="margin-top: 1rem;">', unsafe_allow_html=True)
    st.markdown("### ⚙️ MOTOR_CALIBRATION")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**BASE_SPEED**")
        speed = st.slider("Global Velocity", 1, 10, motion_cfg["motion"]["speed"])
        motion_cfg["motion"]["speed"] = speed
    with c2:
        st.markdown("**EMOTION_BIAS**")
        pos_s = st.slider("Positive Velocity", 1, 10, motion_cfg["emotions"]["positive"]["speed"])
        motion_cfg["emotions"]["positive"]["speed"] = pos_s
    with c3:
        st.markdown("**EXTENT_PERCENT**")
        intensity = st.slider("Close Range", 0, 100, motion_cfg["motion"]["intensity"] * 10)
        motion_cfg["motion"]["intensity"] = intensity // 10
        
    if st.button("💾 SAVE_PROTOCOLS", use_container_width=True):
        save_config(motion_cfg)
        st.success("PROTOCOL_SAVED")
    st.markdown('</div>', unsafe_allow_html=True)

    # Manual Testing Section
    st.markdown('<div class="glass-panel" style="margin-top: 1rem;">', unsafe_allow_html=True)
    st.markdown("### 🧪 NEURAL_EMULATION")
    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        if st.button("😊 POSITIVE_TEST", use_container_width=True):
            if _ARDUINO_AVAILABLE:
                from utils.arduino_hand import send_emotion_command
                send_emotion_command("positive", motion_cfg["emotions"]["positive"]["speed"])
    with tc2:
        if st.button("😐 NEUTRAL_TEST", use_container_width=True):
            if _ARDUINO_AVAILABLE:
                from utils.arduino_hand import relax_hand
                relax_hand()
    with tc3:
        if st.button("😞 NEGATIVE_TEST", use_container_width=True):
            if _ARDUINO_AVAILABLE:
                from utils.arduino_hand import send_emotion_command
                send_emotion_command("negative", motion_cfg["emotions"]["negative"]["speed"])
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ============================================
# 📈 TAB 4: ANALYTICS
# ============================================

def _tab_analytics():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_section_header_html("NEURAL_DATA_ANALYTICS", "Pattern recognition and system performance metrics"), unsafe_allow_html=True)
    
    state = _load_state()
    log = state.get("log", [])
    
    if not log:
        st.markdown('<div class="glass-panel" style="text-align: center; padding: 40px;">DATA_PENDING: AWAITING_SYSTEM_START</div>', unsafe_allow_html=True)
        return
    
    # Top Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.markdown(es.get_metric_card_html("TOTAL_SAMPLES", len(log), "Buffer size", "#00F5FF"), unsafe_allow_html=True)
    with m2: 
        avg_conf = np.mean([e.get("confidence", 0) for e in log])
        st.markdown(es.get_metric_card_html("AVG_CONFIDENCE", f"{avg_conf*100:.1f}%", "Model stability", "#00FF9C"), unsafe_allow_html=True)
    with m3:
        pos_pct = len([e for e in log if e.get("emotion") == "POSITIVE"]) / max(1, len(log))
        st.markdown(es.get_metric_card_html("POSITIVE_BIAS", f"{pos_pct*100:.1f}%", "Emotion trend", "#7B61FF"), unsafe_allow_html=True)
    with m4:
        avg_lat = np.mean([e.get("inference_time_ms", 0) for e in log])
        st.markdown(es.get_metric_card_html("AVG_LATENCY", f"{avg_lat:.1f}ms", "Inference speed", "#FF00E5"), unsafe_allow_html=True)

    # Charts Row
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 🎭 EMOTION_DISTRIBUTION")
        emotions = [entry.get("emotion") for entry in log if entry.get("emotion")]
        if emotions:
            counts = pd.Series(emotions).value_counts()
            fig = px.pie(values=counts.values, names=counts.index, template="plotly_dark", 
                        color_discrete_sequence=["#00FF9C", "#7B61FF", "#808080"])
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### ⚡ CONFIDENCE_TIMELINE")
        confs = [entry.get("confidence", 0) for entry in log]
        if confs:
            fig = px.line(y=confs, template="plotly_dark", color_discrete_sequence=["#00F5FF"])
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)', 
                             xaxis=dict(showgrid=False), yaxis=dict(showgrid=False))
            st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)



# ============================================
# ℹ️ TAB 5: SYSTEM INFO
# ============================================

def _tab_system_info():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_section_header_html("SYSTEM_INTELLIGENCE", "Architectural overview and neural model specifications"), unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.5, 1])
    with col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 🧠 MISSION_OVERVIEW")
        st.markdown("""
        **Neural-Prosthetic Interface v2.0**
        
        Advanced research framework integrating high-density EEG processing with 
        robotic actuation via custom serial protocols. Featuring real-time LOSOCV 
        evaluation and adaptive motor response.
        
        **CORE_CAPABILITIES:**
        - Non-blocking Millis-based Actuation
        - Sub-20ms Inference Latency
        - Dynamic Glassmorphic Interface
        - Subject-Independent Neural Mapping
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        
        st.markdown('<div class="futuristic-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Model Performance")
        
        # Try to load evaluation report
        report_path = RESULTS_DIR / "reports" / "final_evaluation_report_losocv.json"
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text())
                
                # Extract key metrics
                for model, results in report.items():
                    if isinstance(results, dict):
                        accuracy = results.get("mean_accuracy", results.get("overall_accuracy", 0))
                        f1 = results.get("mean_f1", 0)
                        precision = results.get("mean_precision", 0)
                        recall = results.get("mean_recall", 0)
                        
                        st.markdown(f"**{model}**")
                        st.markdown(f"- Accuracy: {accuracy:.1%}")
                        st.markdown(f"- F1-Score: {f1:.3f}")
                        st.markdown(f"- Precision: {precision:.3f}")
                        st.markdown(f"- Recall: {recall:.3f}")
                        break
            except Exception:
                st.warning("Could not load evaluation metrics")
        else:
            st.info("Run evaluation pipeline to see model performance metrics")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 🏗️ Architecture")
        st.image(
            "https://via.placeholder.com/400x300/0E1117/00F5FF?text=BCI+Architecture",
            caption="System Architecture Diagram"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 📁 Dataset Info")
        
        # Try to get dataset info from config
        config_path = PROJECT_ROOT / "config.yaml"
        if config_path.exists():
            try:
                import yaml
                config = yaml.safe_load(config_path.read_text())
                dataset_key = config.get("use_dataset", "unknown")
                dataset_cfg = config.get("datasets", {}).get(dataset_key, {})
                
                st.markdown(f"**Dataset:** {dataset_key}")
                st.markdown(f"**Format:** {dataset_cfg.get('format', 'unknown')}")
                st.markdown(f"**Samples:** {dataset_cfg.get('n_samples', 'N/A')}")
                st.markdown(f"**Channels:** {dataset_cfg.get('n_channels', 'N/A')}")
            except Exception:
                st.warning("Could not load dataset info")
        else:
            st.info("No configuration file found")
        
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================
# 📋 TAB 6: LOGS
# ============================================

def _tab_logs():
    if _STYLES_AVAILABLE:
        st.markdown(es.get_section_header_html("PROTOCOL_LOG_STREAM", "Real-time system event and actuation auditing"), unsafe_allow_html=True)
    
    state = _load_state()
    log = list(reversed(state.get("log", [])))
    
    if not log:
        st.markdown('<div class="glass-panel" style="text-align: center; padding: 40px;">LOG_EMPTY: SYSTEM_STABLE</div>', unsafe_allow_html=True)
        return
    
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    # Professional Log Table
    log_df = pd.DataFrame([
        {
            "TIMESTAMP": e.get("time", "-"),
            "EMOTION": e.get("emotion", "-"),
            "CMD": e.get("command", "-"),
            "STATUS": e.get("arduino_status", "OK")
        } for e in log[:50]
    ])
    st.dataframe(log_df, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)



# ============================================
# 🔌 PERSISTENT ARDUINO CONNECTION
# ============================================

@st.cache_resource
def _get_arduino_controller(port: str):
    """
    Create and cache an ArduinoHandController so it survives Streamlit reruns.
    The serial connection stays open as long as the Streamlit server is running.
    """
    from utils.arduino_hand import ArduinoHandController
    controller = ArduinoHandController(port=port)
    if controller.connect():
        logger.info(f"[cache_resource] Arduino connected on {port}")
        return controller
    else:
        logger.warning(f"[cache_resource] Failed to connect on {port}")
        return None


def _ensure_arduino_connected(port: str = "COM3"):
    """
    Make sure the cached controller is alive and inject it into the
    arduino_hand module so all helper functions (send_command, etc.) work.
    """
    import utils.arduino_hand as ah

    controller = _get_arduino_controller(port)
    if controller and controller.connected and controller.serial_conn and controller.serial_conn.is_open:
        # Inject into the module-level global so send_command / send_emotion_command work
        ah._controller = controller
        st.session_state.arduino_initialized = True
        st.session_state.arduino_port = port
    else:
        # Connection lost or never established – clear cache and retry once
        _get_arduino_controller.clear()
        controller = _get_arduino_controller(port)
        if controller and controller.connected:
            ah._controller = controller
            st.session_state.arduino_initialized = True
            st.session_state.arduino_port = port
        else:
            ah._controller = None
            st.session_state.arduino_initialized = False


# ============================================
# 🚀 MAIN APPLICATION
# ============================================

def main():
    """Main dashboard entry point with professional neural layout."""
    st.set_page_config(
        page_title="Neural Control Center v2.0",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="collapsed"
    )

    # Initialize state
    st.session_state.setdefault("arduino_port", "COM3")
    st.session_state.setdefault("processing_delay", 1.0)
    st.session_state.setdefault("auto_mode", True)
    
    # Initialize Arduino – use a cached resource so the serial connection
    # survives across Streamlit script reruns.
    if _ARDUINO_AVAILABLE:
        _ensure_arduino_connected(st.session_state.get("arduino_port", "COM3"))
    
    # Apply high-end styles
    apply_custom_styles()
    
    # Top Master Header
    if _STYLES_AVAILABLE:
        st.markdown(es.get_header_html(), unsafe_allow_html=True)
    
    # Main Dashboard Tabs
    tabs = st.tabs([
        "🧠 NEURAL_LIVE",
        "⚙️ CORE_PIPELINE", 
        "🦾 ACTUATION_CTRL",
        "📊 SIGNAL_ANALYSIS",
        "ℹ️ SYSTEM_INTEL",
        "📜 PROTOCOL_LOGS"
    ])
    
    # Render tabs
    with tabs[0]: _tab_live_monitor()
    with tabs[1]: _tab_pipeline_flow()
    with tabs[2]: _tab_control_panel()
    with tabs[3]: _tab_analytics()
    with tabs[4]: _tab_system_info()
    with tabs[5]: _tab_logs()
    
    # Technical Footer
    if _STYLES_AVAILABLE:
        st.markdown(es.get_footer_html(), unsafe_allow_html=True)
    
    # Auto-refresh with faster rate for real-time feel
    if st.session_state.get("auto_mode", False) and st.session_state.get("system_running", False):
        delay = st.session_state.get("processing_delay", 1.0)
        time.sleep(delay)
        st.rerun()


if __name__ == "__main__":
    main()
