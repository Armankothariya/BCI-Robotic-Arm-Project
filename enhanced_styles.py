"""
Professional Neural Interface Design System (PNIDS)
High-end UI/UX components for BCI Control Centers.
"""

def get_particle_background_js():
    """High-performance Neural Web Background"""
    return """
    <canvas id="neural-canvas" style="position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; z-index: -1;"></canvas>
    <script>
    (function() {
        const canvas = document.getElementById('neural-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        let width, height, particles = [];
        
        function init() {
            width = window.innerWidth;
            height = window.innerHeight;
            canvas.width = width;
            canvas.height = height;
            particles = [];
            for(let i=0; i<80; i++) {
                particles.push({
                    x: Math.random() * width,
                    y: Math.random() * height,
                    vx: (Math.random() - 0.5) * 0.5,
                    vy: (Math.random() - 0.5) * 0.5,
                    r: Math.random() * 2 + 1
                });
            }
        }
        
        function draw() {
            ctx.fillStyle = 'rgba(10, 14, 39, 0.2)';
            ctx.fillRect(0, 0, width, height);
            
            ctx.strokeStyle = 'rgba(102, 126, 234, 0.15)';
            ctx.fillStyle = 'rgba(102, 126, 234, 0.5)';
            
            for(let i=0; i<particles.length; i++) {
                let p = particles[i];
                p.x += p.vx;
                p.y += p.vy;
                
                if(p.x < 0 || p.x > width) p.vx *= -1;
                if(p.y < 0 || p.y > height) p.vy *= -1;
                
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
                ctx.fill();
                
                for(let j=i+1; j<particles.length; j++) {
                    let p2 = particles[j];
                    let dx = p.x - p2.x;
                    let dy = p.y - p2.y;
                    let dist = Math.sqrt(dx*dx + dy*dy);
                    
                    if(dist < 150) {
                        ctx.lineWidth = 1 - dist/150;
                        ctx.beginPath();
                        ctx.moveTo(p.x, p.y);
                        ctx.lineTo(p2.x, p2.y);
                        ctx.stroke();
                    }
                }
            }
            requestAnimationFrame(draw);
        }
        
        init();
        draw();
        window.addEventListener('resize', init);
    })();
    </script>
    """

def get_glassmorphism_css():
    """Premium Cyberpunk UI Styles"""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=JetBrains+Mono&display=swap');

    :root {
        --primary: #00F5FF;
        --secondary: #7B61FF;
        --accent: #FF00E5;
        --success: #00FF9C;
        --warning: #FFB800;
        --danger: #FF4B4B;
        --bg-dark: #0A0E27;
        --glass: rgba(255, 255, 255, 0.03);
        --glass-border: rgba(255, 255, 255, 0.1);
    }

    /* Global Overrides */
    .stApp {
        background: var(--bg-dark) !important;
        font-family: 'Outfit', sans-serif !important;
    }

    /* Professional Glass Cards */
    .st-emotion-cache-12w0qpk, .glass-panel {
        background: var(--glass) !important;
        backdrop-filter: blur(12px) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 24px !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37) !important;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
    }

    .glass-panel:hover {
        border-color: var(--primary) !important;
        box-shadow: 0 8px 32px 0 rgba(0, 245, 255, 0.15) !important;
        transform: translateY(-5px);
    }

    /* Cyberpunk Scanlines */
    .stApp::before {
        content: " ";
        display: block;
        position: fixed;
        top: 0;
        left: 0;
        bottom: 0;
        right: 0;
        background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.25) 50%), 
                    linear-gradient(90deg, rgba(255, 0, 0, 0.06), rgba(0, 255, 0, 0.02), rgba(0, 0, 255, 0.06));
        z-index: 2000;
        background-size: 100% 2px, 3px 100%;
        pointer-events: none;
        opacity: 0.3;
    }

    /* Holographic Headers */
    .hologram-title {
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        letter-spacing: -2px !important;
        background: linear-gradient(to right, var(--primary), var(--secondary), var(--accent));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 30px rgba(0, 245, 255, 0.3);
        margin-bottom: 0 !important;
    }

    /* Futuristic Buttons */
    .stButton > button {
        background: linear-gradient(135deg, rgba(0, 245, 255, 0.1), rgba(123, 97, 255, 0.1)) !important;
        border: 1px solid var(--primary) !important;
        color: var(--primary) !important;
        border-radius: 12px !important;
        padding: 0.6rem 2.5rem !important;
        text-transform: uppercase !important;
        letter-spacing: 2px !important;
        font-weight: 700 !important;
        transition: all 0.3s !important;
        position: relative;
        overflow: hidden;
    }

    .stButton > button:hover {
        background: var(--primary) !important;
        color: var(--bg-dark) !important;
        box-shadow: 0 0 25px var(--primary) !important;
    }

    /* Neon Metrics */
    .metric-container {
        border-left: 4px solid var(--primary);
        padding-left: 1rem;
        margin: 1rem 0;
    }

    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2rem;
        color: var(--primary);
        text-shadow: 0 0 10px var(--primary);
    }

    /* Custom Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: transparent !important;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: var(--glass) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 12px !important;
        padding: 10px 25px !important;
        color: white !important;
    }

    .stTabs [aria-selected="true"] {
        border-color: var(--primary) !important;
        background: rgba(0, 245, 255, 0.1) !important;
    }

    /* Animations */
    @keyframes flicker {
        0% { opacity: 0.97; }
        5% { opacity: 0.95; }
        10% { opacity: 0.9; }
        15% { opacity: 0.95; }
        20% { opacity: 0.98; }
        25% { opacity: 0.95; }
        30% { opacity: 0.9; }
        100% { opacity: 1; }
    }
    .flicker { animation: flicker 3s linear infinite; }

    /* Hide default Streamlit elements for cleaner look */
    #MainMenu, footer, header {visibility: hidden;}
    </style>
    """

def get_status_indicator(label, status, color="#00F5FF"):
    """Professional status badge with pulse"""
    return f"""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
        <div style="width: 10px; height: 10px; border-radius: 50%; background-color: {color}; 
                    box-shadow: 0 0 10px {color}; animation: pulse 2s infinite;"></div>
        <span style="color: rgba(255,255,255,0.6); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px;">{label}:</span>
        <span style="color: {color}; font-weight: 700; letter-spacing: 1px;">{status}</span>
    </div>
    <style>
    @keyframes pulse {{
        0% {{ transform: scale(1); opacity: 1; }}
        50% {{ transform: scale(1.5); opacity: 0.5; }}
        100% {{ transform: scale(1); opacity: 1; }}
    }}
    </style>
    """

def get_emotion_orb_html(emotion, confidence):
    """3D-style Floating Emotion Orb"""
    colors = {
        "POSITIVE": {"primary": "#00FF9C", "secondary": "#00F5FF"},
        "NEGATIVE": {"primary": "#FF4B4B", "secondary": "#7B61FF"},
        "NEUTRAL": {"primary": "#808080", "secondary": "#E0E0E0"}
    }
    theme = colors.get(emotion.upper(), colors["NEUTRAL"])
    
    return f"""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 350px;">
        <div class="orb-container">
            <div class="orb" style="background: radial-gradient(circle at 30% 30%, {theme['primary']}, {theme['secondary']});">
                <div class="orb-inner"></div>
            </div>
            <div class="orb-ring"></div>
            <div class="orb-ring-outer"></div>
        </div>
        <h1 class="hologram-title flicker" style="margin-top: 20px;">{emotion}</h1>
        <div style="color: {theme['primary']}; font-family: 'JetBrains Mono'; font-size: 1.2rem;">
            CONFIDENCE: {confidence*100:.2f}%
        </div>
    </div>
    <style>
    .orb-container {{
        position: relative;
        width: 200px;
        height: 200px;
    }}
    .orb {{
        width: 100%;
        height: 100%;
        border-radius: 50%;
        position: relative;
        z-index: 2;
        box-shadow: inset -20px -20px 50px rgba(0,0,0,0.5), 
                    0 0 50px {theme['primary']}55;
        animation: float 4s ease-in-out infinite;
    }}
    .orb-inner {{
        position: absolute;
        top: 20%;
        left: 20%;
        width: 30%;
        height: 30%;
        background: rgba(255,255,255,0.4);
        filter: blur(10px);
        border-radius: 50%;
    }}
    .orb-ring {{
        position: absolute;
        top: -10%;
        left: -10%;
        width: 120%;
        height: 120%;
        border: 2px solid {theme['primary']}33;
        border-radius: 50%;
        animation: rotate 10s linear infinite;
    }}
    .orb-ring-outer {{
        position: absolute;
        top: -20%;
        left: -20%;
        width: 140%;
        height: 140%;
        border: 1px dashed {theme['secondary']}22;
        border-radius: 50%;
        animation: rotate-reverse 15s linear infinite;
    }}
    @keyframes float {{
        0%, 100% {{ transform: translateY(0) scale(1); }}
        50% {{ transform: translateY(-20px) scale(1.05); }}
    }}
    @keyframes rotate {{
        from {{ transform: rotate(0deg); }}
        to {{ transform: rotate(360deg); }}
    }}
    @keyframes rotate-reverse {{
        from {{ transform: rotate(360deg); }}
        to {{ transform: rotate(0deg); }}
    }}
    </style>
    """
    
def get_section_header_html(title, subtitle):
    """Futuristic Section Header with Line Accent"""
    return f"""<div style="margin: 2rem 0 1.5rem 0; padding-bottom: 0.5rem; border-bottom: 2px solid rgba(0, 245, 255, 0.1);">
    <h3 style="color: white; margin: 0; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; font-size: 1.2rem;">{title}</h3>
    <div style="color: #00F5FF; font-size: 0.75rem; opacity: 0.7; letter-spacing: 1px;">{subtitle}</div>
</div>
"""

def get_metric_card_html(label, value, detail, color="#00F5FF"):
    """Premium Data Metric Card"""
    return f"""
    <div class="glass-panel" style="padding: 1.2rem !important; min-height: 120px;">
        <div style="color: rgba(255,255,255,0.4); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 2px; margin-bottom: 0.5rem;">{label}</div>
        <div style="color: {color}; font-size: 1.8rem; font-weight: 800; font-family: 'JetBrains Mono'; text-shadow: 0 0 15px {color}33;">{value}</div>
        <div style="color: rgba(255,255,255,0.3); font-size: 0.65rem; margin-top: 0.3rem;">{detail}</div>
    </div>
    """

def get_neural_network_svg():
    """Animated Neural Network Architecture SVG"""
    return """<div style="width: 100%; text-align: center; margin: 2rem 0; padding: 2rem; background: rgba(0,0,0,0.2); border-radius: 20px;">
<svg width="600" height="200" viewBox="0 0 600 200">
    <defs>
        <linearGradient id="lineGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" style="stop-color:#00F5FF;stop-opacity:0" />
            <stop offset="50%" style="stop-color:#00F5FF;stop-opacity:1" />
            <stop offset="100%" style="stop-color:#00F5FF;stop-opacity:0" />
        </linearGradient>
        <filter id="glow">
            <feGaussianBlur stdDeviation="2.5" result="coloredBlur"/>
            <feMerge>
                <feMergeNode in="coloredBlur"/>
                <feMergeNode in="SourceGraphic"/>
            </feMerge>
        </filter>
    </defs>
    <!-- Nodes -->
    <circle cx="100" cy="100" r="8" fill="#00F5FF" filter="url(#glow)">
        <animate attributeName="r" values="8;10;8" dur="3s" repeatCount="indefinite" />
    </circle>
    <circle cx="300" cy="100" r="8" fill="#7B61FF" filter="url(#glow)">
        <animate attributeName="r" values="8;10;8" dur="3s" begin="1s" repeatCount="indefinite" />
    </circle>
    <circle cx="500" cy="100" r="8" fill="#FF00E5" filter="url(#glow)">
        <animate attributeName="r" values="8;10;8" dur="3s" begin="2s" repeatCount="indefinite" />
    </circle>
    <!-- Lines -->
    <path d="M 100 100 L 300 100" stroke="#00F5FF" stroke-width="2" opacity="0.3" />
    <path d="M 300 100 L 500 100" stroke="#7B61FF" stroke-width="2" opacity="0.3" />
    <!-- Pulse -->
    <circle r="4" fill="#00F5FF">
        <animateMotion path="M 100 100 L 300 100" dur="2s" repeatCount="indefinite" />
    </circle>
    <circle r="4" fill="#7B61FF">
        <animateMotion path="M 300 100 L 500 100" dur="2s" repeatCount="indefinite" />
    </circle>
    <text x="100" y="140" fill="white" font-family="Outfit" font-size="12" text-anchor="middle">EEG_INPUT</text>
    <text x="300" y="140" fill="white" font-family="Outfit" font-size="12" text-anchor="middle">CORTEX_ENGINE</text>
    <text x="500" y="140" fill="white" font-family="Outfit" font-size="12" text-anchor="middle">ACTUATOR_OUTPUT</text>
</svg>
</div>
"""

def get_robotic_hand_html(state="NEUTRAL"):
    """Futuristic Robotic Hand Visualization with SVG Animations"""
    # Define finger positions based on state
    # States: POSITIVE (CLOSED), NEGATIVE (OPEN), NEUTRAL (RELAX)
    
    # Defaults (Relaxed)
    angles = {"thumb": 30, "index": 45, "middle": 45, "ring": 45, "pinky": 45}
    glow_color = "var(--primary)"
    status_text = "SYSTEM_IDLE"
    
    # Humanized Anatomical Pose Mapping
    if state == "POSITIVE": # GRIP
        angles = {
            "thumb": 70, 
            "index": 150, 
            "middle": 155, 
            "ring": 160, 
            "pinky": 165
        }
        glow_color = "var(--success)"
        status_text = "NEURAL_GRIP_ACTIVE"
    elif state == "NEGATIVE": # FULL EXTENSION
        angles = {
            "thumb": -10, 
            "index": -5, 
            "middle": 0, 
            "ring": 5, 
            "pinky": 10
        }
        glow_color = "var(--danger)"
        status_text = "EXTENSOR_RELEASE"
    elif state == "NEUTRAL": # NATURAL RESTING POSE
        angles = {
            "thumb": 35, 
            "index": 45, 
            "middle": 50, 
            "ring": 55, 
            "pinky": 60
        }
        glow_color = "var(--primary)"
        status_text = "NEURAL_REST_STATE"

    return f"""<!DOCTYPE html><html><body style="margin:0; padding:0; background:transparent; overflow:hidden;">
<div class="actuator-container" style="perspective: 1500px; width: 100%; height: 440px; display: flex; align-items: center; justify-content: center; font-family: 'Outfit', sans-serif;">
    <div class="neural-titan-hand" style="transform: rotateX(25deg) rotateY(-25deg); transform-style: preserve-3d; position: relative; width: 260px; height: 340px;">
        
        <!-- Deep Shadow/Glow -->
        <div style="position: absolute; top: 60%; left: 50%; transform: translate(-50%, -50%); width: 280px; height: 100px; background: {glow_color}22; filter: blur(40px); border-radius: 50%; pointer-events: none;"></div>

        <svg width="260" height="340" viewBox="0 0 260 340" style="overflow: visible;">
            <defs>
                <linearGradient id="ceramicGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" style="stop-color:#ffffff;stop-opacity:1" />
                    <stop offset="60%" style="stop-color:#f1f5f9;stop-opacity:1" />
                    <stop offset="100%" style="stop-color:#cbd5e1;stop-opacity:1" />
                </linearGradient>
                <linearGradient id="coreGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" style="stop-color:#0f172a;stop-opacity:1" />
                    <stop offset="50%" style="stop-color:#334155;stop-opacity:1" />
                    <stop offset="100%" style="stop-color:#0f172a;stop-opacity:1" />
                </linearGradient>
                <filter id="bloom-heavy">
                    <feGaussianBlur stdDeviation="4" result="blur" />
                    <feComposite in="SourceGraphic" in2="blur" operator="over" />
                </filter>
                <filter id="rim-light">
                    <feDropShadow dx="-1" dy="-1" stdDeviation="1" flood-color="#00f5ff" flood-opacity="0.8" />
                </filter>
            </defs>

            <!-- Wrist Power Piston -->
            <rect x="100" y="270" width="60" height="50" rx="6" fill="url(#coreGrad)" stroke="#475569" stroke-width="1" />
            <rect x="115" y="280" width="30" height="30" rx="15" fill="#000" stroke="{glow_color}" stroke-width="1" opacity="0.5" />
            <path d="M 90 270 L 170 270 L 180 240 L 80 240 Z" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
            
            <!-- Palm Structure -->
            <rect x="70" y="170" width="120" height="70" rx="25" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
            <!-- Neural Veins on Palm -->
            <path d="M 100 200 Q 130 180 160 205" fill="none" stroke="{glow_color}" stroke-width="1.5" opacity="0.6" filter="url(#bloom-heavy)">
                <animate attributeName="stroke-dasharray" from="0,100" to="100,0" dur="2s" repeatCount="indefinite" />
            </path>
            
            <!-- Fingers Actuators with Humanized Delays -->
            <!-- Thumb: Moves with more independence -->
            <g class="joint" style="transform-origin: 70px 205px; transform: rotate({angles['thumb']}deg); transition-delay: 0.1s;">
                <rect x="70" y="195" width="45" height="20" rx="10" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
                <rect x="115" y="198" width="35" height="14" rx="7" fill="url(#ceramicGrad)" stroke="{glow_color}" stroke-width="1" />
                <circle cx="115" cy="205" r="7" fill="url(#coreGrad)" />
                <circle cx="70" cy="205" r="4" fill="{glow_color}" filter="url(#bloom-heavy)" />
            </g>

            <!-- Index: Leads the movement -->
            <g class="joint" style="transform-origin: 90px 170px; transform: rotate(-{angles['index']}deg); transition-delay: 0s;">
                <rect x="80" y="120" width="20" height="50" rx="10" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
                <circle cx="90" cy="120" r="7" fill="url(#coreGrad)" />
                <line x1="90" y1="120" x2="90" y2="150" stroke="{glow_color}" stroke-width="1" opacity="0.8" filter="url(#bloom-heavy)" />
                <rect x="82" y="80" width="16" height="40" rx="8" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" />
                <circle cx="90" cy="80" r="5" fill="url(#coreGrad)" />
                <rect x="84" y="60" width="12" height="20" rx="4" fill="url(#ceramicGrad)" stroke="{glow_color}" stroke-width="1" />
            </g>

            <!-- Middle: Secondary lead -->
            <g class="joint" style="transform-origin: 130px 170px; transform: rotate(-{angles['middle']}deg); transition-delay: 0.05s;">
                <rect x="120" y="110" width="20" height="60" rx="10" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
                <circle cx="130" cy="110" r="7" fill="url(#coreGrad)" />
                <line x1="130" y1="110" x2="130" y2="150" stroke="{glow_color}" stroke-width="1" opacity="0.8" filter="url(#bloom-heavy)" />
                <rect x="122" y="70" width="16" height="40" rx="8" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" />
                <circle cx="130" cy="70" r="5" fill="url(#coreGrad)" />
                <rect x="124" y="50" width="12" height="20" rx="4" fill="url(#ceramicGrad)" stroke="{glow_color}" stroke-width="1" />
            </g>

            <!-- Ring: Following movement -->
            <g class="joint" style="transform-origin: 170px 170px; transform: rotate(-{angles['ring']}deg); transition-delay: 0.12s;">
                <rect x="160" y="120" width="20" height="50" rx="10" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
                <circle cx="170" cy="120" r="7" fill="url(#coreGrad)" />
                <line x1="170" y1="120" x2="170" y2="150" stroke="{glow_color}" stroke-width="1" opacity="0.8" filter="url(#bloom-heavy)" />
                <rect x="162" y="80" width="16" height="40" rx="8" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" />
                <circle cx="170" cy="80" r="5" fill="url(#coreGrad)" />
                <rect x="164" y="60" width="12" height="20" rx="4" fill="url(#ceramicGrad)" stroke="{glow_color}" stroke-width="1" />
            </g>

            <!-- Pinky: Last to move -->
            <g class="joint" style="transform-origin: 205px 185px; transform: rotate(-{angles['pinky']}deg); transition-delay: 0.2s;">
                <rect x="195" y="150" width="16" height="35" rx="8" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" filter="url(#rim-light)" />
                <circle cx="203" cy="150" r="5" fill="url(#coreGrad)" />
                <rect x="197" y="120" width="12" height="30" rx="6" fill="url(#ceramicGrad)" stroke="#cbd5e1" stroke-width="1" />
                <circle cx="203" cy="120" r="4" fill="url(#coreGrad)" />
                <rect x="199" y="105" width="8" height="15" rx="4" fill="url(#ceramicGrad)" stroke="{glow_color}" stroke-width="1" />
            </g>
        </svg>

        <!-- Glass Overlay HUD -->
        <div style="position: absolute; top: -30px; left: -20px; background: rgba(255,255,255,0.05); backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.1); padding: 10px 15px; border-radius: 12px; font-family: 'JetBrains Mono'; font-size: 0.65rem; color: white; transform: rotateY(15deg);">
            <div style="color: {glow_color}; font-weight: 800; letter-spacing: 1px;">TITAN_V3_LINK</div>
            <div style="font-size: 0.5rem; opacity: 0.6;">SYSTEM: {status_text}</div>
            <div style="margin-top: 5px; height: 2px; width: 100%; background: {glow_color}33;">
                <div style="height: 100%; width: 98%; background: {glow_color};"></div>
            </div>
        </div>
    </div>
</div>

<style>
@keyframes titan-float {{
    0%, 100% {{ transform: rotateX(25deg) rotateY(-25deg) translateY(0) rotateZ(0deg); }}
    25% {{ transform: rotateX(27deg) rotateY(-23deg) translateY(-5px) rotateZ(1deg); }}
    50% {{ transform: rotateX(28deg) rotateY(-22deg) translateY(-12px) rotateZ(0deg); }}
    75% {{ transform: rotateX(26deg) rotateY(-24deg) translateY(-5px) rotateZ(-1deg); }}
}}
.neural-titan-hand {{
    animation: titan-float 10s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite;
}}
.joint {{
    transition: transform 1.2s cubic-bezier(0.34, 1.56, 0.64, 1);
}}
@keyframes tremor {{
    0%, 100% {{ transform: translateX(0); }}
    50% {{ transform: translateX(0.5px); }}
}}
.joint rect {{
    animation: tremor 0.1s infinite;
    animation-play-state: paused;
}}
.joint:hover rect {{
    animation-play-state: running;
}}
.actuator-container {{
    background: radial-gradient(circle at 50% 50%, rgba(255,255,255,0.05) 0%, transparent 80%);
    border-radius: 30px;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: inset 0 0 80px rgba(0,0,0,0.3);
}}
</style>
</body></html>"""

def get_header_html():
    """Master Control Interface Header"""
    return """
    <div style="display: flex; justify-content: space-between; align-items: center; padding: 1rem 0; margin-bottom: 2rem; border-bottom: 1px solid var(--glass-border);">
        <div>
            <div style="color: var(--primary); font-size: 0.7rem; letter-spacing: 3px; text-transform: uppercase;">Neural Interface v2.0</div>
            <h2 style="margin: 0; color: white; font-weight: 700; letter-spacing: -1px;">MASTER CONTROL PANEL</h2>
        </div>
        <div style="text-align: right;">
            <div id="uptime" style="color: rgba(255,255,255,0.4); font-family: 'JetBrains Mono'; font-size: 0.8rem;">SYSTEM_UPTIME: 00:42:15:09</div>
            <div style="color: var(--success); font-size: 0.8rem; font-weight: 700;">● SYSTEM_STABLE</div>
        </div>
    </div>
    """

def get_footer_html():
    """Technical footer"""
    return """
    <div style="margin-top: 5rem; padding: 2rem 0; border-top: 1px solid var(--glass-border); text-align: center; color: rgba(255,255,255,0.2); font-family: 'JetBrains Mono'; font-size: 0.7rem;">
        &lt; BCI_CORE_MODULE_42 / ENCRYPTED_STREAM_ACTIVE / Kothariya Mohamad Arman &gt;
    </div>
    """
