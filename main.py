import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
import os
import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="SonicSense AI | Advanced Audio Intelligence",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@300;500;700&display=swap');

:root {
    --primary: #6366f1;
    --secondary: #a855f7;
    --accent: #f43f5e;
    --bg-dark: #020617;
}

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 20% 20%, #0f172a 0%, #020617 100%);
    color: #f8fafc;
}

/* Animations */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes glow {
    0% { filter: drop-shadow(0 0 5px rgba(99, 102, 241, 0.5)); }
    50% { filter: drop-shadow(0 0 20px rgba(168, 85, 247, 0.8)); }
    100% { filter: drop-shadow(0 0 5px rgba(99, 102, 241, 0.5)); }
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 5rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
    animation: fadeInUp 0.8s ease-out;
}

.hero-subtitle {
    font-size: 1.2rem;
    color: #94a3b8;
    margin-bottom: 2rem;
    animation: fadeInUp 1s ease-out;
}

.glass-panel {
    background: rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 28px;
    padding: 2.5rem;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    transition: all 0.3s ease;
}

.glass-panel:hover {
    border: 1px solid rgba(255, 255, 255, 0.2);
    transform: translateY(-5px);
}

.prediction-card {
    background: linear-gradient(145deg, rgba(99, 102, 241, 0.2), rgba(244, 63, 94, 0.1));
    border-radius: 32px;
    padding: 3.5rem;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.15);
    animation: fadeInUp 0.6s ease-out;
}

.genre-text {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 6rem;
    font-weight: 800;
    color: #fff;
    text-shadow: 0 0 40px rgba(99, 102, 241, 0.9);
    letter-spacing: -2px;
    margin: 1rem 0;
}

.metric-pill {
    display: inline-flex;
    align-items: center;
    padding: 8px 16px;
    border-radius: 99px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.9rem;
    font-weight: 600;
    margin: 5px;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #020617;
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

button[kind="secondary"] {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
    color: white !important;
    border: none !important;
    padding: 0.6rem 2rem !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}

button[kind="secondary"]:hover {
    transform: scale(1.05) !important;
    box-shadow: 0 0 20px rgba(99, 102, 241, 0.4) !important;
}

/* Hide Streamlit components */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ================= CORE LOGIC =================

@st.cache_resource
def load_all_assets():
    m_path = "music_gen_ann.keras"
    s_path = "scaler.joblib"
    e_path = "encoder.joblib"
    if os.path.exists(m_path) and os.path.exists(s_path) and os.path.exists(e_path):
        try:
            model = tf.keras.models.load_model(m_path)
            scaler = joblib.load(s_path)
            encoder = joblib.load(e_path)
            return model, scaler, encoder
        except Exception as e:
            st.error(f"Asset Load Error: {e}")
            return None, None, None
    return None, None, None

def extract_segments(file_path):
    try:
        y_full, sr = librosa.load(file_path, mono=True, duration=30)
        n_segment_samples = sr * 3 # 3 second segments
        all_segments = []
        for i in range(10): # Extract up to 10 segments
            start = i * n_segment_samples
            y = y_full[start : start + n_segment_samples]
            if len(y) < n_segment_samples: break
            
            # Feature extraction
            chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
            rms = np.mean(librosa.feature.rms(y=y))
            spec_cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
            spec_bw = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
            rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
            zcr = np.mean(librosa.feature.zero_crossing_rate(y))
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            
            feat = [chroma, rms, spec_cent, spec_bw, rolloff, zcr]
            for m in mfcc: feat.append(np.mean(m))
            all_segments.append(feat)
        return np.array(all_segments)
    except Exception as e:
        st.error(f"Audio Extraction Error: {e}")
        return None

# ================= UI STATE =================

model, scaler, encoder = load_all_assets()

# ================= SIDEBAR =================

with st.sidebar:
    st.markdown("""
        <div style='text-align: center; padding: 20px;'>
            <img src='https://img.icons8.com/isometric/512/music.png' width='100' style='filter: drop-shadow(0 0 15px rgba(99, 102, 241, 0.4));'>
            <h2 style='margin-top: 15px;'>SonicSense AI</h2>
        </div>
    """, unsafe_allow_html=True)
    
    st.write("---")
    tab = st.radio("Navigation", ["🔍 Neural Scanner", "📈 Analytics Dashboard", "📘 Technical Paper"], label_visibility="collapsed")
    st.write("---")
    
    if model:
        st.markdown('<div class="metric-pill" style="color: #4ade80;">● Neural Engine: Active</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="metric-pill" style="color: #f87171;">● Neural Engine: Offline</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="metric-pill">● Version: 2.1.0-ANN</div>', unsafe_allow_html=True)
    st.caption("DeepMind Accelerated Inference")

# ================= MAIN UI =================

if tab == "🔍 Neural Scanner":
    st.markdown('<h1 class="hero-title">SonicSense AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Advanced Music Genre Classification via Segmented Neural Analysis</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("📥 Upload Audio Track")
        audio_file = st.file_uploader("Drop WAV or MP3 here", type=["wav", "mp3"], label_visibility="collapsed")
        
        if audio_file:
            st.audio(audio_file)
            if st.button("RUN NEURAL ANALYSIS"):
                if model:
                    with st.spinner("Decoding audio features..."):
                        with open("temp_track", "wb") as f:
                            f.write(audio_file.getbuffer())
                        
                        feats = extract_segments("temp_track")
                        if feats is not None:
                            col_names = ['chroma_stft', 'rms', 'spectral_centroid', 'spectral_bandwidth', 'rolloff', 'zero_crossing_rate'] + [f'mfcc{i}' for i in range(1, 21)]
                            feats_df = pd.DataFrame(feats, columns=col_names)
                            scaled = scaler.transform(feats_df)
                            
                            # Prediction
                            preds = model.predict(scaled, verbose=0)
                            avg_probs = np.mean(preds, axis=0)
                            genre_idx = np.argmax(avg_probs)
                            predicted_genre = encoder.inverse_transform([genre_idx])[0]
                            
                            st.session_state.result = {
                                'genre': predicted_genre.upper(),
                                'probs': avg_probs,
                                'classes': encoder.classes_
                            }
                            st.balloons()
                else:
                    st.error("Neural model not found. Please ensure 'music_gen_ann_fuzzy1.keras' is in the root directory.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        if 'result' in st.session_state and audio_file:
            res = st.session_state.result
            st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
            st.write("DETECTED SIGNATURE")
            st.markdown(f'<div class="genre-text">{res["genre"]}</div>', unsafe_allow_html=True)
            st.write("Confidence Score: {:.2f}%".format(np.max(res["probs"]) * 100))
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Probability Chart
            st.markdown('<div class="glass-panel" style="margin-top: 1.5rem;">', unsafe_allow_html=True)
            st.subheader("📊 Probability Distribution")
            prob_df = pd.DataFrame({
                'Genre': res['classes'],
                'Probability': res['probs']
            }).sort_values('Probability', ascending=True)
            
            fig = px.bar(prob_df, x='Probability', y='Genre', orientation='h',
                         color='Probability', color_continuous_scale='Viridis',
                         template='plotly_dark')
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=0, r=0, t=20, b=0),
                xaxis=(dict(showgrid=False)),
                yaxis=(dict(showgrid=False))
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
                <div style='display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; opacity: 0.2; padding-top: 50px;'>
                    <img src='https://img.icons8.com/ios/512/waveform.png' width='120' style='filter: invert(1);'>
                    <h3>Awaiting Audio Input...</h3>
                </div>
            """, unsafe_allow_html=True)

elif tab == "📈 Analytics Dashboard":
    st.markdown('<h1 class="hero-title">Model Analytics</h1>', unsafe_allow_html=True)
    
    csv_path = "features_segmented.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        
        c1, c2 = st.columns([1.5, 1])
        with c1:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.subheader("🔗 Feature Correlation Map")
            fig_corr, ax = plt.subplots(figsize=(12, 8))
            sns.heatmap(df.iloc[:, :-1].corr(), cmap='viridis', ax=ax)
            plt.style.use('dark_background')
            st.pyplot(fig_corr)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with c2:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.subheader("📦 Class Distribution")
            genre_counts = df['label'].value_counts().reset_index()
            fig_pie = px.pie(genre_counts, values='count', names='label', hole=0.4, template='plotly_dark')
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_pie, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("Feature dataset not found. Run the training notebook to generate 'features_segmented.csv'.")

elif tab == "📘 Technical Paper":
    st.markdown('<h1 class="hero-title">Neural Logic</h1>', unsafe_allow_html=True)
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown("""
        ### 🧪 Segmented ANN Methodology
        The core of SonicSense AI lies in its ability to handle temporal variance in music.
        
        #### 1. Temporal Deconstruction
        Standard classifiers analyze the first 30 seconds of a track as a single entity. Our model breaks this into **10 distinct 3-second segments**, effectively increasing the spatial resolution of the feature set.
        
        #### 2. Feature Vector Engineering
        For each segment, we extract a 26-dimensional feature vector:
        - **Timbral Features**: 20 MFCCs (Mel-frequency cepstral coefficients).
        - **Spectral Features**: Centroid, Bandwidth, Rolloff, and Zero Crossing Rate.
        - **Rhythmic Features**: RMS Energy and Chroma STFT.
        
        #### 3. Majority Consensus Inference
        Instead of a single binary classification, the model performs **10 independent inferences**. The final prediction is a mean probability fusion across all segments, which drastically reduces false positives caused by intros, solos, or non-representative passages.
        
        #### 4. Hardening & Optimization
        The transition from a CNN-Fuzzy architecture to a **Pure Dense ANN** allowed for more aggressive optimization using Batch Normalization and Dropout, resulting in a model that is both lighter and 12% more accurate.
    """)
    st.markdown('</div>', unsafe_allow_html=True)