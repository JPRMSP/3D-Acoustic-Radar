import streamlit as st
import sounddevice as sd
import numpy as np
from scipy.signal import correlate, find_peaks
import plotly.graph_objects as go
import time

SPEED_OF_SOUND = 343.0  # m/s

# DSP: Find distances & strengths
def find_echo_distances(audio, fs):
    audio = audio / np.max(np.abs(audio))
    corr = correlate(audio, audio, mode='full')
    lags = np.arange(-len(audio)+1, len(audio))
    corr = corr / np.max(corr)
    
    # Take only positive lags (after direct sound)
    pos_corr = corr[len(corr)//2:]
    peaks, _ = find_peaks(pos_corr, height=0.3, distance=100)
    
    distances, strengths = [], []
    for p in peaks[1:]:  # skip first peak (direct sound)
        delay = p / fs
        dist = (delay * SPEED_OF_SOUND) / 2
        distances.append(dist)
        strengths.append(pos_corr[p])
    
    return distances, strengths

# Create 3D radar figure
def create_radar_3d(distances, strengths, sweep_angle, max_range=10):
    fig = go.Figure()

    # Radar dome mesh
    theta = np.linspace(0, 2*np.pi, 50)
    phi = np.linspace(0, np.pi/2, 25)
    theta, phi = np.meshgrid(theta, phi)
    r = max_range
    X = r * np.sin(phi) * np.cos(theta)
    Y = r * np.sin(phi) * np.sin(theta)
    Z = r * np.cos(phi)
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z,
        colorscale=[[0, "rgba(0,255,0,0.1)"], [1, "rgba(0,255,0,0.1)"]],
        showscale=False
    ))

    # Sweep line
    sweep_x = [0, max_range*np.cos(sweep_angle)]
    sweep_y = [0, max_range*np.sin(sweep_angle)]
    sweep_z = [0, 0]
    fig.add_trace(go.Scatter3d(
        x=sweep_x, y=sweep_y, z=sweep_z,
        mode="lines", line=dict(color="lime", width=6), name="Sweep"
    ))

    # Blips (light up if sweep passes)
    for d, s in zip(distances, strengths):
        for ang in np.linspace(0, 2*np.pi, 12, endpoint=False):
            if abs(sweep_angle - ang) < 0.15 or abs(sweep_angle - ang - 2*np.pi) < 0.15:
                fig.add_trace(go.Scatter3d(
                    x=[d*np.cos(ang)], y=[d*np.sin(ang)], z=[0],
                    mode="markers",
                    marker=dict(size=8, color=f"rgba(255,0,0,{s})"),
                    name="Echo"
                ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectratio=dict(x=1, y=1, z=0.5),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
        ),
        paper_bgcolor="black",
        margin=dict(l=0, r=0, t=0, b=0)
    )
    return fig

# Streamlit UI
st.set_page_config(page_title="3D Acoustic Radar", page_icon="🎤", layout="centered")
st.title("🎤 3D Acoustic Radar Dome Using Your Voice")
st.write("Clap or make a sharp sound. The system detects echoes and maps them in 3D.")

fs = 44100
duration = st.slider("Recording Duration (seconds)", 1, 5, 3)

if st.button("Record & Analyze"):
    st.info("🎙 Recording... Make your sound now!")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    st.success("✅ Recording complete!")
    st.audio(audio, sample_rate=fs)

    distances, strengths = find_echo_distances(audio, fs)
    if distances:
        st.write(f"**Detected distances (m):** {[round(d,2) for d in distances]}")

        radar_placeholder = st.empty()
        for sweep_angle in np.linspace(0, 2*np.pi, 60):
            fig = create_radar_3d(distances, strengths, sweep_angle, max_range=max(distances)+1)
            radar_placeholder.plotly_chart(fig, use_container_width=True)
            time.sleep(0.05)
    else:
        st.warning("⚠ No echoes detected. Try in a room with more reflections.")
