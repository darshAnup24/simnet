import streamlit as st
import torch
import numpy as np
import pandas as pd

st.set_page_config(page_title="SimNet — Latency Predictor", page_icon="🔬")

MODEL_PATH = "/home/madhav/Documents/codehemangstyle/simnet/bak_models/CNN3_F_3_2_128_2_1_2_256_2_0_2_256_2_0_1_040821_best.pt"

# TorchScript model (expects flat vector: 111 context steps × 50 inst-length features = 5550)
model = None
try:
    model = torch.jit.load(MODEL_PATH)
    model.eval()
except Exception as e:
    st.error(f"Could not load model from `{MODEL_PATH}`: {e}")

ctx_len = 111
inst_len = 50
n_feat = ctx_len * inst_len

st.title("📊 SimNet — Instruction Latency Predictor")
st.markdown(
    "SimNet replaces slow cycle-accurate simulation with an ML model that predicts "
    "the latency of each instruction from static + dynamic processor state."
)

if model is None:
    st.stop()

st.success("✅ Model loaded successfully")

num_rows = st.slider("Number of instructions to simulate", min_value=1, max_value=50, value=10)

if st.button("Run Latency Prediction", type="primary"):
    # Generate a batch of instruction feature vectors (placeholder for real trace input)
    features = np.random.randn(num_rows, n_feat).astype(np.float32)

    @st.cache_data(show_spinner=False)
    def predict(feats: np.ndarray):
        t = torch.from_numpy(feats)
        with torch.no_grad():
            out = model(t)
        return out.cpu().numpy()

    latencies = predict(features)
    n_cols = latencies.shape[1]

    df = pd.DataFrame(latencies, columns=[f"latency_col_{i}" for i in range(n_cols)])
    df.index = df.index + 1
    df.index.name = "instruction #"

    st.subheader("Predicted Latencies (cycles)")
    st.dataframe(df, use_container_width=True)

    st.subheader("Latency Distribution")
    st.bar_chart(df.mean().rename("avg predicted latency"))

st.caption(
    "In a full run, the C++ simulator reads real gem5 `.qq`/`.tra` traces, calls this "
    "model per instruction, and runs a parallel ROB/SQ simulation to predict overall IPC."
)
