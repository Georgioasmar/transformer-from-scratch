from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from course_helpers import load_data
from model import GPT

st.title("Inside a story Transformer")
st.caption("Inspect a prompt, trace attention and sample a continuation.")
if not Path("decoder.pt").exists():
    st.info("Run study.ipynb first to train the decoder. Keep its original corpus in data/.")
    st.stop()

@st.cache_resource
def load():
    data = load_data(vocab_size=8000)
    net = GPT(data["vocab_size"],48,192,3)
    net.load_state_dict(torch.load("decoder.pt",map_location="cpu",weights_only=True))
    return data,net.eval()

data,net = load()
prompt = st.text_input("Opening words","Once upon a time")
ids = data["encode"](prompt)[-48:]
if not ids:
    st.stop()
labels = [f"{i+1} · {data['itos'][v]}" for i,v in enumerate(ids)]
st.caption("Last 48 tokens · unfamiliar words share the unknown token")
st.write("  →  ".join(labels))
temperature = st.slider("Temperature",0.1,2.0,0.9)
layer = st.radio("Attention layer",[1,2,3],horizontal=True)
with torch.inference_mode():
    x = torch.tensor([ids])
    scores = net(x)[0,-1]
    attention = net.blocks[layer-1].sa.attn.squeeze(0).numpy()
    st.subheader("Which earlier words can each position see?")
    st.dataframe(pd.DataFrame(attention,index=labels,columns=labels).style.background_gradient(axis=None).format("{:.2f}"))
    prob,idx = (scores/temperature).softmax(-1).topk(8)
    st.subheader("Likely next tokens")
    st.bar_chart(pd.Series(prob.numpy(),index=[data["itos"][i] for i in idx.tolist()]))
    if st.button("Continue for 24 tokens"):
        for _ in range(24):
            p = (net(x[:,-48:])[:,-1]/temperature).softmax(-1)
            x = torch.cat([x,torch.multinomial(p,1)],dim=1)
        st.write(data["decode"](x[0].tolist()))
