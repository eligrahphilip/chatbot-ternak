import re
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "eligrahphilip/chatbot-penyakit-ternak"   # ganti dengan repo Hugging Face Anda
AMBANG = 0.5

st.set_page_config(page_title="Chatbot Penyakit Ternak", page_icon="🐄")

@st.cache_resource
def muat():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
    kb = pd.read_csv("pengetahuan.csv").set_index("label")
    kamus = pd.read_csv("kamus.csv")
    pasangan = sorted(zip(kamus.informal.str.lower(), kamus.baku), key=lambda p: -len(p[0]))
    return tok, model, kb, pasangan

tok, model, kb, pasangan = muat()
id2label = {i: l for i, l in enumerate(sorted(kb.index))}
assert model.classifier.out_features == len(id2label), "Jumlah label tidak cocok"

def normalisasi(teks):
    teks = teks.lower()
    for a, b in pasangan:
        teks = re.sub(rf"\b{re.escape(a)}\b", b, teks)
    return teks

def jawab(jenis, cerita):
    x = tok(normalisasi(cerita), return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        prob = torch.softmax(model(**x).logits[0], dim=-1)
    mask = torch.tensor([id2label[i].startswith(jenis + " - ") for i in range(len(prob))])
    prob = prob * mask
    prob = prob / prob.sum()
    top = torch.topk(prob, 3)
    skor = [(id2label[i.item()], p.item()) for p, i in zip(top.values, top.indices)]
    label, p = skor[0]
    if p < AMBANG:
        return ("Gejala belum cukup jelas. Coba ceritakan lebih detail (bagian tubuh, "
                "nafsu makan, kotoran, sejak kapan) atau hubungi dokter hewan.")
    r = kb.loc[label]
    lain = ", ".join(f"{l.split(' - ')[1]} ({s:.0%})" for l, s in skor[1:])
    out = (f"### Dugaan awal: {r.penyakit} ({p:.0%})\n\n"
           f"**Ciri khas:** {r.gejala}\n\n"
           f"**Pencegahan / penanganan awal:** {r.pencegahan}\n\n")
    if r.wajib_lapor == "Ya":
        out += "**⚠️ Penyakit ini wajib dilaporkan ke dinas peternakan setempat.**\n\n"
    elif r.wajib_lapor == "Konsultasi":
        out += "**⚠️ Jika banyak ternak sakit atau mati mendadak, segera lapor ke dinas peternakan.**\n\n"
    out += f"*Kemungkinan lain: {lain}*\n\n"
    out += "_Ini hanya diagnosis awal berbasis perilaku, bukan pengganti dokter hewan._"
    return out

st.title("🐄 Chatbot Diagnosis & Pencegahan Awal Penyakit Ternak")
st.caption("Berbasis perilaku hewan (IndoBERT)")
jenis = st.sidebar.selectbox("Jenis ternak", ["Kambing", "Sapi", "Ayam"])

if "chat" not in st.session_state:
    st.session_state.chat = [("assistant", "Halo! Ceritakan perilaku ternak Anda, misalnya: "
                              "*kambing saya lemes, ga mau makan, mencret terus*.")]
for role, msg in st.session_state.chat:
    st.chat_message(role).markdown(msg)

if cerita := st.chat_input("Ceritakan perilaku ternak Anda..."):
    st.session_state.chat.append(("user", cerita))
    st.chat_message("user").markdown(cerita)
    balasan = jawab(jenis, cerita)
    st.session_state.chat.append(("assistant", balasan))
    st.chat_message("assistant").markdown(balasan)
