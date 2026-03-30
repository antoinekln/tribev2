import streamlit as st
import torch
import numpy as np
import os
from pathlib import Path
from tribev2.demo_utils import TribeModel
from tribev2.plotting import PlotBrainPyvista, PlotBrainNilearn
import matplotlib.pyplot as plt

# Configuration de la page
st.set_page_config(page_title="TRIBE v2 - Brain Explorer", layout="wide")

st.title("🧠 TRIBE v2 : Explorateur de Cerveau 3D")
st.markdown("Interface interactive pour prédire l'activité fMRI à partir de vos stimuli (Vidéo ou Texte).")

# Création du dossier cache si inexistant
CACHE_FOLDER = Path("./cache")
CACHE_FOLDER.mkdir(exist_ok=True)

# --- Fonctions de Chargement ---
@st.cache_resource
def get_model(local_path="./tribev2_huggingface"):
    """Charge le modèle TRIBE v2 (localement par défaut)."""
    try:
        # On charge le modèle (il gère déjà le GPU/CPU tout seul)
        if Path(local_path).exists():
            st.sidebar.success(f"📍 Modèle local : {local_path}")
            model = TribeModel.from_pretrained(local_path, checkpoint_name="best.ckpt")
        else:
            st.sidebar.info("📥 Téléchargement facebook/tribev2...")
            model = TribeModel.from_pretrained("facebook/tribev2")
        return model
    except Exception as e:
        st.sidebar.error(f"Erreur lors du chargement du modèle : {e}")
        return None

def get_plotter(use_3d=True):
    """Initialise le plotter (3D PyVista ou 2D Nilearn)."""
    if use_3d:
        return PlotBrainPyvista(mesh="fsaverage5")
    else:
        return PlotBrainNilearn(mesh="fsaverage5")

# --- Barre latérale ---
st.sidebar.header("🔑 Authentification")
hf_token = st.sidebar.text_input("Hugging Face Token (hf_...)", type="password", help="Obligatoire pour LLaMA 3.2")

if hf_token:
    os.environ["HF_TOKEN"] = hf_token
    try:
        from huggingface_hub import login
        login(token=hf_token)
    except Exception as e:
        st.sidebar.error(f"Erreur login : {e}")

st.sidebar.divider()
st.sidebar.header("⚙️ Configuration")
mode_3d = st.sidebar.toggle("Activer le rendu 3D HD (PyVista)", value=True)
subject_id = st.sidebar.slider("Sujet cible (0-24)", 0, 24, 0, help="Le modèle a été entraîné sur 25 sujets.")
lang = st.sidebar.selectbox("Langue du stimulus", ["french", "english", "spanish"], index=0)

st.sidebar.divider()
st.sidebar.header("🎨 Visualisation")
n_steps = st.sidebar.slider("Nombre de timesteps à afficher", 1, 20, 8)
cmap = st.sidebar.selectbox("Palette de couleurs", ["hot", "magma", "viridis", "inferno"], index=0)
norm_val = st.sidebar.slider("Normalisation (Percentile)", 50, 100, 99)

# Chargement initial
model = get_model()
plotter = get_plotter(use_3d=mode_3d)

# --- Zone principale ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Entrée Stimulus")
    input_type = st.tabs(["📝 Texte", "🎥 Vidéo"])
    
    selected_stimulus = None
    
    with input_type[0]:
        text_input = st.text_area("Entrez un texte :", 
                                "Imaginez une forêt dense où le vent souffle doucement.")
        if text_input:
            text_path = CACHE_FOLDER / "input_text.txt"
            text_path.write_text(text_input, encoding="utf-8")
            selected_stimulus = {"type": "text", "path": text_path}
            
    with input_type[1]:
        uploaded_video = st.file_uploader("Uploader une vidéo", type=["mp4", "mov", "avi"])
        if uploaded_video:
            v_path = CACHE_FOLDER / uploaded_video.name
            with open(v_path, "wb") as f:
                f.write(uploaded_video.getbuffer())
            st.video(str(v_path))
            selected_stimulus = {"type": "video", "path": v_path}

with col2:
    st.subheader("🔮 Analyse et Brain Plot")
    if selected_stimulus and st.button("Lancer l'Analyse"):
        try:
            with st.spinner("1/2 - Extraction des événements et features..."):
                if selected_stimulus["type"] == "video":
                    df = model.get_events_dataframe(video_path=selected_stimulus["path"], language=lang)
                else:
                    df = model.get_events_dataframe(text_path=selected_stimulus["path"], language=lang)
            
            with st.spinner(f"2/2 - Prédiction pour le Sujet {subject_id}..."):
                # On force le sujet dans le dataframe pour la personnalisation
                df["subject"] = subject_id
                preds, segments = model.predict(events=df)
                
                # Visualisation
                p_batch = preds[:n_steps]
                s_batch = segments[:n_steps]
                
                views = ["left", "right", "dorsal", "ventral"] if mode_3d else ["left", "right"]
                
                fig = plotter.plot_timesteps(
                    p_batch, 
                    segments=s_batch, 
                    cmap=cmap, 
                    norm_percentile=norm_val, 
                    vmin=.5, 
                    show_stimuli=True,
                    views=views
                )
                
                st.pyplot(fig)
                
                st.success(f"Analyse terminée. {len(preds)} timesteps générés.")
                
        except Exception as e:
            if "gated repo" in str(e).lower() or "403" in str(e):
                st.error("🔒 Accès refusé à LLaMA 3.2. Veuillez vérifier votre Token Hugging Face et l'approbation de Meta.")
            else:
                st.error(f"Erreur : {str(e)}")
    else:
        st.info("Sélectionnez un stimulus et cliquez sur 'Lancer l'Analyse'.")

st.divider()
st.caption("TRIBE v2 - Meta Research Foundation Model for Neuroscience.")
