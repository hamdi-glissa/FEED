"""Interface (Streamlit).  Lancer :  streamlit run frontend/app.py"""
import requests
import streamlit as st

API = "http://localhost:8000"

st.title("Préparation de données")

file = st.file_uploader("Déposer un fichier CSV", type=["csv"])
module = st.selectbox("Module", ["cleaning", "analysis", "labeling", "mining"])

if file and st.button("Lancer"):
    info = requests.post(f"{API}/datasets", files={"file": (file.name, file.getvalue())}).json()
    decision = requests.post(
        f"{API}/datasets/{info['dataset_id']}/run", params={"module": module}
    ).json()
    st.write(decision["message"] or decision["action"])
    with st.expander("Vue avancée"):
        st.json(decision)

# TODO (Epic 9) : réclamation / suggestion (accepter ou ignorer), résultats,
#                 téléchargement, historique du pipeline
