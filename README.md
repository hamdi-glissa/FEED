# Plateforme de préparation de données

Orchestrateur (cerveau) + 4 modules (muscles) + moteur de profilage partagé.

## Structure
- `backend/contract.py` : formats partagés (Profil, Consigne, Décision, Rapport)
- `backend/profiling/` : moteur de profilage (Epic 2)
- `backend/orchestrator/` : perception, garde-fous, décision (Epic 3)
- `backend/modules/` : nettoyage, analyse, étiquetage, fouille (Epics 4 à 8)
- `frontend/` : interface (Epic 9)

## Lancer
```
pip install -r requirements.txt
uvicorn backend.main:app --reload      # API
streamlit run frontend/app.py          # interface
pytest                                 # tests
```
(à lancer depuis la racine du projet)
