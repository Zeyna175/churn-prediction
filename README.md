# Prédiction du Churn Client — Telco Customer Churn

Projet final du module Supervised Learning (Master IA) — pipeline complet
de la donnée brute à un modèle prédictif déployé en API.

## Problème

Prédire, pour chaque client d'un opérateur télécom, sa probabilité de
résiliation (churn), afin de cibler une campagne de rétention. Dataset :
Telco Customer Churn (IBM Sample, ~7043 clients, ~20 features).

Voir `rapport.md` pour le détail complet du cadrage métier (coûts
d'erreur, métrique choisie, seuil).

## Données

- Source : [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Fichier attendu : `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Modèle

- **Algorithme** : Régression Logistique, hyperparamètres optimisés avec
  Optuna (60 essais, F2-score en validation croisée)
- **Métrique principale** : F2-score (privilégie le rappel, cohérent avec
  l'asymétrie des coûts d'erreur métier)
- **Performance** : F2-score = 0,7201 (validation croisée)
- **Seuil de décision** : 0,15 (optimisé selon les coûts métier, voir
  Mission 4 du rapport)
- **Calibration** : CalibratedClassifierCV (méthode isotonique)
- **Interprétabilité** : analyse SHAP complète (voir rapport)

## Structure du dépôt

churn-prediction/
├── data/raw/ # Dataset brut
├── notebooks/ # Notebooks des missions 1 à 4
│ ├── 01_eda.ipynb
│ ├── 02_pipeline_baseline.ipynb
│ ├── 03_modeling.ipynb
│ └── 04_tuning_shap.ipynb
├── src/ # Modules Python réutilisables
├── tests/ # Tests pytest
│ └── test_api.py
├── api/ # API FastAPI
│ └── main.py
├── model/ # Pipeline et seuil sérialisés (joblib)
│ ├── pipeline_final.joblib
│ └── seuil_optimal.joblib
├── rapport.md # Rapport complet du projet (6 missions)
├── model_card.md # Model card
├── README.md # Ce fichier
├── requirements.txt # Dépendances (versions épinglées)
└── .gitignore


## Installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancer l'API

```powershell
uvicorn api.main:app --reload
```

L'API est accessible sur `http://127.0.0.1:8000`.

### Endpoints disponibles

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Statut de l'API et version |
| POST | `/predict` | Prédiction de churn pour un client (JSON) |
| GET | `/model-info` | Métadonnées du modèle (features, performance, seuil) |

### Exemple d'appel — GET /health

```powershell
curl http://127.0.0.1:8000/health
```

Réponse :
```json
{"status":"ok","version":"1.0.0"}
```

### Exemple d'appel — GET /model-info

```powershell
curl http://127.0.0.1:8000/model-info
```

### Exemple d'appel — POST /predict

```powershell
curl -Method POST -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":55.0,"TotalCharges":660.0,"tenure_group":"1-2ans"}'
```

Réponse :
```json
{"prediction":"Churn","probabilite_churn":0.4898,"seuil_utilise":0.15}
```

## Lancer les tests

```powershell
pytest tests/test_api.py -v
```

5 tests couvrant :
1. Forme de la sortie
2. Plage des probabilités ([0, 1])
3. Gestion des valeurs manquantes
4. Présence des features attendues
5. Performance sur un jeu de référence (F2-score > 0,3)

## Reproduire l'entraînement

Exécuter les notebooks dans l'ordre :
1. `notebooks/01_eda.ipynb` — analyse exploratoire
2. `notebooks/02_pipeline_baseline.ipynb` — pipeline et baseline
3. `notebooks/03_modeling.ipynb` — benchmark de modèles
4. `notebooks/04_tuning_shap.ipynb` — tuning, calibration, SHAP, sérialisation du modèle final

## Documentation complémentaire

- `rapport.md` — rapport complet (cadrage, EDA, pipeline, modélisation,
  tuning, SHAP, déploiement, questions de réflexion)
- `model_card.md` — model card (données d'entraînement, performance par
  sous-groupe, limites connues)

## Auteur

Nabou (Seynabou Gueye) — Master 1 DSIA, Institut Supérieur d'Informatique
(ISI) Dakar



