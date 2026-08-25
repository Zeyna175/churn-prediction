import pytest
import pandas as pd
import numpy as np
import joblib
import os

# Chemin vers le pipeline sérialisé
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'pipeline_final.joblib')

@pytest.fixture(scope='module')
def pipeline():
    return joblib.load(MODEL_PATH)

@pytest.fixture
def sample_data():
    """Un échantillon de client valide, avec toutes les features attendues."""
    return pd.DataFrame([{
        'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'No',
        'tenure': 12, 'PhoneService': 'Yes', 'MultipleLines': 'No',
        'InternetService': 'DSL', 'OnlineSecurity': 'No', 'OnlineBackup': 'Yes',
        'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No',
        'StreamingMovies': 'No', 'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check', 'MonthlyCharges': 55.0, 'TotalCharges': 660.0,
        'tenure_group': '1-2ans'
    }])

def test_output_shape(pipeline, sample_data):
    """La sortie a la bonne forme (une prédiction par ligne d'entrée)."""
    preds = pipeline.predict(sample_data)
    assert preds.shape[0] == sample_data.shape[0]

def test_probabilities_in_range(pipeline, sample_data):
    """Les probabilités prédites sont bien dans [0, 1]."""
    proba = pipeline.predict_proba(sample_data)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))

def test_handles_missing_values(pipeline, sample_data):
    """Le pipeline gère les valeurs manquantes sans planter."""
    sample_with_nan = sample_data.copy()
    sample_with_nan.loc[0, 'TotalCharges'] = np.nan
    sample_with_nan.loc[0, 'OnlineSecurity'] = np.nan
    preds = pipeline.predict(sample_with_nan)
    assert preds is not None
    assert len(preds) == 1

def test_expected_features_present(sample_data):
    """Les features attendues par le pipeline sont bien présentes dans l'input."""
    expected_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges', 'tenure_group'
    ]
    for feature in expected_features:
        assert feature in sample_data.columns, f"Feature manquante : {feature}"

def test_reference_performance(pipeline):
    """La performance sur un mini-jeu de référence reste correcte (F2 minimal)."""
    from sklearn.metrics import fbeta_score

    df = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'WA_Fn-UseC_-Telco-Customer-Churn.csv'))
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['tenure_group'] = pd.cut(df['tenure'], bins=[-1, 12, 24, 48, 100], labels=['0-1an', '1-2ans', '2-4ans', '4ans+'])

    sample_ref = df.sample(200, random_state=42)
    X_ref = sample_ref.drop(columns=['customerID', 'Churn'])
    y_ref = sample_ref['Churn'].map({'Yes': 1, 'No': 0})

    y_pred_ref = pipeline.predict(X_ref)
    f2 = fbeta_score(y_ref, y_pred_ref, beta=2)

    assert f2 > 0.3, f"F2-score trop bas sur le jeu de référence : {f2:.4f}"