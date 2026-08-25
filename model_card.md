# Model Card — Prédiction du Churn Client

## Détails du modèle

- **Type de modèle** : Régression Logistique (scikit-learn)
- **Version** : 1.0.0
- **Date d'entraînement** : Août 2026
- **Hyperparamètres** (optimisés avec Optuna, 60 essais) :
  - C = 4,13
  - penalty = l1
  - solver = saga
  - class_weight = balanced
  - tol = 1,35e-05
  - max_iter = 1500
- **Calibration** : CalibratedClassifierCV (méthode isotonique, CV=5)
- **Développeur** : Nabou (Seynabou Gueye), Master 1 DSIA, ISI Dakar

## Utilisation prévue

**Usage principal** : identifier les clients à risque de résiliation
(churn) pour permettre au service marketing de cibler une campagne de
rétention.

**Utilisateurs prévus** : équipe marketing / rétention client d'un
opérateur télécom.

**Hors périmètre** : ce modèle ne doit pas être utilisé pour des décisions
individuelles automatisées sans supervision humaine (ex. refus de service),
ni transposé tel quel à un autre marché ou opérateur sans réentraînement.

## Données d'entraînement

- **Source** : Telco Customer Churn (IBM Sample, disponible sur Kaggle)
- **Taille** : 7043 clients, 21 colonnes brutes (20 features + cible)
- **Période** : instantané, pas de dimension temporelle explicite dans le
  dataset
- **Split** : 80% train (5634) / 20% test (1409), stratifié
- **Déséquilibre de classes** : ~26,5% de churn dans le dataset (train et
  test, grâce à la stratification)
- **Feature engineering** : ajout de `tenure_group` (ancienneté catégorisée
  en 4 tranches), seule feature retenue parmi 3 testées

## Métriques de performance

| Métrique | Valeur (validation croisée) |
|---|---|
| F2-score (métrique principale) | 0,7201 |
| Comparaison — baseline naïve | 0,0000 |
| Comparaison — régression logistique par défaut | 0,5574 |

**Seuil de décision retenu** : 0,15 (optimisé selon les coûts métier :
1 faux négatif ≈ 300€, 1 faux positif ≈ 20€), réduisant le coût total
estimé de 48% par rapport au seuil par défaut de 0,5.

## Performance par sous-groupe

D'après l'analyse d'erreurs (Mission 3) et l'analyse SHAP (Mission 4), le
modèle est **moins performant** sur les segments suivants :
- Clients avec une ancienneté "intermédiaire" (ni très récents, ni très
  fidèles) — profil sur-représenté parmi les faux négatifs (25 mois de
  tenure moyenne chez les FN, contre 18 mois pour l'ensemble des churners)
- Clients combinant plusieurs signaux "à risque" statistiquement (fibre
  optique, contrat mensuel, services streaming) mais restant fidèles dans
  les faits — sur-représentés parmi les faux positifs

Aucune analyse de performance par sous-groupe démographique (genre, senior
citizen) n'a révélé d'écart significatif — ces variables ont un pouvoir
prédictif très faible (information mutuelle proche de 0 pour `gender`).

## Limites connues

- **Absence de dimension temporelle** : le dataset est un instantané, sans
  historique de comportement dans le temps — le modèle ne capture aucune
  tendance ou évolution récente du client.
- **Stationnarité non garantie** : les patterns de churn identifiés
  (contrat, ancienneté, mode de paiement) peuvent évoluer avec des
  changements tarifaires ou concurrentiels (voir Mission 0, risque de
  concept drift).
- **Coûts d'erreur estimés grossièrement** : les montants de 300€ (FN) et
  20€ (FP) utilisés pour optimiser le seuil sont des ordres de grandeur,
  pas des coûts réels mesurés — à recalibrer avec des données financières
  réelles de l'opérateur.
- **Rappel imparfait** : même après optimisation, le modèle manque une
  partie des churners réels (faux négatifs), notamment sur le profil
  "ancienneté intermédiaire" identifié en Mission 3.
- **Explicabilité globale mais pas causale** : les valeurs SHAP expliquent
  la contribution de chaque feature à la prédiction, mais ne permettent
  pas d'affirmer une causalité (ex. réduire les charges d'un client ne
  garantit pas une baisse de son risque de churn).

## Qu'est-ce qu'une model card et pourquoi est-elle un standard ?

Une model card est un document standardisé qui accompagne un modèle de
machine learning, décrivant son usage prévu, ses données d'entraînement,
ses performances et ses limites — de façon analogue à une notice
d'utilisation d'un médicament. Elle a été formalisée par Mitchell et al.
dans *"Model Cards for Model Reporting"* (FAccT 2019). Elle est devenue un
standard car elle favorise la transparence, aide les utilisateurs à
évaluer si le modèle convient à leur cas d'usage, et documente les
biais ou limites potentielles avant un déploiement en production —
particulièrement important pour des décisions ayant un impact sur des
personnes réelles, comme le ciblage marketing ici.

## Plan de monitoring (production)

Voir section dédiée dans `rapport.md` (Mission 5) pour le détail des
signaux à surveiller (data drift, concept drift, performance drift) et les
outils recommandés (Evidently, WhyLogs).