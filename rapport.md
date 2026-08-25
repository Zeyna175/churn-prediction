# Rapport — Projet Final Supervised Learning
## Prédiction du churn client (Telco Customer Churn)

**Étudiante :** Seynabou Gueye
**Formation :** Master 1 DSIA — Institut Supérieur d'Informatique (ISI) Dakar
**Enseignant :** Ibrahima SY
**Année universitaire :** 2025–2026

---
---

## Mission 0 — Cadrage du problème

### Problème métier

Prédire, pour chaque client actif, sa probabilité de résiliation (churn) afin que
le service marketing lui adresse en priorité une offre de rétention ciblée.
La variable `Churn` est définie dans le dataset comme le fait qu'un client ait
résilié son contrat durant le dernier mois d'observation (`Churn = Yes/No`).

### Coûts d'erreur

| Erreur | Description | Coût estimé | Justification |
|---|---|---|---|
| Faux négatif (FN) | Client qui va churner, non détecté | ~300 € | Coût de remplacement : acquisition d'un nouveau client + perte de revenu récurrent (ARPU × durée restante estimée) |
| Faux positif (FP) | Client fidèle ciblé à tort | ~20 € | Coût d'une offre de rétention typique (remise, mois offert) |

Ratio approximatif : **1 FN ≈ 15 FP**. Le faux négatif est nettement plus grave :
manquer un churner coûte l'intégralité de sa valeur future, alors qu'une offre
envoyée à tort ne coûte que le prix de l'offre. Cette asymétrie oriente le
projet vers le **rappel** plutôt que la précision brute.

### Métrique

- **Métrique principale : F2-score** sur la classe `Churn = Yes` (pénalise
  davantage les faux négatifs, β=2, cohérent avec le ratio de coûts).
- **Métriques secondaires** :
  1. Rappel (recall) seul
  2. AUC-PR (plus informative que l'AUC-ROC en cas de déséquilibre modéré ~27%)
- **Seuil de performance visé (fixé a priori)** : Rappel ≥ 75 % sur la classe
  churn, avec précision ≥ 40 %.

### Risques & hypothèses

- **Stationnarité** : non garantie (changement tarifaire, concurrence) →
  risque de concept drift, à surveiller en Mission 5.
- **Latence** : pas de contrainte temps réel, un scoring batch suffit.
- **RGPD** : anonymisation des features, explicabilité nécessaire pour toute
  décision impactant le client.
- **Explicabilité** : nécessaire vis-à-vis du métier → justifie l'usage de
  SHAP en Mission 4.

---

## Mission 1 — Données et analyse exploratoire

### Profiling

- **Dimensions** : 7043 lignes × 21 colonnes.
- **Types** : 2 colonnes int64 (SeniorCitizen, tenure), 1 colonne float64
  (MonthlyCharges), 18 colonnes de type texte (str/object), dont `TotalCharges`
  qui est chargée par erreur comme texte alors qu'elle est numérique.
- **Valeurs manquantes** : `isnull().sum()` ne détecte aucun NaN au chargement,
  car les valeurs manquantes de `TotalCharges` sont encodées comme une chaîne
  vide `" "` plutôt qu'un vrai NaN. Après conversion en numérique
  (`pd.to_numeric(errors='coerce')`), on détecte **11 valeurs manquantes
  (0,16 % du total)**.
- **Explication** : les 11 clients concernés ont tous `tenure = 0`
  (nouveaux clients, aucun mois de facturation encore écoulé). Le montant
  total est donc logiquement absent, pas une erreur de saisie. Stratégie
  retenue : imputer `TotalCharges = 0` pour ces lignes (ou `tenure × MonthlyCharges`,
  ce qui donne le même résultat = 0).

### Détection de fuite de données

Calcul de l'information mutuelle entre chaque feature et la cible `Churn`.
Aucune feature ne présente un score anormalement élevé (max = 0,092 pour
`Contract`), ce qui exclut une fuite de données directe. Toutes les valeurs
sont cohérentes avec des variables connues **avant** la résiliation du client.

**Top 5 features les plus prédictives (information mutuelle)** :
1. Contract (0,092)
2. tenure (0,077)
3. OnlineSecurity (0,061)
4. TechSupport (0,059)
5. OnlineBackup (0,056)

### Analyse bivariée — Hypothèse 1 : Contract

**Hypothèse** : les clients en contrat mensuel churnent davantage que ceux
en contrat annuel.

**Vérification** : taux de churn par type de contrat :
- Month-to-month : 42,7 %
- One year : 11,3 %
- Two year : 2,8 %

**Conclusion** : hypothèse confirmée, avec un effet très marqué (rapport de
~15x entre Month-to-month et Two year). Cohérent avec le score
d'information mutuelle le plus élevé obtenu pour `Contract`.

### Analyse bivariée — Hypothèse 2 : tenure

**Hypothèse** : les clients avec une faible ancienneté churnent davantage
que les clients fidèles depuis longtemps.

**Vérification** : la distribution de `tenure` selon `Churn` montre un pic
massif de churners dans les tout premiers mois (0-2 mois), une décroissance
rapide ensuite, alors que les non-churners sont répartis plus uniformément
avec un pic important vers 70 mois (clients très fidèles).

**Conclusion** : hypothèse confirmée. Le risque de churn est concentré sur
les nouveaux clients — un signal fort pour le feature engineering (Mission 2),
par exemple une catégorisation de l'ancienneté en tranches
(nouveau/intermédiaire/fidèle).

**Chiffres** : ancienneté moyenne de 37,6 mois pour les non-churners contre
18,0 mois pour les churners (plus du double).

### Analyse bivariée — Hypothèse 3 : OnlineSecurity

**Hypothèse** : les clients sans OnlineSecurity churnent davantage que ceux
qui y ont souscrit.

**Vérification** : taux de churn par modalité :
- No : 41,8 %
- Yes : 14,6 %
- No internet service : 7,4 %

**Conclusion** : hypothèse confirmée. L'écart entre "No" et "Yes" est proche
d'un facteur 3. Les clients sans service de sécurité en ligne sont
nettement plus à risque — cohérent avec un moindre engagement/attachement
au bouquet de services souscrit.

### Analyse bivariée — Hypothèse 4 : PaymentMethod

**Hypothèse** : les clients qui paient par chèque électronique churnent
davantage que ceux qui paient par prélèvement automatique ou carte bancaire.

**Vérification** : taux de churn par mode de paiement :
- Electronic check : 45,3 %
- Mailed check : 19,1 %
- Bank transfer (automatic) : 16,7 %
- Credit card (automatic) : 15,2 %

**Conclusion** : hypothèse confirmée, de manière très marquée. Le paiement
par chèque électronique est associé à un taux de churn ~3x supérieur aux
paiements automatiques — probablement lié à un moindre engagement passif
du client (paiement actif répété vs prélèvement automatique).

### Synthèse — 3 insights majeurs

1. **L'engagement contractuel est le facteur dominant du churn.**
   Le type de contrat est la feature la plus discriminante (information
   mutuelle la plus élevée), avec un taux de churn de 42,7 % en contrat
   mensuel contre seulement 2,8 % en contrat 2 ans — un rapport de 15x.
   Le churn est structurellement un phénomène de "faible engagement",
   confirmé également par le mode de paiement (chèque électronique vs
   prélèvement automatique, rapport de 3x).

2. **Le risque de churn est concentré sur les nouveaux clients.**
   L'ancienneté moyenne des churners (18 mois) est deux fois plus faible
   que celle des non-churners (37,6 mois), avec un pic massif de
   résiliations dans les tout premiers mois. Les premiers mois de la
   relation client sont donc la période critique à surveiller pour la
   rétention.

3. **L'absence de services à valeur ajoutée (sécurité, support) est un
   signal d'alerte.** Les clients sans OnlineSecurity churnent 3x plus
   que ceux qui y ont souscrit (41,8 % vs 14,6 %). Ce type de service
   crée un attachement supplémentaire au-delà du simple abonnement
   internet/téléphone, réduisant la probabilité de départ.

**Conclusion transversale** : le profil type du client à risque combine
un contrat mensuel, une faible ancienneté, un paiement par chèque
électronique, et l'absence de services de sécurité/support — un profil
cohérent qui guidera le feature engineering en Mission 2 (ex. score
composite d'engagement, catégorisation de l'ancienneté).

---

## Mission 2 — Préparation et pipeline sans fuite de données

### Split d'abord

Split stratifié 80/20 réalisé avant toute transformation :
- Train : 5634 lignes, Test : 1409 lignes
- Taux de churn identique dans les deux ensembles (26,54 %), garanti par
  la stratification.

**Pourquoi avant toute transformation ?** Si les statistiques d'imputation,
d'encodage ou de scaling sont calculées sur l'ensemble des données avant le
split, elles intègrent de l'information provenant du test set. Le modèle
"voit" indirectement une partie du test au moment de l'entraînement, ce qui
gonfle artificiellement le score de test (fuite de données). Le test set
doit simuler des données réellement inédites, comme en production.

### Pipeline

ColumnTransformer construit avec deux sous-pipelines :
- **Numérique** (tenure, MonthlyCharges, TotalCharges) : imputation par la
  médiane + StandardScaler.
- **Catégoriel** (16 colonnes) : imputation par le mode + OneHotEncoder.

**Où les statistiques sont-elles apprises ?** Uniquement lors de l'appel
`.fit()` sur `X_train`. Sur `X_test`, seul `.transform()` est appelé,
réutilisant les statistiques apprises sur le train (aucun recalcul).

### Baseline (régression logistique)

Pipeline complet (ColumnTransformer + LogisticRegression) entraîné sur le
train, évalué sur le test :

| Métrique | Valeur |
|---|---|
| Accuracy | 0,81 |
| Précision (Churn) | 0,66 |
| Rappel (Churn) | 0,56 |
| F1 (Churn) | 0,60 |
| **F2-score (métrique principale)** | **0,576** |

**Constat** : le rappel (56 %) est le point faible — cohérent avec l'analyse
de Mission 0 : au seuil par défaut (0,5), le modèle favorise la précision
au détriment du rappel, alors que les faux négatifs sont les erreurs les
plus coûteuses. Ce sera retravaillé via l'ajustement du seuil (Mission 4).

**F2-score = 0,576 → c'est la valeur de référence à battre** pour les
prochaines missions (feature engineering, autres modèles, tuning).

### Feature engineering

3 features testées individuellement en validation croisée (F1 macro, 5 plis) :

| Feature | Score CV | Gain vs baseline (0,7313) |
|---|---|---|
| tenure_group (ancienneté catégorisée) | 0,7330 | +0,0017 ✅ retenue |
| nb_services (nombre de services souscrits) | 0,7311 | -0,0002 ❌ supprimée |
| charges_per_tenure (ratio charges/ancienneté) | 0,7312 | -0,0001 ❌ supprimée |

**Décision (rasoir d'Occam)** : seule `tenure_group` est conservée. Les deux
autres features n'apportent pas de gain réel — leur information est
probablement déjà capturée par les colonnes existantes (services
individuels, tenure et TotalCharges bruts). Elles sont donc écartées pour
garder le modèle simple et éviter la sur-paramétrisation inutile.

**Pipeline final de la Mission 2** :
- Numérique : tenure, MonthlyCharges, TotalCharges (imputation médiane + StandardScaler)
- Catégoriel : les 16 colonnes originales + tenure_group (imputation mode + OneHotEncoder)

---

## Mission 3 — Modélisation et comparaison rigoureuse

### Baseline naïve

Un DummyClassifier prédisant toujours la classe majoritaire (No Churn)
obtient :
- Accuracy : 73 % (trompeur — reflète simplement la proportion de la classe majoritaire)
- F2-score : 0,0000 (aucune détection de churn)

Cela confirme que l'accuracy seule ne suffit pas comme métrique en
cas de déséquilibre, et valide le choix du F2-score comme métrique
principale (Mission 0). Tout modèle ML doit significativement dépasser
ce F2-score de 0.

### Benchmark de modèles (validation croisée, StratifiedKFold 5 plis)

| Modèle | F2-score (moyenne ± écart-type) |
|---|---|
| **Régression Logistique** | **0,5574 ± 0,0314** |
| Forêt Aléatoire | 0,5060 ± 0,0239 |
| SVM | 0,5072 ± 0,0097 |

![Boxplot des scores par pli](../notebooks/images/boxplot_modeles.png)

**Modèle le plus performant en moyenne** : Régression Logistique.
**Modèle le plus stable** : SVM (écart-type le plus faible, boîte la plus
compacte sur le boxplot, aucun outlier visible). La régression logistique
présente la plus grande variance entre plis, avec deux valeurs aberrantes
(un pli exceptionnellement haut à ~0,61, un autre plus bas à ~0,51).

### Test statistique (Wilcoxon)

Comparaison des 2 meilleurs modèles (Régression Logistique vs SVM) sur les
scores F2 des 5 plis de validation croisée :

- Statistique de Wilcoxon : 0,0000
- p-valeur : 0,0625 → **non significatif** au seuil de 0,05

**Interprétation** : la régression logistique a été strictement meilleure
que le SVM sur les 5 plis sans exception (statistique = 0), mais avec
seulement 5 paires d'observations, la p-valeur minimale atteignable par le
test de Wilcoxon est justement 0,0625 — il est mathématiquement impossible
d'obtenir p < 0,05 avec n=5, même en cas de victoire totale sur tous les
plis. Le résultat est donc à interpréter avec prudence : l'avantage de la
régression logistique semble réel et consistant (0 défaite sur 5 plis),
mais la taille d'échantillon limite la puissance statistique du test.
Une validation croisée à 10 plis permettrait de trancher plus formellement.

### Analyse d'erreurs

Sur le test set (374 vrais churners), le modèle final (régression
logistique) manque **180 faux négatifs (48%)** — les erreurs les plus
coûteuses selon Mission 0.

**Profil des faux négatifs** :
- 75,6% sont en contrat Month-to-month (cohérent avec le profil à risque
  identifié en Mission 1, mais le modèle échoue quand même sur ce segment)
- 56% n'ont pas d'OnlineSecurity
- Ancienneté moyenne de 25,2 mois — plus élevée que la moyenne des
  churners du dataset entier (18 mois), suggérant que le modèle rate
  surtout les churners avec un profil "intermédiaire" (ni nouveaux, ni
  très fidèles) qui ressemblent statistiquement à des clients stables.
- MonthlyCharges moyen de 67,2€, sans profil extrême marqué.

**Piste d'amélioration suggérée** : cette analyse suggère qu'une feature
combinant tenure et contract (interaction) pourrait aider à mieux
distinguer les churners "intermédiaires" des clients stables — à explorer
en Mission 4 lors du tuning et de l'analyse SHAP.

---

## Mission 4 — Optimisation, calibration et interprétabilité

### Tuning (Optuna)

Optimisation de la régression logistique sur 6 hyperparamètres (C, penalty,
class_weight, tol, max_iter, l1_ratio pour elasticnet), 60 essais avec
MedianPruner, métrique optimisée : F2-score en validation croisée.

**Meilleurs paramètres** :
- C = 4,13
- penalty = l1
- class_weight = balanced
- tol = 1,35e-05
- max_iter = 1500

**Résultat** : F2-score = 0,7201 (contre 0,5574 pour le modèle par défaut
en Mission 3) — **gain de +0,1627**.

**Hyperparamètre le plus influent** : `class_weight='balanced'`, qui
pénalise davantage les erreurs sur la classe minoritaire (Churn) pendant
l'entraînement — cohérent avec l'objectif métier de Mission 0 (le rappel
prime sur la précision vu l'asymétrie des coûts FN/FP).

### Calibration

Le reliability diagram du modèle tuné (avant calibration) montre une
sous-estimation systématique dans la zone intermédiaire de probabilités
(0,4 à 0,8) : le modèle est trop confiant sur le risque de churn dans
cette zone — probablement un effet secondaire de `class_weight='balanced'`
qui gonfle les probabilités pour compenser le déséquilibre des classes.

Après application de `CalibratedClassifierCV` (méthode isotonique, CV=5),
la courbe suit fidèlement la diagonale de calibration parfaite sur
l'ensemble de la plage de probabilités.

**Pourquoi c'est important pour le ciblage marketing** : une probabilité de
churn fiable permet de prioriser réellement les offres de rétention selon
le niveau de risque (ex. offre plus généreuse pour un risque de 80% que
pour un risque de 50%). Un modèle mal calibré fausserait cette priorisation
même s'il classe correctement en Yes/No.

### Interprétabilité (SHAP)

**Top 10 features par importance globale (mean |SHAP value|)** :
1. MonthlyCharges (1,087)
2. InternetService_Fiber optic (0,952)
3. tenure (0,946)
4. Contract_Month-to-month (0,371)
5. StreamingMovies_Yes (0,341)
6. StreamingTV_Yes (0,312)
7. Contract_Two year (0,274, effet protecteur)
8. MultipleLines_Yes (0,253)
9. PaperlessBilling_No (0,169)
10. TotalCharges (0,163)

**Observation clé** : contrairement au classement d'information mutuelle
univariée de Mission 1 (dominé par Contract et tenure), SHAP révèle que
MonthlyCharges et InternetService_Fiber optic ont l'effet marginal le plus
fort une fois les autres variables prises en compte dans le modèle.
**Coefficient de MonthlyCharges = -1,27** (négatif) : à tenure et contrat
équivalents, des charges mensuelles **élevées sont associées à un risque de
churn plus faible**, et inversement.

**Summary plot — lecture** :
- MonthlyCharges **élevé** → **protège** du churn (SHAP négatif) ;
  MonthlyCharges **bas** → pousse vers le churn (SHAP positif)
- tenure élevée → protège du churn
- InternetService_Fiber optic (présence) → augmente le risque de churn,
  probablement lié à un coût plus élevé ou plus de concurrence sur ce
  segment
- Contract_Month-to-month (présence) → augmente le risque de churn
- Contract_Two year (présence) → effet protecteur net, réduit le risque
- Les features en bas du classement (services annexes, "No internet
  service") ont un impact marginal quasi nul, cohérent avec leur faible
  score d'information mutuelle en Mission 1.

### Explications individuelles (SHAP waterfall)

**Vrai Positif (client correctement identifié comme churner)** :
Prédiction finale f(x) = 0,273 (churn), partant d'une base E[f(X)] = -0,645.
Facteurs qui poussent vers le churn : MonthlyCharges bas pour ce client
(+0,87, contribution positive car charges en dessous de la moyenne),
tenure faible (+0,69), Contract_Month-to-month (+0,36), PaymentMethod_Electronic
check (+0,24). Facteur atténuant : InternetService_Fiber optic (-0,95), qui
n'a pas suffi à contrebalancer l'ensemble des autres signaux de risque.

**Vrai Négatif (client fidèle correctement identifié)** :
Prédiction finale f(x) = -2,08 (non-churn), largement en dessous du seuil.
Facteurs dominants qui protègent du churn : MonthlyCharges élevé pour ce
client (-2,04, contribution négative car charges au-dessus de la moyenne),
tenure élevée (-1,67), Contract_Two year (-0,66). Fait notable :
InternetService_Fiber optic pousse malgré tout vers le churn (+0,95) même
ici, mais reste largement insuffisant face aux deux facteurs protecteurs
dominants — illustre bien comment le modèle pondère des signaux parfois
contradictoires.

**Faux Positif (client fidèle prédit à tort comme churner)** :
Prédiction finale f(x) = 2,022 (churn prédit), alors que le client est
resté. Facteurs qui ont trompé le modèle : tenure faible (+1,08),
InternetService_Fiber optic (+0,95), StreamingTV_Yes (+0,44),
StreamingMovies_Yes (+0,39), Contract_Month-to-month (+0,36) — un profil
qui coche presque toutes les cases "à risque" statistiquement. Seul
MonthlyCharges élevé pour ce client (-1,45, contribution négative) tirait
vers le non-churn, mais insuffisant face à l'accumulation des autres
signaux. Illustre une limite du modèle : il capture bien les tendances
moyennes, mais certains clients individuels restent fidèles malgré un
profil globalement à risque (facteurs non observés dans les données :
satisfaction, absence d'alternative locale, etc.).

**Dependence plot — MonthlyCharges** :
Relation strictement linéaire et décroissante entre MonthlyCharges et sa
valeur SHAP (cohérent avec la nature linéaire de la régression logistique,
coefficient = -1,27) : plus MonthlyCharges augmente, plus la contribution
SHAP diminue (devient négative), donc plus le risque de churn prédit
diminue. Contrairement à l'intuition initiale, des charges mensuelles
élevées sont associées à une probabilité de churn plus faible dans ce
modèle (toutes choses égales par ailleurs). Explication probable : à
tenure et type de contrat équivalents, des charges élevées reflètent un
client ayant souscrit à plus de services (donc plus engagé/attaché),
plutôt qu'un simple facteur de coût qui pousserait à la résiliation. Ceci
illustre l'importance de distinguer corrélation univariée (Mission 1 : les
insights bivariés ne contrôlaient pas les autres variables) et effet
marginal dans un modèle multivarié.

### Choix du seuil de décision

Test de seuils de 0,05 à 0,90 par pas de 0,05, coût total calculé selon
les coûts métier de Mission 0 (FN = 300€, FP = 20€) :

| Seuil | FN | FP | Coût total |
|---|---|---|---|
| 0,05 | 2 | 842 | 17 440 € |
| 0,10 | 4 | 712 | 15 440 € |
| **0,15** | **9** | **628** | **15 260 € (minimum)** |
| 0,20 | 15 | 559 | 15 680 € |
| 0,50 (défaut) | 78 | 296 | 29 320 € |
| 0,90 | 344 | 9 | 103 380 € |

**Seuil optimal retenu : 0,15**, contre 0,5 par défaut.

**Justification** : le coût d'un faux négatif (300€) étant 15 fois
supérieur à celui d'un faux positif (20€), il est économiquement rationnel
d'abaisser fortement le seuil pour capturer un maximum de vrais churners
(9 FN au lieu de 78), quitte à cibler davantage de clients fidèles à tort
(628 FP au lieu de 296) — ce surcoût reste largement compensé par la
réduction des FN.

**Impact** : le passage du seuil 0,5 à 0,15 réduit le coût total de
29 320 € à 15 260 €, soit une **réduction de 48 %** — sans aucun
changement du modèle, uniquement par l'ajustement du seuil de décision.
Ce résultat confirme et quantifie l'intuition posée en Mission 0 : la
métrique et le seuil doivent être définis en fonction des coûts métier
réels, et non par défaut.

## Mission 5 — Déploiement, tests et monitoring

### Sérialisation

Pipeline final (régression logistique tunée, Mission 4) exporté avec
`joblib` dans `model/pipeline_final.joblib`, ainsi que le seuil de
décision optimal (0,15) dans `model/seuil_optimal.joblib`.

**Vérification** : après rechargement (`joblib.load`), les prédictions sur
le test set sont strictement identiques à celles du pipeline original
(`np.array_equal` = True). La sérialisation est donc fiable et
reproductible.
### Tests (pytest)

5 tests écrits dans `tests/test_api.py`, tous passants :

1. `test_output_shape` — la sortie a la bonne forme
2. `test_probabilities_in_range` — les probabilités sont dans [0, 1]
3. `test_handles_missing_values` — le pipeline gère les valeurs manquantes
4. `test_expected_features_present` — les features attendues sont présentes
5. `test_reference_performance` — F2-score > 0,3 sur un échantillon de référence (200 clients)

```
5 passed in 2.47s
```
### API REST (FastAPI)

3 endpoints exposés et testés avec curl :

**GET /health**
```json
{"status":"ok","version":"1.0.0"}
```

**GET /model-info**
```json
{"features_attendues": [...], "modele": "Régression Logistique (tunée avec Optuna)", "seuil_decision": 0.15, "metrique_principale": "F2-score", ...}
```

**POST /predict** (exemple : client contrat mensuel, tenure=12, MonthlyCharges=55€)
```json
{"prediction":"Churn","probabilite_churn":0.4898,"seuil_utilise":0.15}
```

L'API applique directement le seuil optimal (0,15) déterminé en Mission 4 :
ce client, avec une probabilité de 0,4898, est classé "Churn" car
0,4898 > 0,15 — il aurait été classé "No Churn" avec le seuil par défaut
de 0,5, illustrant concrètement l'impact du choix du seuil sur les
décisions opérationnelles.
### Monitoring

En production, trois types de dérive doivent être surveillés en continu :

**1. Data drift** (dérive des données d'entrée)
Vérifier que la distribution des features reçues par l'API reste cohérente
avec celle du train. Exemple : si la proportion de clients en contrat
mensuel augmente fortement, ou si de nouveaux `PaymentMethod` apparaissent,
le modèle peut devenir moins fiable sans que ses prédictions individuelles
semblent aberrantes.

**2. Concept drift** (dérive de la relation features → cible)
Le lien entre les features et le churn peut évoluer avec le temps (nouvelle
offre concurrente, hausse tarifaire) sans que la distribution des features
elle-même change. C'est la dérive la plus dangereuse car invisible sans
suivi de la performance réelle sur de nouvelles données étiquetées.

**3. Performance drift**
Suivre dans le temps le F2-score, le rappel et la précision sur les
nouvelles cohortes de clients (dès que le vrai statut de churn devient
connu, avec un délai). Une dégradation progressive de ces métriques est le
signal direct qu'un réentraînement est nécessaire.

**Outil recommandé** : Evidently AI (open-source), qui permet de générer
des rapports de data drift (test de Kolmogorov-Smirnov ou Population
Stability Index par feature) et de suivre les métriques de performance
dans le temps via des dashboards automatisés. Alternative : WhyLogs pour
un profiling léger et continu des données en production.

**Fréquence suggérée** : vérification hebdomadaire du data drift (aucune
dépendance au délai d'observation du churn), et suivi mensuel de la
performance réelle (une fois le statut de churn des clients confirmé).

## Questions de réflexion

### 1. Concept drift

Un modèle bon à l'entraînement peut se dégrader en production si la
relation entre les features et la cible change avec le temps — par
exemple si un concurrent lance une offre agressive, changeant le
comportement de résiliation sans que le profil des clients change. Le
modèle continue à appliquer des règles apprises sur le passé, devenues
obsolètes. À surveiller : l'évolution du F2-score/rappel réel dans le
temps (dès que le statut de churn des nouveaux clients est connu), et la
stabilité des coefficients/importances SHAP sur des réentraînements
périodiques.

### 2. Information mutuelle vs corrélation de Pearson

La corrélation de Pearson ne mesure que les relations **linéaires** entre
deux variables numériques. L'information mutuelle est plus générale : elle
capture **toute forme de dépendance statistique**, linéaire ou non, et
fonctionne aussi bien avec des variables catégorielles. Par exemple, une
relation en U (churn élevé aux âges extrêmes, faible au milieu) aurait une
corrélation de Pearson proche de 0 alors que l'information mutuelle
détecterait bien la dépendance.

### 3. No Free Lunch

Le théorème du No Free Lunch stipule qu'aucun algorithme n'est
universellement meilleur sur tous les problèmes possibles : la
performance d'un modèle dépend de la structure des données (linéarité,
bruit, interactions). C'est pourquoi ce projet compare 3 familles de
modèles différentes (linéaire, arbres, SVM) plutôt que de choisir un
algorithme a priori — seule l'évaluation empirique sur ce dataset précis
permet de déterminer lequel convient le mieux (ici, la régression
logistique, suggérant une structure globalement proche de la linéarité).

### 4. Fairness

Le modèle n'a pas été formellement audité pour l'équité, mais l'analyse
SHAP montre que les variables démographiques sensibles (`gender`,
`SeniorCitizen`) ont un pouvoir prédictif quasi nul (information mutuelle
proche de 0), limitant le risque de discrimination indirecte via ces
variables. Deux métriques pourraient être utilisées pour vérifier
formellement l'équité entre sous-groupes (ex. hommes/femmes) :
- **Demographic parity** : le taux de prédictions positives (churn) doit
  être similaire entre les sous-groupes, indépendamment du taux réel de
  churn.
- **Equalized odds** : le taux de vrais positifs et de faux positifs
  doivent être similaires entre les sous-groupes.
Ces métriques se mesurent en comparant les matrices de confusion du
modèle, calculées séparément pour chaque sous-groupe démographique.

### 5. Fuite de données — points de vigilance du pipeline

Les endroits où une fuite aurait pu s'introduire, et comment elle a été
évitée dans ce projet :
- **Split train/test** : effectué avant toute transformation (Mission 2)
  — évite que les statistiques de test influencent l'entraînement.
- **Imputation et scaling** : encapsulés dans un `Pipeline`/`ColumnTransformer`
  scikit-learn, `fit` uniquement sur le train — les statistiques
  (médiane, mode, moyenne/écart-type) ne voient jamais le test.
- **Feature engineering** (`tenure_group`) : basé sur une règle fixe
  (bins de `pd.cut`), appliquée identiquement au train et au test sans
  calculer de statistique sur l'ensemble des données.
- **Validation croisée** : le préprocesseur est réajusté à chaque pli
  (`Pipeline` complet passé à `cross_val_score`), pas de fuite entre
  plis d'entraînement et de validation.
- **Vérification explicite** (Mission 1) : calcul de l'information
  mutuelle pour détecter une feature "trop prédictive", qui
  aurait signalé une fuite directe — aucune détectée.