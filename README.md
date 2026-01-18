# AutoML-14

Pipeline AutoML automatique pour la classification (binaire, multiclass, multilabel) et la régression.

## Installation

```bash
conda env create -f env.yml
conda activate automl
```

## Utilisation

### 1. Utilisation directe en Python

```python
import automl

# Entraînement automatique
automl.fit("/chemin/vers/dataset.data")

# Évaluation sur le jeu de test
automl.eval()

# Prédiction sur un nouveau jeu de données
predictions = automl.predict("/chemin/vers/test.data")

# Sauvegarde du modèle
automl.save_model("mon_modele.joblib")

# Chargement d'un modèle sauvegardé
automl.load_model("mon_modele.joblib")
predictions = automl.predict("/chemin/vers/test.data")
```

#### Fonctions disponibles

| Fonction | Description |
|----------|-------------|
| `fit(data_path, verbose=True)` | Charge les données, sélectionne et entraîne le meilleur modèle |
| `eval(verbose=True)` | Évalue le modèle sur le jeu de test et retourne un dictionnaire de métriques |
| `predict(data_path_or_array, verbose=True)` | Fait des prédictions sur de nouvelles données (chemin ou array). Retourne une liste |
| `save_model(filepath)` | Sauvegarde le modèle entraîné (format joblib) |
| `load_model(filepath, verbose=True)` | Charge un modèle sauvegardé. Permet ensuite d'utiliser `predict()` et `eval()` |
| `get_model_info()` | Retourne les informations sur le modèle (type, hyperparamètres, etc.) |

### 2. Exécution sur cluster SLURM

```bash
cd autolm-14
sbatch run_automl.slurm
```

Le script lance automatiquement l'entraînement sur les 5 datasets (data_A à data_E) en parallèle.

#### Consulter les résultats

```bash
# Voir les sorties
cat automl_<JOB_ID>_<TASK_ID>.out

# Voir les erreurs
cat automl_<JOB_ID>_<TASK_ID>.err
```

## Format des données

Le répertoire de données doit contenir :

```
dataset/
├── nom.data       # Features (valeurs séparées par espaces)
├── nom.solution   # Labels/Targets
└── nom.type       # Type de chaque colonne (Numerical/Categorical/Binary)
```

## Types de problèmes supportés

- **Classification binaire** : 1 colonne target avec valeurs 0/1
- **Multiclass** : 1 colonne target ou one-hot encoding
- **Multilabel** : Plusieurs colonnes target binaires
- **Régression** : 1 colonne target avec valeurs continues

## Modèles utilisés

| Classification | Régression |
|---------------|------------|
| SVC | LinearRegression |
| KNeighborsClassifier | RandomForestRegressor |
| GaussianNB | GradientBoostingRegressor |
| RidgeClassifier | |
| RandomForestClassifier | |
| GradientBoostingClassifier | |
| LogisticRegression | |

## Exemple complet

```python
import automl

# === Entraînement ===
automl.fit("/info/corpus/ChallengeMachineLearning/data_A/data_A.data")

# === Évaluation ===
metrics = automl.eval()
print(f"Accuracy: {metrics['accuracy']:.4f}")

# === Sauvegarde ===
automl.save_model("mon_modele.joblib")

# === Prédiction sur un fichier de test ===
path_test = "/info/corpus/ChallengeMachineLearning/data_A/data_A_test.data"
predictions = automl.predict(path_test)
print(f"Nombre de prédictions: {len(predictions)}")

# === Informations sur le modèle ===
info = automl.get_model_info()
print(f"Type de modèle: {info['model_type']}")
print(f"Hyperparamètres: {info['hyperparameters']}")
```

### Utilisation avec un modèle sauvegardé

```python
import automl

# Charger un modèle précédemment entraîné
automl.load_model("mon_modele.joblib")

# Faire des prédictions directement
predictions = automl.predict("/chemin/vers/nouvelles_donnees.data")
```

## Auteurs

Équipe AutoLM-14 - Master 1 Informatique, Université du Mans
