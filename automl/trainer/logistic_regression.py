from sklearn.model_selection import RandomizedSearchCV
from automl.trainer.model import model_entrainer
from sklearn.ensemble import VotingClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical
from sklearn.metrics import confusion_matrix
import numpy as np
from automl.tuple import Data_set, type_enum
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report

def logreg_trainer(model, dataset):
    """
    Entraine une logistic regression avec recherche d'hyperparamètres en 2 etapes : 
    1. randomizedSearch sur C 
    2. bayesianSearch sur C
    3. appliquer un kbest sur les features 
    4. comparer le model avec kbest et sans kbest retourner le meilleur
    """
    # RECONNAITRE LE TYPE DU PROBLEME ET L'EQUILIBRE POUR DETERMINER LES METRIQUES
    # equilibre_labels=True signifie dataset équilibré, False signifie déséquilibré
    if dataset.equilibre_labels:
        # Dataset équilibré : pas besoin de pondération
        model.set_params(class_weight=None)
        if dataset.type_probleme in [type_enum.MULTILABEL, type_enum.MULTICLASS]:
            scoring = 'f1_macro'
        else:  # BINARY_CLASSIFICATION
            scoring = 'accuracy'
    else:
        # Dataset déséquilibré : utiliser class_weight='balanced'
        model.set_params(class_weight='balanced')
        if dataset.type_probleme in [type_enum.MULTILABEL, type_enum.MULTICLASS]:
            scoring = 'f1_weighted'
        else:  # BINARY_CLASSIFICATION
            scoring = 'f1'

    # Préparer les données et adapter le format de Y selon le type de problème
    X_train = np.array(dataset.X_train)
    Y_train_raw = np.array(dataset.Y_train)
    X_dev = np.array(dataset.X_dev)
    Y_dev_raw = np.array(dataset.Y_dev)
    
    # Adapter le format de Y selon le type de problème
    if dataset.type_probleme == type_enum.MULTICLASS:
        # Pour multiclass : si one-hot encoding, convertir en indices
        if Y_train_raw.ndim == 2 and Y_train_raw.shape[1] > 1:
            Y_train = np.argmax(Y_train_raw, axis=1)
            Y_dev = np.argmax(Y_dev_raw, axis=1)
        elif Y_train_raw.ndim == 2 and Y_train_raw.shape[1] == 1:
            Y_train = Y_train_raw.ravel()
            Y_dev = Y_dev_raw.ravel()
        else:
            Y_train = Y_train_raw
            Y_dev = Y_dev_raw
    else:
        # Pour classification binaire
        if Y_train_raw.ndim == 2 and Y_train_raw.shape[1] == 1:
            Y_train = Y_train_raw.ravel()
            Y_dev = Y_dev_raw.ravel()
        else:
            Y_train = Y_train_raw
            Y_dev = Y_dev_raw

    # ETAPE 1 : Randomized Search sur C 
    param_dist_1 = {
        'C': np.logspace(-4, 4, 50),
        'penalty': ['l2']
    }

    random_search = RandomizedSearchCV(
        model,
        param_distributions=param_dist_1,
        n_iter=20,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1
    )

    random_search.fit(X_train, Y_train)
    best_params_rs = random_search.best_params_

    # ETAPE 2 : Bayesian Optimization sur C
    model.set_params(**best_params_rs)

    search_spaces = {
        'C': Real(
            max(1e-4, best_params_rs['C'] / 10),
            best_params_rs['C'] * 10,
            prior='log-uniform'
        )
    }

    bayes_search = BayesSearchCV(
        model,
        search_spaces=search_spaces,
        n_iter=25,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1
    )

    bayes_search.fit(X_train, Y_train)
    best_model = bayes_search.best_estimator_

    # Model sans selection de features
    best_model.fit(X_train, Y_train)
    score_no_kbest = best_model.score(X_dev, Y_dev)

    # Avec selection de features, on garde les features les plus correlles avec le cible
    pipeline_kbest = Pipeline([
        ('kbest', SelectKBest(score_func=f_classif)),
        ('clf', best_model)
    ])

    param_k = {
        'kbest__k': [5, 10, 20, 'all']
    }

    kbest_search = RandomizedSearchCV(
        pipeline_kbest,
        param_distributions=param_k,
        n_iter=4,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1
    )

    kbest_search.fit(X_train, Y_train)
    score_kbest = kbest_search.score(X_dev, Y_dev)

    # model sans Kbest vs model avec kbest
    if score_kbest > score_no_kbest:
        final_model = kbest_search.best_estimator_
    else:
        final_model = best_model

    # trained model remplissage d'attribut
    trained_model = model_entrainer()
    trained_model.model_fiter = final_model
    trained_model.hyperparameters = {'best_params': bayes_search.best_params_,}

    predictions = final_model.predict(X_dev)
    trained_model.metrics = classification_report(Y_dev, predictions, output_dict=True)

    return trained_model
