
from sklearn.model_selection import RandomizedSearchCV
from automl.trainer.model import model_entrainer
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical
from sklearn.metrics import confusion_matrix
import numpy as np
from automl.tuple import Data_set, type_enum
from concurrent.futures import ThreadPoolExecutor

def gb_trainer(model, dataset):
    """
    Entraine un XGBoostClassifier avec recherche d'hyperparamètres en 3 étapes :
    1. learning_rate + n_estimators
    2. max_depth + min_child_weight + gamma
    3. subsample + colsample_bytree + reg_alpha + reg_lambda
    4. Vote avec les 5 meilleurs modeles
    """

    # determiner le scoring selon le type de problème et l'equilibre
    if dataset.equilibre_labels:
        if dataset.type_probleme in [type_enum.MULTILABEL, type_enum.MULTICLASS]:
            scoring = 'f1_macro'
        else:  # BINARY_CLASSIFICATION
            scoring = 'accuracy'
    else:
        if dataset.type_probleme in [type_enum.MULTILABEL, type_enum.MULTICLASS]:
            scoring = 'f1_micro'
        else:
            scoring = 'f1'

    # ETAPE 1
    param_dist_1 = {
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'n_estimators': [50, 100, 150, 200, 250]
    }
    
    random_search_1 = RandomizedSearchCV(
        model,
        param_distributions=param_dist_1,
        n_iter=10,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1
    )
    random_search_1.fit(dataset.X_train, dataset.Y_train)
    best_params_1 = random_search_1.best_params_

    # ETAPE 2 
    param_dist_2 = {
        'learning_rate': [best_params_1['learning_rate']],
        'n_estimators': [best_params_1['n_estimators']],
        'max_depth': [3, 5, 7, 9, 12],
        'min_child_weight': [1, 3, 5, 7],
        'gamma': [0, 0.1, 0.2, 0.3, 0.5]
    }

    random_search_2 = RandomizedSearchCV(
        model,
        param_distributions=param_dist_2,
        n_iter=10,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1
    )
    random_search_2.fit(dataset.X_train, dataset.Y_train)
    best_params_2 = random_search_2.best_params_

    # ETAPE 3 
    search_spaces = {
        'learning_rate': [best_params_2['learning_rate']],
        'n_estimators': [best_params_2['n_estimators']],
        'max_depth': [best_params_2['max_depth']],
        'min_child_weight': [best_params_2['min_child_weight']],
        'gamma': [best_params_2['gamma']],
        'subsample': Real(0.6, 1.0),
        'colsample_bytree': Real(0.6, 1.0),
        'reg_alpha': Real(0, 1.0),
        'reg_lambda': Real(1e-3, 1.0)
    }

    bayes_search = BayesSearchCV(
        model,
        search_spaces=search_spaces,
        n_iter=20,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1
    )
    bayes_search.fit(dataset.X_train, dataset.Y_train)

    # Top 5 modèles
    results = bayes_search.cv_results_
    top_5_indices = np.argsort(results['mean_test_score'])[-5:][::-1]
    top_5_params = [results['params'][i] for i in top_5_indices]

    # Entrainer les modèles
    def train_single_model(params, model_class, X_train, Y_train, model_id):
        m = model_class(**params)
        m.fit(X_train, Y_train)
        return (f'model_{model_id}', m)

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [
            executor.submit(train_single_model, params, model.__class__, dataset.X_train, dataset.Y_train, i+1)
            for i, params in enumerate(top_5_params)
        ]
        top_5_models = [future.result() for future in futures]

    # VotingClassifier
    voting_model = VotingClassifier(estimators=top_5_models, voting='soft')
    voting_model.fit(dataset.X_train, dataset.Y_train)

    # Créer l'objet de retour
    trained_model = model_entrainer()
    trained_model.model_fiter = voting_model
    trained_model.hyperparameters = {
        'top_5_params': top_5_params,
        'best_from_bayes': bayes_search.best_params_
    }

    # Predictions et matrice de confusion
    predictions = voting_model.predict(dataset.X_dev)
    trained_model.confusion_matrix = confusion_matrix(dataset.Y_dev, predictions)

    return trained_model
