from sklearn.model_selection import GridSearchCV
from automl.trainer.model import model_entrainer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
from automl.tuple import Data_set, type_enum
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error


def lr_trainer(model, dataset):
    """
    Entraine une Linear Regression avec recherche d'hyperparamètres en une etape : 
    1. grid search sur fit_intercept
    2. appliquer un pca sur les features
    3. appliquer un polynomialFeatures sur les features
    4. comparer les trois model retourner le meilleur
    """

    # Préparer les données et aplatir Y si nécessaire
    X_train = np.array(dataset.X_train)
    Y_train = np.array(dataset.Y_train)
    if Y_train.ndim == 2 and Y_train.shape[1] == 1:
        Y_train = Y_train.ravel()
    
    X_dev = np.array(dataset.X_dev)
    Y_dev = np.array(dataset.Y_dev)
    if Y_dev.ndim == 2 and Y_dev.shape[1] == 1:
        Y_dev = Y_dev.ravel()

    # ETAPE 1 : grid search sur fit intercept
    param_dist = {
        'fit_intercept': [True, False]
    }

    grid_search = GridSearchCV(
        model,
        param_grid=param_dist,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )

    grid_search.fit(X_train, Y_train)
    best_params = grid_search.best_params_

    # Modele avec les meilleurs hyperparametres 
    best_model = model.set_params(**best_params)
    best_model.fit(X_train, Y_train)
    score_base = best_model.score(X_dev, Y_dev)

    # model avec pipeline PCA 
    pipeline_pca = Pipeline([
        ('pca', PCA()),
        ('reg', best_model)
    ])
    pipeline_pca.fit(X_train, Y_train)
    score_pca = pipeline_pca.score(X_dev, Y_dev)

    # model avec Pipeline PolynomialFeatures 
    pipeline_poly = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('reg', best_model)
    ])
    pipeline_poly.fit(X_train, Y_train)
    score_poly = pipeline_poly.score(X_dev, Y_dev)

    # selection du meilleur modele
    scores = {'base': score_base, 'pca': score_pca, 'poly': score_poly}
    best_key = max(scores, key=scores.get)

    if best_key == 'base':
        final_model = best_model
    elif best_key == 'pca':
        final_model = pipeline_pca
    else:
        final_model = pipeline_poly

    # Retour model trainer
    trained_model = model_entrainer()
    trained_model.model_fiter = final_model
    trained_model.hyperparameters = {'best_params': best_params}

    # metriques
    predictions = final_model.predict(X_dev)
    mse = mean_squared_error(Y_dev, predictions)
    mae = mean_absolute_error(Y_dev, predictions)
    r2 =  r2_score(Y_dev, predictions)
    trained_model.metrics = {"mse": mse,"mae": mae,"r2": r2}

    return trained_model
