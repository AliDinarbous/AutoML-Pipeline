from automl.trainer.model import model_entrainer
from automl.tuple import type_enum

from sklearn.neighbors import KNeighborsClassifier

def knn_trainer(model, dataset) -> model_entrainer:
    """
    Entraîne un modèle KNN avec une recherche d'hyperparamètres et retourne le modèle entraîné.
    
    Args:
        model: Le modèle KNN à entraîner
        dataset: Le dataset contenant les données d'entraînement et de validation
        
    Returns:
        best_model: Le modèle KNN entraîné avec les meilleurs hyperparamètres
    """
    from sklearn.model_selection import GridSearchCV
    import numpy as np

    param_grid = {
        'n_neighbors': [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        'weights': ['uniform', 'distance'],
        'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
        'leaf_size': [10, 20, 30, 40, 50],
        'p': [1, 2, 3, 4, 5],
        'n_jobs': [5]
    }
    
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
    
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train, Y_train)
    
    trained_model = model_entrainer()
    trained_model.model_fiter = grid_search.best_estimator_
    trained_model.hyperparameters = grid_search.best_params_
    
    predictions = trained_model.model_fiter.predict(X_dev)
    
    from sklearn.metrics import confusion_matrix
    trained_model.confusion_matrix = confusion_matrix(Y_dev, predictions)
    
    return trained_model