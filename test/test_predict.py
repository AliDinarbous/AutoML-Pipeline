"""
Test de la méthode predict() avec les données data_A
"""

import sys
import os
import numpy as np

# Ajouter le répertoire parent au path pour importer automl
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from automl import automl
from automl.data_retrive import load_data


def test_predict_with_data_A():
    """
    Test de la méthode predict() en utilisant les données de data_A
    """
    print("=" * 60)
    print("Test de la méthode predict() avec data_A")
    print("=" * 60)
    
    # Chemin vers les données et le modèle
    data_path = os.path.join(os.path.dirname(__file__), 'data_A')
    model_path = os.path.join(os.path.dirname(__file__), 'saved_model_data_A.pkl')
    
    # Étape 1: Charger ou entraîner le modèle
    if os.path.exists(model_path):
        print("\n1. Chargement du modèle sauvegardé...")
        automl.load_model(model_path, verbose=True)
        print("✓ Modèle chargé avec succès")
    else:
        print("\n1. Entraînement du modèle (première exécution)...")
        trained_model = automl.fit(data_path, verbose=True)
        
        # Sauvegarder le modèle pour les prochaines exécutions
        print("\nSauvegarde du modèle pour les prochaines exécutions...")
        automl.save_model(model_path)
        print("✓ Modèle sauvegardé")
    
    # Étape 2: Évaluer le modèle sur le jeu de test
    print("\n2. Évaluation du modèle...")
    metrics = automl.eval(verbose=True)
    
    # Étape 3: Charger les données de data_A pour prédiction
    print("\n3. Chargement des données pour prédiction...")
    X_data = load_data(data_path)
    print(f"Données chargées: {X_data.shape}")
    print(f"Premières lignes:\n{X_data.head()}")
    
    # Filtrer pour ne garder que les features (exclure les colonnes target_*)
    feature_cols = [col for col in X_data.columns if col.startswith('feature_')]
    X_data_features = X_data[feature_cols]
    print(f"Features seulement: {X_data_features.shape}")
    
    # Étape 4: Faire des prédictions avec la méthode predict()
    print("\n4. Prédictions avec la méthode predict()...")
    
    # Test avec un fichier .data directement
    print("\n4a. Test avec le fichier .data directement:")
    data_file = os.path.join(data_path, 'sample.data')
    predictions_from_file = automl.predict(data_file, verbose=True)
    print(f"Type de prédictions: {type(predictions_from_file)}")
    print(f"Nombre de prédictions: {len(predictions_from_file)}")
    print(f"Premières prédictions: {predictions_from_file[:5]}")
    
    # Test avec un répertoire (ancien comportement)
    print("\n4b. Test avec le répertoire (rétrocompatibilité):")
    predictions_from_path = automl.predict(data_path, verbose=True)
    print(f"Type de prédictions: {type(predictions_from_path)}")
    print(f"Nombre de prédictions: {len(predictions_from_path)}")
    print(f"Premières prédictions: {predictions_from_path[:5]}")
    
    # Test avec un tableau numpy
    print("\n4c. Test avec un tableau numpy:")
    X_array = X_data_features.values[:5]  # Prendre seulement les 5 premières lignes (features uniquement)
    predictions_from_array = automl.predict(X_array, verbose=True)
    print(f"Type de prédictions: {type(predictions_from_array)}")
    print(f"Nombre de prédictions: {len(predictions_from_array)}")
    print(f"Prédictions: {predictions_from_array}")
    
    # Étape 5: Vérifications de cohérence
    print("\n5. Vérifications de cohérence...")
    
    # Vérifier que le nombre de prédictions correspond au nombre d'échantillons
    assert len(predictions_from_file) == len(X_data_features), \
        f"Erreur: Nombre de prédictions ({len(predictions_from_file)}) != Nombre d'échantillons ({len(X_data_features)})"
    print("✓ Le nombre de prédictions correspond au nombre d'échantillons")
    
    # Vérifier que les prédictions sont cohérentes entre fichier .data et répertoire
    assert predictions_from_file == predictions_from_path, \
        "Erreur: Les prédictions diffèrent entre le fichier .data et le répertoire"
    print("✓ Les prédictions sont cohérentes entre fichier .data et répertoire")
    
    # Vérifier que les prédictions sont cohérentes avec le tableau numpy
    assert predictions_from_path[:5] == predictions_from_array, \
        "Erreur: Les prédictions diffèrent entre le répertoire et le tableau numpy"
    print("✓ Les prédictions sont cohérentes entre le répertoire et le tableau numpy")
    
    # Vérifier que les prédictions sont du bon type
    assert all(isinstance(pred, (int, float, list)) for pred in predictions_from_path), \
        "Erreur: Les prédictions ne sont pas du bon type"
    print("✓ Les prédictions sont du bon type")
    
    # Étape 6: Test de sauvegarde et rechargement avec un fichier temporaire
    print("\n6. Test de sauvegarde et rechargement (fichier temporaire)...")
    temp_model_path = os.path.join(os.path.dirname(__file__), 'temp_model.pkl')
    
    # Sauvegarder le modèle dans un fichier temporaire
    automl.save_model(temp_model_path)
    print(f"✓ Modèle sauvegardé dans {temp_model_path}")
    
    # Charger le modèle temporaire
    automl.load_model(temp_model_path, verbose=True)
    print("✓ Modèle rechargé")
    
    # Faire des prédictions avec le modèle rechargé
    predictions_after_load = automl.predict(X_array, verbose=False)
    assert predictions_after_load == predictions_from_array, \
        "Erreur: Les prédictions diffèrent après rechargement du modèle"
    print("✓ Les prédictions sont cohérentes après rechargement")
    
    # Nettoyer le fichier temporaire
    if os.path.exists(temp_model_path):
        os.remove(temp_model_path)
        print(f"✓ Fichier temporaire supprimé: {temp_model_path}")
    
    # Étape 7: Afficher les informations du modèle
    print("\n7. Informations du modèle...")
    model_info = automl.get_model_info()
    print("Informations du modèle:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
    print("✓ TOUS LES TESTS SONT PASSÉS AVEC SUCCÈS!")
    print("=" * 60)


def test_predict_error_handling():
    """
    Test de la gestion des erreurs de la méthode predict()
    """
    print("\n" + "=" * 60)
    print("Test de gestion des erreurs")
    print("=" * 60)
    
    # Réinitialiser l'état (simuler un redémarrage)
    automl._automl_state = {
        "dataset": None,
        "best_model": None,
        "trained_model": None,
        "is_fitted": False
    }
    
    # Test: Appeler predict() sans avoir entraîné le modèle
    print("\n1. Test: Appeler predict() sans entraînement...")
    try:
        automl.predict("dummy_path", verbose=False)
        print("✗ ERREUR: Une exception aurait dû être levée")
    except RuntimeError as e:
        print(f"✓ Exception attendue levée: {e}")
    
    print("\n" + "=" * 60)
    print("✓ Test de gestion des erreurs réussi")
    print("=" * 60)


if __name__ == "__main__":
    # Exécuter les tests
    test_predict_with_data_A()
    test_predict_error_handling()
