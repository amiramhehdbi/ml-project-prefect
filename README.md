# Adult Census Income : Atelier 2 (Modularisation du code)

## Étape 01 : blocs du notebook -> fonctions

| Bloc du notebook CRISP-DM | Fonction (`model_pipeline.py`) |
|---|---|
| Phases 2-3 : chargement, nettoyage, `fnlwgt`, features, encodage, standardisation | `prepare_data()` |
| Phase 4 : Decision Tree (ou KNN) | `train_model()` |
| Phase 5 : Accuracy, Precision, Recall, F1, AUC + seuils | `evaluate_model()` |
| Phase 6 : sauvegarde (joblib) | `save_model()` |
| Phase 6 : rechargement | `load_model()` |
| Prédiction avec le modèle sauvegardé | `predict()` |

## Fichiers

```
prenom-nom-classe-ml_project/
├── venv/
├── requirements.txt
├── test_environment.py
├── model_pipeline.py      <- les fonctions
├── main.py                <- exécution via arguments CLI
├── pipeline_demo.ipynb    <- appel des fonctions étape par étape
├── data/                  <- adult.data, adult.test (téléchargés automatiquement)
├── model.joblib           <- créé par --train
└── preprocessor.joblib    <- créé par --prepare / --train
```

## Étape 02 : données

`prepare_data()` télécharge `adult.data` et `adult.test` depuis UCI.
Sans Internet dans WSL, copier les fichiers depuis Windows :

```bash
mkdir -p ~/prenom-nom-classe-ml_project/data
cp /mnt/c/Users/{nom_utilisateur}/Desktop/MlOps/adult.* ~/prenom-nom-classe-ml_project/data/
```

## Étape 06 : tests

```bash
source venv/bin/activate
python3 main.py --prepare      # Data prepared.
python3 main.py --train        # Model saved to model.joblib
python3 main.py --evaluate     # Accuracy + métriques
python3 main.py --predict      # prédictions sur le jeu de test
python3 main.py --train --model knn    # modèle KNN (comparaison)
jupyter notebook               # ouvrir pipeline_demo.ipynb
```
# Webhook integration test
Webhook demo 2026-12-04T11:20:36+01:00
