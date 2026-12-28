
from fonctions import Transform_vect_num
import torch
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.datasets import load_files
import torch.nn as nn
import os
from fonctions import load_images, hash_5_characters
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def train_random_forest(dataset_path, parametres):
    print("Chargement des données depuis :", dataset_path)
    data = load_files(
        dataset_path,
        load_content=False,
        shuffle=False
    )
    
    X = Transform_vect_num(data.filenames)
    y = data.target

    # Noms des classes
    class_names = data.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Entraînement démarré de Forêt aléatoire !")
    # Entraînement

    clf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(      
            **parametres
        )
    )

    #clf = RandomForestClassifier(
    #    **parametres
    #)

    clf.fit(X_train, y_train)

    print("Entraînement terminé !")

    #Évaluer les performances du modèle

    from sklearn.metrics import (
        classification_report,
        confusion_matrix
    )

    # Prédictions
    y_pred = clf.predict(X_test)

    # Rapport de classification
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names
        )
    )

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    print("Matrice de confusion :")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Matrice de confusion - Forêt aléatoire")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")

    #Visualiser la matrice de confusion

    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=45
    )
    plt.yticks(
        range(len(class_names)),
        class_names
    )
    plt.colorbar()
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, cm[i, j],
                    ha="center", va="center")
    plt.tight_layout()
    plt.show()


def train_resnet(dataset_path, parametres):
    print("récupération des données pour le réseau ResNet")
    data = load_files(
        dataset_path,
        load_content=False,
        shuffle=False
    )
    print(data.filenames.shape)
    print(data.target.shape)
    class_names = data.target_names

    X = load_images(data.filenames)
    y = data.target

    generator = torch.Generator().manual_seed(0)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    import matplotlib.pyplot as plt
    import numpy as np
    from tqdm.auto import tqdm

    # Si les pixels sont codés de 0 à 255, les ramener entre 0 et 1
    if X_tensor.max() > 1:
        X_tensor = X_tensor / 255.0

    #Convertir au format attendu par Pytorch : (N, C, H, W) au lieu de (N, H, W, C)
    X_tensor = X_tensor.permute(0, 3, 1, 2)


    # Graine aléatoire, pour la reproductibilité (tirage des exemples visualisés,
    # découpage train/test, initialisation des couches réentraînées, ordre des batches)
    torch.manual_seed(42)

    # weights.transforms() renvoie le pré-traitement (redimensionnement, normalisation)
    # attendu par le modèle pré-entraîné que nous utiliserons plus bas
    weights = parametres['weights']
    preprocess = weights.transforms()
    X_preprocessed = torch.stack([preprocess(img) for img in X_tensor])

    dataset = TensorDataset(X_preprocessed, y_tensor)

    #utiliser 80% des données pour l'entrainement et 20% pour le test
    n_train = len(dataset) * 80//100
    n_test = len(dataset) - n_train
    print("total",len(dataset))
    print("Entrainement",n_train)
    print("Test",n_test)
    train_dataset, test_dataset = random_split(dataset, [n_train, n_test], generator=generator)

    batch_size = 30

    loader = DataLoader(dataset, batch_size=30, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    #Chargement du modèle ResNet50 pré-entraîné sur ImageNet
    model = resnet50(**parametres)

    print("Classes :", train_loader.dataset.dataset.tensors[1].unique())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Matériel utilisé :", device)

    # remplace la sortie ImageNet par 10 classes.

    model.fc = nn.Linear(model.fc.in_features, len(data.target_names))
    model = model.to(device)

    # CrossEntropyLoss.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    filename = 'Garbage_ResNet50.pt'+hash_5_characters(dataset_path)
    if os.path.exists(filename):
        model.load_state_dict(torch.load(filename, map_location=device, weights_only=True))
    else:
        #Entrainement du modèle
        print("Entrainement du modèle ResNet50 !")
        for epoch in range(5):
            model.train()
            total_loss = 0

            for images, labels in tqdm(train_loader, desc="Entraînement"):
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"Époque {epoch + 1}, perte : {total_loss / len(train_loader):.4f}")

        torch.save(model.state_dict(), filename)

    # Évaluation finale sur le jeu de test
    print("Évaluation finale sur le jeu de test")
    model.eval()
    y_test, y_pred = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu()

            y_test.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
    )

    # Rapport de classification
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names
        )
    )

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 8))

    plt.imshow(cm, interpolation="nearest")

    plt.title("Matrice de confusion - ResNet50")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")

    #Visualiser la matrice de confusion

    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=45
    )
    plt.yticks(
        range(len(class_names)),
        class_names
    )
    plt.colorbar()
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, cm[i, j],
                    ha="center", va="center")

    plt.tight_layout()
    plt.show()


def train_mlp_classifier(dataset_path,parametres):
    print("Chargement des données depuis :", dataset_path)
    
    data = load_files(
        dataset_path,
        load_content=False,
        shuffle=False
    )
    print(data.filenames.shape)
    
    class_names = data.target_names

    X = Transform_vect_num(data.filenames)
    y = data.target

    print(X.shape)
    print(y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Entraînement démarré de Regression linéaire !")

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(      
            **parametres
        )
    )

    #param_grid = {
    #    "mlpclassifier__hidden_layer_sizes": [(512,), (1024,)]
    #}

    #grid = GridSearchCV(
    #    estimator=model,
    #    param_grid=param_grid,
    #   cv=5,
    #    scoring="accuracy",
    #    n_jobs=-1,
    #    verbose=1
    #)

    #grid.fit(X_train, y_train)

    model.fit(X_train, y_train)

    print("Fin d'entraînement !")

    #print("Meilleure taille :", grid.best_params_["mlpclassifier__hidden_layer_sizes"])
    #print("Meilleur score CV :", grid.best_score_)

    mlp = model.named_steps["mlpclassifier"]

    print("Nombre d'itérations :", mlp.n_iter_)
    print("Score de validation :", mlp.best_validation_score_)


    # Prédiction
    y_pred = model.predict(X_test)

    from sklearn.metrics import (
        classification_report,
        confusion_matrix
    )



    # Rapport de classification
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names
        )
    )

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 8))

    plt.imshow(cm, interpolation="nearest")

    plt.title("Matrice de confusion - Régression linéaire")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")

    #Visualiser la matrice de confusion
    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=45
    )
    plt.yticks(
        range(len(class_names)),
        class_names
    )
    plt.colorbar()
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, cm[i, j],
                    ha="center", va="center")
    plt.tight_layout()
    plt.show()

