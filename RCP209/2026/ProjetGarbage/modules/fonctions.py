# . Fonctions utilisées pour Lire et transformer les images par la suite

import hashlib
import numpy as np
from PIL import Image
import os
from sklearn.datasets import load_files
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import csv
import shutil
from matplotlib.pyplot import imsave
from skimage.feature import hog


def copy_directory(source_dir, destination_dir):
    """Copie récursivement un répertoire dans un autre."""
    shutil.copytree(source_dir, destination_dir, dirs_exist_ok=True)


def Transform_vect_num(imgs):
    vectors = []
    for img_path in imgs:
        with Image.open(img_path) as img:
            vectors.append(np.array(img).flatten())
    return np.array(vectors)


def load_images(imgs):
    images = []

    for img_path in imgs:
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img = img.resize((32, 32))
            img_array = np.array(img)
            images.append(img_array)

    return np.array(images)


def hash_5_characters(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:5]


# Redimensionnement des images dans un dataset et enregistrer
def resize_images(source_dir, destination_dir,target_size):

    print("Redimensionnement des images dans un dataset en ", target_size)
    # Extensions des images acceptées
    extensions = (".jpg", ".jpeg")

    # Compteur
    total_images = 0
    errors = 0

    # Parcours des dossiers et sous-dossiers
    for root, dirs, files in os.walk(source_dir):

        # Reproduire l'arborescence
        relative_path = os.path.relpath(root, source_dir)
        output_folder = os.path.join(destination_dir, relative_path)

        os.makedirs(output_folder, exist_ok=True)
        for file in files:
            if file.lower().endswith(extensions):
                image_path = os.path.join(root, file)
                output_path = os.path.join(output_folder, file)
                try:
                    # Ouvrir l'image
                    with Image.open(image_path) as img:

                        # Conversion en RGB
                        img = img.convert("RGB")

                        # Redimensionnement
                        img = img.resize(
                            target_size,
                            Image.Resampling.LANCZOS
                        )

                        # Enregistrement
                        img.save(output_path, quality=95)

                        total_images += 1

                except Exception as e:
                    errors += 1
                    print(f"Erreur : {image_path} : {e}")

    print("Redimensionnement terminé !")
    print("Nombre d'images traitées :", total_images)
    print("Nombre d'erreurs :", errors)
    print("Répertoire de destination :", destination_dir)


def balance_dataset(dataset_path, datasettarget_path):

    shutil.copytree(dataset_path, datasettarget_path, dirs_exist_ok=True)
    
    data = load_files(
        datasettarget_path,
        load_content=False,
        shuffle=False
    )

    class_names = data.target_names
    
    print ("Chemin : ",datasettarget_path)
    print("Nombre Total d'images initiales:", len(data.filenames))
    print("Nombre Total de classes initiales:", len(data.target))
    print("Classes :", data.target_names)

    # Extraire 20% aléatoirement pour nos besoin d'évaluation des modèles 

    X = np.array(data.filenames)
    y = np.array(data.target)

    # Identifier les classes et leurs effectifs
    classes, counts = np.unique(y, return_counts=True)

    print("Effectifs avant équilibrage :")
    for c in classes:
        print(data.target_names[c], np.sum(y == c))

    # Nombre d'échantillons de la plus petite classe
    min_count = counts.min()

    # Extraire le même nombre d'échantillons pour chaque classe
    rng = np.random.RandomState(42)

    indices = np.concatenate([
        rng.choice(np.where(y == c)[0], min_count, replace=False)
        for c in classes
    ])

    # Mélanger les indices
    rng.shuffle(indices)

    for i, img_path in enumerate(data.filenames):

        # Supprimer les images non sélectionnées
        if i not in indices:
            os.remove(img_path)

    data = load_files(
        datasettarget_path,
        load_content=False,
        shuffle=False
    )

    print("Nombre Total d'images :", len(data.filenames))
    print("Nombre Total de classes :", len(data.target))
    print("Classes :", data.target_names)

    X_balanced = X[indices]
    y_balanced = y[indices]

    print("Effectifs après équilibrage :")
    for c in classes:
        print(data.target_names[c], np.sum(y_balanced == c))


def report_dataset_statistics(dataset_path):

    # Chargement des chemins et des labels
    data = load_files(
        dataset_path,
        load_content=False,
        shuffle=True
    )

    # Récupération des chemins des images
    image_paths = data.filenames

    # Récupération des labels
    labels = data.target

    # Noms des classes
    class_names = data.target_names

    print("Nombre d'images :", len(image_paths))
    print("Nombre de classes :", len(class_names))
    print("Classes :", class_names)

    class_counts = Counter(labels)

    for i, class_name in enumerate(class_names):
        print(f"{class_name} : {class_counts[i]} images")

    print("Dimension des images")

    image_dimensions = []

    for path in image_paths:
        try:
            img = Image.open(path)
            width, height = img.size
            channels = len(img.getbands())

            image_dimensions.append(
                (width, height, channels)
            )

        except Exception as e:
            print("Image non valide :", path)

    df_dimensions = pd.DataFrame(
        image_dimensions,
        columns=["Largeur", "Hauteur", "Canaux"]
    )

    print(df_dimensions.describe())
    print(
        df_dimensions.value_counts().head(10)
    )

    print("Distribution des classes")

    class_distribution = pd.DataFrame({
        "Classe": class_names,
        "Nombre_images": [
            class_counts[i] for i in range(len(class_names))
        ]
    })

    class_distribution["Pourcentage"] = (
        class_distribution["Nombre_images"] /
        class_distribution["Nombre_images"].sum()
    ) * 100

    print(class_distribution)

    print ("Visualisation de la distribution")

    # Calcul du nombre d'images par classe
    class_counts = np.bincount(labels)

    # Visualisation
    plt.figure(figsize=(12, 6))

    plt.bar(class_names, class_counts)

    plt.title("Distribution des images par classe")
    plt.xlabel("Classes")
    plt.ylabel("Nombre d'images")

    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

    print("Visualisation de la distribution en pourcentage")
    plt.figure(figsize=(8, 8))

    plt.pie(
        class_distribution["Nombre_images"],
        labels=class_distribution["Classe"],
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Répartition des images par classe")
    plt.show()

    print("Déterminer si le dataset est équilibré")
    max_images = class_distribution["Nombre_images"].max()
    min_images = class_distribution["Nombre_images"].min()

    print("Classe majoritaire :",
        class_distribution.loc[
            class_distribution["Nombre_images"].idxmax(),
            "Classe"
        ])

    print("Classe minoritaire :",
        class_distribution.loc[
            class_distribution["Nombre_images"].idxmin(),
            "Classe"
        ])

    print("Ratio de déséquilibre :", round(max_images / min_images, 2))

    print(" étude des idmensions des images")

    dimensions = []

    for path in image_paths:
        try:
            with Image.open(path) as img:
                dimensions.append(img.size)
        except Exception:
            continue

    dimension_counts = Counter(dimensions)

    print("Nombre de dimensions différentes :",
        len(dimension_counts))

    print("\nDimensions les plus fréquentes :")

    for dimension, count in dimension_counts.most_common(10):
        print(dimension, ":", count, "images")


def extract_hog_features(source_dir, destination_dir):
    extensions = (".jpg", ".jpeg")

    os.makedirs(destination_dir, exist_ok=True)

    total_images = 0
    errors = 0
    feature_sizes = set()
    index_path = os.path.join(destination_dir, "hog_index.csv")

    with open(index_path, "w", newline="", encoding="utf-8") as index_file:
        writer = csv.writer(index_file)
        writer.writerow(["relative_path", "hog_file", "feature_size"])

        for root, _, files in os.walk(source_dir):
            relative_folder = os.path.relpath(root, source_dir)
            output_folder = os.path.join(destination_dir, relative_folder)
            os.makedirs(output_folder, exist_ok=True)

            for filename in files:
                if not filename.lower().endswith(extensions):
                    continue

                image_path = os.path.join(root, filename)
                relative_path = os.path.relpath(image_path, source_dir)
                output_path = os.path.join(output_folder, filename)

                try:
                    with Image.open(image_path) as img:
                        img = img.convert("RGB")
                        image_array = np.asarray(img)

                    features, hog_image = hog(
                        img,
                        orientations=9,
                        pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2),
                        block_norm="L2-Hys",
                        transform_sqrt=True,
                        feature_vector=True,
                        visualize=True,
                        channel_axis=-1
                    )

                    imsave(output_path, hog_image)

                    feature_sizes.add(features.shape[0])

                    writer.writerow([
                        relative_path,
                        os.path.relpath(output_path, destination_dir),
                        features.shape[0]
                    ])

                    total_images += 1

                except Exception as e:
                    errors += 1
                    print(f"Erreur : {image_path} : {e}")

    print("Extraction HOG terminée")
    print("Images traitées :", total_images)
    print("Erreurs :", errors)
    print("Dimensions des vecteurs trouvées :", feature_sizes)