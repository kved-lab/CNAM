import os

import numpy as np
from PIL import Image
from sklearn.datasets import load_files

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
            img = img.resize((244, 244))
            img_array = np.array(img)
            images.append(img_array)

    return np.array(images)


# Entrainement réseau ResNet

from email import generator

import torch
from torchvision.models import resnet50, ResNet50_Weights
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn as nn


print("récupération des données pour le réseau ResNet")
dataset_path = "C:\\Users\\frede\\Repo\\Datalake\\archive\\original_resized244"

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
weights = ResNet50_Weights.DEFAULT
preprocess = weights.transforms()
X_preprocessed = torch.stack([preprocess(img) for img in X_tensor])

dataset = TensorDataset(X_preprocessed, y_tensor)

#utiliser la moitier des données pour l'entrainement et l'autre moitié pour le test
n_train = len(dataset) // 2
n_test = len(dataset) - n_train
train_dataset, test_dataset = random_split(dataset, [n_train, n_test], generator=generator)

batch_size = 30

loader = DataLoader(dataset, batch_size=30, shuffle=True)
train_loader = DataLoader(train_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

#Chargement du modèle ResNet50 pré-entraîné sur ImageNet
model = resnet50(weights=weights)

print("Classes :", train_loader.dataset.dataset.tensors[1].unique())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Matériel utilisé :", device)

# remplace la sortie ImageNet par 10 classes.

model.fc = nn.Linear(model.fc.in_features, len(data.target_names))
model = model.to(device)

# CrossEntropyLoss attend les logits : n'ajoutez pas de softmax dans le modèle.
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

if os.path.exists('Garbage_ResNet50244.pt'):
    model.load_state_dict(torch.load('Garbage_ResNet50244.pt', map_location=device, weights_only=True))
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

    torch.save(model.state_dict(), 'Garbage_ResNet50244.pt')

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
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score, 
    recall_score
)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

#precision
precision = precision_score(y_test, y_pred, average='weighted')

#recall
recall = recall_score(y_test, y_pred, average='weighted')

print("Accuracy :", accuracy)
print("Precision :", precision)
print("Recall :", recall)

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
#print(cm)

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
