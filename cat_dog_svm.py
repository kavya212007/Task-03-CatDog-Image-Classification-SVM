import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

IMG_SIZE = 64
SAMPLES_PER_CLASS = 1000

cat_path = "PetImages/Cat"
dog_path = "PetImages/Dog"

images = []
labels = []

def load_images(folder, label, limit):
    count = 0
    for file in os.listdir(folder):
        if count >= limit:
            break

        path = os.path.join(folder, file)

        img = cv2.imread(path)

        if img is None:
            continue

        try:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = img.flatten()

            images.append(img)
            labels.append(label)
            count += 1

        except:
            continue

print("Loading Cat images...")
load_images(cat_path, 0, SAMPLES_PER_CLASS)

print("Loading Dog images...")
load_images(dog_path, 1, SAMPLES_PER_CLASS)

X = np.array(images)
y = np.array(labels)

print("Dataset Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training SVM Model...")

model = SVC(kernel="rbf")

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Cat","Dog"]))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Cat","Dog"],
    yticklabels=["Cat","Dog"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

plt.show()

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

results.to_csv("svm_predictions.csv", index=False)

print("\nDone!")