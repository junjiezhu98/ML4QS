
import os
import copy
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from model import SpinCNN

# =====================================
# 1. Reproducibility
# =====================================

torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# =====================================
# 2. Load dataset
# =====================================

data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)

print("X shape:", X.shape)
print("y shape:", y.shape)


# =====================================
# 3. Split dataset
# =====================================

# First: 70% train, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second: split temporary into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# =====================================
# 4. Convert to PyTorch tensors
# =====================================

# CNN input shape: [samples, channels, sequence_length]

X_train = torch.tensor(X_train).unsqueeze(1)
X_val = torch.tensor(X_val).unsqueeze(1)
X_test = torch.tensor(X_test).unsqueeze(1)

y_train = torch.tensor(y_train)
y_val = torch.tensor(y_val)
y_test = torch.tensor(y_test)


train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64
)


# =====================================
# 5. Define 1D CNN
# =====================================

class SpinCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv1d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Linear(32, 2)

    def forward(self, x):

        x = self.features(x)

        x = x.squeeze(-1)

        x = self.classifier(x)

        return x


model = SpinCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nModel:")
print(model)


# =====================================
# 6. Training and validation
# =====================================

epochs = 40

train_losses = []
val_losses = []

best_val_loss = float("inf")
best_model_state = copy.deepcopy(model.state_dict())


for epoch in range(epochs):

    # Training
    model.train()

    running_loss = 0.0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_train_loss = (
        running_loss / len(train_dataset)
    )

    train_losses.append(epoch_train_loss)


    # Validation
    model.eval()

    val_running_loss = 0.0

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            val_running_loss += (
                loss.item() * inputs.size(0)
            )

    epoch_val_loss = (
        val_running_loss / len(val_dataset)
    )

    val_losses.append(epoch_val_loss)


    # Save best validation model
    if epoch_val_loss < best_val_loss:

        best_val_loss = epoch_val_loss

        best_model_state = copy.deepcopy(
            model.state_dict()
        )


    if (epoch + 1) % 5 == 0:

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {epoch_train_loss:.4f} "
            f"Val Loss: {epoch_val_loss:.4f}"
        )


# Restore best model
model.load_state_dict(best_model_state)


# =====================================
# 7. Evaluate on test set
# =====================================

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nTest Accuracy:", accuracy)

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "Ordered",
            "Disordered"
        ],
        zero_division=0
    )
)


# =====================================
# 8. Confusion matrix
# =====================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Ordered",
        "Disordered"
    ]
)

disp.plot(cmap="Blues")

plt.title("CNN Confusion Matrix")
plt.tight_layout()

os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.show()


# =====================================
# 9. Plot training and validation loss
# =====================================

plt.figure(figsize=(8, 5))

plt.plot(
    train_losses,
    label="Training Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")

plt.title("CNN Training History")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/training_loss.png",
    dpi=300
)

plt.show()


# =====================================
# 10. Save trained model
# =====================================

torch.save(
    model.state_dict(),
    "results/tfim_cnn.pth"
)

print("\nModel saved successfully!")
