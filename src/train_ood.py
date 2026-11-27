
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

from model import SpinCNN


# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------

np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cpu")
print("Using device:", device)


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
fields = data["fields"].astype(np.float32)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Fields shape:", fields.shape)


# --------------------------------------------------
# 3. Split by magnetic-field values
# --------------------------------------------------

# Training fields
train_fields = [
    0.2, 0.3, 0.4, 0.5,
    1.72, 1.86, 2.0
]

# Validation fields: unseen during training
val_fields = [
    0.6, 1.58
]

# OOD test fields: completely unseen
test_fields = [
    0.7, 1.3, 1.44
]


def make_mask(values, selected_fields):
    return np.isclose(
        values[:, None],
        np.array(selected_fields)[None, :],
        atol=1e-5
    ).any(axis=1)


train_mask = make_mask(fields, train_fields)
val_mask = make_mask(fields, val_fields)
test_mask = make_mask(fields, test_fields)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]


# --------------------------------------------------
# 4. Verify split
# --------------------------------------------------

print("\nDataset split by field values:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("OOD Test:", X_test.shape)

print("\nTrain fields:", np.unique(fields[train_mask]))
print("Validation fields:", np.unique(fields[val_mask]))
print("OOD test fields:", np.unique(fields[test_mask]))

assert not np.any(train_mask & val_mask)
assert not np.any(train_mask & test_mask)
assert not np.any(val_mask & test_mask)

assert len(X_train) + len(X_val) + len(X_test) == len(X)


# --------------------------------------------------
# 5. Convert to PyTorch tensors
# --------------------------------------------------

def make_loader(X_data, y_data, shuffle=False):
    x_tensor = torch.tensor(X_data).unsqueeze(1)
    y_tensor = torch.tensor(y_data, dtype=torch.long)

    dataset = TensorDataset(x_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=64,
        shuffle=shuffle
    )


train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val)
test_loader = make_loader(X_test, y_test)


# --------------------------------------------------
# 6. Initialize model
# --------------------------------------------------

model = SpinCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

best_val_loss = float("inf")
best_model_path = "results/tfim_cnn_ood.pth"


# --------------------------------------------------
# 7. Training and validation
# --------------------------------------------------

epochs = 60

for epoch in range(epochs):

    model.train()
    train_loss = 0.0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * inputs.size(0)

    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)

    val_loss /= len(val_loader.dataset)

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            best_model_path
        )

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )


# --------------------------------------------------
# 8. Evaluate on completely unseen fields
# --------------------------------------------------

checkpoint = torch.load(
    best_model_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)
        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())


accuracy = accuracy_score(
    all_labels,
    all_predictions
)

balanced_accuracy = balanced_accuracy_score(
    all_labels,
    all_predictions
)

print("\nOOD Test Results:")
print("Accuracy:", accuracy)
print("Balanced Accuracy:", balanced_accuracy)

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Ordered", "Disordered"]
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)

print("\nOOD model saved:", best_model_path)
