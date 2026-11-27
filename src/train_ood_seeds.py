
import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from model import SpinCNN


# -------------------------
# Configuration
# -------------------------

SEEDS = [42, 123, 2026]

TRAIN_FIELDS = [0.2, 0.3, 0.4, 0.5, 1.72, 1.86, 2.0]
VAL_FIELDS = [0.6, 1.58]
TEST_FIELDS = [0.7, 1.3, 1.44]

EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 0.001

os.makedirs("results", exist_ok=True)

device = torch.device("cpu")


# -------------------------
# Load dataset
# -------------------------

data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
fields = data["fields"].astype(np.float32)


def select_fields(field_values):

    mask = np.zeros(len(fields), dtype=bool)

    for h in field_values:
        mask |= np.isclose(fields, h, atol=1e-5)

    return X[mask], y[mask]


X_train, y_train = select_fields(TRAIN_FIELDS)
X_val, y_val = select_fields(VAL_FIELDS)
X_test, y_test = select_fields(TEST_FIELDS)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("OOD Test:", X_test.shape)

assert len(X_train) == 1400
assert len(X_val) == 400
assert len(X_test) == 600

assert len(X_val) > 0
assert len(X_test) > 0

# -------------------------
# Training function
# -------------------------

def train_one_seed(seed):

    print(f"\n========== Seed {seed} ==========")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = SpinCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    train_dataset = TensorDataset(
        torch.tensor(X_train).unsqueeze(1),
        torch.tensor(y_train)
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    X_val_tensor = torch.tensor(X_val).unsqueeze(1)
    y_val_tensor = torch.tensor(y_val)

    best_val_loss = float("inf")
    checkpoint_path = f"results/tfim_cnn_seed_{seed}.pth"

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for batch_X, batch_y in train_loader:

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(batch_y)

        train_loss /= len(train_dataset)

        model.eval()

        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(
                val_logits,
                y_val_tensor
            ).item()

        if not np.isfinite(val_loss):
            raise ValueError("Validation loss is NaN or infinite.")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(),
                checkpoint_path
            )

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}: "
                f"Train Loss={train_loss:.4f}, "
                f"Val Loss={val_loss:.4f}"
            )

    # Load best validation checkpoint
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device,
                   weights_only=True)
    )

    model.eval()

    X_test_tensor = torch.tensor(X_test).unsqueeze(1)

    with torch.no_grad():
        logits = model(X_test_tensor)
        probabilities = torch.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1).numpy()

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    print(f"OOD Accuracy: {accuracy:.4f}")
    print(f"OOD Balanced Accuracy: {balanced_accuracy:.4f}")

    return {
        "seed": seed,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "checkpoint": checkpoint_path
    }


# -------------------------
# Run all seeds
# -------------------------

results = []

for seed in SEEDS:
    result = train_one_seed(seed)
    results.append(result)


# -------------------------
# Save summary
# -------------------------

csv_path = "results/multi_seed_results.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "seed",
            "accuracy",
            "balanced_accuracy",
            "checkpoint"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


accuracies = np.array([
    r["accuracy"] for r in results
])

balanced_accuracies = np.array([
    r["balanced_accuracy"] for r in results
])

print("\n========== Final Summary ==========")

print(
    f"Accuracy: {accuracies.mean():.4f} "
    f"+/- {accuracies.std(ddof=1):.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracies.mean():.4f} "
    f"+/- {balanced_accuracies.std(ddof=1):.4f}"
)

print(f"\nResults saved to {csv_path}")
