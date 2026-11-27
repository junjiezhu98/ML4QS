
import numpy as np
import torch

from model import SpinCNN
from sklearn.model_selection import train_test_split


device = torch.device("cpu")

# Load model
model = SpinCNN().to(device)

checkpoint = torch.load(
    "results/tfim_cnn.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

# Load dataset
data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"]

# Reproduce the original random split
indices = np.arange(len(y))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.15,
    random_state=42,
    stratify=y
)

X_test = X[test_idx]
y_test = y[test_idx]


def predict_ordered_probability(configurations):

    x = torch.tensor(
        configurations,
        dtype=torch.float32
    ).unsqueeze(1)

    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)

    return probabilities[:, 0].numpy()


# Original predictions
original_probs = predict_ordered_probability(X_test)

sensitivities = []

# Flip each spin position
for i in range(X_test.shape[1]):

    X_flipped = X_test.copy()
    X_flipped[:, i] *= -1

    flipped_probs = predict_ordered_probability(X_flipped)

    differences = np.abs(
        flipped_probs - original_probs
    )

    sensitivities.append(differences)


sensitivities = np.array(sensitivities)

print("\nGlobal spin sensitivity:")

for i in range(8):
    mean_value = sensitivities[i].mean()
    std_value = sensitivities[i].std()

    print(
        f"Spin {i+1}: "
        f"Mean = {mean_value:.5f}, "
        f"Std = {std_value:.5f}"
    )

edge = np.mean([
    sensitivities[0],
    sensitivities[7]
])

bulk = np.mean(
    sensitivities[2:6],
    axis=0
)

print("\nEdge mean:", edge.mean())
print("Bulk mean:", bulk.mean())
print("Edge std:", edge.std())
print("Bulk std:", bulk.std())

# sensitivities shape: (8, number_of_test_samples)

# Calculate regional sensitivity for each test sample
edge_per_sample = np.mean(
    sensitivities[[0, 7], :],
    axis=0
)

bulk_per_sample = np.mean(
    sensitivities[2:6, :],
    axis=0
)

print("\nRegional sensitivity:")

print(
    f"Edge: Mean = {edge_per_sample.mean():.5f}, "
    f"Std = {edge_per_sample.std():.5f}"
)

print(
    f"Bulk: Mean = {bulk_per_sample.mean():.5f}, "
    f"Std = {bulk_per_sample.std():.5f}"
)
