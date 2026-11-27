
import numpy as np
import torch

from model import SpinCNN


# 1. Load model
device = torch.device("cpu")

model = SpinCNN().to(device)

checkpoint = torch.load(
    "results/tfim_cnn_ood.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()


# 2. Load dataset
data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"]
fields = data["fields"].astype(np.float32)


def predict_ordered_probability(configurations):

    inputs = torch.tensor(
        configurations,
        dtype=torch.float32
    ).unsqueeze(1)

    with torch.no_grad():
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)

    return probabilities[:, 0].numpy()


# 3. Analyze each OOD field
test_fields = [0.7, 1.3, 1.44]

all_results = {}

for h in test_fields:

    mask = np.isclose(fields, h, atol=1e-5)

    X_field = X[mask]

    # Original predictions
    original_probs = predict_ordered_probability(X_field)

    # Sensitivity for each spin and each sample
    sensitivity_matrix = np.zeros(
        (8, len(X_field))
    )

    for i in range(8):

        X_flipped = X_field.copy()
        X_flipped[:, i] *= -1

        flipped_probs = predict_ordered_probability(
            X_flipped
        )

        sensitivity_matrix[i] = np.abs(
            flipped_probs - original_probs
        )

    # Mean sensitivity per spin
    mean_sensitivity = sensitivity_matrix.mean(axis=1)

    # Regional sensitivity per sample
    edge_per_sample = sensitivity_matrix[[0, 7], :].mean(axis=0)
    bulk_per_sample = sensitivity_matrix[2:6, :].mean(axis=0)

    edge_mean = edge_per_sample.mean()
    bulk_mean = bulk_per_sample.mean()

    all_results[f"{h:.2f}"] = {
        "spin_mean": mean_sensitivity,
        "edge_mean": edge_mean,
        "bulk_mean": bulk_mean
    }

    print(f"\n========== h/J = {h} ==========")

    for i, value in enumerate(mean_sensitivity):
        print(f"Spin {i+1}: {value:.5f}")

    print(f"Edge sensitivity: {edge_mean:.5f}")
    print(f"Bulk sensitivity: {bulk_mean:.5f}")
    print(f"Bulk / Edge ratio: {bulk_mean / edge_mean:.3f}")


# 4. Save results
np.savez(
    "results/ood_sensitivity.npz",
    **{
        f"{h}_spin": result["spin_mean"]
        for h, result in all_results.items()
    }
)

print("\nOOD interpretability results saved.")
