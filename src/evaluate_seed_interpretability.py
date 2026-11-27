
import numpy as np
import torch
import csv

from model import SpinCNN
from sklearn.metrics import accuracy_score

device = torch.device("cpu")

SEEDS = [42, 123, 2026]
TEST_FIELDS = [0.7, 1.3, 1.44]

data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"]
fields = data["fields"]

all_results = []
spin_results = []


def get_probabilities(model, configurations):
    inputs = torch.tensor(
        configurations,
        dtype=torch.float32
    ).unsqueeze(1)

    with torch.no_grad():
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)

    return probabilities.numpy()


for seed in SEEDS:

    print(f"\n========== Seed {seed} ==========")

    model = SpinCNN().to(device)

    checkpoint = torch.load(
        f"results/tfim_cnn_seed_{seed}.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    for h in TEST_FIELDS:

        mask = np.isclose(fields, h, atol=1e-5)

        X_field = X[mask]
        y_field = y[mask]

        # Original predictions
        original_probs = get_probabilities(
            model, X_field
        )

        predictions = original_probs.argmax(axis=1)
        accuracy = accuracy_score(y_field, predictions)

        # Spin-flip sensitivity
        sensitivity = np.zeros((8, len(X_field)))

        for i in range(8):

            X_flipped = X_field.copy()
            X_flipped[:, i] *= -1

            flipped_probs = get_probabilities(
                model, X_flipped
            )

            sensitivity[i] = np.abs(
                flipped_probs[:, 0] -
                original_probs[:, 0]
            )

        spin_mean = sensitivity.mean(axis=1)

        edge_mean = sensitivity[[0, 7], :].mean()
        bulk_mean = sensitivity[2:6, :].mean()

        ratio = bulk_mean / edge_mean

        print(
            f"h/J={h:.2f} | "
            f"Accuracy={accuracy:.4f} | "
            f"Edge={edge_mean:.5f} | "
            f"Bulk={bulk_mean:.5f} | "
            f"Ratio={ratio:.3f}"
        )

        all_results.append({
            "seed": seed,
            "field": h,
            "accuracy": accuracy,
            "edge_sensitivity": edge_mean,
            "bulk_sensitivity": bulk_mean,
            "bulk_edge_ratio": ratio
        })

        for i, value in enumerate(spin_mean):

            spin_results.append({
                "seed": seed,
                "field": h,
                "spin": i + 1,
                "sensitivity": value
            })



# Save detailed results without pandas

def save_csv(filename, rows):

    if not rows:
        return

    with open(filename, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "results/seed_interpretability.csv",
    all_results
)

save_csv(
    "results/seed_spin_sensitivity.csv",
    spin_results
)


# Summary across seeds

print("\n========== Summary Across Seeds ==========")

for h in TEST_FIELDS:

    selected = [
        r for r in all_results
        if np.isclose(r["field"], h)
    ]

    print(f"\nh/J = {h:.2f}")

    for key in [
        "accuracy",
        "edge_sensitivity",
        "bulk_sensitivity",
        "bulk_edge_ratio"
    ]:

        values = np.array([
            r[key] for r in selected
        ])

        mean = values.mean()
        std = values.std(ddof=1)

        print(
            f"{key}: {mean:.5f} +/- {std:.5f}"
        )


print("\nAll results saved.")
