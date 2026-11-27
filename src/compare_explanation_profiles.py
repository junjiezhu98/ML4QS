
import csv
import numpy as np
from itertools import combinations

filename = "results/seed_spin_sensitivity.csv"

# Load CSV
records = []

with open(filename, "r", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        records.append({
            "seed": int(row["seed"]),
            "field": float(row["field"]),
            "spin": int(row["spin"]),
            "sensitivity": float(row["sensitivity"])
        })


# Build one 8-spin profile per seed and field
profiles = {}

for row in records:
    key = (row["seed"], row["field"])

    if key not in profiles:
        profiles[key] = np.zeros(8)

    profiles[key][row["spin"] - 1] = row["sensitivity"]


# Compare profiles across seeds
seeds = [42, 123, 2026]
test_fields = [0.7, 1.3, 1.44]

for h in test_fields:

    print(f"\n========== h/J = {h:.2f} ==========")

    correlations = []
    cosine_similarities = []

    for seed_a, seed_b in combinations(seeds, 2):

        a = profiles[(seed_a, h)]
        b = profiles[(seed_b, h)]

        pearson = np.corrcoef(a, b)[0, 1]

        cosine = np.dot(a, b) / (
            np.linalg.norm(a) * np.linalg.norm(b)
        )

        correlations.append(pearson)
        cosine_similarities.append(cosine)

        print(
            f"Seeds {seed_a} vs {seed_b}: "
            f"Pearson={pearson:.4f}, "
            f"Cosine={cosine:.4f}"
        )

    print(
        f"Mean Pearson correlation: "
        f"{np.mean(correlations):.4f}"
    )

    print(
        f"Mean cosine similarity: "
        f"{np.mean(cosine_similarities):.4f}"
    )
