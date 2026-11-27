
import numpy as np

data = np.load("results/tfim_dataset.npz")

X = data["X"]
y = data["y"]
fields = data["fields"]

print("X shape:", X.shape)
print("y shape:", y.shape)
print("fields shape:", fields.shape)

print("\nUnique magnetic fields:")

for h in np.unique(fields):
    mask = np.isclose(fields, h)

    print(
        f"h/J = {h:.6f}, "
        f"samples = {mask.sum()}, "
        f"ordered = {(y[mask] == 0).sum()}, "
        f"disordered = {(y[mask] == 1).sum()}"
    )
