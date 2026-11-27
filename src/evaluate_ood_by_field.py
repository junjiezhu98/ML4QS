
import numpy as np
import torch

from model import SpinCNN


# Load model
device = torch.device("cpu")

model = SpinCNN().to(device)

checkpoint = torch.load(
    "results/tfim_cnn_ood.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()


# Load dataset
data = np.load("results/tfim_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"]
fields = data["fields"].astype(np.float32)


# OOD test fields
test_fields = [0.7, 1.3, 1.44]

print("\nOOD Performance by Magnetic Field")

for h in test_fields:

    mask = np.isclose(fields, h, atol=1e-5)

    X_field = X[mask]
    y_field = y[mask]

    inputs = torch.tensor(
        X_field,
        dtype=torch.float32
    ).unsqueeze(1)

    with torch.no_grad():
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1).numpy()

    accuracy = np.mean(predictions == y_field)

    true_class_prob = probabilities[
        torch.arange(len(y_field)),
        torch.tensor(y_field, dtype=torch.long)
    ].numpy()

    mean_confidence = true_class_prob.mean()

    phase = "Ordered" if y_field[0] == 0 else "Disordered"

    print(f"\nh/J = {h}")
    print("Phase:", phase)
    print("Samples:", len(y_field))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Mean true-class probability: {mean_confidence:.4f}")
