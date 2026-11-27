import numpy as np
import torch

from model import SpinCNN


# Load model
device = torch.device("cpu")

model = SpinCNN().to(device)

checkpoint = torch.load(
    "results/tfim_cnn.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()


# Original configuration
sample = np.array(
    [1, 1, 1, 1, -1, -1, -1, 1],
    dtype=np.float32
)


def get_ordered_probability(configuration):

    x = torch.tensor(
        configuration,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)

    return probabilities[0, 0].item()


# Original prediction
original_probability = get_ordered_probability(sample)

print("Original ordered probability:",
      original_probability)


# Flip one spin at a time
sensitivities = []

for i in range(len(sample)):

    modified = sample.copy()

    modified[i] *= -1

    new_probability = get_ordered_probability(modified)

    difference = abs(
        new_probability - original_probability
    )

    sensitivities.append(difference)

    print(
        f"Spin {i+1}: "
        f"New probability = {new_probability:.4f}, "
        f"Change = {difference:.4f}"
    )


# Display sensitivity ranking
ranking = np.argsort(sensitivities)[::-1]

print("\nSensitivity ranking:")

for i in ranking:
    print(
        f"Spin {i+1}: {sensitivities[i]:.4f}"
    )