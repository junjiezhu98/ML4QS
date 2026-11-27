
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Create folders
folders = [
    "datasets",
    "models",
    "figures",
]

for folder in folders:
    (RESULTS / folder).mkdir(parents=True, exist_ok=True)


# File organization rules
file_groups = {
    "datasets": [
        "tfim_dataset.npz",
    ],

    "models": [
        "tfim_cnn.pth",
        "tfim_cnn_ood.pth",
        "tfim_cnn_seed_42.pth",
        "tfim_cnn_seed_123.pth",
        "tfim_cnn_seed_2026.pth",
    ],

    "figures": [
        "training_loss.png",
        "confusion_matrix.png",
        "ood_accuracy.png",
        "spin_sensitivity.png",
    ],
}


# Move files if they exist
for folder, filenames in file_groups.items():

    for filename in filenames:

        source = RESULTS / filename
        destination = RESULTS / folder / filename

        if source.exists():

            if destination.exists():
                print(f"Already organized: {filename}")
                continue

            shutil.move(str(source), str(destination))
            print(f"Moved: {filename} -> {folder}/")

        elif destination.exists():
            print(f"Already in place: {folder}/{filename}")

        else:
            print(f"Not found (skipped): {filename}")


# Keep CSV and analysis files in results/
print("\n========== CSV files ==========")

for file in sorted(RESULTS.glob("*.csv")):
    print(file.name)

print("\n========== Other result files ==========")

for file in sorted(RESULTS.iterdir()):
    if file.is_file():
        print(file.name)

print("\nOrganization completed.")
