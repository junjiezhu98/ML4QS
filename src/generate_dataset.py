
import numpy as np
from scipy.sparse.linalg import eigsh

from ising_model import build_ising_hamiltonian


def generate_measurements(
    n_spins,
    J,
    h,
    n_samples,
    rng
):
    """
    Generate Z-basis measurement samples
    from the ground state of the TFIM.
    """

    # Build Hamiltonian
    H = build_ising_hamiltonian(
        n_spins=n_spins,
        J=J,
        h=h
    )

    # Calculate ground state
    eigenvalues, eigenvectors = eigsh(
        H,
        k=1,
        which="SA"
    )

    psi = eigenvectors[:, 0]

    # Born probabilities
    probabilities = np.abs(psi) ** 2
    probabilities = probabilities / probabilities.sum()

    # Sample computational basis states
    outcomes = rng.choice(
        len(probabilities),
        size=n_samples,
        p=probabilities
    )

    # Convert basis indices to spin configurations
    configurations = np.array([
        [
            1 if ((index >> (n_spins - 1 - i)) & 1) == 0
            else -1
            for i in range(n_spins)
        ]
        for index in outcomes
    ])

    return configurations


def create_dataset(
    n_spins=8,
    samples_per_field=200,
    seed=42
):

    rng = np.random.default_rng(seed)

    ordered_fields = np.linspace(0.2, 0.7, 6)
    disordered_fields = np.linspace(1.3, 2.0, 6)

    X = []
    y = []
    field_values = []

    # Ordered phase: label 0
    for h in ordered_fields:

        samples = generate_measurements(
            n_spins,
            1.0,
            h,
            samples_per_field,
            rng
        )

        X.append(samples)
        y.extend([0] * len(samples))
        field_values.extend([h] * len(samples))

    # Disordered phase: label 1
    for h in disordered_fields:

        samples = generate_measurements(
            n_spins,
            1.0,
            h,
            samples_per_field,
            rng
        )

        X.append(samples)
        y.extend([1] * len(samples))
        field_values.extend([h] * len(samples))

    X = np.vstack(X)
    y = np.array(y)
    field_values = np.array(field_values)

    # Shuffle the dataset
    permutation = rng.permutation(len(X))

    X = X[permutation]
    y = y[permutation]
    field_values = field_values[permutation]

    return X, y, field_values


if __name__ == "__main__":

    X, y, fields = create_dataset()

    print("Dataset shape:", X.shape)
    print("Labels shape:", y.shape)

    print("Ordered samples:", np.sum(y == 0))
    print("Disordered samples:", np.sum(y == 1))

    print("First 5 configurations:")
    print(X[:5])

    np.savez(
        "results/tfim_dataset.npz",
        X=X,
        y=y,
        fields=fields
    )

    print("Dataset saved successfully!")


    # Compare nearest-neighbor correlations
    ordered_samples = X[y == 0]
    disordered_samples = X[y == 1]

    ordered_corr = np.mean(
        ordered_samples[:, :-1] * ordered_samples[:, 1:]
    )

    disordered_corr = np.mean(
        disordered_samples[:, :-1] * disordered_samples[:, 1:]
    )

    print("\nNearest-neighbor correlations:")
    print("Ordered phase:", ordered_corr)
    print("Disordered phase:", disordered_corr)

