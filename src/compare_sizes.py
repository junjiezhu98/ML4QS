
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh

from ising_model import (
    build_ising_hamiltonian,
    calculate_observables
)

# Compare different system sizes
system_sizes = [4, 6, 8, 10, 12]

# Magnetic field values
h_values = np.linspace(0.1, 2.0, 35)

J = 1.0

plt.figure(figsize=(9, 6))

for n_spin in system_sizes:

    magnetization_squared = []

    print(f"\nCalculating n_spin = {n_spin}")

    for h in h_values:

        # Build Hamiltonian
        H = build_ising_hamiltonian(
            n_spins=n_spin,
            J=J,
            h=h
        )

        # Calculate ground state
        eigenvalues, eigenvectors = eigsh(
            H,
            k=1,
            which="SA"
        )

        ground_state = eigenvectors[:, 0]

       # Calculate physical observables
        magnetization_z, magnetization_squared_value, zz_correlation = (
            calculate_observables(ground_state, n_spin)
        )

        magnetization_squared.append(magnetization_squared_value)

    plt.plot(
        h_values,
        magnetization_squared,
        marker="o",
        markersize=3,
        label=f"L = {n_spin}"
    )

plt.axvline(
    x=1.0,
    linestyle="--",
    color="black",
    label="Critical point (thermodynamic limit)"
)

plt.xlabel("Transverse field h/J")
plt.ylabel(r"$\langle (M_z/L)^2 \rangle$")
plt.title("Finite-size comparison of the TFIM")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    "/results/compare_system_sizes.png",
    dpi=300
)
plt.show()
