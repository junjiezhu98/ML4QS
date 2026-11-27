
import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix, identity, kron
from scipy.sparse.linalg import eigsh


# Pauli matrices
I2 = csr_matrix(np.eye(2, dtype=complex))
X = csr_matrix([[0, 1], [1, 0]], dtype=complex)
Z = csr_matrix([[1, 0], [0, -1]], dtype=complex)


def operator_on_site(operator, site, n_spins):
    """
    Construct an operator acting on one site of an n-spin chain.

    site is zero-indexed:
    site=0 means the first spin.
    """
    result = None

    for i in range(n_spins):
        local_operator = operator if i == site else I2

        if result is None:
            result = local_operator
        else:
            result = kron(result, local_operator, format="csr")

    return result


def build_ising_hamiltonian(n_spins, J=1.0, h=1.0):
    """
    Open-boundary transverse-field Ising Hamiltonian:

        H = -J * sum_i Z_i Z_(i+1) - h * sum_i X_i
    """
    dimension = 2 ** n_spins
    H = csr_matrix((dimension, dimension), dtype=complex)

    # Nearest-neighbour interactions
    for i in range(n_spins - 1):
        Zi = operator_on_site(Z, i, n_spins)
        Zj = operator_on_site(Z, i + 1, n_spins)
        H += -J * (Zi @ Zj)

    # Transverse magnetic field
    for i in range(n_spins):
        Xi = operator_on_site(X, i, n_spins)
        H += -h * Xi

    return H


def calculate_ground_state(H):
    """
    Calculate the lowest-energy eigenvalue and eigenvector.
    """
    eigenvalues, eigenvectors = eigsh(
        H,
        k=2,
        which="SA"
    )

    order = np.argsort(eigenvalues)
    ground_energy = eigenvalues[order[0]]
    ground_state = eigenvectors[:, order[0]]

    return ground_energy.real, ground_state


def expectation_value(state, operator):
    """
    Calculate <psi|O|psi>.
    """
    return np.vdot(state, operator @ state).real


def calculate_observables(state, n_spins):
    """
    Calculate physical observables in the ground state.
    """
    magnetization_z = 0.0
    magnetization_z_squared = 0.0
    nearest_neighbor_correlation = 0.0

    # Total magnetization operator Mz = sum_i Zi
    Mz = csr_matrix(
        (2 ** n_spins, 2 ** n_spins),
        dtype=complex
    )

    for i in range(n_spins):
        Zi = operator_on_site(Z, i, n_spins)
        Mz += Zi

    magnetization_z = expectation_value(state, Mz) / n_spins

    # <(Mz/L)^2>
    magnetization_z_squared = (
        expectation_value(state, Mz @ Mz) / n_spins**2
    )

    # Average nearest-neighbour ZZ correlation
    for i in range(n_spins - 1):
        Zi = operator_on_site(Z, i, n_spins)
        Zj = operator_on_site(Z, i + 1, n_spins)

        nearest_neighbor_correlation += expectation_value(
            state, Zi @ Zj
        )

    nearest_neighbor_correlation /= (n_spins - 1)

    return (
        magnetization_z,
        magnetization_z_squared,
        nearest_neighbor_correlation
    )


if __name__ == "__main__":

    n_spins = 8
    J = 1.0

    # Avoid exactly zero field because of ground-state degeneracy.
    field_values = np.linspace(0.1, 2.0, 35)

    energies = []
    magnetizations = []
    magnetization_squared = []
    correlations = []

    for h in field_values:

        H = build_ising_hamiltonian(
            n_spins=n_spins,
            J=J,
            h=h
        )

        energy, ground_state = calculate_ground_state(H)

        mz, mz2, corr = calculate_observables(
            ground_state,
            n_spins
        )

        energies.append(energy / n_spins)
        magnetizations.append(mz)
        magnetization_squared.append(mz2)
        correlations.append(corr)

        print(
            f"h/J={h/J:.2f} | "
            f"E/L={energy/n_spins:.5f} | "
            f"<Mz/L>={mz:.5f} | "
            f"<(Mz/L)^2>={mz2:.5f} | "
            f"<ZZ>={corr:.5f}"
        )

    # Plot the results
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(field_values, energies, "o-")
    axes[0, 0].set_title("Ground-state energy per spin")
    axes[0, 0].set_xlabel("Transverse field h")
    axes[0, 0].set_ylabel("E0 / L")

    axes[0, 1].plot(field_values, magnetizations, "o-")
    axes[0, 1].set_title("Average Z magnetization")
    axes[0, 1].set_xlabel("Transverse field h")
    axes[0, 1].set_ylabel("<Mz / L>")

    axes[1, 0].plot(field_values, magnetization_squared, "o-")
    axes[1, 0].set_title("Squared Z magnetization")
    axes[1, 0].set_xlabel("Transverse field h")
    axes[1, 0].set_ylabel("<(Mz / L)^2>")

    axes[1, 1].plot(field_values, correlations, "o-")
    axes[1, 1].set_title("Nearest-neighbour ZZ correlation")
    axes[1, 1].set_xlabel("Transverse field h")
    axes[1, 1].set_ylabel("<Zi Zi+1>")

    for ax in axes.flat:
        ax.axvline(J, linestyle="--", alpha=0.6)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("results/day1_ising_observables.png", dpi=200)
    plt.show()

    n_spins = 4
    H = build_ising_hamiltonian(n_spins, J=1.0, h=0.8)

    # 1. Hamiltonian must be Hermitian
    assert np.allclose(
        (H - H.getH()).toarray(),
        0.0,
        atol=1e-10
    )

    # 2. Ground-state vector must be normalized
    energy, psi = calculate_ground_state(H)

    assert np.isclose(np.linalg.norm(psi), 1.0)

    # 3. Ground-state energy must be real
    assert np.isclose(energy.imag if np.iscomplexobj(energy) else 0, 0)

    print("All validation checks passed.")
    print("Ground-state energy:", energy)