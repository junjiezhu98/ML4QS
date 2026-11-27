# Interpreting Neural Networks for Quantum Phase Classification

**Spatial Sensitivity and Out-of-Distribution Generalization in the Transverse-Field Ising Model**

## Overview

Can neural networks learn physically meaningful patterns when classifying quantum phases, or do they rely on features that fail under distribution shifts?

This project investigates the interpretability and out-of-distribution (OOD) generalization of convolutional neural networks (CNNs) applied to quantum phase classification in the one-dimensional transverse-field Ising model (TFIM).

Rather than focusing only on classification accuracy, the project examines how model predictions respond to local spin perturbations and whether independently trained models learn consistent spatial sensitivity patterns.

The broader motivation is to understand the reliability and interpretability of machine learning models in quantum many-body physics.

## Research Questions

This study explores three questions:

1. **Quantum phase classification:** Can a CNN distinguish ordered and disordered regimes using spin configurations sampled from quantum ground states?
2. **OOD generalization:** How does classification performance change when the model is evaluated at previously unseen magnetic-field values?
3. **Interpretability and consistency:** Do independently trained models exhibit consistent spatial sensitivity patterns under distribution shifts?

## Physical Model

We consider the one-dimensional transverse-field Ising model:

\[
H=-J\sum_{i=1}^{L-1}Z_iZ_{i+1}
-h\sum_{i=1}^{L}X_i
\]

where:

- \(J\) is the nearest-neighbor interaction strength.
- \(h\) is the transverse magnetic field.
- \(X_i\) and \(Z_i\) are Pauli operators acting on site \(i\).
- \(L\) is the number of spins.

In the thermodynamic limit, the model has a quantum critical point at \(h/J=1\).

For this finite-size study, ground states are computed using exact diagonalization. Spin configurations are then sampled from their Born probability distributions in the computational (Z) basis.

The classification task distinguishes:

- **Ordered regime:** low transverse-field values.
- **Disordered regime:** high transverse-field values.

The crossover region is excluded from the binary classification dataset.

## Methodology

### 1. Dataset Generation

- System size: \(L=8\)
- Total configurations: 2,400
- Magnetic-field values: 12
- Samples per field: 200
- Balanced binary classification dataset

The input consists of spin configurations with values \(s_i\in\{-1,+1\}\).

### 2. CNN Classification

A one-dimensional CNN is trained to classify spin configurations into ordered and disordered regimes.

The architecture contains:

- Two 1D convolutional layers
- ReLU activation functions
- Adaptive average pooling
- A fully connected classification layer

A random sample-level split is used for the initial in-distribution baseline.

### 3. Field-Level OOD Evaluation

To investigate generalization to unseen physical parameters, the dataset is divided by magnetic-field values rather than randomly splitting individual samples.

The field-level split is:

| Split | Magnetic-field values \(h/J\) |
|---|---|
| Training | 0.2, 0.3, 0.4, 0.5, 1.72, 1.86, 2.0 |
| Validation | 0.6, 1.58 |
| OOD test | 0.7, 1.3, 1.44 |

This ensures that test-field values are not present in the training or validation sets.

Three random seeds are used to examine the robustness of the results.

### 4. Interpretability Analysis

Spatial sensitivity is evaluated by flipping individual spins and measuring the resulting change in the model's predicted probability of the ordered class.

For a configuration \(x\), the sensitivity of spin \(i\) is defined as:

\[
S_i(x)=
\left|
P(y=0\mid x^{(i)})
-
P(y=0\mid x)
\right|
\]

where \(x^{(i)}\) denotes the configuration obtained by flipping spin \(i\).

Sensitivity values are averaged over test samples.

The analysis compares:

- Edge spins: positions 1 and 8.
- Bulk spins: positions 3–6.
- Spatial sensitivity profiles across independently trained models.

Pearson correlation and cosine similarity are used to quantify the consistency of sensitivity profiles across random seeds.

## Experimental Results

### Classification Performance

| Evaluation | Accuracy |
|---|---:|
| Random sample-level test split | 85.83% |
| Field-level OOD, seed 42 | 73.67% |
| Field-level OOD, seed 123 | 74.00% |
| Field-level OOD, seed 2026 | 74.83% |
| **Mean field-level OOD accuracy** | **74.17% ± 0.60%** |

Mean balanced accuracy across the three OOD runs is **72.54% ± 0.51%**.

The OOD results indicate a performance decrease when the model is evaluated at previously unseen magnetic-field values.

The random-split and field-level OOD experiments use different training-set sizes, so their accuracy difference should be interpreted as a preliminary comparison rather than an isolated causal estimate of distribution shift.

### Spatial Sensitivity

The following table summarizes edge and bulk sensitivity across three random seeds.

| \(h/J\) | Edge sensitivity | Bulk sensitivity | Bulk/Edge ratio |
|---|---:|---:|---:|
| 0.70 | 0.20765 | 0.46453 | 2.238 |
| 1.30 | 0.15559 | 0.24523 | 1.578 |
| 1.44 | 0.14652 | 0.21464 | 1.467 |

The models exhibit higher sensitivity to bulk spins than to edge spins across the evaluated OOD fields.

The bulk-to-edge sensitivity ratio also decreases as the evaluated field moves from \(h/J=0.70\) to \(h/J=1.44\).

These observations suggest a non-uniform spatial response in the learned models. However, the pattern may also be influenced by convolutional padding, finite-size effects, and the statistics of the input configurations.

### Explanation Consistency Across Random Seeds

| \(h/J\) | Mean Pearson correlation | Mean cosine similarity |
|---|---:|---:|
| 0.70 | 0.9931 | 0.9994 |
| 1.30 | 0.9935 | 0.9996 |
| 1.44 | 0.9887 | 0.9995 |

The spatial sensitivity profiles are highly similar across independently trained models.

This indicates that the observed spatial response pattern is reproducible across the three training seeds.

However, consistency alone does not establish that the explanations correspond to physically correct or causally important features.

## Discussion

The experiments provide three preliminary observations:

1. CNNs can classify quantum spin configurations with reasonable accuracy.
2. Performance decreases when evaluating previously unseen magnetic-field values, highlighting the challenge of generalization across physical parameters.
3. Independently trained models exhibit highly consistent spatial sensitivity profiles, with stronger responses to bulk than edge spin flips.

Together, these results motivate further investigation into the relationship between interpretability and generalization reliability in machine learning for quantum many-body systems.

## Limitations

This is a preliminary computational study with several limitations:

- The system size is limited to \(L=8\).
- Only three random seeds are used.
- The binary classification task excludes the crossover region.
- Spin-flip sensitivity measures model response to input perturbations; it is not equivalent to causal physical importance.
- Convolutional padding may contribute to the observed edge-versus-bulk sensitivity differences.
- The comparison between random-split and field-level OOD accuracy is not yet controlled for equal training-set size.
- Further tests across system sizes, architectures, and physical observables are needed to establish the physical significance of the observed patterns.

## Technologies

- Python
- NumPy
- SciPy
- PyTorch
- Matplotlib
- Exact diagonalization
- Quantum many-body physics
- Interpretable machine learning

## Project Structure

```text
interpretable-quantum-ml/
│
├── src/
│   ├── ising_model.py
│   ├── generate_dataset.py
│   ├── train_cnn.py
│   ├── train_ood.py
│   └── ...
│
├── notebooks/
│   └── day1_ising_model.ipynb
│
├── results/
│   ├── datasets/
│   ├── models/
│   ├── figures/
│   ├── README_results.md
│   └── *.csv
│
├── .gitignore
└── README.md
```

The structure above summarizes the main project components. Individual scripts and result files may vary as the project develops.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/junjiezhu98/ML4QS.git
cd ML4QS
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install numpy scipy matplotlib torch scikit-learn pandas jupyter
```

### 4. Generate the dataset

```bash
python src/generate_dataset.py
```

### 5. Train the baseline CNN

```bash
python src/train_cnn.py
```

### 6. Run field-level OOD evaluation

```bash
python src/train_ood.py
```

Check the individual scripts for configuration details and additional experiment commands.

## Author

**Jun Jie Zhu**

MSc in Artificial Intelligence, University of Bologna

Research interests:

- Machine learning for quantum systems
- Quantum many-body physics
- Interpretable and reliable machine learning
- Quantum machine learning

## Acknowledgement

This project was developed as an independent research project exploring the intersection of interpretable machine learning and quantum many-body physics.