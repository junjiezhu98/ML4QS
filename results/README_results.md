# Experimental Results

## Project

Interpreting Neural Networks for Quantum Phase Classification

## Dataset

- Model: 1D Transverse-Field Ising Model (TFIM)
- System size: L = 8
- Total configurations: 2,400
- Magnetic-field values: 12
- Samples per field: 200

## Classification

### Random split

- Test accuracy: 85.83%

### Field-level OOD

- Seed 42: 73.67%
- Seed 123: 74.00%
- Seed 2026: 74.83%
- Mean accuracy: 74.17% ± 0.60%
- Mean balanced accuracy: 72.54% ± 0.51%

## Spatial Sensitivity

| h/J | Edge | Bulk | Bulk/Edge |
|---|---:|---:|---:|
| 0.70 | 0.20765 | 0.46453 | 2.238 |
| 1.30 | 0.15559 | 0.24523 | 1.578 |
| 1.44 | 0.14652 | 0.21464 | 1.467 |

Values are means across three random seeds.

## Explanation Consistency

| h/J | Pearson | Cosine |
|---|---:|---:|
| 0.70 | 0.9931 | 0.9994 |
| 1.30 | 0.9935 | 0.9996 |
| 1.44 | 0.9887 | 0.9995 |

## Limitations

- Finite system size (L = 8).
- Three random seeds.
- Spin-flip sensitivity is not equivalent to causal physical importance.
- Convolutional padding may contribute to edge-bulk differences.
- OOD results require matched-size baseline controls for stronger attribution.