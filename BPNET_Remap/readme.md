# BPNet-ReMap

**Variant-aware signal recovery for ReMap ChIP-seq occupancy, integrated with ReguBERT.**

<p align="center">
  <img src="https://github.com/user-attachments/assets/f72d8055-73f5-4bb3-ac24-4bf58bfe217e" width="900" alt="BPNet-ReMap variant-aware architecture">
</p>

## Overview

Experimentally measured ChIP-seq occupancy exists only for the reference sequence, so no signal is available for an altered allele. To extend the framework to variant interpretation, we developed **BPNet-ReMap**, a BPNet-style convolutional regression model that learns the relationship between DNA sequence and ReMap occupancy from reference data.

BPNet-ReMap is a dilated residual CNN rather than the original BPNet architecture. Instead of separate profile and count heads, it regresses a single per-nucleotide signal track.

## Training

| Component | Detail |
|---|---|
| **Input** | 1 kb genome-wide human windows |
| **Target** | ReMap 2022 density BigWig track (log1p-transformed) |
| **Loss** | Peak-weighted mean squared error (MSE) |
| **Optimizer** | Adam with cosine learning-rate annealing and gradient clipping |
| **Validation** | 10% of sequences held out |
| **Model selection** | Lowest validation loss |
| **Monitoring metric** | Per-sequence Pearson correlation between predicted and measured signal |

The peak-weighted MSE up-weights positions carrying real signal, so that rare, high-occupancy peaks are not overwhelmed by background.

## Reference-to-Alternate Inference

At inference, BPNet-ReMap predicts signal for any sequence, including alternate alleles, without requiring a BigWig file.

- **Measured signal is preserved** wherever it exists.
- **Predictions fill only missing positions**: the entire track for an alternate allele, or isolated gaps such as unmappable regions.
- The resulting reference or alternate signal is **pooled to the token level** and supplied to **ReguBERT** together with its sequence.
- This enables **variant-aware prediction** from the reference-to-alternate comparison.

Together, these steps provide a reproducible bridge between experimental profiling and computational regulatory inference.
