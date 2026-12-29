# Persistent Homology for Fundus Classification

Research reproducibility repository for a controlled evaluation of persistent-homology (PH) features alongside ImageNet-pretrained CNNs on the Eye Diseases Classification (EDC) fundus dataset.

## Research questions

- Does PH add detectable predictive value over CNN features under selection-separated, grouped evaluation?
- Do vessel-derived PH descriptors outperform non-topological vessel features and capacity-matched controls?
- How do source-dependent class availability, duplicate grouping, and paired-eye inference affect interpretation?

## Study overview

The study compares EfficientNet-B3, EfficientNet-V2-S and ConvNeXt-Tiny, using seeds 42–44 and grouped five-fold development evaluation. The stricter-grouping sensitivity analysis includes 3,627 development images in 2,470 effective groups. The fixed 583-image holdout was not evaluated in these new experiments.

The development evidence does not establish a consistent benefit from PH; it also does not establish equivalence. Source confounding and incomplete patient verification limit interpretation. The revised analyses are exploratory, not a prospective equivalence study.

## Reproducibility and availability

Training workflows, source code, environment information and aggregate results are being organized in this private repository. The source datasets, patient linkage tables, per-image predictions and checkpoints are not redistributed here pending data-license and privacy review. A complete public release and persistent archive DOI have not yet been established.

## Dataset

- Eye Diseases Classification (EDC): https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification
- ODIR-5K metadata is used for partial identity/label verification; unmatched images remain proxy-grouped.

## Status

Private research repository prepared for manuscript revision. The code and evidence should be reviewed by the authors before public release or journal submission. No clinical-use claim is made.
