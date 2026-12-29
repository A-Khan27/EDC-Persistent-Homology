# Persistent Homology for Fundus Classification

Reproducibility resources for a controlled evaluation of persistent-homology (PH) features alongside ImageNet-pretrained CNNs on the Eye Diseases Classification (EDC) fundus dataset.

## Research questions

- Does PH add detectable predictive value over CNN features under selection-separated, grouped evaluation?
- Do vessel-derived PH descriptors outperform non-topological vessel features and capacity-matched controls?
- How do source-dependent class availability, duplicate grouping, and paired-eye inference affect interpretation?

## Study overview

The study compares EfficientNet-B3, EfficientNet-V2-S and ConvNeXt-Tiny using seeds 42–44 and grouped five-fold development evaluation. The stricter-grouping sensitivity analysis includes 3,627 development images in 2,470 effective groups. The fixed 583-image holdout was not evaluated in these new experiments.

The development evidence does not establish a consistent benefit from PH; it also does not establish equivalence. Source confounding and incomplete patient verification limit interpretation. The revised analyses are exploratory, not a prospective equivalence study.

## Reproducibility resources

| Resource | Description |
| --- | --- |
| [REPRODUCE.md](REPRODUCE.md) | Workflow, dependencies and required inputs |
| [Integrated review notebook](EDC_Integrated_Review_10_5h_V2.ipynb) | Stricter grouping and fixed-epoch experiments |
| [Nested FP32 resume notebook](EDC_Final_Nested_FP32_Last36_Path_Fixed.ipynb) | Selection-separated training continuation |
| [Publication evidence notebook](EDC_Final_Publication_Evidence_CPU_Path_Fixed.ipynb) | Verification and statistical consolidation |
| [Training worker](train_worker.py) and [nested worker](nested_worker.py) | Archived training implementations |
| [Verified OOF metrics](ALL_VERIFIED_OOF_METRICS.csv) | Aggregate model performance |
| [Paired bootstrap results](ALL_PAIRED_GROUP_BOOTSTRAP.csv) | Group-level paired confidence intervals |
| [Source-stratified recall](SOURCE_STRATIFIED_CLASS_RECALL.csv) | Class-specific performance across naming styles |
| [Verified protocols](VERIFIED_PROTOCOLS.json) | Experimental settings |
| [Checksums](SHA256SUMS.txt) | Integrity of the distributed research artifacts |

## Data and code availability

- Eye Diseases Classification (EDC): https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification
- ODIR-5K metadata is used for partial identity/label verification; unmatched images remain proxy-grouped.
- This repository provides selected training and analysis code and aggregate results. The original datasets, patient linkage tables, split manifests, per-image predictions and checkpoints are not redistributed here pending data-license and privacy review. Some workflows require previously saved Kaggle evidence bundles. No persistent archive DOI or open-source license has yet been assigned.

## Status

Research resources accompanying a manuscript under revision. No clinical-use claim is made. A complete independent reproduction has not been established from this repository alone.
