# Reproduction workflow

These notebooks and workers are the archived research implementations, not a standalone generic training package. They expect the original EDC dataset and explicit Kaggle evidence bundles; adjust input paths to locally authorized copies. Do not run a notebook on a held-out cohort to tune decisions.

1. Run the Integrated Review V2 notebook to generate the stricter-grouped manifest, features, and fixed-epoch OOF results. It expects two T4 GPUs and access to the prior input bundle.
2. Run the Nested FP32 notebook using its explicitly named compatible prior-run archive; this is the resume implementation and expects saved jobs. The nested worker does inner epoch selection and outer refit as defined in the notebook.
3. Run the publication evidence CPU notebook to verify complete result archives and compute paired group bootstrap intervals. See publication_consolidation.py.
4. Compare the output with the aggregate CSV files in this repository. Vessel and PAPILA values are reported references, not independently recomputed by the final consolidation.

Environment: Python 3.13, PyTorch 2.11.0+cu130 / torchvision 0.26.0+cu130 in the recorded Kaggle runs; use appropriate CUDA wheels. Only known versions are pinned in requirements.txt. Other package versions should be resolved against the recorded environment; a fully locked environment is not asserted. Exact historical source mapping remains unverified.

No raw images, patient crosswalks, per-image predictions, manifests or model checkpoints are included. Request authorized inputs from the study authors. No public redistribution license has yet been selected.
