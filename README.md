# Catalog-Guided Federated Learning for Healthcare

This repository accompanies BioMedInformatics manuscript **biomedinformatics-4686651**, *Catalog-Guided Federated Learning for Healthcare: A Reference Architecture for Data Discovery, Governance, and Model Coordination*.

It contains the Python source, pinned dependencies, schemas, and fixtures from Supplementary File S1. Both experiments use synthetic records. The archived outputs are distributed separately in Supplementary File S1.

## Reproduce the experiments

Use Python 3.12.14 in a virtual environment. From the repository root:

```sh
cd companion/prototype
python -m pip install -r requirements.txt
python run_experiments.py --output reproduced_components
python run_catalog_evaluation.py --output reproduced_catalog
python run_catalog_evaluation.py --audit reproduced_catalog/jobs/seed11_q0_semantic
```

Use a fresh output directory for each run. See the [prototype notes](companion/prototype/README.md) and [protocol specification](companion/SPECIFICATION.md) for the implemented scope and limitations.
