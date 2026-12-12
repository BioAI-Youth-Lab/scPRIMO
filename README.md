# scPRIMO

PRIMO is a paper-release codebase for LLM-guided perturbation response prediction. The release path is centered on the final old-flow GRCA implementation used in the paper experiments:

- control-derived cell context;
- control-centered residual effect statistics;
- LLM-based retrieval of functionally similar known drugs for unseen drugs;
- GRCA conditioning for cINN generation;
- scVI decoder export to predicted expression profiles.

This repository is intentionally narrower than the original experimental workspace. Baseline training scripts, notebooks, scratch artifacts, and hard-coded local experiment paths are not part of the main release.

## Layout

```text
src/primo/
  conditioning/   control PCA and residual-stat covariates
  data/           dataset/split loading and NIPS reference construction
  llm/            LLM drug-similar selector
  models/         old-flow cINN with GRCA conditioning
  predict/        NIPS/SciPlex h5ad export
  train/          scVI decoder and GRCA training entrypoints
  evaluation/     direction metrics
  utils/          standardization, split, embedding, and compatibility helpers
  vendor/         minimal PerturbNet/net2net/scVI compatibility code
configs/          example NIPS/SciPlex configs
scripts/          shell wrappers for common workflows
prompts/          Two-stage retrieval and verification templates
retrieval_cache/  Archived NeurIPS retrieval maps and candidate weights
```

## Installation

```bash
conda env create -f environment.yml
conda activate primo
pip install -e .
```

The release has been smoke-tested in the `torch_pbnet` environment with
Python 3.10, PyTorch 1.13.1+cu117, and `scvi-tools==0.7.1`. GPU training
requires a PyTorch/CUDA build compatible with your system.

## Data and Checkpoints

Large files are not stored in Git. Place them under:

```text
data/
  nips/
  sciplex/
checkpoints/
  chemicalVAE/
  nips/scvi/
  sciplex/scvi/
artifacts/
  nips/
  sciplex/
outputs/
```

Expected ChemicalVAE files:

```text
checkpoints/chemicalVAE/model_params_525.pt
checkpoints/chemicalVAE/onehot_zinc.npy
checkpoints/chemicalVAE/mu.npy
checkpoints/chemicalVAE/std.npy
```

## Basic Workflow

Build the NIPS reference:

```bash
primo-build-nips-reference \
  --adata_path data/nips/nips_processed_min50_split82.h5ad \
  --output_h5ad outputs/nips/nips_ref_global_hvg5000_globaldeg1000.h5ad
```

Train scVI decoders:

```bash
scripts/train_scvi_nips.sh
scripts/train_scvi_sciplex.sh
```

These commands write checkpoints to `checkpoints/nips/scvi/fold{fold}_{test_size}/`
and `checkpoints/sciplex/scvi/fold{fold}_{test_size}/`, which are the default
locations consumed by the GRCA training and prediction scripts.

Train GRCA cINN:

```bash
scripts/train_nips.sh
scripts/train_sciplex.sh
```

Export predictions:

```bash
scripts/predict_nips.sh
scripts/predict_sciplex.sh
```

Evaluate direction metrics:

```bash
scripts/evaluate_nips.sh
scripts/evaluate_sciplex.sh
```

## NeurIPS Retrieval Cache

The [two-stage retrieval evaluation](retrieval_cache/two_stage/nips/README.md) includes 292 NeurIPS queries across three splits, candidate scores, normalized weights, coverage and [paired results](retrieval_cache/two_stage/nips/by_split.csv).

| Fold | Single retrieval | Verified retrieval |
| --- | --- | --- |
| 1 | [Map](retrieval_cache/two_stage/nips/fold1/single/similars_map.json) | [Map](retrieval_cache/two_stage/nips/fold1/verified/similars_map.json) |
| 2 | [Map](retrieval_cache/two_stage/nips/fold2/single/similars_map.json) | [Map](retrieval_cache/two_stage/nips/fold2/verified/similars_map.json) |
| 3 | [Map](retrieval_cache/two_stage/nips/fold3/single/similars_map.json) | [Map](retrieval_cache/two_stage/nips/fold3/verified/similars_map.json) |

Use the matching data, checkpoint and training statistics to replay a map without API calls. For fold 1, run

```bash
primo-predict-nips --config configs/nips.yaml --fold 1 --test_size 0.2 \
  --prediction_seed 2025 --library_source train \
  --similars_map_path retrieval_cache/two_stage/nips/fold1/verified/similars_map.json
```

## Retrieval prompts

The default selector uses the [two-stage protocol](prompts/two_stage/README.md). It sends the [retrieval prompt](prompts/two_stage/retrieval.txt) twice and then the [verification prompt](prompts/two_stage/verification.txt) with both replies. For new retrievals, configure the API key for your provider through OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY or LLM_API_KEY.

## Baselines

This release focuses on reproducing PRIMO/ours. External baseline predictions can be evaluated if converted to the formats accepted by `primo.evaluation`, but baseline training stacks are intentionally excluded.

## Release Notes

The files in `src/primo/models`, `src/primo/train`, and `src/primo/predict` were migrated from the final paper GRCA scripts and renamed into a clean package layout. Utility code originally inherited from `perturbnet/util.py` has been split into focused modules; `src/primo/utils/perturbnet_legacy.py` is kept only as a compatibility re-export layer. The original experimental `refactor` training pipeline is not the source of truth for this release.

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.
