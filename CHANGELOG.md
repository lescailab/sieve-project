# Changelog

All notable changes to SIEVE are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.4.2] - 2026-12-12

### Changed
- Cross-validation reseeds before each fold. On CPU, a single training on a fold's split (`--split-file`) reproduces that fold exactly.

### Added
- `--version` on every command-line tool.

## [1.4.1] - 2026-12-06

### Changed
- Faster training: the gradient of the relative-position bias is computed as a deterministic matrix product, reducing GPU time per step and cloud cost while keeping training reproducible on a given GPU.

## [1.4.0]

### Added
- CodeCarbon energy and emissions tracking for training and explanation (`co2footprint/emissions.csv`).
- `--split-file` in `train.py` reuses the train and validation partition recorded in a `fold_info.yaml`.
- `--chromosome-embedding / --no-chromosome-embedding` (default on); the opt-out rebuilds the chromosome-blind architecture of pre-1.2 checkpoints for like-for-like comparison, and loaders rebuild the recorded architecture.
- Ancestry-stratified null permutation in `create_null_baseline.py` (`--stratify-pc-map`, `--stratify-num-pcs`, `--n-strata`), forwarded by `run_null_baseline_analysis.sh`.
- Higher-order interaction discovery module (`discover_interactions.py`, `src/explain/higher_order.py`, evaluation scripts).

### Changed
- Single-split training builds the chromosome-aware model by default, consistent with cross-validation; `--no-chromosome-embedding` reproduces earlier chromosome-blind checkpoints.
- `explain.py`, `discover_interactions.py` and `validate_epistasis.py` rebuild chromosome-blind checkpoints with their original attention instead of padding them to the chromosome-aware layout.
- The training configuration records `chromosome_aware`, and `run_null_baseline_analysis.sh` forwards it to the null model.

## [1.3.0] - "Stars End" - 2026-07-25

### Added
- Rank-quantile normalisation and FDR correction for gene–gene interaction scores.
- A `delta_rank` ranking metric, now the recommended metric for variant and gene ranking.
- A selectable classifier head (`flatten` or `attention_pool`), configurable and backward compatible.
- Conda packaging support for osx-arm64.
- Experimental documentation for a forthcoming carbon-footprint reporting feature (not yet part of the release).

### Changed
- Unified the project version across all packaging files to a single source of truth.
- Consolidated the documentation into a single source and improved its accuracy and build tooling.

## [1.2.0] - "Prime Radiant" - 2026-04-29

See the [GitHub release](https://github.com/lescailab/sieve-project/releases/tag/v1.2.0).

## [0.1.0] - "running dragon" - 2026-01-21

Initial pre-release. See the
[GitHub release](https://github.com/lescailab/sieve-project/releases/tag/0.1.0).

[1.3.0]: https://github.com/lescailab/sieve-project/releases/tag/v1.3.0
[1.2.0]: https://github.com/lescailab/sieve-project/releases/tag/v1.2.0
[0.1.0]: https://github.com/lescailab/sieve-project/releases/tag/0.1.0
