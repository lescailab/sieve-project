#!/usr/bin/env python3
"""
Create null baseline datasets with permuted labels for attribution calibration.

This script creates copies of preprocessed data with randomly shuffled labels,
breaking any real genotype-phenotype relationship. Models trained on this data
establish the null distribution of attributions.

Usage:
    # Single permutation
    python scripts/create_null_baseline.py \
        --input data/preprocessed.pt \
        --output data/preprocessed_NULL.pt \
        --seed 42

    # Multiple permutations for robust null distribution
    python scripts/create_null_baseline.py \
        --input data/preprocessed.pt \
        --output-dir data/null_permutations \
        --n-permutations 5

    # Permutation within strata of ancestral propensity (use whenever
    # principal components enter the classifier head)
    python scripts/create_null_baseline.py \
        --input data/preprocessed.pt \
        --output data/preprocessed_NULL_pcstrat.pt \
        --stratify-pc-map pca_pc_map.tsv \
        --stratify-num-pcs 10 \
        --n-strata 10 \
        --seed 42

Author: Francesco Lescai
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.cli import add_version_argument

from src.data.covariates import _normalise_pc_columns, compute_file_sha256


def _estimate_strata(
    labels: np.ndarray,
    sample_ids: List[str],
    pc_map_path: str,
    num_pcs: int,
    n_strata: int,
) -> dict:
    """
    Estimate ancestral propensity and assign samples to propensity strata.

    The propensity is the fitted probability of being a case given the
    ancestry principal components. It is deterministic for a given input, so
    it is computed once and reused across permutations.
    """
    import pandas as pd
    import sklearn
    from sklearn.linear_model import LogisticRegression

    pc_df = pd.read_csv(pc_map_path, sep='\t')
    if 'sample_id' not in pc_df.columns:
        raise ValueError(
            f"PC map must contain a 'sample_id' column; got {list(pc_df.columns)}"
        )
    pc_df['sample_id'] = pc_df['sample_id'].astype(str)
    if pc_df['sample_id'].duplicated().any():
        duplicated = pc_df.loc[pc_df['sample_id'].duplicated(), 'sample_id'].iloc[0]
        raise ValueError(f"PC map contains duplicate sample_id entries (e.g. {duplicated!r})")
    pc_df = pc_df.set_index('sample_id')
    # Same header matching as the training loader (case-insensitive, trimmed),
    # so any PC map accepted by --pc-map is accepted here.
    available = _normalise_pc_columns(pc_df.columns)
    missing_columns = [f'PC{i}' for i in range(1, num_pcs + 1) if i not in available]
    if missing_columns:
        raise ValueError(f"PC map is missing required columns: {missing_columns}")
    pc_columns = [available[i] for i in range(1, num_pcs + 1)]

    missing_samples = [sid for sid in sample_ids if sid not in pc_df.index]
    if missing_samples:
        raise ValueError(
            f"{len(missing_samples)} samples are missing from the PC map "
            f"(e.g. {missing_samples[0]})"
        )

    features = pc_df.loc[sample_ids, pc_columns].to_numpy(dtype=float)

    # Unpenalised fit. penalty=None is deprecated from scikit-learn 1.8 in
    # favour of C=inf; choosing by version keeps both ranges free of warnings.
    sklearn_major_minor = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
    if sklearn_major_minor >= (1, 8):
        model = LogisticRegression(C=np.inf, max_iter=10_000)
    else:
        model = LogisticRegression(penalty=None, max_iter=10_000)
    model.fit(features, labels)
    propensity = model.predict_proba(features)[:, 1]

    # duplicates='drop' keeps qcut from failing on tied quantile edges.
    strata = pd.qcut(propensity, q=n_strata, labels=False, duplicates='drop')
    return {'strata': np.asarray(strata), 'propensity': propensity}


def stratified_permutation(
    labels: np.ndarray,
    sample_ids: List[str],
    pc_map_path: str,
    num_pcs: int,
    n_strata: int,
    rng: np.random.Generator,
    strata_state: Optional[dict] = None,
):
    """
    Permute labels only within strata of PC-based case propensity.

    The ancestry-phenotype association is preserved, and every
    genotype-phenotype association within ancestry is broken.

    Parameters
    ----------
    labels : np.ndarray
        Original binary labels.
    sample_ids : list of str
        Sample identifiers, in the same order as ``labels``.
    pc_map_path : str
        TSV with ``sample_id`` and ``PC1..PCk`` columns.
    num_pcs : int
        Number of PCs used to estimate ancestral propensity.
    n_strata : int
        Number of quantile bins of propensity.
    rng : np.random.Generator
        Random generator driving the within-stratum shuffles.
    strata_state : dict, optional
        Output of a previous estimation on the same input; when given, the
        propensity model is not refitted.

    Returns
    -------
    tuple
        ``(permuted_labels, info_dict)``.
    """
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    if strata_state is None:
        strata_state = _estimate_strata(labels, sample_ids, pc_map_path, num_pcs, n_strata)
    strata = strata_state['strata']
    propensity = strata_state['propensity']

    permuted = labels.copy()
    rows = []
    for stratum in np.unique(strata):
        idx = np.flatnonzero(strata == stratum)
        if len(np.unique(labels[idx])) < 2:
            raise ValueError(
                f"Stratum {stratum} contains a single class; "
                "use a smaller --n-strata"
            )
        permuted[idx] = labels[rng.permutation(idx)]
        rows.append([int(stratum), int(len(idx)), int((labels[idx] == 1).sum())])

    for stratum, _, cases in rows:
        idx = strata == stratum
        assert int((permuted[idx] == 1).sum()) == cases, (
            f"Case count changed within stratum {stratum}"
        )

    auc_original = float(roc_auc_score(labels, propensity))
    auc_permuted = float(roc_auc_score(permuted, propensity))
    unchanged = int((labels == permuted).sum())

    print(f"{'stratum':>8} {'n':>6} {'cases_original':>15} {'cases_permuted':>15}")
    for stratum, n, cases in rows:
        print(f"{stratum:>8} {n:>6} {cases:>15} {cases:>15}")
    print(f"Propensity AUC, original labels: {auc_original:.3f}")
    print(f"Propensity AUC, permuted labels: {auc_permuted:.3f}")
    print(f"Labels unchanged in position: {unchanged}/{len(labels)}")

    info = {
        'permutation': 'within strata of PC-based case propensity',
        'num_pcs': int(num_pcs),
        'n_strata': len(rows),
        'pc_map': str(Path(pc_map_path).resolve()),
        'pc_map_sha256': compute_file_sha256(pc_map_path),
        'propensity_auc_original': auc_original,
        'propensity_auc_permuted': auc_permuted,
        'strata_case_counts': rows,
    }
    return permuted, info


def create_single_permutation(
    input_path: str,
    output_path: str,
    seed: int = 42,
    stratify: Optional[dict] = None,
) -> dict:
    """
    Create a single permuted dataset.

    Parameters
    ----------
    input_path : str
        Path to original preprocessed data
    output_path : str
        Path to save permuted data
    seed : int
        Random seed for reproducibility
    stratify : dict, optional
        Keys ``pc_map``, ``num_pcs`` and ``n_strata``. When given, labels are
        permuted within strata of ancestral propensity instead of across all
        samples. The dictionary may be shared across calls: the propensity
        model is fitted on the first call and stored under ``state``.

    Returns
    -------
    dict
        Statistics about the permutation
    """
    print(f"Loading original data from {input_path}...")
    data = torch.load(input_path, weights_only=False)

    # Handle different data structures
    if 'labels' in data:
        labels = data['labels']
    elif 'samples' in data:
        # If samples are stored as list of objects
        labels = torch.tensor([s.label if hasattr(s, 'label') else s['label']
                               for s in data['samples']])
    else:
        raise ValueError("Cannot find labels in preprocessed data. "
                        f"Available keys: {list(data.keys())}")

    n_samples = len(labels)
    n_cases = (labels == 1).sum().item()
    n_controls = (labels == 0).sum().item()

    print(f"Original data: {n_samples} samples ({n_cases} cases, {n_controls} controls)")

    # Report all keys found in the data, everything except 'labels'
    # (or the label field inside 'samples') will be copied verbatim.
    all_keys = sorted(data.keys())
    print(f"Data keys ({len(all_keys)}): {all_keys}")

    # Permute labels using a local RNG to avoid mutating global NumPy state
    rng = np.random.default_rng(seed)
    if stratify is None:
        permutation_info = {'permutation': 'unrestricted'}
        permuted_indices = rng.permutation(n_samples)

        if isinstance(labels, torch.Tensor):
            permuted_labels = labels[permuted_indices].clone()
        else:
            permuted_labels = [labels[i] for i in permuted_indices]
    else:
        if 'samples' not in data:
            raise ValueError(
                "Stratified permutation needs sample identifiers under 'samples'. "
                f"Available keys: {list(data.keys())}"
            )
        sample_ids = [str(s.sample_id if hasattr(s, 'sample_id') else s['sample_id'])
                      for s in data['samples']]
        if len(sample_ids) != n_samples:
            raise ValueError(
                f"{len(sample_ids)} samples but {n_samples} labels in the input"
            )
        labels_np = np.asarray(labels)
        if stratify.get('state') is None:
            stratify['state'] = _estimate_strata(
                labels_np, sample_ids, stratify['pc_map'],
                stratify['num_pcs'], stratify['n_strata'],
            )
        permuted_np, permutation_info = stratified_permutation(
            labels_np, sample_ids, stratify['pc_map'], stratify['num_pcs'],
            stratify['n_strata'], rng, strata_state=stratify['state'],
        )
        if isinstance(labels, torch.Tensor):
            permuted_labels = torch.as_tensor(permuted_np, dtype=labels.dtype)
        else:
            permuted_labels = list(permuted_np)

    # Verify permutation changed positions
    if isinstance(labels, torch.Tensor):
        same_position = (labels == permuted_labels).sum().item()
    else:
        same_position = sum(1 for i, l in enumerate(labels) if l == permuted_labels[i])

    print(f"Labels in same position after permutation: {same_position}/{n_samples} "
          f"({100*same_position/n_samples:.1f}%)")

    # Create permuted dataset
    permuted_data = {}
    for key, value in data.items():
        if key == 'labels':
            permuted_data[key] = permuted_labels
        elif key == 'samples' and isinstance(value, list):
            # Need to update labels within sample objects
            permuted_samples = []
            for i, sample in enumerate(value):
                if hasattr(sample, '_replace'):  # namedtuple
                    permuted_samples.append(sample._replace(label=permuted_labels[i].item()))
                elif isinstance(sample, dict):
                    new_sample = sample.copy()
                    new_sample['label'] = permuted_labels[i].item() if isinstance(permuted_labels[i], torch.Tensor) else permuted_labels[i]
                    permuted_samples.append(new_sample)
                else:
                    # Try to set attribute directly
                    sample_copy = sample  # May need deep copy depending on structure
                    sample_copy.label = permuted_labels[i].item() if isinstance(permuted_labels[i], torch.Tensor) else permuted_labels[i]
                    permuted_samples.append(sample_copy)
            permuted_data[key] = permuted_samples
        else:
            permuted_data[key] = value

    # Add metadata
    permuted_data['_null_baseline_metadata'] = {
        'is_null_baseline': True,
        'permutation_seed': seed,
        'original_path': str(input_path),
        'n_samples': n_samples,
        'n_cases': n_cases,
        'n_controls': n_controls,
        'same_position_count': same_position,
        **permutation_info,
    }

    # Verify all original keys are preserved (only labels should differ)
    preserved_keys = sorted(k for k in permuted_data.keys()
                            if k != '_null_baseline_metadata')
    original_keys = sorted(data.keys())
    if preserved_keys != original_keys:
        missing = set(original_keys) - set(preserved_keys)
        extra = set(preserved_keys) - set(original_keys)
        raise RuntimeError(
            f"Key mismatch after permutation! "
            f"Missing: {missing}, Extra: {extra}"
        )
    print(f"Verified: all {len(original_keys)} original keys preserved")

    # Report non-label fields that were copied verbatim
    for key in original_keys:
        if key in ('labels', 'samples'):
            continue
        value = permuted_data[key]
        if isinstance(value, torch.Tensor):
            print(f"  {key}: Tensor {value.shape} {value.dtype} (unchanged)")
        elif isinstance(value, list):
            print(f"  {key}: list[{len(value)}] (unchanged)")
        elif isinstance(value, dict):
            print(f"  {key}: dict with {len(value)} entries (unchanged)")
        else:
            print(f"  {key}: {type(value).__name__} (unchanged)")

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving permuted data to {output_path}...")
    torch.save(permuted_data, output_path)

    stats = {
        'n_samples': n_samples,
        'n_cases': n_cases,
        'n_controls': n_controls,
        'same_position': same_position,
        'seed': seed,
    }

    print("Done!")
    return stats


def create_multiple_permutations(
    input_path: str,
    output_dir: str,
    n_permutations: int = 5,
    base_seed: int = 42,
    stratify: Optional[dict] = None,
) -> list:
    """
    Create multiple permuted datasets for robust null distribution.

    Parameters
    ----------
    input_path : str
        Path to original preprocessed data
    output_dir : str
        Directory to save permuted datasets
    n_permutations : int
        Number of permutations to create
    base_seed : int
        Base random seed (each permutation uses base_seed + i)
    stratify : dict, optional
        Stratification settings, see ``create_single_permutation``. The
        propensity strata are estimated once and reused for every permutation.

    Returns
    -------
    list
        List of statistics dicts for each permutation
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Creating {n_permutations} permuted datasets...")
    all_stats = []

    for i in range(n_permutations):
        seed = base_seed + i
        output_path = output_dir / f"preprocessed_NULL_perm{i}.pt"

        print(f"\n--- Permutation {i+1}/{n_permutations} (seed={seed}) ---")
        stats = create_single_permutation(input_path, str(output_path), seed,
                                          stratify=stratify)
        stats['permutation_index'] = i
        stats['output_path'] = str(output_path)
        all_stats.append(stats)

    # Save summary
    summary_path = output_dir / "permutation_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("Null Baseline Permutation Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Original data: {input_path}\n")
        f.write(f"Number of permutations: {n_permutations}\n")
        f.write(f"Base seed: {base_seed}\n\n")
        for stats in all_stats:
            f.write(f"Permutation {stats['permutation_index']}: seed={stats['seed']}, "
                   f"same_position={stats['same_position']}/{stats['n_samples']}\n")

    print(f"\nSummary saved to {summary_path}")
    return all_stats


def parse_args():
    parser = argparse.ArgumentParser(
        description='Create null baseline datasets with permuted labels',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_version_argument(parser)

    parser.add_argument('--input', type=str, required=True,
                       help='Path to original preprocessed data (.pt file)')

    # Single permutation mode
    parser.add_argument('--output', type=str, default=None,
                       help='Output path for single permuted dataset')

    # Multiple permutation mode
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for multiple permuted datasets')
    parser.add_argument('--n-permutations', type=int, default=5,
                       help='Number of permutations (only with --output-dir)')

    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (or base seed for multiple permutations)')

    # Ancestry-stratified permutation
    parser.add_argument('--stratify-pc-map', type=str, default=None,
                       help='TSV with sample_id and PC1..PCk columns (the same file '
                            'passed to --pc-map in training). When given, labels are '
                            'permuted only within strata of ancestral propensity, so '
                            'the ancestry-phenotype association is preserved and every '
                            'genotype-phenotype association within ancestry is broken.')
    parser.add_argument('--stratify-num-pcs', type=int, default=None,
                       help='Number of PCs used to estimate ancestral propensity. '
                            'Required with --stratify-pc-map.')
    parser.add_argument('--n-strata', type=int, default=10,
                       help='Quantile bins of ancestral propensity.')

    return parser.parse_args()


def main():
    args = parse_args()

    if args.output and args.output_dir:
        raise ValueError("Specify either --output (single) or --output-dir (multiple), not both")

    if (args.stratify_pc_map is None) != (args.stratify_num_pcs is None):
        raise ValueError(
            "--stratify-pc-map and --stratify-num-pcs must be given together"
        )
    stratify = None
    if args.stratify_pc_map is not None:
        if args.stratify_num_pcs <= 0:
            raise ValueError("--stratify-num-pcs must be > 0")
        stratify = {
            'pc_map': args.stratify_pc_map,
            'num_pcs': args.stratify_num_pcs,
            'n_strata': args.n_strata,
        }

    if not args.output and not args.output_dir:
        # Default to single permutation with auto-named output
        input_path = Path(args.input)
        args.output = str(input_path.parent / f"{input_path.stem}_NULL{input_path.suffix}")

    if args.output:
        create_single_permutation(args.input, args.output, args.seed,
                                  stratify=stratify)
    else:
        create_multiple_permutations(args.input, args.output_dir,
                                    args.n_permutations, args.seed,
                                    stratify=stratify)


if __name__ == '__main__':
    main()
