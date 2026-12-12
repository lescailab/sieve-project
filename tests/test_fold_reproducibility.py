"""
A cross-validation fold is reproduced on CPU by a single training on that fold's split.

Each fold is seeded before its data loaders and model are built, so the random state
of fold k depends only on the seed, not on the folds trained before it. On CPU, a
single training given the fold's ``fold_info.yaml`` through ``--split-file`` must
therefore give the same best model, weight for weight. CUDA is not covered: its
floating-point index_add_ is not guaranteed to be deterministic.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import train as train_script
from scripts.train import _run_training
from src.data.vcf_parser import SampleVariants, VariantRecord

N_SAMPLES = 24
N_FOLDS = 3

COMMON_ARGS = [
    '--level', 'L3', '--epochs', '8', '--lr', '0.01', '--batch-size', '4',
    '--latent-dim', '8', '--hidden-dim', '8', '--num-heads', '2',
    '--num-attention-layers', '1', '--device', 'cpu', '--class-weighting', 'off',
    '--seed', '11',
]


def _make_samples():
    """Alternating case/control samples with separable genotypes, three variants each."""
    labels = np.array([1, 0] * (N_SAMPLES // 2))
    samples = []
    for i, label in enumerate(labels):
        variants = [
            VariantRecord(
                chrom=chrom,
                pos=1000 * (j + 1) + i,
                ref='A',
                alt='T',
                gene=gene,
                consequence='missense_variant',
                genotype=2 if label else 1,
                annotations={'sift': 0.05 * j, 'polyphen': 0.1 * j},
            )
            for j, (chrom, gene) in enumerate([('1', 'GENE1'), ('1', 'GENE1'), ('2', 'GENE2')])
        ]
        samples.append(SampleVariants(f'S{i}', label=int(label), variants=variants))
    return samples


@pytest.fixture
def preprocessed(tmp_path):
    path = tmp_path / 'preprocessed.pt'
    torch.save({'samples': _make_samples(), 'metadata': {}}, path)
    return path


def _train(monkeypatch, out: Path, argv):
    """Run train.py's training body in-process, seeding once as main() does."""
    out.mkdir(parents=True)
    monkeypatch.setattr(sys, 'argv', ['train.py', *COMMON_ARGS, *argv])
    args = train_script.parse_args()
    args.experiment_name = out.name
    train_script.set_seed(args.seed)
    _run_training(args, out)


def _state(path: Path):
    return torch.load(path, weights_only=False)['model_state_dict']


@pytest.mark.parametrize('fold_idx', range(N_FOLDS))
def test_single_training_on_fold_split_reproduces_fold(monkeypatch, tmp_path, preprocessed, fold_idx):
    cv_out = tmp_path / 'cv'
    _train(monkeypatch, cv_out, ['--preprocessed-data', str(preprocessed), '--cv', str(N_FOLDS)])

    single_out = tmp_path / f'single_fold_{fold_idx}'
    split_file = cv_out / f'fold_{fold_idx}' / 'fold_info.yaml'
    _train(monkeypatch, single_out, [
        '--preprocessed-data', str(preprocessed), '--split-file', str(split_file),
    ])

    fold_state = _state(cv_out / f'fold_{fold_idx}' / 'best_model.pt')
    single_state = _state(single_out / 'best_model.pt')
    assert fold_state.keys() == single_state.keys()
    for key in fold_state:
        assert torch.equal(fold_state[key], single_state[key]), key
