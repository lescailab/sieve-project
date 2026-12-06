"""
Tests for the bucket-bias lookup used by position-aware attention.

The lookup must return exactly the values of ``nn.Embedding`` and a table
gradient equal to the ``nn.Embedding`` gradient up to floating-point summation
order, leave every other gradient of the layer unchanged, and give
bit-identical gradients when a backward pass is repeated.

Author: Francesco Lescai
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.models.attention as attention_module
from src.models.attention import PositionAwareSparseAttention, _BucketBiasLookup


def _buckets(shape, num_rows, cross_fraction=0.9, seed=0, device="cpu"):
    # Most pairs in the last row, as the cross-chromosome bucket is in practice.
    g = torch.Generator(device="cpu").manual_seed(seed)
    near = torch.randint(0, num_rows - 1, shape, generator=g)
    cross = torch.rand(shape, generator=g) < cross_fraction
    return torch.where(cross, torch.full_like(near, num_rows - 1), near).to(device)


def _embedding_grad(weight, buckets, grad_out):
    w = weight.detach().clone().requires_grad_(True)
    F.embedding(buckets, w).backward(grad_out)
    return w.grad


def _lookup_grad(weight, buckets, grad_out):
    w = weight.detach().clone().requires_grad_(True)
    _BucketBiasLookup.apply(w, buckets).backward(grad_out)
    return w.grad


def test_forward_matches_embedding():
    weight = torch.randn(33, 4)
    buckets = _buckets((2, 50, 50), 33)
    assert torch.equal(_BucketBiasLookup.apply(weight, buckets), F.embedding(buckets, weight))


@pytest.mark.parametrize("chunk", [7, 1 << 20])
def test_gradient_matches_embedding(monkeypatch, chunk):
    # A chunk of 7 exercises several chunks and a partial last chunk.
    monkeypatch.setattr(attention_module, "_BUCKET_GRAD_CHUNK", chunk)
    weight = torch.randn(33, 4, dtype=torch.float64)
    buckets = _buckets((3, 40, 40), 33)
    grad_out = torch.randn(3, 40, 40, 4, dtype=torch.float64)
    expected = _embedding_grad(weight, buckets, grad_out)
    assert torch.allclose(_lookup_grad(weight, buckets, grad_out), expected, rtol=1e-10, atol=1e-12)


def test_gradcheck():
    weight = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
    buckets = _buckets((2, 6, 6), 5, cross_fraction=0.5)
    assert torch.autograd.gradcheck(lambda w: _BucketBiasLookup.apply(w, buckets), (weight,))


def test_empty_bucket_rows_get_zero_gradient():
    weight = torch.randn(6, 3)
    buckets = torch.zeros(1, 4, 4, dtype=torch.long)
    grad = _lookup_grad(weight, buckets, torch.ones(1, 4, 4, 3))
    assert torch.equal(grad[1:], torch.zeros(5, 3))
    assert torch.equal(grad[0], torch.full((3,), 16.0))


@pytest.mark.parametrize("chromosome_aware", [False, True])
def test_layer_output_and_other_gradients_unchanged(monkeypatch, chromosome_aware):
    torch.manual_seed(0)
    layer = PositionAwareSparseAttention(
        latent_dim=16, num_heads=4, dropout=0.0,
        num_chromosomes=24 if chromosome_aware else 0, chromosome_aware=chromosome_aware,
    )
    with torch.no_grad():
        layer.position_bias.weight.normal_()
    x = torch.randn(2, 30, 16)
    positions = torch.sort(torch.randint(0, 10_000_000, (2, 30)), dim=1).values
    chrom = torch.sort(torch.randint(1, 23, (2, 30)), dim=1).values if chromosome_aware else None

    def run():
        layer.zero_grad()
        out, _ = layer(x, positions, chrom_ids=chrom)
        out.pow(2).sum().backward()
        return out.detach(), {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}

    out_new, grads_new = run()
    # Reference: the nn.Embedding module call that the lookup replaces.
    monkeypatch.setattr(_BucketBiasLookup, "apply", staticmethod(lambda w, b: F.embedding(b, w)))
    out_ref, grads_ref = run()

    assert torch.equal(out_new, out_ref)
    assert grads_new.keys() == grads_ref.keys()
    for name in grads_ref:
        if name == "position_bias.weight":
            assert torch.allclose(grads_new[name], grads_ref[name], rtol=1e-4, atol=1e-6)
        else:
            assert torch.equal(grads_new[name], grads_ref[name]), name


def test_state_dict_layout_unchanged():
    layer = PositionAwareSparseAttention(latent_dim=16, num_heads=4, num_chromosomes=24)
    assert layer.state_dict()["position_bias.weight"].shape == (33, 4)
    blind = PositionAwareSparseAttention(latent_dim=16, num_heads=4, chromosome_aware=False)
    assert blind.state_dict()["position_bias.weight"].shape == (32, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_repeated_backward_is_bit_identical_on_cuda():
    weight = torch.randn(33, 4, device="cuda")
    buckets = _buckets((4, 500, 500), 33, device="cuda")
    grad_out = torch.randn(4, 500, 500, 4, device="cuda")
    first = _lookup_grad(weight, buckets, grad_out)
    for _ in range(3):
        assert torch.equal(_lookup_grad(weight, buckets, grad_out), first)
    expected = _embedding_grad(weight, buckets, grad_out)
    assert torch.allclose(first, expected, rtol=1e-4, atol=1e-4 * expected.abs().max().item())
