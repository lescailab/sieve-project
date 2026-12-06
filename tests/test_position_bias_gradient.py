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


def _assert_close_per_bucket(grad, buckets, grad_out, rel=1e-6):
    """
    Compare a float32 table gradient with a float64 reference, element by element.

    The tolerance of each (bucket, head) entry is proportional to the sum of the
    absolute values it adds up, the scale of floating-point summation error,
    so small distance buckets are held to their own magnitude and not to that
    of the dominant cross-chromosome bucket.
    """
    reference = _embedding_grad(torch.zeros(grad.shape, dtype=torch.float64, device=grad.device),
                                buckets, grad_out.double())
    abs_sum = _embedding_grad(torch.zeros(grad.shape, dtype=torch.float64, device=grad.device),
                              buckets, grad_out.double().abs())
    error = (grad.double() - reference).abs()
    assert torch.all(error <= rel * abs_sum + 1e-30), (error / abs_sum.clamp_min(1e-30)).max().item()


def _multi_chunk_case(device):
    # 3,000,000 pairs: two full chunks of 2**20 and a partial third chunk. The
    # second half of the batch repeats the buckets of the first with negated
    # gradients of large magnitude, so every bucket sum cancels to zero in exact
    # arithmetic and any summation error is exposed against the absolute sum.
    torch.manual_seed(0)
    half = _buckets((1, 1000, 1000), 33, device=device)
    small = _buckets((1, 1000, 1000), 33, seed=1, device=device)
    buckets = torch.cat([half, half, small])
    big = torch.randn(1, 1000, 1000, 4, device=device) * 1e3
    grad_out = torch.cat([big, -big, torch.randn(1, 1000, 1000, 4, device=device)])
    assert buckets.numel() > 2 * attention_module._BUCKET_GRAD_CHUNK
    assert buckets.numel() % attention_module._BUCKET_GRAD_CHUNK != 0
    return torch.randn(33, 4, device=device), buckets, grad_out


@pytest.mark.parametrize("chunk", [7, 1 << 20])
def test_gradient_accuracy_per_bucket_cpu(monkeypatch, chunk):
    monkeypatch.setattr(attention_module, "_BUCKET_GRAD_CHUNK", chunk)
    torch.manual_seed(0)
    half = _buckets((2, 60, 60), 33)
    buckets = torch.cat([half, half])
    big = torch.randn(2, 60, 60, 4) * 1e3
    grad_out = torch.cat([big, -big]) + torch.randn(4, 60, 60, 4)
    weight = torch.randn(33, 4)
    _assert_close_per_bucket(_lookup_grad(weight, buckets, grad_out), buckets, grad_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_repeated_backward_is_bit_identical_on_cuda():
    weight, buckets, grad_out = _multi_chunk_case("cuda")
    first = _lookup_grad(weight, buckets, grad_out)
    for _ in range(3):
        assert torch.equal(_lookup_grad(weight, buckets, grad_out), first)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gradient_accuracy_per_bucket_on_cuda():
    weight, buckets, grad_out = _multi_chunk_case("cuda")
    _assert_close_per_bucket(_lookup_grad(weight, buckets, grad_out), buckets, grad_out)
