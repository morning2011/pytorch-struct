"""Tests for the differentiable non-projective dependency tree entropy.

The reference is an exhaustive enumeration of every valid dependency tree for
each sentence, evaluated in float64 with a log-sum-exp normalization and
differentiable log-scores (so the reference gradient is the exact gradient of
the complete tree distribution).
"""
import itertools

import pytest
import torch

from torch_struct import NonProjectiveDependencyCRF, deptree_entropy
from torch_struct.deptree import deptree_nonproj, deptree_part

PRECISION_TOL = 1e-8


def _enumerate_trees(length, multi_root):
    """All valid trees for one sentence of ``length`` real words.

    A tree is a list of ``(head, child)`` arcs; a root arc (virtual root ->
    word ``j``) is stored as ``(j, j)`` and scored by ``scores[j, j]``.
    """
    choices = []
    for child in range(length):
        options = [(-1, child)]  # virtual root, score lives on diagonal
        for head in range(length):
            if head != child:
                options.append((head, child))
        choices.append(options)

    trees = []
    for assigns in itertools.product(*choices):
        parents = [option[0] for option in assigns]
        root_count = sum(parent == -1 for parent in parents)
        if not multi_root and root_count != 1:
            continue
        valid = True
        for child in range(length):
            seen = set()
            cur = child
            while cur != -1:
                if cur in seen:  # cycle
                    valid = False
                    break
                seen.add(cur)
                cur = parents[cur]
            if not valid:
                break
        if valid:
            trees.append(
                [(parent if parent != -1 else child, child)
                 for (parent, child) in assigns]
            )
    return trees


def _reference_entropy_and_grad(scores, lengths, multi_root):
    """Exhaustive float64 entropy and its gradient w.r.t. ``scores``."""
    batch, _, _ = scores.shape
    entropies = []
    for b in range(batch):
        length = int(lengths[b])
        trees = _enumerate_trees(length, multi_root)
        log_weights = []
        for arcs in trees:
            log_weight = scores.new_zeros(())
            for head, child in arcs:
                log_weight = log_weight + scores[b, head, child]
            log_weights.append(log_weight)
        log_weights = torch.stack(log_weights)
        log_partition = torch.logsumexp(log_weights, dim=0)
        log_probs = log_weights - log_partition
        probs = log_probs.exp()
        entropies.append(-(probs * log_probs).sum())
    entropy = torch.stack(entropies)
    grad = torch.autograd.grad(entropy.sum(), scores)[0]
    return entropy.detach(), grad.detach()


@pytest.mark.parametrize("multi_root", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_entropy_matches_full_enumeration(multi_root, seed):
    torch.manual_seed(seed)
    batch, N = 4, 5
    lengths = torch.tensor([N, N - 1, N - 2, 2])
    scores = torch.randn(batch, N, N, dtype=torch.float64) * 2.0
    scores_leaf = scores.clone().requires_grad_(True)

    entropy = deptree_entropy(scores_leaf, multi_root, lengths)
    entropy.sum().backward()

    ref_entropy, ref_grad = _reference_entropy_and_grad(
        scores.clone().requires_grad_(True), lengths, multi_root
    )

    assert entropy.shape == (batch,)
    assert torch.isfinite(entropy).all()
    assert (entropy >= 0).all()
    assert (entropy - ref_entropy).abs().max() <= PRECISION_TOL
    assert (scores_leaf.grad - ref_grad).abs().max() <= PRECISION_TOL


@pytest.mark.parametrize("multi_root", [True, False])
def test_entropy_random_lengths_and_scales(multi_root):
    torch.manual_seed(7)
    batch, N = 6, 6
    lengths = torch.randint(2, N + 1, (batch,))
    for scale in (0.5, 3.0):
        scores = torch.randn(batch, N, N, dtype=torch.float64) * scale
        leaf = scores.clone().requires_grad_(True)
        entropy = deptree_entropy(leaf, multi_root, lengths)
        entropy.sum().backward()
        ref_h, ref_g = _reference_entropy_and_grad(
            scores.clone().requires_grad_(True), lengths, multi_root
        )
        assert (entropy - ref_h).abs().max() <= PRECISION_TOL
        assert (leaf.grad - ref_g).abs().max() <= PRECISION_TOL


@pytest.mark.parametrize("multi_root", [True, False])
def test_column_constant_shift_invariant(multi_root):
    torch.manual_seed(3)
    batch, N = 3, 5
    lengths = torch.tensor([5, 4, 3])
    scores = torch.randn(batch, N, N, dtype=torch.float64)

    base = scores.clone().requires_grad_(True)
    h0 = deptree_entropy(base, multi_root, lengths)
    h0.sum().backward()
    g0 = base.grad.clone()

    # Add one constant to every candidate incoming arc of each word
    # (a per-child / column-wise shift, including the diagonal root score).
    column_shift = torch.randn(N, dtype=torch.float64) * 8.0
    shifted = (scores + column_shift.unsqueeze(0).unsqueeze(0)).clone()
    shifted.requires_grad_(True)
    h1 = deptree_entropy(shifted, multi_root, lengths)
    h1.sum().backward()

    assert (h1 - h0.detach()).abs().max() < 1e-10
    assert (shifted.grad - g0).abs().max() < 1e-10


@pytest.mark.parametrize("multi_root", [True, False])
def test_batch_permutation_invariant(multi_root):
    torch.manual_seed(11)
    batch, N = 4, 5
    lengths = torch.tensor([5, 4, 3, 2])
    scores = torch.randn(batch, N, N, dtype=torch.float64)

    entropy = deptree_entropy(scores, multi_root, lengths)
    perm = torch.tensor([3, 0, 2, 1])
    permuted = deptree_entropy(scores[perm], multi_root, lengths[perm])
    assert torch.allclose(permuted, entropy[perm], atol=1e-12)


@pytest.mark.parametrize("multi_root", [True, False])
def test_padding_does_not_contribute(multi_root):
    torch.manual_seed(5)
    batch, N = 3, 5
    lengths = torch.tensor([5, 3, 2])
    scores = torch.randn(batch, N, N, dtype=torch.float64)

    leaf = scores.clone().requires_grad_(True)
    entropy = deptree_entropy(leaf, multi_root, lengths)
    entropy.sum().backward()

    padding = torch.zeros(batch, N, N, dtype=torch.bool)
    for b, length in enumerate(lengths.tolist()):
        padding[b, length:, :] = True
        padding[b, :, length:] = True

    # Padding arc scores receive exactly zero gradient.
    assert leaf.grad[padding].abs().max().item() == 0.0

    # Arbitrary padding scores do not change the entropy.
    perturbed = scores.clone()
    perturbed[padding] = torch.randn(
        int(padding.sum()), dtype=torch.float64
    ) * 100.0
    h_perturbed = deptree_entropy(perturbed, multi_root, lengths)
    assert (h_perturbed - entropy.detach()).abs().max() < 1e-12


@pytest.mark.parametrize("multi_root", [True, False])
def test_concentrated_distribution_finite_nonnegative(multi_root):
    torch.manual_seed(9)
    batch, N = 2, 4
    lengths = torch.tensor([4, 3])
    scores = torch.randn(batch, N, N, dtype=torch.float64)
    scores[0, 1, 2] += 25.0  # one dominant arc
    scores[1, 2, 2] += 20.0  # one dominant root arc

    leaf = scores.clone().requires_grad_(True)
    entropy = deptree_entropy(leaf, multi_root, lengths)
    entropy.sum().backward()

    assert torch.isfinite(entropy).all()
    assert (entropy >= 0).all()
    assert torch.isfinite(leaf.grad).all()

    # Still matches the exact enumeration for the representable gap.
    ref_h, ref_g = _reference_entropy_and_grad(
        scores.clone().requires_grad_(True), lengths, multi_root
    )
    assert (entropy - ref_h).abs().max() <= PRECISION_TOL
    assert (leaf.grad - ref_g).abs().max() <= PRECISION_TOL


@pytest.mark.parametrize("multi_root", [True, False])
def test_length_one_is_deterministic(multi_root):
    scores = torch.randn(2, 3, 3, dtype=torch.float64)
    lengths = torch.tensor([1, 1])
    leaf = scores.clone().requires_grad_(True)
    entropy = deptree_entropy(leaf, multi_root, lengths)
    entropy.sum().backward()
    assert torch.allclose(entropy, torch.zeros(2, dtype=torch.float64))
    assert leaf.grad.abs().max().item() == 0.0


def test_distribution_entropy_api_and_existing_queries():
    torch.manual_seed(0)
    scores = torch.randn(2, 4, 4, dtype=torch.float64).requires_grad_(True)
    lengths = torch.tensor([4, 2])

    for multi_root in (True, False):
        dist = NonProjectiveDependencyCRF(
            scores, lengths=lengths, multiroot=multi_root
        )
        entropy = dist.entropy
        assert entropy.shape == (2,)
        assert entropy.requires_grad
        entropy.sum().backward()
        assert scores.grad is not None and torch.isfinite(scores.grad).all()
        scores.grad.zero_()

        # Existing partition / marginal queries keep their original meaning.
        with torch.no_grad():
            assert torch.allclose(
                dist.partition,
                deptree_part(scores.detach(), multi_root, lengths),
            )
            assert torch.allclose(
                dist.marginals,
                deptree_nonproj(scores.detach(), multi_root, lengths),
            )


def test_float32_smoke():
    scores = torch.randn(2, 5, 5, dtype=torch.float32).requires_grad_(True)
    lengths = torch.tensor([5, 3])
    for multi_root in (True, False):
        entropy = deptree_entropy(scores, multi_root, lengths)
        entropy.sum().backward()
        assert entropy.shape == (2,)
        assert torch.isfinite(entropy).all()
        assert (entropy >= 0).all()
        assert torch.isfinite(scores.grad).all()
        scores.grad.zero_()
