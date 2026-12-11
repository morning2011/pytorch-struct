"""Tests for batch non-projective dependency tree decoding.

Covers :func:`torch_struct.deptree_decode` and
:class:`torch_struct.NonProjectiveDependencyCRF.argmax` against a direct
enumeration oracle, including the double-precision optimality tolerance,
mixed lengths, batch-order invariance and deterministic tie handling.
"""
import itertools

import pytest
import torch

from torch_struct import (
    DepTree,
    NonProjectiveDependencyCRF,
    deptree_decode,
)

NEG = float("-inf")


def _brute_force_optimal(arc_scores, multi_root, lengths):
    """Exhaustive oracle over all parent assignments for one batch."""
    batch, n_max, _ = arc_scores.shape
    scores = arc_scores.double()
    if lengths is None:
        lengths = [n_max] * batch
    if torch.is_tensor(lengths):
        lengths = [int(x) for x in lengths.tolist()]
    optimal = torch.full((batch,), NEG, dtype=torch.float64)

    for b in range(batch):
        n = lengths[b]
        choices = []
        for child in range(n):
            options = [(-1, float(scores[b, child, child]))]  # virtual root
            for head in range(n):
                if head != child:
                    options.append((head, float(scores[b, head, child])))
            choices.append(options)

        best = NEG
        for assignment in itertools.product(*[range(len(c)) for c in choices]):
            parents = []
            total = 0.0
            n_roots = 0
            for child, choice_idx in enumerate(assignment):
                head, weight = choices[child][choice_idx]
                parents.append(head)
                total += weight
                n_roots += int(head == -1)
            if not multi_root and n_roots != 1:
                continue
            valid = True
            for start in range(n):
                seen = set()
                cur = start
                while cur != -1:
                    if cur in seen:
                        valid = False
                        break
                    seen.add(cur)
                    cur = parents[cur]
                if not valid:
                    break
            if valid:
                best = max(best, total)
        assert best != NEG
        optimal[b] = best
    return optimal


def _check_tree_validity(arcs, lengths, multi_root):
    batch, n_max, _ = arcs.shape
    if torch.is_tensor(lengths):
        lengths = [int(x) for x in lengths.tolist()]
    for b, n in enumerate(lengths):
        arc = arcs[b]
        assert arc.dtype == torch.long
        assert int(arc.sum()) == n
        # No arcs may touch padding nodes.
        assert int(arc[n:, :].sum()) == 0
        assert int(arc[:, n:].sum()) == 0
        # Every valid child has exactly one incoming arc.
        for child in range(n):
            assert int(arc[:n, child].sum()) == 1
        root_count = int(arc[torch.arange(n), torch.arange(n)].sum())
        assert root_count >= 1
        if not multi_root:
            assert root_count == 1
        # Parent chains must reach the (implicit) root without cycles.
        parents = [-1] * n
        for head, child in arc[:n, :n].nonzero().tolist():
            parents[child] = -1 if head == child else head
        for start in range(n):
            seen = set()
            cur = start
            while cur != -1:
                assert cur not in seen
                seen.add(cur)
                cur = parents[cur]


@pytest.mark.parametrize("multi_root", [True, False])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_decode_matches_exhaustive_optimum(multi_root, dtype):
    torch.manual_seed(7)
    for _ in range(10):
        batch = int(torch.randint(1, 4, (1,)))
        n = int(torch.randint(2, 7, (1,)))
        scores = torch.randn(batch, n, n, dtype=dtype) * 3.0
        if torch.rand(()) < 0.3:
            scores = torch.zeros(batch, n, n, dtype=dtype)
        lengths = [int(torch.randint(1, n + 1, (1,))) for _ in range(batch)]

        arcs = deptree_decode(scores, multi_root=multi_root, lengths=lengths)
        _check_tree_validity(arcs, lengths, multi_root)

        rescored = (arcs.double() * scores.double()).sum(dim=(-1, -2))
        optimal = _brute_force_optimal(scores, multi_root, lengths)
        assert (rescored - optimal).abs().max().item() <= 1e-10


def test_double_precision_total_within_1e10():
    """The scored tree total (float64) must match the optimal value to 1e-10."""
    torch.manual_seed(11)
    scores = torch.randn(8, 6, 6, dtype=torch.float64)
    lengths = torch.tensor([6, 3, 6, 2, 5, 4, 6, 1])
    for multi_root in (True, False):
        arcs = deptree_decode(scores, multi_root=multi_root, lengths=lengths)
        total = (arcs * scores).sum(dim=(-1, -2))
        optimal = _brute_force_optimal(scores, multi_root, lengths.tolist())
        assert torch.all((total - optimal).abs() <= 1e-10)


def test_mixed_lengths_only_use_valid_nodes():
    scores = torch.randn(4, 6, 6, dtype=torch.float64)
    lengths = torch.tensor([6, 2, 5, 1])
    arcs = deptree_decode(scores, multi_root=True, lengths=lengths)
    _check_tree_validity(arcs, lengths, True)

    # Padding scores must not change the decoded tree: replacing all entries
    # involving invalid nodes with extreme values leaves the output identical.
    perturbed = scores.clone()
    for b, n in enumerate(lengths.tolist()):
        perturbed[b, n:, :] = 1e6
        perturbed[b, :, n:] = -1e6
    arcs_perturbed = deptree_decode(perturbed, multi_root=True, lengths=lengths)
    assert torch.equal(arcs, arcs_perturbed)


def test_batch_reorder_invariance():
    torch.manual_seed(3)
    scores = torch.randn(6, 8, 8, dtype=torch.float64)
    lengths = [8, 3, 8, 1, 5, 2]
    for multi_root in (True, False):
        arcs = deptree_decode(scores, multi_root=multi_root, lengths=lengths)
        perm = [4, 0, 5, 2, 1, 3]
        permuted = scores[perm]
        perm_lengths = [lengths[i] for i in perm]
        arcs_perm = deptree_decode(
            permuted, multi_root=multi_root, lengths=perm_lengths
        )
        for new_b, old_b in enumerate(perm):
            n = lengths[old_b]
            assert torch.equal(
                arcs_perm[new_b, :n, :n], arcs[old_b, :n, :n]
            )


@pytest.mark.parametrize("multi_root", [True, False])
def test_ties_are_stable_and_valid(multi_root):
    scores = torch.full((3, 6, 6), 1.5, dtype=torch.float64)
    first = deptree_decode(scores, multi_root=multi_root)
    second = deptree_decode(scores, multi_root=multi_root)
    # Deterministic: identical inputs always yield identical structures.
    assert torch.equal(first, second)
    _check_tree_validity(first, [6, 6, 6], multi_root)
    # Every valid tree has exactly N arcs of equal weight -> optimal total.
    total = (first * scores).sum(dim=(-1, -2))
    assert torch.allclose(total, torch.full((3,), 6 * 1.5, dtype=torch.float64))
    # Stability under batch permutation as well.
    perm = [2, 0, 1]
    permuted = deptree_decode(scores[perm], multi_root=multi_root)
    for new_b, old_b in enumerate(perm):
        assert torch.equal(permuted[new_b], first[old_b])


def test_tie_with_one_distinguished_arc():
    scores = torch.zeros((2, 5, 5), dtype=torch.float64)
    scores[0, 0, 1] = 1.0  # unique best arc 0 -> 1
    arcs = deptree_decode(scores, multi_root=True)
    _check_tree_validity(arcs, [5, 5], True)
    assert arcs[0, 0, 1] == 1
    assert (arcs[0] * scores[0]).sum() == 1.0


def test_arc_representation_round_trip():
    scores = torch.randn(2, 5, 5, dtype=torch.float64)
    arcs = deptree_decode(scores, multi_root=True)
    sequence, extra = DepTree.from_parts(arcs)
    rebuilt = DepTree.to_parts(sequence, extra)
    assert torch.equal(arcs, rebuilt)
    for b in range(2):
        for child in range(5):
            head_value = int(sequence[b, child])
            if head_value == 0:
                assert arcs[b, child, child] == 1
            else:
                assert arcs[b, head_value - 1, child] == 1


@pytest.mark.parametrize("multi_root", [True, False])
def test_nonprojective_distribution_argmax(multi_root):
    torch.manual_seed(5)
    scores = torch.randn(3, 6, 6, dtype=torch.float32)
    lengths = torch.tensor([6, 3, 5])
    dist = NonProjectiveDependencyCRF(
        scores, lengths=lengths, multiroot=multi_root
    )
    arcs = dist.argmax
    assert torch.equal(arcs, dist.decode())
    _check_tree_validity(arcs, lengths, multi_root)
    total = (arcs.double() * scores.double()).sum(dim=(-1, -2))
    optimal = _brute_force_optimal(scores, multi_root, lengths.tolist())
    assert (total - optimal).abs().max().item() <= 1e-10


def test_decode_rejects_bad_inputs():
    with pytest.raises(ValueError):
        deptree_decode(torch.randn(4, 5))
    with pytest.raises(ValueError):
        deptree_decode(torch.randn(2, 3, 4, 5))
    with pytest.raises(ValueError):
        deptree_decode(torch.randn(2, 4, 4), lengths=[5, 4])
    with pytest.raises(ValueError):
        deptree_decode(torch.randn(2, 4, 4), lengths=[4])


def test_decode_larger_batch_smoke():
    torch.manual_seed(9)
    scores = torch.randn(8, 24, 24, dtype=torch.float64)
    lengths = [24 if b % 2 == 0 else 11 for b in range(8)]
    arcs = deptree_decode(scores, multi_root=False, lengths=lengths)
    _check_tree_validity(arcs, lengths, False)
