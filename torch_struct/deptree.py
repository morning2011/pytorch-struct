import torch
from .helpers import _Struct, Chart


def convert(logits):
    "move root arcs from diagonal"
    new_shape = list(logits.shape)
    new_shape[1] += 1
    new_shape[2] += 1
    new_logits = torch.zeros(new_shape).type_as(logits.data)
    new_logits.fill_(-1e9)
    new_logits[:, 1:, 1:] = logits

    N = logits.size(1)
    new_logits[:, 0, 1:] = logits[:, torch.arange(N), torch.arange(N)]
    new_logits[:, torch.arange(1, N + 1), torch.arange(1, N + 1)] = -1e9
    return new_logits


def unconvert(logits):
    "Move root arcs to diagonal"
    new_shape = list(logits.shape)
    new_shape[1] -= 1
    new_shape[2] -= 1
    new_logits = torch.zeros(new_shape, dtype=logits.dtype, device=logits.device)

    new_logits.fill_(-1e9)
    new_logits[:, :, :] = logits[:, 1:, 1:]
    N = new_logits.size(1)
    new_logits[:, torch.arange(N), torch.arange(N)] = logits[:, 0, 1:]
    return new_logits


# Constants
A, B, R, C, L, I = 0, 1, 1, 1, 0, 0


class DepTree(_Struct):
    """
    A projective dependency CRF.

    Parameters:
        arc_scores_in: Arc scores of shape (B, N, N) or (B, N, N, L) with root scores on
        diagonal.

    Note: For single-root case, do not set cache=True for now.
    """

    def logpartition(self, arc_scores_in, lengths=None, force_grad=False):
        multiroot = getattr(self, "multiroot", True)
        if arc_scores_in.dim() not in (3, 4):
            raise ValueError("potentials must have dim of 3 (unlabeled) or 4 (labeled)")

        labeled = arc_scores_in.dim() == 4
        semiring = self.semiring
        arc_scores_in = convert(arc_scores_in)
        arc_scores_in, batch, N, lengths = self._check_potentials(
            arc_scores_in, lengths
        )
        arc_scores_in.requires_grad_(True)
        arc_scores = semiring.sum(arc_scores_in) if labeled else arc_scores_in
        alpha = [
            [
                [Chart((batch, N, N), arc_scores, semiring) for _ in range(2)]
                for _ in range(2)
            ]
            for _ in range(2)
        ]
        mask = torch.zeros(alpha[A][C][L].data.shape).bool()
        mask[:, :, :, 0].fill_(True)
        alpha[A][C][L].data[:] = semiring.fill(
            alpha[A][C][L].data[:], mask, semiring.one
        )
        alpha[A][C][R].data[:] = semiring.fill(
            alpha[A][C][R].data[:], mask, semiring.one
        )
        mask = torch.zeros(alpha[B][C][L].data[:].shape).bool()
        mask[:, :, :, -1].fill_(True)
        alpha[B][C][L].data[:] = semiring.fill(
            alpha[B][C][L].data[:], mask, semiring.one
        )
        alpha[B][C][R].data[:] = semiring.fill(
            alpha[B][C][R].data[:], mask, semiring.one
        )

        if multiroot:
            start_idx = 0
        else:
            start_idx = 1

        for k in range(1, N - start_idx):
            f = torch.arange(start_idx, N - k), torch.arange(k + start_idx, N)
            ACL = alpha[A][C][L][start_idx : N - k, :k]
            ACR = alpha[A][C][R][start_idx : N - k, :k]
            BCL = alpha[B][C][L][k + start_idx :, N - k :]
            BCR = alpha[B][C][R][k + start_idx :, N - k :]
            x = semiring.dot(ACR, BCL)
            arcs_l = semiring.times(x, arc_scores[:, :, f[1], f[0]])
            alpha[A][I][L][start_idx : N - k, k] = arcs_l
            alpha[B][I][L][k + start_idx : N, N - k - 1] = arcs_l
            arcs_r = semiring.times(x, arc_scores[:, :, f[0], f[1]])
            alpha[A][I][R][start_idx : N - k, k] = arcs_r
            alpha[B][I][R][k + start_idx : N, N - k - 1] = arcs_r
            AIR = alpha[A][I][R][start_idx : N - k, 1 : k + 1]
            BIL = alpha[B][I][L][k + start_idx :, N - k - 1 : N - 1]
            new = semiring.dot(ACL, BIL)
            alpha[A][C][L][start_idx : N - k, k] = new
            alpha[B][C][L][k + start_idx : N, N - k - 1] = new
            new = semiring.dot(AIR, BCR)
            alpha[A][C][R][start_idx : N - k, k] = new
            alpha[B][C][R][k + start_idx : N, N - k - 1] = new

        if not multiroot:
            root_incomplete_span = semiring.times(
                alpha[A][C][L][1, : N - 1], arc_scores[:, :, 0, 1:]
            )
            for k in range(1, N):
                AIR = root_incomplete_span[:, :, :k]
                BCR = alpha[B][C][R][k, N - k :]
                alpha[A][C][R][0, k] = semiring.dot(AIR, BCR)

        final = alpha[A][C][R][(0,)]
        v = torch.stack([final[:, i, l] for i, l in enumerate(lengths)], dim=1)
        return v, [arc_scores_in]

    def _check_potentials(self, arc_scores, lengths=None):
        semiring = self.semiring
        batch, N, N2, *_ = self._get_dimension(arc_scores)
        assert N == N2, "Non-square potentials"
        if lengths is None:
            lengths = torch.LongTensor([N - 1] * batch).to(arc_scores.device)
        assert max(lengths) <= N, "Length longer than N"
        arc_scores = semiring.convert(arc_scores)

        # Set the extra elements of the log-potentials to zero.
        keep = torch.ones_like(arc_scores).bool()
        for b in range(batch):
            keep[:, b, lengths[b] + 1 :, :].fill_(0.0)
            keep[:, b, :, lengths[b] + 1 :].fill_(0.0)
        arc_scores = semiring.fill(arc_scores, ~keep, semiring.zero)
        return arc_scores, batch, N, lengths

    def _arrange_marginals(self, grads):
        return self.semiring.convert(unconvert(self.semiring.unconvert(grads[0])))

    @staticmethod
    def to_parts(sequence, extra=None, lengths=None):
        """
        Convert a sequence representation to arcs

        Parameters:
            sequence : b x N long tensor in [0, N] (indexing is +1)
            extra : None
            lengths : lengths of sequences

        Returns:
            arcs : b x N x N arc indicators
        """
        batch, N = sequence.shape
        if lengths is None:
            lengths = torch.LongTensor([N] * batch)
        labels = torch.zeros(batch, N + 1, N + 1).long()
        for n in range(1, N + 1):
            labels[torch.arange(batch), sequence[:, n - 1], n] = 1
        for b in range(batch):
            labels[b, lengths[b] + 1 :, :] = 0
            labels[b, :, lengths[b] + 1 :] = 0
        return unconvert(labels)

    @staticmethod
    def from_parts(arcs):
        """
        Convert a arc representation to sequence

        Parameters:
            arcs : b x N x N arc indicators

        Returns:
            sequence : b x N long tensor in [0, N] (indexing is +1)
        """
        batch, N, _ = arcs.shape
        labels = torch.zeros(batch, N).long()
        on = arcs.nonzero()
        for i in range(on.shape[0]):
            if on[i][1] == on[i][2]:
                labels[on[i][0], on[i][2]] = 0
            else:
                labels[on[i][0], on[i][2]] = on[i][1] + 1
        return labels, None


def deptree_part(arc_scores, multi_root, lengths=None, eps=1e-5):
    if lengths is not None:
        batch, N, N = arc_scores.shape
        x = torch.arange(N, device=arc_scores.device).expand(batch, N)
        if not torch.is_tensor(lengths):
            lengths = torch.tensor(lengths, device=arc_scores.device)
        lengths = lengths.unsqueeze(1)
        x = x < lengths
        det_offset = torch.diag_embed((~x).float())
        x = x.unsqueeze(2).expand(-1, -1, N)
        mask = torch.transpose(x, 1, 2) * x
        mask = mask.float()
        mask[mask == 0] = float("-inf")
        mask[mask == 1] = 0
        arc_scores = arc_scores + mask
    input = arc_scores
    eye = torch.eye(input.shape[1], device=input.device)
    laplacian = input.exp() + eps
    lap = laplacian.masked_fill(eye != 0, 0)
    lap = -lap + torch.diag_embed(lap.sum(1), offset=0, dim1=-2, dim2=-1)
    if lengths is not None:
        lap += det_offset

    if multi_root:
        rss = torch.diagonal(input, 0, -2, -1).exp()  # root selection scores
        lap = lap + torch.diag_embed(rss, offset=0, dim1=-2, dim2=-1)
    else:
        lap[:, 0] = torch.diagonal(input, 0, -2, -1).exp()
    return lap.logdet()


def deptree_nonproj(arc_scores, multi_root, lengths=None, eps=1e-5):
    """
    Compute the marginals of a non-projective dependency tree using the
    matrix-tree theorem.

    Allows for overlapping arcs.

    Much faster, but cannot provide a semiring.

    Parameters:
         arc_scores : b x N x N arc scores with root scores on diagonal.
         multi_root (bool) : multiple roots
         lengths : length of examples
         eps (float) : given

    Returns:
         arc_marginals : b x N x N.
    """
    if lengths is not None:
        batch, N, N = arc_scores.shape
        x = torch.arange(N, device=arc_scores.device).expand(batch, N)
        if not torch.is_tensor(lengths):
            lengths = torch.tensor(lengths, device=arc_scores.device)
        lengths = lengths.unsqueeze(1)
        x = x < lengths
        det_offset = torch.diag_embed((~x).float())
        x = x.unsqueeze(2).expand(-1, -1, N)
        mask = torch.transpose(x, 1, 2) * x
        mask = mask.float()
        mask[mask == 0] = float("-inf")
        mask[mask == 1] = 0
        arc_scores = arc_scores + mask

    input = arc_scores
    eye = torch.eye(input.shape[1], device=input.device)
    laplacian = input.exp() + eps
    lap = laplacian.masked_fill(eye != 0, 0)
    lap = -lap + torch.diag_embed(lap.sum(1), offset=0, dim1=-2, dim2=-1)
    if lengths is not None:
        lap += det_offset

    if multi_root:
        rss = torch.diagonal(input, 0, -2, -1).exp()  # root selection scores
        lap = lap + torch.diag_embed(rss, offset=0, dim1=-2, dim2=-1)
        inv_laplacian = lap.inverse()
        factor = (
            torch.diagonal(inv_laplacian, 0, -2, -1)
            .unsqueeze(2)
            .expand_as(input)
            .transpose(1, 2)
        )
        term1 = input.exp().mul(factor).clone()
        term2 = input.exp().mul(inv_laplacian.transpose(1, 2)).clone()
        output = term1 - term2
        roots_output = (
            torch.diagonal(input, 0, -2, -1)
            .exp()
            .mul(torch.diagonal(inv_laplacian.transpose(1, 2), 0, -2, -1))
        )
    else:
        lap[:, 0] = torch.diagonal(input, 0, -2, -1).exp()
        inv_laplacian = lap.inverse()
        factor = (
            torch.diagonal(inv_laplacian, 0, -2, -1)
            .unsqueeze(2)
            .expand_as(input)
            .transpose(1, 2)
        )
        term1 = input.exp().mul(factor).clone()
        term2 = input.exp().mul(inv_laplacian.transpose(1, 2)).clone()
        term1[:, :, 0] = 0
        term2[:, 0] = 0
        output = term1 - term2
        roots_output = (
            torch.diagonal(input, 0, -2, -1)
            .exp()
            .mul(inv_laplacian.transpose(1, 2)[:, 0])
        )
    output = output + torch.diag_embed(roots_output, 0, -2, -1)
    return output


def _deptree_valid_mask(arc_scores, lengths):
    """Build the (B, N, N) validity mask for matrix-tree dependency scores.

    An arc position (head i, child j) is valid only when both endpoints are
    real words (indices below the per-sentence effective length). Returns the
    masked scores with invalid entries set to -inf and the boolean mask.
    """
    batch, N, _ = arc_scores.shape
    device = arc_scores.device
    if lengths is None:
        lengths_t = torch.full((batch,), N, dtype=torch.long, device=device)
    else:
        lengths_t = torch.as_tensor(lengths, device=device)
        if lengths_t.dtype != torch.long:
            lengths_t = lengths_t.long()
    pos = torch.arange(N, device=device).view(1, N)
    real = pos < lengths_t.view(batch, 1)
    valid = real.unsqueeze(1) & real.unsqueeze(2)
    neg_inf = torch.tensor(float("-inf"), dtype=arc_scores.dtype, device=device)
    masked = torch.where(valid, arc_scores, neg_inf)
    return masked, valid, real, lengths_t


def _deptree_entropy_from_scores(scores, real, multi_root, weight_floor=0.0):
    """Matrix-tree entropy from centered, length-masked scores.

    ``scores`` are the (possibly per-sentence centered) masked arc scores;
    invalid padding positions are ``-inf``. ``real`` marks the effective
    (non-padding) word positions.

    ``weight_floor`` adds a small constant to the exponential arc weights
    used to build the Laplacian (mirroring the ``eps`` convention of
    :func:`deptree_part`). It is ``0`` for the exact path; a tiny positive
    value is only used as a last-resort stabilization for inputs so extreme
    that weights underflow and the exact Laplacian becomes singular.
    """
    N = scores.shape[-1]
    dtype = scores.dtype
    device = scores.device
    eye = torch.eye(N, dtype=dtype, device=device)
    weights = scores.exp()

    # Column in-degree Laplacian (matrix-tree cofactor of the augmented
    # graph with the virtual root removed).
    lap_weights = weights + weight_floor
    lap = lap_weights.masked_fill(eye != 0, 0)
    lap = -lap + torch.diag_embed(lap.sum(1), offset=0, dim1=-2, dim2=-1)

    # Padding gadget: identity on padded diagonal entries so the N x N
    # determinant factors into the real L x L tree partition.
    det_offset = torch.diag_embed((~real).to(dtype))
    lap = lap + det_offset

    root_scores = torch.diagonal(scores, 0, -2, -1).exp()
    # The floor also keeps the single-root replacement column nonzero when
    # the root exponentials have underflowed (stabilized fallback only).
    root_weights = root_scores + weight_floor
    if multi_root:
        lap = lap + torch.diag_embed(root_weights, offset=0, dim1=-2, dim2=-1)
    else:
        # Exactly-one-root gadget (same construction as deptree_part).
        lap[:, 0] = root_weights

    log_partition = torch.logdet(lap)

    # Arc marginals from the Laplacian inverse (matrix-tree theorem), using
    # the same extraction convention as deptree_nonproj.
    inv_laplacian = lap.inverse()
    factor = (
        torch.diagonal(inv_laplacian, 0, -2, -1)
        .unsqueeze(2)
        .expand_as(scores)
        .transpose(1, 2)
    )
    term1 = weights.mul(factor)
    term2 = weights.mul(inv_laplacian.transpose(1, 2))
    if not multi_root:
        term1 = term1.clone()
        term2 = term2.clone()
        term1[:, :, 0] = 0.0
        term2[:, 0] = 0.0
    marginals = term1 - term2
    if multi_root:
        # Every word's diagonal is an independent root choice; its marginal
        # is r_i * inv[i, i].
        roots_marginal = root_scores.mul(
            torch.diagonal(inv_laplacian, 0, -2, -1)
        )
    else:
        # Exactly-one-root gadget: column 0 of the Laplacian was replaced by
        # the root weights, so root marginals use column 0 of the inverse.
        roots_marginal = root_scores.mul(
            inv_laplacian.transpose(1, 2)[:, 0]
        )
    marginals = marginals + torch.diag_embed(
        roots_marginal, 0, -2, -1
    )

    # The expectation term multiplies the centered scores by the marginals.
    # Padding scores are -inf (masked) while padding marginals are exactly 0,
    # so replace the non-finite padding scores by 0 to avoid -inf * 0 = nan;
    # those positions contribute nothing either way.
    finite_scores = torch.where(
        torch.isfinite(scores), scores, torch.zeros_like(scores)
    )
    return log_partition - (finite_scores * marginals).sum(dim=(1, 2))


def deptree_entropy(arc_scores, multi_root, lengths=None):
    r"""
    Differentiable per-sentence entropy of a non-projective dependency tree
    distribution computed with the matrix-tree theorem.

    Arc scores use the same convention as :func:`deptree_part` and
    :func:`deptree_nonproj`: ``arc_scores[b, i, j]`` is the score of the arc
    from head ``i`` to child ``j``, and the diagonal ``arc_scores[b, i, i]``
    is the score of attaching word ``i`` to the virtual root.

    The entropy follows from the exponential-family identity

    .. math::
        H[Z] = \log Z - \sum_{i,j} \phi(i, j)\, p(i, j),

    where :math:`\log Z` is the matrix-tree log-partition and :math:`p(i,j)`
    are the (exact, floor-free) arc marginals. Both the returned entropy and
    its gradient with respect to ``arc_scores`` agree with exhaustive
    enumeration of the complete tree distribution in double precision.

    Invariances / masking guarantees:

    * Permuting sentences inside the batch permutes the returned entropies.
    * Adding one constant to every candidate incoming arc of a word (a
      column-wise shift of the score matrix, including the diagonal root
      score) adds the same constant to every tree score and leaves the
      entropy (and its gradient) unchanged.
    * Positions at or beyond ``lengths`` (padding) contribute neither to the
      entropy value nor to the arc-score gradient.
    * Highly concentrated but representable distributions still yield a
      finite, non-negative entropy.

    Parameters:
        arc_scores (tensor): shape ``(B, N, N)``, root scores on the diagonal.
        multi_root (bool): if ``True`` any number of words may be roots;
            if ``False`` exactly one root is required.
        lengths (long tensor or list, optional): effective sentence lengths
            of shape ``(B,)``. Defaults to ``N`` for every sentence.

    Returns:
        entropy (tensor): shape ``(B,)`` per-sentence tree entropies.
    """
    if arc_scores.dim() != 3:
        raise ValueError("arc_scores must have dim 3 (unlabeled arc scores)")
    batch, N, N2 = arc_scores.shape
    if N != N2:
        raise ValueError("Non-square arc_scores")

    masked, _valid, real, _lengths = _deptree_valid_mask(arc_scores, lengths)

    # Per-sentence uniform shift of all valid arc scores. Every tree contains
    # exactly one incoming arc per real word (L arcs), so a uniform shift
    # adds the same constant to every tree score: the distribution, the
    # entropy and its gradient are invariant. Centering at the max keeps
    # exp(.) bounded and avoids overflow for concentrated scores. The shift
    # is detached: it is a numerical constant for the backward pass, and
    # gradient invariance under the shift makes the resulting gradient equal
    # to the one at the original scores.
    shift = masked.amax(dim=(1, 2), keepdim=True).detach()
    shift = torch.where(
        torch.isfinite(shift), shift, torch.zeros_like(shift)
    )
    scores = masked - shift

    # Exact floor-free path: matches exhaustive double-precision enumeration
    # to machine precision for every representable distribution.
    try:
        entropy = _deptree_entropy_from_scores(
            scores, real, multi_root, weight_floor=0.0
        )
        exact_finite = bool(torch.isfinite(entropy).all())
    except RuntimeError:
        # A pathological score scale can make exp(.) underflow and the exact
        # Laplacian singular (inverse failure).
        exact_finite = False
        entropy = None

    if not exact_finite:
        # Stabilized last-resort path with a tiny weight floor (same
        # convention as the eps argument of deptree_part). Only used for
        # inputs outside the normal representable range.
        floor = 1e-10 if scores.dtype == torch.float64 else 1e-6
        entropy = _deptree_entropy_from_scores(
            scores, real, multi_root, weight_floor=floor
        )

    # The entropy of a distribution is always non-negative; this only removes
    # round-off-level negative values from the cancellation above. It is
    # inactive for ordinary (non-degenerate) distributions.
    return entropy.clamp_min(0.0)
