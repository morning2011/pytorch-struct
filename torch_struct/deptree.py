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


def _deptree_mask(arc_scores, lengths, eps):
    """
    Validate inputs and build the length mask for the matrix-tree functions.

    Sentences are padded so that entries that do not belong to a sentence are
    flagged in *valid*. The returned *scores* are the exponentiated, shifted
    arc scores: subtracting a per-sentence constant (the largest valid score,
    clamped to be non-negative) keeps the exponentiation finite for large but
    finite scores. The same constant scales *eps* so that the Laplacian is
    exactly ``exp(-shift)`` times the unshifted one; adding ``length * shift``
    to the log-determinant therefore recovers the unshifted partition exactly.

    Returns:
        scores, valid, present, lengths, shift, eps
    """
    batch, N, N2 = arc_scores.shape
    assert N == N2, "Non-square potentials"
    device = arc_scores.device
    if lengths is None:
        lengths = torch.full((batch,), N, dtype=torch.long, device=device)
    elif torch.is_tensor(lengths):
        lengths = lengths.to(device=device, dtype=torch.long).reshape(-1)
    else:
        lengths = torch.tensor(list(lengths), dtype=torch.long, device=device)
    assert lengths.shape[0] == batch, "Lengths must be a per-batch vector"
    assert int(lengths.min()) >= 0, "Lengths must be non-negative"
    assert int(lengths.max()) <= N, "Length longer than N"

    # present[b, i] is True iff token i belongs to sentence b.
    present = torch.arange(N, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    # valid[b, i, j] is True iff both endpoints belong to the sentence.
    valid = present.unsqueeze(2) & present.unsqueeze(1)

    masked = arc_scores.masked_fill(~valid, float("-inf"))
    # The amax over -inf padding selects the same value as the sentence's own
    # block, so the shift -- and thus each sentence's arithmetic -- does not
    # depend on how the batch is padded. Shift down only when the largest
    # finite score is positive; this keeps exp() finite for large but finite
    # scores while leaving the arithmetic (and eps scale) untouched when all
    # scores are at most zero. It is detached because a common scale does not
    # change arc marginals.
    shift = masked.amax(dim=(-2, -1))
    shift = torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))
    shift = shift.clamp(min=0.0).detach()

    scores = torch.exp(masked - shift.view(batch, 1, 1))
    scores = torch.where(valid, scores, torch.zeros_like(scores))
    # Scale the epsilon regularizer by the same factor so the Laplacian is
    # exactly exp(-shift) times the unshifted one, preserving the relative
    # regularizer; length * shift added back gives the unshifted partition.
    eps = eps * torch.exp(-shift)
    return scores, valid, present, lengths, shift, eps


def _length_groups(lengths):
    """
    Split a per-batch length vector into groups of equal length.

    Every sentence within a group has the same native matrix size, so the
    batched linear algebra over that group is bitwise identical to running the
    sentence on its own. No padding is ever fed to the determinant or inverse.
    """
    groups = []
    for length in lengths.unique(sorted=True).tolist():
        index = (lengths == length).nonzero(as_tuple=True)[0]
        groups.append((int(length), index))
    return groups


def _deptree_native_laplacian(scores, eps, length, multi_root):
    """
    Build the matrix-tree Laplacian for a group of equal-length sentences.

    Only the sentence's own ``length x length`` block is used, following the
    original library convention (column degree, root scores on the diagonal or
    in row 0 for the single-root case).
    """
    sub = scores[..., :length, :length]
    eye = torch.eye(length, dtype=torch.bool, device=scores.device)
    lap = sub + eps.view(-1, 1, 1)
    lap = lap.masked_fill(eye, 0)
    lap = -lap + torch.diag_embed(lap.sum(1), offset=0, dim1=-2, dim2=-1)
    roots = torch.diagonal(sub, 0, -2, -1)  # exp(root selection scores)
    if multi_root:
        lap = lap + torch.diag_embed(roots, offset=0, dim1=-2, dim2=-1)
    else:
        lap = torch.cat([roots.unsqueeze(1), lap[:, 1:]], dim=1)
    return lap, roots, sub


def _deptree_pad(block, N):
    "Place a G x L x L block in the top-left corner of a G x N x N matrix."
    G, L, _ = block.shape
    block = torch.cat(
        [block, torch.zeros(G, N - L, L, dtype=block.dtype, device=block.device)], dim=1
    )
    block = torch.cat(
        [block, torch.zeros(G, N, N - L, dtype=block.dtype, device=block.device)], dim=2
    )
    return block


def deptree_part(arc_scores, multi_root, lengths=None, eps=1e-5):
    if arc_scores.dim() != 3:
        raise ValueError("potentials must have dim of 3 (unlabeled)")
    scores, valid, present, lengths, shift, eps = _deptree_mask(arc_scores, lengths, eps)
    batch, N, _ = scores.shape
    output = torch.zeros(batch, dtype=scores.dtype, device=scores.device)
    for length, index in _length_groups(lengths):
        if length == 0:
            value = torch.zeros(index.shape[0], dtype=scores.dtype, device=scores.device)
        else:
            lap, _, _ = _deptree_native_laplacian(
                scores.index_select(0, index),
                eps.index_select(0, index),
                length,
                multi_root,
            )
            value = torch.linalg.slogdet(lap)[1]
        output = output.index_put((index,), value)
    return output + lengths.to(scores.dtype) * shift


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
    if arc_scores.dim() != 3:
        raise ValueError("potentials must have dim of 3 (unlabeled)")
    scores, valid, present, lengths, shift, eps = _deptree_mask(arc_scores, lengths, eps)
    batch, N, _ = scores.shape
    output = torch.zeros(batch, N, N, dtype=scores.dtype, device=scores.device)
    for length, index in _length_groups(lengths):
        if length == 0:
            continue
        lap, roots, sub = _deptree_native_laplacian(
            scores.index_select(0, index),
            eps.index_select(0, index),
            length,
            multi_root,
        )
        inv_laplacian = lap.inverse()
        inv_transposed = inv_laplacian.transpose(1, 2)
        factor = (
            torch.diagonal(inv_laplacian, 0, -2, -1)
            .unsqueeze(2)
            .expand_as(sub)
            .transpose(1, 2)
        )
        term1 = sub.mul(factor)
        term2 = sub.mul(inv_transposed)
        if multi_root:
            block = term1 - term2
            roots_output = roots * torch.diagonal(inv_transposed, 0, -2, -1)
        else:
            # Arcs into the root (column 0) and arcs out of the root (row 0) are
            # accounted for by the root scores below.
            term1 = term1.clone()
            term1[:, :, 0] = 0
            term2 = term2.clone()
            term2[:, 0] = 0
            block = term1 - term2
            roots_output = roots * inv_transposed[:, 0]
        block = block + torch.diag_embed(roots_output, 0, -2, -1)
        output = output.index_put((index,), _deptree_pad(block, N))
    # Padded arcs carry no probability mass and must have zero gradient.
    return torch.where(valid, output, torch.zeros_like(output))
