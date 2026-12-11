import torch
from .helpers import _Struct, Chart

_NEG_INF = float("-inf")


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


def _edmonds_max_parent(weights, root):
    """
    Chu-Liu/Edmonds algorithm for a maximum-weight directed arborescence.

    Given a dense weight matrix ``weights`` with ``weights[u][v]`` the score of
    the directed edge ``u -> v`` (``-inf`` for absent/self edges) and a root
    vertex ``root`` that has no incoming edge, return ``parent`` where
    ``parent[v] = u`` selects the edge ``u -> v`` for every ``v != root`` and
    ``parent[root] = -1``. The selected edges form the globally optimal
    out-arborescence rooted at ``root``.

    Ties are resolved deterministically: among equal-weight incoming edges the
    smallest source index is chosen, and contracted parallel edges keep the
    lexicographically smallest original endpoints. The result therefore does
    not depend on iteration order or batch placement.

    The recursion uses Python ``float`` (double precision) arithmetic.
    """
    k = len(weights)
    best_u = [-1] * k
    best_w = [_NEG_INF] * k
    for v in range(k):
        if v == root:
            continue
        bu, bw = -1, _NEG_INF
        for u in range(k):
            if u == v:
                continue
            w = weights[u][v]
            if w != w or w == _NEG_INF:  # NaN or absent (-inf) edge
                continue
            if bu == -1 or w > bw or (w == bw and u < bu):
                bu, bw = u, w
        best_u[v], best_w[v] = bu, bw

    # Find the directed cycles in the greedy parent map v -> best_u[v].
    color = [0] * k  # 0 = unvisited, 1 = on current path, 2 = finished
    cycles = []
    for start in range(k):
        if start == root or color[start] != 0 or best_u[start] == -1:
            continue
        path = []
        position = {}
        cur = start
        while cur != root and cur != -1 and color[cur] == 0:
            color[cur] = 1
            position[cur] = len(path)
            path.append(cur)
            cur = best_u[cur]
        if cur != root and cur != -1 and color[cur] == 1 and cur in position:
            cycles.append(path[position[cur] :])
        for node in path:
            color[node] = 2

    if not cycles:
        return best_u

    # Contract every cycle into a single super-node. New node ordering puts
    # the root first, then one super-node per cycle, then untouched vertices.
    new_index = {}
    kind = []  # each entry: ("root",) / ("cycle", cycle_nodes) / ("node", old)
    root_new = 0
    new_index[root] = 0
    kind.append(("root",))
    for cycle in cycles:
        ni = len(kind)
        kind.append(("cycle", cycle))
        for v in cycle:
            new_index[v] = ni
    for v in range(k):
        if v == root or v in new_index:
            continue
        ni = len(kind)
        kind.append(("node", v))
        new_index[v] = ni

    k2 = len(kind)
    contracted = [[_NEG_INF] * k2 for _ in range(k2)]
    provenance = [[None] * k2 for _ in range(k2)]
    for u in range(k):
        for v in range(k):
            w = weights[u][v]
            if w != w or w == _NEG_INF or u == v:
                continue
            u2, v2 = new_index[u], new_index[v]
            if u2 == v2:
                # Edges internal to one contracted component are dropped; the
                # cycle's own selected edges are restored during expansion.
                continue
            if kind[v2][0] == "cycle":
                # Entering a cycle: the contracted edge score is the original
                # score minus the selected cycle edge into the same member.
                candidate_w = w - best_w[v]
            else:
                candidate_w = w
            current = contracted[u2][v2]
            candidate_key = (-candidate_w, u, v)
            if provenance[u2][v2] is None:
                contracted[u2][v2] = candidate_w
                provenance[u2][v2] = (u, v)
            else:
                pu, pv = provenance[u2][v2]
                incumbent_key = (-current, pu, pv)
                if candidate_key < incumbent_key:
                    contracted[u2][v2] = candidate_w
                    provenance[u2][v2] = (u, v)

    parent_contracted = _edmonds_max_parent(contracted, root_new)

    # Expand the contracted solution back to the original vertex coordinates.
    parent = best_u[:]
    for v2 in range(1, k2):
        u2 = parent_contracted[v2]
        u_old, v_old = provenance[u2][v2]
        if kind[v2][0] == "cycle":
            cycle = kind[v2][1]
            # The winning entering edge replaces the cycle edge into the entry
            # member; every other internal cycle edge is retained.
            parent[v_old] = u_old
            for v in cycle:
                if v != v_old:
                    parent[v] = best_u[v]
        else:
            parent[v_old] = u_old
    parent[root] = -1
    return parent


def _deptree_decode_sentence(scores, multi_root):
    """
    Decode one sentence from an ``n x n`` list of Python floats.

    The matrix uses the dependency convention ``scores[head, child]`` with the
    root-arc score of node ``m`` stored on the diagonal ``scores[m, m]``. A
    virtual root vertex ``n`` supplies the root arcs ``n -> m``.

    Returns ``parents`` of length ``n`` with ``parents[m]`` the head index
    (``0..n-1``) or ``-1`` when ``m`` is a root (arc stored on the diagonal).
    """
    n = len(scores)
    virtual_root = n

    def build_weights(only_root=None):
        weights = [[_NEG_INF] * (n + 1) for _ in range(n + 1)]
        for m in range(n):
            if only_root is None or only_root == m:
                weights[virtual_root][m] = float(scores[m][m])
            for h in range(n):
                if h != m:
                    weights[h][m] = float(scores[h][m])
        return weights

    def to_parents(parent_map):
        parents = [-1] * n
        for m in range(n):
            u = parent_map[m]
            parents[m] = -1 if u == virtual_root else u
        return parents

    if multi_root:
        # Any number of virtual-root outgoing arcs (multiple roots) is allowed.
        parent_map = _edmonds_max_parent(build_weights(), virtual_root)
        return to_parents(parent_map)

    # Exactly one root: force the single virtual-root edge to point at each
    # candidate root in turn and keep the best arborescence. The candidate
    # order makes ties deterministic (smallest root index wins).
    best_key = None
    best_parents = None
    for root_candidate in range(n):
        parent_map = _edmonds_max_parent(
            build_weights(only_root=root_candidate), virtual_root
        )
        parents = to_parents(parent_map)
        total = 0.0
        for m, h in enumerate(parents):
            if h == -1:
                total += float(scores[m][m])
            else:
                total += float(scores[h][m])
        key = (-total, root_candidate)
        if best_key is None or key < best_key:
            best_key = key
            best_parents = parents
    return best_parents


def deptree_decode(arc_scores, multi_root=True, lengths=None):
    """
    Batch maximum-tree decoding for the non-projective dependency model.

    Returns the globally highest-scoring dependency tree for every sentence,
    using the Chu-Liu/Edmonds maximum spanning arborescence algorithm. The
    score convention matches :func:`deptree_nonproj` and :class:`DepTree`:
    ``arc_scores[b, h, m]`` is the score of arc ``h -> m`` and
    ``arc_scores[b, m, m]`` is the score of the root arc ``ROOT -> m``.

    Parameters:
        arc_scores (tensor) : shape ``(B, N, N)`` arc scores with root scores
            on the diagonal. Float32/float64 and any device are accepted; the
            combinatorial optimization runs in double precision.
        multi_root (bool) : if ``True`` any number of root arcs is permitted
            (a multi-root dependency forest); if ``False`` each output tree has
            exactly one root.
        lengths (None, tensor or sequence) : number of valid nodes for each
            batch element, shape ``(B,)``. Nodes with index ``>= lengths[b]``
            are ignored entirely: no output arc touches them and padding
            entries never influence the decode. Defaults to ``N`` for every
            sentence.

    Returns:
        arcs (LongTensor) : shape ``(B, N, N)`` binary arc indicators in the
            same arc representation as :meth:`DepTree.to_parts` (root arcs on
            the diagonal). Each valid child has exactly one incoming arc and
            the selected arcs form a valid rooted tree satisfying the root
            constraint. Decoding is deterministic for tied scores and
            invariant to batch reordering.
    """
    if arc_scores.dim() != 3:
        raise ValueError(
            "deptree_decode expects unlabeled arc_scores of shape (B, N, N); "
            "got shape %s" % (tuple(arc_scores.shape),)
        )
    batch, n_max, n_max2 = arc_scores.shape
    if n_max != n_max2:
        raise ValueError("Non-square arc potentials: %s" % (tuple(arc_scores.shape),))

    if lengths is None:
        length_list = [n_max] * batch
    else:
        if not torch.is_tensor(lengths):
            lengths = torch.as_tensor(lengths)
        length_list = [int(x) for x in lengths.detach().cpu().reshape(-1).long().tolist()]
    if len(length_list) != batch:
        raise ValueError(
            "lengths must have one entry per batch element (got %d lengths for "
            "batch size %d)" % (len(length_list), batch)
        )
    for b, length in enumerate(length_list):
        if length < 1 or length > n_max:
            raise ValueError(
                "lengths[%d]=%d is outside the valid range [1, N=%d]"
                % (b, length, n_max)
            )

    # Run the optimization in float64 on CPU; results are discrete arcs, so the
    # returned tensor lives on the input device with integer indicators.
    scores_double = arc_scores.detach().double().cpu()
    arcs = torch.zeros(batch, n_max, n_max, dtype=torch.long, device=arc_scores.device)

    for b, length in enumerate(length_list):
        sentence_scores = scores_double[b, :length, :length].tolist()
        parents = _deptree_decode_sentence(sentence_scores, multi_root)
        for child, head in enumerate(parents):
            if head < 0:
                # Root arc for `child` is represented on the diagonal.
                arcs[b, child, child] = 1
            else:
                arcs[b, head, child] = 1
    return arcs
