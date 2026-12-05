"""The output head: an adaptive softmax tied to the input tables."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .kernels import IGNORE, linear_cross_entropy, use
from .configuration_budgie import BudgieConfig
from .embeddings import AdaptiveInput

LOSS_CHUNK = 2048  # tokens whose vocabulary logits exist at the same time when computing the loss


class AdaptiveSoftmaxHead(nn.Module):
    """Adaptive softmax over frequency ranks, using the weights of an AdaptiveInput table.

    The first cluster's tokens are scored against that cluster's embedding rows, together with one
    extra "cluster" logit per tail cluster (this module's only parameters, `cluster_vectors`). A
    tail cluster's tokens are then scored inside the cluster, after projecting the hidden state
    down through the same Linear that projects that cluster's embeddings up. P(token) is
    P(cluster) * P(token | cluster). Logits are soft-capped at config.logit_softcap. With no
    adaptive_cutoffs there is one cluster and this is an ordinary tied full softmax.

    The table is passed to each call, not stored, so its weights are not registered twice."""

    def __init__(self, config: BudgieConfig):
        super().__init__()
        self.cuts, self.softcap = config.adaptive_cuts, config.logit_softcap
        # sequence_nll goes through Liger's kernel only for rows at least this long (None / 0: never). It costs 7-12 ms per
        # row whatever the row's length (four kernel calls and their bookkeeping), so it only pays where rows are long:
        # on a V100, 16 x 512 tokens ran 6x SLOWER than the chunked path, 2 x 4096 about 5% faster, both at ~7x less
        # memory (bench_dpo_loss.py, 2026-11-15). train_dpo.py sets it from config.DPO_FUSED_LOSS_MIN_TOKENS.
        self.fused_sequence_min_tokens = None
        n_tail = len(config.adaptive_cutoffs)
        self.cluster_vectors = nn.Parameter(torch.zeros(n_tail, config.hidden_size)) if n_tail else None

    def _cap(self, x):
        x = x.float()
        return self.softcap * torch.tanh(x / self.softcap) if self.softcap else x

    def _logits(self, h, table: AdaptiveInput):
        """h [N, d] -> (first-cluster + cluster-choice logits [N, c0 + n_tail], [logits inside each tail cluster])."""
        head = h @ table.tok[0].weight.t()
        if self.cluster_vectors is not None:
            head = torch.cat([head, h @ self.cluster_vectors.t()], -1)
        tails = [(h @ table.proj[i - 1].weight) @ table.tok[i].weight.t() for i in range(1, len(table.tok))]
        return head, tails

    def _token_nll(self, h, rank, table):
        """Per-token negative log-likelihood [N] (0 where ignored) and the valid mask, for hidden
        states h and target ranks (-1 = ignore)."""
        valid, tgt = rank >= 0, rank.clamp_min(0)
        if use("loss", h):
            return self._token_nll_fused(h, valid, tgt, table), valid
        return self._token_nll_plain(h, rank, table), valid

    def _token_nll_plain(self, h, rank, table):
        """_token_nll without the fused kernel: per-token NLL [N] (0 where ignored), differentiable."""
        cuts = self.cuts
        valid, tgt = rank >= 0, rank.clamp_min(0)
        head, tails = self._logits(h, table)
        head = self._cap(head)
        if tails:
            cluster = torch.bucketize(tgt, torch.tensor(cuts[1:-1], device=tgt.device), right=True)
            head_idx = torch.where(cluster == 0, tgt, cuts[1] + cluster - 1)
        else:
            cluster, head_idx = torch.zeros_like(tgt), tgt
        nll = torch.logsumexp(head, -1) - head.gather(1, head_idx[:, None])[:, 0]
        for i, logits in enumerate(tails, start=1):
            logits = self._cap(logits)
            local = (tgt - cuts[i]).clamp(0, cuts[i + 1] - cuts[i] - 1)
            inside = torch.logsumexp(logits, -1) - logits.gather(1, local[:, None])[:, 0]
            nll = nll + torch.where(cluster == i, inside, torch.zeros_like(inside))
        return torch.where(valid, nll, torch.zeros_like(nll))

    def _clusters(self, tgt):
        """(cluster of every target rank, its row in the first-cluster logits)."""
        cuts = self.cuts
        if len(cuts) > 2:
            cluster = torch.bucketize(tgt, self._bounds(tgt.device), right=True)
            return cluster, torch.where(cluster == 0, tgt, cuts[1] + cluster - 1)
        return torch.zeros_like(tgt), tgt

    def _bounds(self, device):
        """cuts[1:-1] as a tensor on `device`, built once (a fresh torch.tensor(..., device=cuda) per call is a
        host-to-device copy that waits for the GPU)."""
        cache = self.__dict__.setdefault("_bounds_cache", {})
        if device not in cache:
            cache[device] = torch.tensor(self.cuts[1:-1], device=device)
        return cache[device]

    def _fused_parts(self, h, valid, tgt, table):
        """What Liger's fused linear cross entropy is run on, one part per cluster: (rows, hidden, weight, target) with
        rows None for every row. The first cluster (its embedding rows plus the cluster-choice vectors) sees every token;
        a tail cluster sees only the tokens that fall in it, through the projection that takes the hidden state down to
        that cluster's width. Ignored tokens carry the ignore index, so they count 0."""
        cuts, ignore = self.cuts, IGNORE
        cluster, head_idx = self._clusters(tgt)
        weight = table.tok[0].weight
        if self.cluster_vectors is not None:
            weight = torch.cat([weight, self.cluster_vectors.to(weight.dtype)], 0)
        yield None, h, weight, torch.where(valid, head_idx, ignore)
        n = len(table.tok)
        if n < 2:
            return
        # rows of every tail cluster from one stable sort, with a single GPU-host sync for all the counts (was one
        # nonzero per cluster); stable sort keeps each cluster's rows in ascending order, as nonzero gave them
        key = torch.where(valid, cluster, torch.full_like(cluster, n))
        order = torch.sort(key, stable=True).indices
        counts = torch.bincount(key, minlength=n + 1).tolist()
        start = counts[0]
        for i in range(1, n):
            if counts[i]:
                rows = order[start:start + counts[i]]
                local = (tgt.index_select(0, rows) - cuts[i]).clamp(0, cuts[i + 1] - cuts[i] - 1)
                yield rows, h.index_select(0, rows) @ table.proj[i - 1].weight, table.tok[i].weight, local
            start += counts[i]

    def _fused_loss(self, h, rank, table):
        """Mean negative log-likelihood by Liger's fused linear cross entropy, which never builds the logits. Same value
        and gradients as the chunked loss below."""
        valid = rank >= 0
        total = sum(linear_cross_entropy(x, w, t, self.softcap, "sum") for _, x, w, t in self._fused_parts(h, valid, rank.clamp_min(0), table))
        return total / valid.sum().clamp_min(1)

    def _token_nll_fused(self, h, valid, tgt, table):
        """_token_nll by the same fused kernel, per token (no gradient): no [tokens, vocabulary] logits at all."""
        nll = torch.zeros(h.shape[0], dtype=torch.float32, device=h.device)
        for rows, x, w, t in self._fused_parts(h, valid, tgt, table):
            each = linear_cross_entropy(x, w, t, self.softcap, "none")
            nll = nll + each if rows is None else nll.index_add(0, rows, each)
        return nll

    def _nll(self, h, rank, table):
        """Summed negative log-likelihood and token count."""
        nll, valid = self._token_nll(h, rank, table)
        return nll.sum(), valid.sum()

    @torch.no_grad()
    def token_nll(self, hidden, labels, table: AdaptiveInput):
        """For evaluation: the negative log-likelihood of every next-token target and its frequency
        rank, both [N]; rank -1 marks an ignored target. Lets a caller split the loss by how
        frequent the token is (e.g. to see what an adaptive softmax costs the rare tokens)."""
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        tgt = labels[:, 1:].reshape(-1).to(h.device)
        rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
        nll = torch.cat([self._token_nll(h[s:s + LOSS_CHUNK], rank[s:s + LOSS_CHUNK], table)[0] for s in range(0, h.shape[0], LOSS_CHUNK)])
        return nll, rank

    def loss(self, hidden, labels, table: AdaptiveInput):
        """Mean next-token negative log-likelihood; labels < 0 (-100) are ignored. Token chunks are
        recomputed in backward instead of keeping their vocabulary logits."""
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        tgt = labels[:, 1:].reshape(-1).to(h.device)
        rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
        if use("loss", h):
            return self._fused_loss(h, rank, table)
        total, count = h.new_zeros((), dtype=torch.float32), rank.new_zeros(())
        for start in range(0, h.shape[0], LOSS_CHUNK):
            args = (h[start:start + LOSS_CHUNK], rank[start:start + LOSS_CHUNK])
            if torch.is_grad_enabled() and h.requires_grad:
                nll, n = checkpoint(lambda a, b: self._nll(a, b, table), *args, use_reentrant=False)
            else:
                nll, n = self._nll(*args, table)
            total, count = total + nll, count + n
        return total / count.clamp_min(1)

    def _row_nll_fused(self, h, rank, table):
        """Summed negative log-likelihood of ONE sequence (h [T, d], rank [T]) by Liger's fused linear cross entropy: a
        scalar, the numerator of _fused_loss. Liger works out the gradient inside its forward pass when its input needs
        one, and backward only scales it by the incoming gradient: one call per sequence is what lets each sequence be
        weighted differently (DPO: d loss / d log-likelihood is different for every sequence)."""
        valid = rank >= 0
        return sum(linear_cross_entropy(x, w, t, self.softcap, "sum")
                   for _, x, w, t in self._fused_parts(h, valid, rank.clamp_min(0), table))

    def sequence_nll(self, hidden, labels, table: AdaptiveInput):
        """Summed next-token negative log-likelihood of each row, [batch] (labels < 0 ignored), with gradients: the
        per-sequence log-likelihoods preference training (DPO) compares.

        With the fused loss kernel ("loss", kernels.py) and rows of at least `fused_sequence_min_tokens` each row goes
        through _row_nll_fused, no [tokens, vocabulary] logits ever exist, and with gradients the row is wrapped in a
        REENTRANT checkpoint: its forward runs without grad (Liger then computes only the loss), and backward runs it again
        with grad, where Liger's kernel produces the gradients and scales them by that row's own weight. One row's gradient
        buffers are alive at a time, not all of them. Otherwise: the chunked path, each chunk recomputed in backward."""
        rows = hidden.shape[0]
        if self.fused_sequence_min_tokens and hidden.shape[1] >= self.fused_sequence_min_tokens and use("loss", hidden):
            h3, tgt = hidden[:, :-1], labels[:, 1:].to(hidden.device)
            rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
            grad = torch.is_grad_enabled() and hidden.requires_grad
            row = lambda a, b: self._row_nll_fused(a, b, table)
            return torch.stack([checkpoint(row, h3[i], rank[i], use_reentrant=True) if grad else row(h3[i], rank[i])
                                for i in range(rows)]).float()
        h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        tgt = labels[:, 1:].reshape(-1).to(h.device)
        rank = torch.where(tgt >= 0, table.rank_of[tgt.clamp_min(0)], torch.full_like(tgt, -1))
        parts = []
        for start in range(0, h.shape[0], LOSS_CHUNK):
            args = (h[start:start + LOSS_CHUNK], rank[start:start + LOSS_CHUNK])
            if torch.is_grad_enabled() and h.requires_grad:
                parts.append(checkpoint(lambda a, b: self._token_nll_plain(a, b, table), *args, use_reentrant=False))
            else:
                parts.append(self._token_nll_plain(*args, table))
        return torch.cat(parts).view(rows, -1).sum(1)

    def log_probs(self, hidden, table: AdaptiveInput):
        """[..., d] -> [..., vocab] log-probabilities, indexed by token id."""
        shape = hidden.shape[:-1]
        head, tails = self._logits(hidden.reshape(-1, hidden.shape[-1]), table)
        lp_head = torch.log_softmax(self._cap(head), -1)
        parts = [lp_head[:, : self.cuts[1]]]
        for i, logits in enumerate(tails, start=1):
            parts.append(torch.log_softmax(self._cap(logits), -1) + lp_head[:, self.cuts[1] + i - 1 : self.cuts[1] + i])
        return torch.cat(parts, -1).index_select(-1, table.rank_of).reshape(*shape, -1)
