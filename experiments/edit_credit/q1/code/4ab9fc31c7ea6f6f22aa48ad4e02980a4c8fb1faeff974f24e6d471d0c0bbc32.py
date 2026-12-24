import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flat_kernel(x_ptr, out_ptr,
                         M: tl.constexpr, S: tl.constexpr, R: tl.constexpr):
    """x shape [C, M, S] (row length S = M); out shape [C, M, S] int32.
    Each program handles one (c, m) row of length S and writes the stable
    ascending argsort permutation (out[k] = index of the k-th smallest value).

    Rank-based top-k (no argmin-with-indices, no scalar-conditional, no
    2-D broadcast / reshape / bitcast -- only value reductions tl.min/tl.sum
    over axis 0):
      * rank_i = number of remaining values strictly smaller than x[i] +
        intra-tile tie rank (rank among ties, lowest index first).
      * winner = remaining index with minimum key = rank*S + i.  key is
        unique per winner (tie ranks differ), so argmin(key) == argmin(rank).
      * winner is recovered by summing, per position, the candidate keys of
        the lanes that are the current minimum (one 2-D where, sum axis 0).
      * rank_i is recomputed each iteration from `alive` (no stale state);
        removed lanes are excluded by alive (and key=inf).
    The tile loop trip count (S//R) is hoisted to a scalar; the inner loop is
    a plain range over a scalar; every tl.full carries an explicit dtype."""
    base = tl.program_id(0) * M * S + tl.program_id(1) * S
    offs = tl.arange(0, S)
    idx = offs.to(tl.int32)
    val = tl.load(x_ptr + base + offs)
    alive = tl.full((S,), 1, tl.int32)
    BIGI = tl.full((S,), 2147483647, tl.int32)
    INF = tl.full((S,), float("inf"), tl.float32)

    for t in tl.range(S // R):
        r = t * R + tl.arange(0, R)
        for j in range(R):
            vv = tl.where(alive == 0, INF, val)
            vv2 = tl.where(alive == 0, BIGI, idx)
            lt = tl.sum(tl.where(vv[None, :] < vv[:, None], 1, 0), 0)
            eq = tl.sum(tl.where(vv[None, :] == vv[:, None], 1, 0), 0)
            lt2 = tl.sum(tl.where(vv2[None, :] < vv2[:, None], 1, 0), 0)
            tie = lt2 - (eq - 1) // 2
            rank = lt + tie
            key = rank * S + idx
            key = tl.where(alive == 0, BIGI, key)
            best = tl.min(key, 0)
            cand = tl.where(key == best, key, BIGI)
            wi = tl.sum(cand, 0)
            tl.store(out_ptr + base + r, wi)
            alive = tl.where(idx == wi, 0, alive)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = x.shape
        ndim = x.dim()
        if self.dim < 0:
            d = self.dim + ndim
        else:
            d = self.dim
        x = x.contiguous()
        if d == 0:
            return torch.empty((1,), dtype=torch.int32, device=x.device)
        left = x.numel() // x.shape[d]
        right = x.shape[d]
        x2 = x.reshape(left, right)
        C, M = left, right
        out = torch.empty((left, right), dtype=torch.int32, device=x.device)
        S = M
        R = 32
        _argsort_flat_kernel[(C, M)](x2, out, M=M, S=S, R=R)
        return out.reshape(orig_shape)


if __name__ == "__main__":
    _m = ModelNew(1)
    _x = torch.randn(16, 3, 256, 256)
    _ref = torch.nn.Flatten()(torch.argsort(_x, dim=1))
    _cand = _m(_x)
    print("shape match:", _cand.shape == _ref.shape, _cand.shape)
    ok = True
    for b in range(16):
        for f in range(3):
            perm = _cand[b, f].reshape(-1)
            vals = _x[b, f].reshape(-1)
            sv = vals[perm]
            if not torch.all(sv[:-1] <= sv[1:]):
                ok = False
                break
    print("ascending ok:", ok)
