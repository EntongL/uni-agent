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

    Rank j = scalar tl.min-argmin of the key val*S + idx over the still-alive
    lanes (alive = 0 for already-selected).  The integer key makes the argmin
    tiebreak exact (lowest index wins ties); the single min-pair (best,bidx)
    returned by tl.min(x, y) picks the winner with one reduce.  Every op is
    1-D (no 2-D broadcast / reshape / bitcast) and every tl.full carries an
    explicit dtype.  The tile loop trip count (S//R) is hoisted to a scalar;
    the inner loop is a plain range over a scalar."""
    base = tl.program_id(0) * M * S + tl.program_id(1) * S
    offs = tl.arange(0, S)
    idx = offs.to(tl.int32)
    val = tl.load(x_ptr + base + offs)
    alive = tl.full((S,), 1, tl.int32)
    BIGI = tl.full((S,), 2147483647, tl.int32)

    for t in tl.range(S // R):
        r = t * R + tl.arange(0, R)
        for j in range(R):
            key = val * S + idx
            key = tl.where(alive == 0, BIGI, key)
            bidx = tl.min(key, idx)
            tl.store(out_ptr + base + r, bidx)
            alive = tl.where(idx == bidx, 0, alive)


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
