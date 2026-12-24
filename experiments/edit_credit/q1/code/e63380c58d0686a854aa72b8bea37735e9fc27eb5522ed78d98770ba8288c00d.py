import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flat_kernel(x_ptr, out_ptr,
                         C: tl.constexpr, M: tl.constexpr,
                         R: tl.constexpr, S: tl.constexpr):
    """x shape [C, M, S]; out shape [C, M, S] int32.
    Each program handles one (c, m) row of length S (=C*M in the flattened
    [C, C*M] view of the argsort result along dim).
    Computes the index of every value in ascending (stable) order via
    per-tile top-k selection of the R smallest remaining values."""
    base = tl.program_id(0) * M * S + tl.program_id(1) * S
    offs = tl.arange(0, S)
    val = tl.load(x_ptr + base + offs)
    idx = offs.to(tl.int32)
    rem = tl.full((S,), 1, tl.int32)

    for k in tl.range(S):
        t = k // R
        r = k % R
        v = tl.where(rem == 0, float("inf"), val)
        i = tl.where(rem == 0, S, idx)
        rmax = tl.max(r)
        for j in tl.range(rmax + 1):
            sel = r == j
            vj = tl.where(sel, v, float("inf"))
            ij = tl.where(sel, i, S)
            best = tl.min(vj)
            bidx = tl.min(ij)
            newrem = tl.where(v == best, 0, rem)
            if tl.sum(newrem != rem) > 0:
                rem = newrem
            val = tl.where(i == bidx, float("inf"), val)
            idx = tl.where(i == bidx, S, idx)
        tl.store(out_ptr + base + k, bidx)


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
        _argsort_flat_kernel[(C, M)](x2, out, C=C, M=M, R=R, S=S)
        return out.reshape(orig_shape)


if __name__ == "__main__":
    _m = ModelNew(1)
    _x = torch.randn(16, 3, 256, 256)
    _ref = torch.nn.Flatten()(torch.argsort(_x, dim=1))
    _cand = _m(_x)
    print("shape match:", _cand.shape == _ref.shape, _cand.shape)
    print("dtype:", _cand.dtype, "ref:", _ref.dtype)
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
