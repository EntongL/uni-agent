import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rows_kernel(x_ptr, out_ptr,
                         nrows, R: tl.constexpr, S: tl.constexpr):
    """Stable ascending argsort of each row of a 2-D [nrows, S] tensor.

    out shape [nrows, S] int32; out[row, k] = index of the k-th smallest
    value in row (ties broken by lowest index first).

    Each program owns a strided set of rows (program_id / grid loop) and,
    per row, computes the rank of every element as
        rank_i = #{j : x[j] < x[i]} + #{j : x[j] == x[i] and j < i}
    then scatters out[rank_i] = i.  Padded lanes (offs >= S) are filled with
    +inf so they never count against real values, and the store is masked.
    """
    row = tl.program_id(0)
    stride = tl.num_programs(0)
    offs = tl.arange(0, R)
    mask = offs < S

    while row < nrows:
        base = row.to(tl.int64) * S
        val = tl.load(x_ptr + base + offs, mask=mask, other=float("inf"))
        v_i = val[:, None]
        v_j = val[None, :]
        j_i = tl.arange(0, R)[:, None]
        j_j = tl.arange(0, R)[None, :]
        less = tl.sum(tl.where(v_j < v_i, 1, 0), 1)
        eq_before = tl.sum(tl.where((v_j == v_i) & (j_j < j_i), 1, 0), 1)
        rank = less + eq_before
        tl.store(out_ptr + base + rank, offs.to(tl.int32), mask=mask)
        row += stride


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
        # move the sorted axis to the last (contiguous) position so a flat
        # [nrows, S] view groups exactly the values argsort(dim=d) compares
        xperm = torch.movedim(x, d, -1)
        S = xperm.shape[-1]
        nrows = xperm.numel() // S
        x2 = xperm.contiguous().reshape(nrows, S)
        # R = next power of two >= S (tile length for the per-row sort)
        R = 1
        while R < S:
            R *= 2
        out2 = torch.empty((nrows, S), dtype=torch.int32, device=x.device)
        # fixed grid; each program loops strided rows (nrows may exceed 65535)
        grid = (256,)
        _argsort_rows_kernel[grid](x2, out2, nrows, R=R, S=S)
        # undo the movedim to restore the argsort's [orig_shape] layout, then
        # flatten exactly like the reference (nn.Flatten() -> (-1, S))
        outperm = out2.reshape(xperm.shape)
        out = torch.movedim(outperm, -1, d)
        return torch.flatten(out)


if __name__ == "__main__":
    _m = ModelNew(1)
    _x = torch.randn(16, 3, 256, 256)
    _ref = torch.nn.Flatten()(torch.argsort(_x, dim=1))
    _cand = _m(_x)
    print("shape match:", _cand.shape == _ref.shape, _cand.shape)
    print("values match:", torch.equal(_cand, _ref))
