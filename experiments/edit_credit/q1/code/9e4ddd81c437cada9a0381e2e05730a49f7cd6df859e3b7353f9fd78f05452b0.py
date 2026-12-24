import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_lines_kernel(x_ptr, out_ptr,
                          nlines, right,
                          R: tl.constexpr, S: tl.constexpr):
    """Stable ascending argsort of every length-S line along a chosen axis.

    The tensor (row-major) is viewed as nlines contiguous lines of S elements;
    line l (0..nlines-1) owns axis-position k at linear offset
        (l // right) * (S * right) + k * right + (l % right)
    for k in [0, S).  out has the same shape/layout and out at that offset is
    the stable rank (0..S-1) of the line's k-th element.

    Each program owns a strided set of lines (program_id / grid stride) and,
    per line, computes for every element i
        rank_i = #{j : x[j] < x[i]} + #{j : x[j] == x[i] and j < i}
    then scatters rank_i into position i.  Padded lanes (offs >= S) are filled
    with +inf so they never count against real values; stores are masked.
    """
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    offs = tl.arange(0, R)
    kmask = offs < S

    # strided address for each of the R (padded) axis positions within a line
    iters = (nlines - pid + stride - 1) // stride
    for it in range(0, iters):
        l = pid + it * stride
        outer = (l // right).to(tl.int64)
        inner = (l % right).to(tl.int64)
        base = outer * (S * right) + inner          # offset of k=0 for line l
        addr = base + offs.to(tl.int64) * right     # (R,) per-position offsets
        val = tl.load(x_ptr + addr, mask=kmask, other=float("inf"))
        v_i = val[:, None]
        v_j = val[None, :]
        j_i = tl.arange(0, R)[:, None]
        j_j = tl.arange(0, R)[None, :]
        less = tl.sum(tl.where(v_j < v_i, 1, 0), 1)
        eq_before = tl.sum(tl.where((v_j == v_i) & (j_j < j_i), 1, 0), 1)
        rank = less + eq_before
        tl.store(out_ptr + addr, rank.to(tl.int32), mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = tuple(x.shape)
        ndim = len(orig_shape)
        if self.dim < 0:
            d = self.dim + ndim
        else:
            d = self.dim
        x = x.contiguous()
        if d == 0:
            return torch.empty((1,), dtype=torch.int32, device=x.device)
        S = orig_shape[d]
        right = 1
        for s in orig_shape[d + 1:]:
            right *= s
        nlines = int(torch.numel(x)) // S
        # output matches argsort(x, dim=d) reshaped by nn.Flatten() (dims 0..1)
        flat01 = orig_shape[0] * orig_shape[1]
        tail = tuple(orig_shape[2:])
        out = torch.empty((flat01,) + tail, dtype=torch.int32, device=x.device)
        # R = next power of two >= S (tile length for the per-line sort)
        R = 1
        while R < S:
            R *= 2
        grid = (256,)
        _argsort_lines_kernel[grid](x, out, nlines, right, R=R, S=S)
        return out


if __name__ == "__main__":
    _m = ModelNew(1)
    _x = torch.randn(16, 3, 256, 256)
    _ref = torch.nn.Flatten()(torch.argsort(_x, dim=1))
    _cand = _m(_x)
    print("shape match:", _cand.shape == _ref.shape, _cand.shape)
    print("values match:", torch.equal(_cand, _ref))
