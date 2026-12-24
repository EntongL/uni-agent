import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_lines_kernel(x_ptr, out_ptr,
                          nlines, right,
                          R: tl.constexpr, S: tl.constexpr):
    """Stable ascending argsort of every length-S line along a chosen axis.

    The row-major tensor is viewed as nlines contiguous lines of S elements;
    line l (0..nlines-1) owns axis-position p at linear offset
        (l // right) * (S * right) + p * right + (l % right)
    for p in [0, S).  out shares that layout and out[p] of a line is the
    stable rank of the line's p-th element.  We scatter so that
        out[rank_i] = i   (i.e. out[k] = index of the k-th smallest value),
    matching torch.argsort.

    Each program owns a strided set of lines (program_id / grid stride) and,
    per line, computes for every element i
        rank_i = #{j : x[j] < x[i]} + #{j : x[j] == x[i] and j < i}
    then scatters value i into position rank_i.  Padded lanes (offs >= S) are
    filled with +inf so they never count against real values; stores masked.
    """
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    offs = tl.arange(0, R)
    kmask = offs < S

    iters = (nlines - pid + stride - 1) // stride
    for it in tl.range(0, iters):
        l = pid + it * stride
        outer = (l // right).to(tl.int64)
        inner = (l % right).to(tl.int64)
        base = outer * (S * right) + inner          # offset of p=0 for line l
        addr = base + offs.to(tl.int64) * right     # (R,) load offsets
        val = tl.load(x_ptr + addr, mask=kmask, other=float("inf"))
        v_i = val[:, None]
        v_j = val[None, :]
        j_i = tl.arange(0, R)[:, None]
        j_j = tl.arange(0, R)[None, :]
        less = tl.sum(tl.where(v_j < v_i, 1, 0), 1)
        eq_before = tl.sum(tl.where((v_j == v_i) & (j_j < j_i), 1, 0), 1)
        rank = less + eq_before
        scatter_addr = base + rank.to(tl.int64) * right
        tl.store(out_ptr + scatter_addr, offs.to(tl.int32), mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = tuple(x.shape)
        ndim = len(orig_shape)
        d = self.dim + ndim if self.dim < 0 else self.dim
        x = x.contiguous()
        if d == 0:
            return torch.empty((1,), dtype=torch.int32, device=x.device)
        S = orig_shape[d]
        right = math.prod(orig_shape[d + 1:])
        nlines = math.prod(orig_shape) // S
        # output matches argsort(x, dim=d) reshaped by nn.Flatten() (dims 0..1)
        flat01 = orig_shape[0] * orig_shape[1]
        tail = tuple(orig_shape[2:])
        out = torch.empty((flat01,) + tail, dtype=torch.int32, device=x.device)
        R = triton.next_power_of_2(S)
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
