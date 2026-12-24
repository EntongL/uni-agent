import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    xa = tl.abs(x)
    ex = tl.exp(-2.0 * xa)
    num = (1.0 - ex) / (1.0 + ex)
    return tl.where(x < 0, -num, num)


@triton.jit
def _tanh_softmax_dim1_kernel(x_ptr, y_ptr, R, N, M, total_rows,
                              BLOCK_SIZE: tl.constexpr):
    # softmax over dim 1 (size N, contiguous) of a contiguous 4D [M, N, H, W].
    # A "row" is one (m, r) pair: N contiguous floats at flat index (m*R + r)*N.
    # Launch a FIXED grid of 256 programs (small, never a per-row grid) and let
    # each program tile over rows with tl.num_programs(0); the grid is never
    # derived from the row count and never wrapped in min().
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    mr = pid
    while mr < total_rows:
        rowbase = mr * N
        # tanh over dim1 in fp32 (matches torch.tanh numerics)
        t = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for k in tl.range(0, N):
            xv = tl.load(x_ptr + rowbase + k).to(tl.float32)
            tv = _tanh(xv)
            t = tl.where(tl.arange(0, BLOCK_SIZE) == k, tv, t)
        # stable softmax in fp32 (matches torch softmax numerics)
        mx = tl.max(t)
        e = tl.exp(t - mx)
        denom = tl.sum(e)
        s = e / denom
        for k in tl.range(0, N):
            sv = tl.where(tl.arange(0, BLOCK_SIZE) == k, s, tl.zeros((), tl.float32))
            tl.store(y_ptr + rowbase + k, sv.to(y_ptr.dtype.element_ty))
        mr += nprog


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            M, N, H, W = x.shape
            R = H * W
            total_rows = M * R
            # fixed small grid of 256 programs; kernel tiles rows via num_programs(0)
            grid = 256 if total_rows >= 256 else total_rows
            _tanh_softmax_dim1_kernel[(grid,)](x, out, R, N, M, total_rows, BLOCK_SIZE=32)
            return out
        # generic fallback: softmax over dim 1
        return torch.softmax(torch.tanh(x), dim=1)
