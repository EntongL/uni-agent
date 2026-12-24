import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(
    x_ptr,
    out_ptr,
    half_n,
    N: tl.constexpr,
):
    # Single program computes GLU then builds diagonal matrix.
    # x is (1, 2*half_n) contiguous; out is (half_n, half_n).
    offs = tl.arange(0, N)
    a = tl.load(x_ptr + offs)             # x[0, 0:N]
    b = tl.load(x_ptr + half_n + offs)    # x[0, half_n:half_n+N]
    d = a * tl.sigmoid(b)                 # diagonal values

    row = tl.arange(0, N)[:, None]        # (N,1)
    col = tl.arange(0, N)[None, :]        # (1,N)
    mask_diag = (row == col)
    d_bcast = d[:, None]
    vals = tl.where(mask_diag, d_bcast, tl.zeros((N, N), dtype=d.dtype))
    out_offs = row * N + col
    tl.store(out_ptr + out_offs, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        half_n = self.input_size // 2
        x_contig = x.contiguous()
        out = torch.empty((half_n, half_n), dtype=x_contig.dtype, device=x_contig.device)
        N = triton.next_power_of_2(half_n)
        _glu_diag_kernel[(1,)](x_contig, out, half_n, N=N)
        return out
