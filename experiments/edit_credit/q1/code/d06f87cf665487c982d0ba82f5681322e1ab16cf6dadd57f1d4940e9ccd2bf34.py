import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(
    X, Y,
    n_elem,
    R,
    dim,
    S_in,
    T_in,
    S_out,
    T_out,
    NROW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    d0 = offs // S_out
    e0 = offs % S_out
    src_d0 = d0 // R
    j = d0 % R
    src_e0 = e0 - j * T_in
    src_idx = src_d0 * S_in + src_e0
    v = tl.load(X + src_idx, mask=mask)
    y = tl.sin(v) / tl.cos(v)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)

        nd = x.dim()
        dim0 = dim
        if dim0 < 0:
            dim0 += nd

        S_in = int(x.numel()) // max(int(x.shape[dim0]), 1)
        S_out = S_in * R
        T_in = int(x.shape[dim0])
        T_out = T_in * R
        NROW = int(x.numel()) // max(T_in, 1)
        n_elem = S_out * NROW

        xflat = x.reshape(-1)
        yflat = torch.empty((n_elem,), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        _repeat_interleave_tan_kernel[(triton.cdiv(n_elem, BLOCK_SIZE),)](
            xflat, yflat, n_elem, R, dim0, S_in, T_in, S_out, T_out, NROW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return yflat.reshape(-1, S_out)
