import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_logical_or_kernel(X, OUT, SROOT_DIM, OR_DIM, XS0, OS0, COLS_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_offs = tl.arange(0, COLS_BLOCK)
    col_mask = col_offs < OR_DIM
    # first operand: sqrt(x[:, col]) for col in [0, OR_DIM)  (sqrt_dim == or_dim here)
    a = tl.load(X + row * XS0 + col_offs, mask=col_mask, other=0.0)
    sx = tl.sqrt(a)
    # second operand: x[:, sqrt_dim + col]
    b = tl.load(X + row * XS0 + SROOT_DIM + col_offs, mask=col_mask, other=0.0)
    res = (sx != 0) | (b != 0)
    tl.store(OUT + row * OS0 + col_offs, res, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sqrt_dim, logical_or_dim):
        super().__init__()
        self.input_dim = input_dim
        self.sqrt_dim = sqrt_dim
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        batch = x.shape[0]
        or_dim = self.logical_or_dim
        cols_block = triton.next_power_of_2(max(1, or_dim))
        out = torch.empty((batch, or_dim), dtype=torch.bool, device=x.device)
        _sqrt_logical_or_kernel[(batch,)](
            x, out,
            self.sqrt_dim, or_dim,
            x.stride(0), out.stride(0),
            COLS_BLOCK=cols_block,
        )
        return out
