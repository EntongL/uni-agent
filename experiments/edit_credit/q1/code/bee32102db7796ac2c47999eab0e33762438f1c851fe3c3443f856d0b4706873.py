import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_silu_bias_kernel(X, BIAS, OUT,
                             IDIM,
                             BLOCK_IDIM: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_IDIM)
    mask = cols < IDIM
    base = row * IDIM + cols
    x = tl.load(X + base, mask=mask, other=0.0)
    cs = tl.cumsum(x, 0)
    cs_silu = cs * tl.sigmoid(cs)
    bias = tl.load(BIAS + cols, mask=mask, other=0.0)
    out = cs_silu + bias
    tl.store(OUT + base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, dim, bias_shape):
        super().__init__()
        self.dim = dim
        self.input_dim = input_dim
        self.cumsum_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        IDIM = x.shape[self.dim]
        total = x.numel()
        # rows are the elements outside the reduced (last) dim when dim is the last axis
        out = torch.empty_like(x)
        BS = x.shape[0]  # batch of rows; dim == 1 (row-wise cumsum over IDIM cols)
        BLOCK_IDIM = triton.next_power_of_2(IDIM)
        _cumsum_silu_bias_kernel[(BS,)](x, self.cumsum_bias, out, IDIM,
                                        BLOCK_IDIM=BLOCK_IDIM)
        return out
