import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_ln_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    # torch.triu on a (B, N) 2D tensor zeros the strictly-lower triangle:
    # element (row, col) is kept when col >= row, zeroed when col < row.
    keep = offs >= row
    x = tl.where(keep, x, 0.0)

    mean = tl.sum(x, axis=0) / N
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = xc * rstd * w + b
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, normalization_eps):
        super().__init__()
        self.input_size = input_size
        self.normalization_eps = normalization_eps
        self.N = input_size
        self.layer_norm = nn.LayerNorm(self.N, eps=normalization_eps)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.N
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _triu_ln_kernel[(B,)](
            x,
            out,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.normalization_eps,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
