import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sq_layernorm_kernel(
    x_ptr, out_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = x * x  # square

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _sq_layernorm_kernel[(M,)](
            x, out, N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
