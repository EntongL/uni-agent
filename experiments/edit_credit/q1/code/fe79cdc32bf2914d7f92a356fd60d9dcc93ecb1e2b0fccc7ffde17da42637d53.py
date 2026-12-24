import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr, out_ptr,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    y = x * x
    mean = tl.sum(y) / N
    var = tl.sum((y - mean) * (y - mean)) / N
    inv = 1.0 / tl.sqrt(var + eps)
    out = (y - mean) * inv
    tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _square_layernorm_kernel[grid](
            x, out, N, self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
