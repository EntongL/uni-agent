import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused LayerNorm as a plain Triton *reduction* (no tl.dot / matrix multiply,
# which is not reliably supported on the Ascend NPU).  Each program handles one
# row and normalizes it over the full N features.  The per-layer linear maps are
# kept as nn.Linear exactly as in the reference, so only the LayerNorm is
# accelerated by Triton.
@triton.jit
def _layer_norm_kernel(
    x_ptr, out_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / N
    rstd = tl.rsqrt(var + 1e-5)
    y = centered * rstd

    tl.store(out_ptr + row * N + offs, y, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        # Mirror the reference: the same nn.ModuleDict of nn.Linear layers,
        # constructed in the same order so the RNG draw order is identical.
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            x = layer(x)
            x = x.contiguous()
            N = x.shape[-1]
            block_n = _next_pow2(N)
            out = torch.empty_like(x)
            _layer_norm_kernel[(x.shape[0],)](x, out, N, BLOCK_N=block_n)
            x = out
        return x
