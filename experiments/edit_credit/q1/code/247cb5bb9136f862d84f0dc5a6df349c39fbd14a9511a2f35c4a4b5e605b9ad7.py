import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # Chain: x -> log2 -> softplus -> softplus, matching the reference output.
    t = tl.log2(x)
    # softplus(z) = log(1 + exp(z)); shift by max(z, 0) for numerical stability.
    t_max = tl.maximum(t, 0.0)
    s1 = t_max + tl.log(1.0 + tl.exp(t - t_max))
    s1_max = tl.maximum(s1, 0.0)
    y = s1_max + tl.log(1.0 + tl.exp(s1 - s1_max))
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        y_flat = torch.empty_like(x_flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_softplus_kernel[grid](x_flat, y_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return y_flat.reshape(orig_shape)
