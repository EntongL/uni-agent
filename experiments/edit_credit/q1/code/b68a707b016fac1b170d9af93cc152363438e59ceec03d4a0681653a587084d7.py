import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = x.to(tl.float32)
    # SiLU(x) = x * sigmoid(x); sigmoid(x) = 1 / (1 + exp(-x))
    sig = 1.0 / (1.0 + tl.exp(-xf))
    silu = xf * sig
    # torch.isneginf: True iff value is negative infinity.
    # (silu == -inf) is False for NaN and +inf, so this is NaN-safe.
    isneg = silu == float("-inf")
    tl.store(OUT + offs, isneg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty_like(x_flat, dtype=torch.bool)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
