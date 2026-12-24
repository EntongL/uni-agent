import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(z_ptr, h_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    z = tl.load(z_ptr + offs, mask=mask).to(tl.float32)
    h = z * tl.sigmoid(z)
    tl.store(h_ptr + offs, h, mask=mask)


@triton.jit
def _expm1_kernel(h_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    h = tl.load(h_ptr + offs, mask=mask).to(tl.float32)
    out = tl.exp(h) - 1.0
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # Linear projection (identical shared nn.Linear as the reference operator).
        z = F.linear(x, self.linear.weight, self.linear.bias)
        numel = z.numel()

        # Elementwise SiLU(z) = z * sigmoid(z) in Triton.
        h = torch.empty_like(z)
        BLOCK = 1024
        _silu_kernel[(triton.cdiv(numel, BLOCK),)](z, h, numel, BLOCK_SIZE=BLOCK)

        # Elementwise expm1 in Triton.
        out = torch.empty_like(z)
        _expm1_kernel[(triton.cdiv(numel, BLOCK),)](h, out, numel, BLOCK_SIZE=BLOCK)
        return out
