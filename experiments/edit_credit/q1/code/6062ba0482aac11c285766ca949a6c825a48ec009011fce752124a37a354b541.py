import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(x_ptr, out_ptr, N, D, eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0)
    norm = tl.sqrt(tl.sum(x * x, axis=0) + eps)
    xhat = x / norm
    ssq = tl.sum(xhat * xhat, axis=0)
    scale = tl.math.rsqrt(ssq + eps)
    out = xhat * scale
    tl.store(out_ptr + row * D + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N, D = x.shape
        BLOCK_D = triton.next_power_of_2(D)
        _normalize_rsqrt_kernel[(N,)](
            x, out, N, D, 1e-12, BLOCK_D=BLOCK_D
        )
        return out
