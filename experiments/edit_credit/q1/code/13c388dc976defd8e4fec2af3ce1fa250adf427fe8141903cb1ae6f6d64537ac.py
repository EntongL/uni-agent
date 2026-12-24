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
    ssq = tl.sum(x * x, axis=0)
    xhat = x / tl.sqrt(ssq + eps)
    xhat_ssq = tl.sum(xhat * xhat, axis=0)
    scale = tl.math.rsqrt(xhat_ssq + eps)
    tl.store(out_ptr + row, scale)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        N, D = x.shape
        out = torch.empty(N, 1, dtype=x.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _normalize_rsqrt_kernel[(N,)](
            x, out, N, D, 1e-12, BLOCK_D=BLOCK_D
        )
        return out
