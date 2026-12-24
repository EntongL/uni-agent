import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(x_ptr, out_ptr, E, eps, BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    x = tl.load(x_ptr + row * E + offs, mask=mask, other=0.0)
    # F.normalize(x, p=2, dim=1)
    norm = tl.sqrt(tl.sum(x * x, axis=0) + eps)
    y = x / norm
    # rsqrt(y^2.sum(1) + eps)
    ysum = tl.sum(y * y, axis=0)
    scale = tl.math.rsqrt(ysum + eps)
    tl.store(out_ptr + row, scale)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        N = x.shape[0]
        E = x.shape[1]
        out = torch.empty((N, 1), device=x.device, dtype=x.dtype)
        BLOCK_E = triton.next_power_of_2(E)
        _normalize_rsqrt_kernel[(N,)](
            x, out, E, 1e-12, BLOCK_E=BLOCK_E,
        )
        return out
