import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, K, D, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # offs is the flat index into out (B*K, row-major)
    r = offs // K
    c = offs % K
    x_a = tl.load(x_ptr + r * D + c)
    x_b = tl.load(x_ptr + r * D + c + K)
    silu_a = x_a * tl.sigmoid(x_a)
    silu_b = x_b * tl.sigmoid(x_b)
    out = silu_a * tl.sigmoid(silu_b)
    tl.store(out_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        K = D // 2
        x = x.contiguous()
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)
        total = B * K
        BLOCK_SIZE = 64
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_glu_kernel[grid](x, out, K, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
