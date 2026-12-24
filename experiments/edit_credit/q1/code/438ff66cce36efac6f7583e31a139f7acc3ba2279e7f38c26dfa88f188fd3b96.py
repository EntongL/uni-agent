import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, Out,
                     B,          # batch_size
                     HALF,       # N // 2  (output width)
                     N,          # full in_features
                     BLOCK_N: tl.constexpr,
                     BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * BLOCK_M

    offs_m = row0 + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    m_mask = offs_m < B
    n_mask = offs_n < HALF

    # read x[:, j] for j in [0, HALF)
    a = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    # out = silu(x) * sigmoid(x)  (elementwise; matches reference width B x HALF)
    out = (a * tl.sigmoid(a)) * tl.sigmoid(a)

    tl.store(Out + offs_m[:, None] * HALF + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, self.half), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        BLOCK_M = 16
        grid = (triton.cdiv(B, BLOCK_M),)
        _silu_glu_kernel[grid](x, out, B, self.half, N,
                               BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
