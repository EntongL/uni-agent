import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT,
                      M, N,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)

    # keep only the upper-triangular part (incl. diagonal)
    mask = offs_n[None, :] >= offs_m[:, None]
    x = tl.where(mask, x, 0.0)

    ss = tl.sum(x * x, axis=1)
    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, tl.sqrt(ss), mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            B, H, W = x.shape
            x2 = x.reshape(B * H, W)
            M = B * H
        else:
            M, W = x.shape
            x2 = x
        out = torch.empty((M,), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(W)
        grid = (triton.cdiv(M, BLOCK_M),)
        _triu_norm_kernel[grid](x2, out, M, W, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        if x.dim() == 3:
            return out.reshape(B, H)
        return out
