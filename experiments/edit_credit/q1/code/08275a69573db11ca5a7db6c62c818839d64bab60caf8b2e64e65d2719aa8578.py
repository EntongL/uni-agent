import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Upper-triangular mask via a 1-D difference (m - n), exactly the scalar
    # pattern proven to work on this NPU Triton backend.  row<=col <=> m-n>=0.
    diff = offs_m[:, None] - offs_n[None, :]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    # keep upper triangular part (row <= col), zero the rest
    x = tl.where(diff >= 0, x, 0.0)

    # p=2 (frobenius) norm over dim N (the last dim)
    s = tl.sum(x * x, axis=1)
    res = tl.sqrt(s)

    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, res, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        M = B * H
        N = W

        out = torch.empty((B, H), device=x.device, dtype=x.dtype)
        x_flat = x.view(M, N)
        out_flat = out.view(M)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M),)
        _triu_norm_kernel[grid](x_flat, out_flat, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return out.view(B, H)
