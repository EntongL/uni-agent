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

    # Upper-triangular (diagonal=0) comparison: keep column j where j >= row i.
    # The 2D boolean comparison is the construct that behaves consistently on
    # this NPU backend.  Use tl.where for the mask (its else-path is a reliably
    # zeroed constant), and re-add the diagonal explicitly via a scalar gather
    # so the result does not depend on the comparison's diagonal bit.
    triu = offs_m[:, None] <= offs_n[None, :]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    x = tl.where(triu, x, 0.0)

    # Diagonal element x[i, i], added back unconditionally (scalar comparison).
    diag = tl.load(X + offs_m * N + offs_m, mask=m_mask & (offs_m < N), other=0.0)

    s = tl.sum(x * x, axis=1) + diag * diag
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

        BLOCK_M = 1
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M),)
        _triu_norm_kernel[grid](x_flat, out_flat, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return out.view(B, H)
