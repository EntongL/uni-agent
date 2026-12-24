import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x_ptrs,
    out_ptr,
    M,
    N,
    S: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_s = tl.arange(0, S)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # Gather S x BLOCK_M x BLOCK_N from the list of tensors.
    vals = tl.zeros((S, BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(S):
        base = x_ptrs[s] + offs_m[:, None] * N + offs_n[None, :]
        v = tl.load(base, mask=mask2d, other=float("-inf"))
        vals = tl.where(offs_s[None, :, None] == s, v[None, :, :], vals)

    # log_softmax along S (axis 0)
    m = tl.max(vals, 0)
    e = tl.exp(vals - m[:, None, :])
    lse = tl.log(tl.sum(e, 0))
    out = vals - m[:, None, :] - lse[:, None, :]

    # Store S x BLOCK_M x BLOCK_N into contiguous (S, M, N).
    for s in tl.static_range(S):
        obase = out_ptr + s * M * N + offs_m[:, None] * N + offs_n[None, :]
        tl.store(obase, tl.where(offs_s[None, :, None] == s, out[None, :, :], out[None, :, :]), mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        S = len(x)
        x0 = x[0]
        M, N = x0.shape
        out = torch.empty((S, M, N), device=x0.device, dtype=x0.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _stack_log_softmax_kernel[grid](
            x, out, M, N,
            S=S, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
