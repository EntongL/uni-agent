import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X is a contiguous [M, N] tensor (flattened after squeeze).
    # Normalize along dim 0 (rows) of the 2D layout.
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_m = pid // num_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    ss = tl.sum(x * x, axis=0)
    norm = tl.sqrt(ss)
    out = x / norm
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        shape = x.shape
        if x.dim() == 1:
            # single column vector: normalize the whole vector
            M = 1
            N = x.numel()
            x2 = x.reshape(1, N)
        else:
            M = shape[0]
            N = x.numel() // M
            x2 = x.reshape(M, N)
        out2 = torch.empty_like(x2)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _squeeze_normalize_kernel[grid](x2, out2, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out2.reshape(shape)
