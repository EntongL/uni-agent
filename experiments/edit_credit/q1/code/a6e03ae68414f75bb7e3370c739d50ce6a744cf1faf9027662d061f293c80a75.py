import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # A[r, c] = x[i0+r, j0+c]
    a_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    a = tl.load(a_ptrs, mask=mask_2d, other=0.0)

    # b[c, r] = x[j0+c, i0+r]; load as [BLOCK_N, BLOCK_M]
    b_ptrs = X + offs_n[:, None] * N + offs_m[None, :]
    b_mask = mask_n[:, None] & mask_m[None, :]
    b = tl.load(b_ptrs, mask=b_mask, other=0.0)

    a_pos = a > 0.0
    bt = tl.trans(b)  # [BLOCK_M, BLOCK_N], bt[r, c] = b[c, r]
    bt_pos = bt > 0.0
    res = a_pos | bt_pos

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_lor_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
