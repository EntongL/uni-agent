import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(X, OUT, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # output tile indexed [r over offs_m (rows i), c over offs_n (cols j)]
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # a = x[i, j] > 0 : row offs_m[r] (<M), col offs_n[c] (<N)
    a_ptr = X + offs_m[:, None] * N + offs_n[None, :]
    a_val = tl.load(a_ptr, mask=mask_out, other=0.0)
    a_pos = a_val > 0.0

    # b = x[j, i] > 0 : row index offs_n (needs <M), col index offs_m (needs <N)
    b_mask = (offs_n[None, :] < M) & (offs_m[:, None] < N)
    b_ptr = X + offs_n[None, :] * N + offs_m[:, None]
    b_val = tl.load(b_ptr, mask=b_mask, other=0.0)
    b_pos = b_val > 0.0

    res = a_pos | b_pos
    out_ptr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, res, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_lor_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
