import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm = offs_m[:, None]
    cn = offs_n[None, :]

    mask = (rm < M) & (cn < N)

    # x[row, col]
    x_rc = tl.load(x_ptr + rm * N + cn, mask=mask, other=0.0)
    # x[col, row]  (transpose access): element at [col, row]
    x_cr = tl.load(x_ptr + cn * N + rm, mask=mask, other=0.0)

    # relu(z) != 0  <=>  z > 0
    a = x_rc > 0.0
    b = x_cr > 0.0
    res = a | b

    tl.store(out_ptr + rm * N + cn, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_lor_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
