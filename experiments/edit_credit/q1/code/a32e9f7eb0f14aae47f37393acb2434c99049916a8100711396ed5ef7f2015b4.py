import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = tl.max(m, 0)
    x = tl.load(X + m[:, None] * N + n[None, :], mask=(n < N)[None, :], other=float("-inf"))
    x_max = tl.max(x, 1)
    e = tl.exp(x - x_max[:, None])
    sum_e = tl.sum(e, 1)
    log_softmax = x - x_max[:, None] - tl.log(sum_e[:, None])
    out = tl.abs(log_softmax)
    tl.store(Out + m[:, None] * N + n[None, :], out, mask=(n < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            B, C, H, W = x.shape
            M = B * H * W
            N = C
        else:
            M, N = x.shape
        x2 = x.view(M, N)
        out2 = out.view(M, N)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _logsoftmax_kernel[grid](x2, out2, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
