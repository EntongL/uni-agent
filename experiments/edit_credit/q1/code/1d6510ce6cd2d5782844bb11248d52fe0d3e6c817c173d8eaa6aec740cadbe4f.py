import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_N)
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
            # LogSoftmax over dim=1: batch is (B,H,W), feature is C
            x2 = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
            out2 = out.permute(0, 2, 3, 1).reshape(B * H * W, C)
            M = B * H * W
            N = C
        else:
            x2 = x
            out2 = out
            M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _logsoftmax_kernel[grid](x2, out2, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
