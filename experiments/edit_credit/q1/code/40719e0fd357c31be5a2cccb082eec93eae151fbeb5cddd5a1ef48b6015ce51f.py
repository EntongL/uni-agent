import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(X, Out,
                                   R, M, N,
                                   BLOCK_M: tl.constexpr,
                                   BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # each output row ob maps to source row b = ob // R
    ob = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    b = ob // R
    b = tl.where(ob < M, b, 0)

    nb = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    offs = b[:, None] * N + nb[None, :]
    mask = (ob[:, None] < M) & (nb[None, :] < N)

    vals = tl.load(X + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)

    out_offs = ob[:, None] * N + nb[None, :]
    tl.store(Out + out_offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        R = self.repeat_times
        M = B * R
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _repeat_interleave_relu_kernel[grid](x, out, R, M, N,
                                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
