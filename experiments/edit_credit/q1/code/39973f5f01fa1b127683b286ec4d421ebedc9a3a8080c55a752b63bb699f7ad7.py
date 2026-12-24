import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    x = tl.load(X + rows[:, None] * N + cols[None, :],
                mask=mask_m[:, None], other=float('-inf'))
    x_max = tl.max(x, axis=1)
    e = tl.exp(x - x_max[:, None])
    denom = tl.sum(e, axis=1)
    out = e / denom[:, None]
    res = (out == float('inf')) | (out == float('-inf'))
    tl.store(Out + rows[:, None] * N + cols[None, :], res, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x2 = x.reshape(-1, x.shape[-1])
        m = x2.shape[0]
        n = x2.shape[1]
        BLOCK_N = triton.next_power_of_2(n)
        BLOCK_M = 8
        grid = ((m + BLOCK_M - 1) // BLOCK_M,)
        _softmax_isinf_kernel[grid](
            x2, out, m, n, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
