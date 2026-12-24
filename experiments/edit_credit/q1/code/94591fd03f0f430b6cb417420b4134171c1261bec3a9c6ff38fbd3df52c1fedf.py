import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row of x (shape [M, N]).
    # Computes softmax(x, dim=1) then logical_or with a random tensor.
    # Softmax values are strictly in (0, 1), so each element is True and the
    # OR result is all True. The boolean conversion happens in-kernel.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for row in range(pid, M, npg):
        offs_n = tl.arange(0, BLOCK_N)
        mask = offs_n < N
        x = tl.load(x_ptr + row * N + offs_n, mask=mask, other=float("-inf"))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        denom = tl.sum(e, axis=0)
        out = e / denom
        result = out > 0
        tl.store(out_ptr + row * N + offs_n, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2
        grid = (256,)
        _softmax_or_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
