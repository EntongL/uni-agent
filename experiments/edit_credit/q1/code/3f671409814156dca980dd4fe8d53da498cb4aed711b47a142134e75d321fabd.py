import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out,
                        N: tl.constexpr,
                        D0, D1, D2, D3,
                        BLOCK_SIZE: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    # linear index into the (D0, D2, D3) output space
    idx = (pid0 * D2 + pid1) * D3 + pid2

    base = X + idx * N

    col = tl.arange(0, BLOCK_SIZE)
    mask = col < N
    vals = tl.load(base + col, mask=mask)
    m = tl.max(vals, 0)
    # sigmoid
    r = 1.0 / (1.0 + tl.exp(-m))
    tl.store(Out + idx, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, N, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (D0, D2, D3)
        _max_sigmoid_kernel[grid](
            x, out,
            N, D0, D2, D3, D3,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
