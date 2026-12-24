import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out,
                        N: tl.constexpr,
                        D2, D3,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    s = pid * nprog
    end = s + nprog

    for idx in range(s, end):
        d3 = idx % D3
        t = idx // D3
        d2 = t % D2
        d0 = t // D2
        base = X + ((d0 * D2 + d2) * D3 + d3) * N
        col = tl.arange(0, BLOCK_SIZE)
        mask = col < N
        vals = tl.load(base + col, mask=mask)
        m = tl.max(vals, 0)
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
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _max_sigmoid_kernel[grid](
            x, out,
            N, D2, D3,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
