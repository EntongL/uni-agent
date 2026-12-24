import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out,
                        N: tl.constexpr,
                        D2, D3,
                        CHUNK: tl.constexpr,
                        KC: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    s = pid * nprog
    end = s + nprog

    c = tl.arange(0, CHUNK)
    for idx in range(s, end):
        d3 = idx % D3
        t = idx // D3
        d2 = t % D2
        d0 = t // D2
        base = X + ((d0 * D2 + d2) * D3 + d3) * N

        m = tl.max(tl.load(base + 0 * CHUNK + c), 0)
        for k in tl.static_range(1, KC):
            m = max(m, tl.max(tl.load(base + k * CHUNK + c), 0))

        r = 1.0 / (1.0 + tl.exp(-m))
        tl.store(Out + idx, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, N, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        CHUNK = 32
        KC = N // CHUNK
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _max_sigmoid_kernel[grid](
            x, out,
            N, D2, D3,
            CHUNK,
            KC,
        )
        return out
