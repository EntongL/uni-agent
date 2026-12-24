import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out,
                        D0, N, D2, D3,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Each program handles a fixed output element (i, k, l); dim 1 (N) is reduced.
    i = pid // (D2 * D3)
    rem = pid % (D2 * D3)
    k = rem // D3
    l = rem % D3
    base = ((i * N + k) * D3 + l) * D2

    best = float('-inf')
    for n in range(N):
        x = tl.load(X + (n * D3 + l) * D2 + k)
        best = tl.maximum(best, x)

    # sigmoid
    r = tl.exp(-best)
    val = 1.0 / (1.0 + r)
    tl.store(Out + i * D2 * D3 + k * D3 + l, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, N, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        NELEM = D0 * D2 * D3
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _max_sigmoid_kernel[grid](
            x, out,
            D0, N, D2, D3,
            BLOCK=32,
        )
        return out
