import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out,
                        D0, N, D2, D3,
                        NUM_PROGS: tl.constexpr,
                        BLOCK: tl.constexpr):
    # Fixed grid of NUM_PROGS programs; each loops tiles of the flat output
    # (i, k, l) space. For each output element the max over dim 1 (N) is taken.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = D0 * D2 * D3
    start = pid * nprog
    end = start + nprog
    if end > total:
        end = total
    for o in range(start, end):
        i = o // (D2 * D3)
        rem = o % (D2 * D3)
        k = rem // D3
        l = rem % D3
        base = (i * D2 + k) * D3 + l

        offs = tl.arange(0, BLOCK)
        mask = offs < N
        # contiguous over dim 1 (N)
        vals = tl.load(X + base + offs, mask=mask, other=float('-inf'))
        m = tl.max(vals, 0)
        r = tl.exp(-m)
        v = 1.0 / (1.0 + r)
        tl.store(Out + o, v)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, N, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        NUM_PROGS = 256
        BLOCK = triton.next_power_of_2(N)
        grid = (NUM_PROGS,)
        _max_sigmoid_kernel[grid](
            x, out,
            D0, N, D2, D3,
            NUM_PROGS=NUM_PROGS,
            BLOCK=BLOCK,
        )
        return out
