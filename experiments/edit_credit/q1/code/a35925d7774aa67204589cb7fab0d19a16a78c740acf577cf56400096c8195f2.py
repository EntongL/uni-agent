import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out,
                        D0, N, D2, D3,
                        BLOCK_N: tl.constexpr, BLOCK_O: tl.constexpr):
    # Each program handles a 2D tile of (n, o). The n axis (dim 1) is contiguous
    # and is reduced with tl.max(axis=0); the o axis (i,k,l) is contiguous and
    # stored. All loads/stores are contiguous vectors (no scalar loop I/O).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_o = D0 * D2 * D3
    o0 = pid * nprog
    o1 = o0 + nprog
    if o1 > total_o:
        o1 = total_o

    offs_n = tl.arange(0, BLOCK_N)
    offs_o = tl.arange(0, BLOCK_O)
    for ob in range(o0, o1, BLOCK_O):
        obase = tl.minimum(ob + offs_o, total_o - 1)  # wrap last partial tile
        i = obase // (D2 * D3)
        rem = obase % (D2 * D3)
        k = rem // D3
        l = rem % D3
        obase_x = (i * D2 + k) * D3 + l
        omask = (ob + offs_o) < total_o
        # X tile: [BLOCK_N, BLOCK_O]
        Xp = X + (offs_n[:, None] * D2 + obase_x[None, :]) * D3
        tile = tl.load(Xp)
        m = tl.max(tile, axis=0)          # [BLOCK_O]
        r = tl.exp(-m)
        v = 1.0 / (1.0 + r)
        tl.store(Out + ob + offs_o, v, mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, N, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        NUM_PROGS = 256
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_O = max(1, 64 * 64 // BLOCK_N)
        grid = (NUM_PROGS,)
        _max_sigmoid_kernel[grid](
            x, out,
            D0, N, D2, D3,
            BLOCK_N=BLOCK_N, BLOCK_O=BLOCK_O,
        )
        return out
