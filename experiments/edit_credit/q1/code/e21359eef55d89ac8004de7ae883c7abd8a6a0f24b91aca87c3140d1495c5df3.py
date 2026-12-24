import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_int_max_kernel(
    x_ptr, y_ptr, out_ptr,
    G, R: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    # x is flat [G]   : x[g]
    # y is [G, R]     : y[g*R + r]
    # out is [G, R]   : out[g*R + r] = max(x[g], y[g*R + r])
    # Fixed grid of programs; each loops tiles over G with tl.num_programs(0).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    gstart = pid * BLOCK_G
    step = npg * BLOCK_G
    for g0 in range(gstart, G, step):
        g = g0 + tl.arange(0, BLOCK_G)
        gmask = g < G
        xv = tl.load(x_ptr + g, mask=gmask)
        for r in tl.static_range(R):
            idx = g * R + r
            yv = tl.load(y_ptr + idx, mask=gmask)
            tl.store(out_ptr + idx, tl.maximum(xv, yv), mask=gmask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)

        R = self.repeat_times
        dim = self.dim
        ndim = x.dim()
        C = x.shape[dim]
        G = x.numel()  # total elements of x == number of rows in the [G, R] layout

        # x flat: x.reshape(-1)[g]  (g indexes x in its original row-major order)
        xf = x.reshape(-1)

        # y: reshape repeated dim (size C*R) into [C, R], move R to last, flatten rest -> [G, R]
        yr = y.reshape(*y.shape[:dim], C, R, *y.shape[dim + 1:])
        yr = yr.movedim(dim + 1, ndim - 1).reshape(G, R)

        # out: same layout as y
        orf = out.reshape(*out.shape[:dim], C, R, *out.shape[dim + 1:])
        orf = orf.movedim(dim + 1, ndim - 1).reshape(G, R)

        BLOCK_G = 256
        NUM_PROGS = 256
        _rep_int_max_kernel[(NUM_PROGS,)](
            xf, yr, orf,
            G, R,
            BLOCK_G=BLOCK_G,
        )
        return out
