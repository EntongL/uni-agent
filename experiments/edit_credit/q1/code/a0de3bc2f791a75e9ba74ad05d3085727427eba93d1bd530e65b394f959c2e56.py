import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_int_max_kernel(
    x_ptr, y_ptr, out_ptr,
    G, S, W, R,
    BLOCK_W: tl.constexpr,
):
    # 2D grid: pid(0) over G*S row tiles, pid(1) over R repeats.
    # row = g*S + s ;  x idx = row*W + w ;  y/out idx = (row*R + r)*W + w.
    p0 = tl.program_id(0)
    r = tl.program_id(1)
    base = p0 * S
    w = tl.arange(0, BLOCK_W)
    wmask = w < W
    for it in range(0, (G * S - base + S - 1) // S):
        row = base + it * S + tl.arange(0, S)
        xoff = row * W + w
        yoff = (row * R + r) * W + w
        xr = tl.load(x_ptr + xoff, mask=wmask)
        yr = tl.load(y_ptr + yoff, mask=wmask)
        tl.store(out_ptr + yoff, tl.maximum(xr, yr), mask=wmask)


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

        # split repeated dim into (G, R)
        xr = x.reshape(tuple(x.shape[:dim]) + (x.shape[dim] // R, R) + tuple(x.shape[dim + 1:]))
        yr = y.reshape(tuple(y.shape[:dim]) + (y.shape[dim] // R, R) + tuple(y.shape[dim + 1:]))
        orr = out.reshape(tuple(out.shape[:dim]) + (out.shape[dim] // R, R) + tuple(out.shape[dim + 1:]))

        # move the repeated (G,R) to the end, flatten everything before it -> [G, R, W]
        xr = xr.movedim(dim, ndim - 1).reshape(xr.numel() // (R * x.shape[dim + 1]), R, x.shape[dim + 1]).contiguous()
        yr = yr.movedim(dim, ndim - 1).reshape(yr.numel() // (R * y.shape[dim + 1]), R, y.shape[dim + 1]).contiguous()
        orr = orr.movedim(dim, ndim - 1).reshape(orr.numel() // (R * out.shape[dim + 1]), R, out.shape[dim + 1]).contiguous()

        G = xr.shape[0]
        W = xr.shape[2]

        S = 64
        BLOCK_W = max(1, min(1024, triton.next_power_of_2(W)))
        g0 = max(1, (G * S + S - 1) // S)
        _rep_int_max_kernel[(g0, R)](
            xr, yr, orr,
            G, S, W, R,
            BLOCK_W=BLOCK_W)
        return out
