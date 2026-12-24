import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_int_max_kernel(
    x_ptr, y_ptr, out_ptr,
    x_pre, x_mid, x_post,
    y_pre, y_mid, y_post,
    R,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed grid of tl.num_programs(0) programs; each loops tiles of BLOCK_SIZE.
    # y flat idx = p*y_mid + m*R + r ; x flat idx = p*x_mid + m*R + r.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    for it in range(0, (numel - base + BLOCK_SIZE - 1) // BLOCK_SIZE):
        y_idx = base + it * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = y_idx < numel

        p = y_idx // y_mid
        rem = y_idx - p * y_mid
        m = rem // R
        r = rem - m * R

        x_idx = p * x_mid + m * R + r
        xr = tl.load(x_ptr + x_idx, mask=mask)
        yr = tl.load(y_ptr + y_idx, mask=mask)
        tl.store(out_ptr + y_idx, tl.maximum(xr, yr), mask=mask)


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

        xg = x.reshape(-1, x.shape[dim], -1).contiguous()
        yg = y.reshape(-1, y.shape[dim], -1).contiguous()
        og = out.reshape(-1, out.shape[dim], -1).contiguous()

        x_mid = xg.shape[1]
        y_mid = yg.shape[1]
        x_post = xg.shape[2]
        y_post = yg.shape[2]
        x_pre = xg.shape[0]
        y_pre = yg.shape[0]
        numel = out.numel()

        BLOCK_SIZE = 1024
        _rep_int_max_kernel[(256,)](
            xg, yg, og,
            x_pre, x_mid, x_post,
            y_pre, y_mid, y_post,
            R, numel,
            BLOCK_SIZE=BLOCK_SIZE)
        return out
