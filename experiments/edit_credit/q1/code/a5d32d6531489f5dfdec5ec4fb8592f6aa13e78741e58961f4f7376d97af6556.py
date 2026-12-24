import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_int_max_kernel(
    x_ptr, y_ptr, out_ptr,
    x_mid,
    y_pre, y_mid, y_post,
    BLOCK_SIZE: tl.constexpr,
):
    # program handles one x-element: x_idx = p*x_mid + m  (m in [0, x_mid))
    p = tl.program_id(0)
    m = tl.program_id(1)
    xr = tl.load(x_ptr + p * x_mid + m)

    y_base = p * y_pre + m * y_mid
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < y_post
    yr = tl.load(y_ptr + y_base + off, mask=mask)
    tl.store(out_ptr + y_base + off, tl.maximum(xr, yr), mask=mask)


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

        if R == 1:
            xr = x.reshape(-1)
            yr = y.reshape(-1)
            orr = out.reshape(-1)
            _rep_int_max_kernel[(orr.numel(), 1)](xr, yr, orr, 1, 1, 1, 1, BLOCK_SIZE=1)
            return out

        # split the repeated dim into (size//R, R); reshape keeps the dim-1
        # stride == R*post and the dim stride == post for all three tensors.
        x = x.reshape(tuple(x.shape[:dim]) + (x.shape[dim] // R, R) + tuple(x.shape[dim + 1:]))
        x = x.contiguous()
        y = y.reshape(tuple(y.shape[:dim]) + (y.shape[dim] // R, R) + tuple(y.shape[dim + 1:]))
        y = y.contiguous()
        out = out.reshape(tuple(out.shape[:dim]) + (out.shape[dim] // R, R) + tuple(out.shape[dim + 1:]))

        x_mid = x.shape[dim + 1]          # == R
        x_post = x.shape[dim + 2]
        y_pre = y.shape[dim + 1]          # == R
        y_mid = y_pre * x_post
        y_post = x_post

        BLOCK = max(1, min(1024, triton.next_power_of_2(y_post)))
        xg = x.reshape(-1, x_mid)

        _rep_int_max_kernel[(xg.shape[0], x_mid)](
            xg, y, out,
            x_mid, y_pre, y_mid, y_post,
            BLOCK_SIZE=BLOCK)
        return out
