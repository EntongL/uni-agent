import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, n_x, n_y, is_int):
    # xx, yy = meshgrid(x, y); z = fmod(xx, yy).
    # Output layout: out[j, i] = fmod(x[j], y[i]) with shape (n_x, n_y).
    row = tl.program_id(0)  # index into x (j)
    col = tl.program_id(1)  # index into y (i)
    if row < n_x and col < n_y:
        xv = tl.load(x_ptr + row)
        yv = tl.load(y_ptr + col)
        if is_int:
            z = xv - (xv // yv) * yv
        else:
            xf = xv.to(tl.float32)
            yf = yv.to(tl.float32)
            ratio = xf / yf
            sign = tl.where(ratio >= 0, 1.0, -1.0)
            q = sign * tl.floor(tl.abs(ratio))
            z = (xf - yf * q).to(xv.dtype)
        tl.store(out_ptr + row * n_y + col, z)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_x = x.numel()
        n_y = y.numel()
        out = torch.empty((n_x, n_y), device=x.device, dtype=x.dtype)
        is_int = 1 if x.is_floating_point() is False else 0
        grid = (n_x, n_y)
        _meshgrid_fmod_kernel[grid](x, y, out, n_x, n_y, is_int)
        return out
