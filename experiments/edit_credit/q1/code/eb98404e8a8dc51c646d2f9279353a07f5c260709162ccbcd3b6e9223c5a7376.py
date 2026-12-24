import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, n_x, n_y, is_int):
    # Output is (n_y, n_x): xx, yy = meshgrid(x, y) -> shape (len(y), len(x))
    # z[i, j] = fmod(x[j], y[i])
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row < n_y and col < n_x:
        if is_int:
            xv = tl.load(x_ptr + col)
            yv = tl.load(y_ptr + row)
            z = xv - (xv // yv) * yv
        else:
            xv = tl.load(x_ptr + col).to(tl.float32)
            yv = tl.load(y_ptr + row).to(tl.float32)
            ratio = xv / yv
            sign = tl.where(ratio >= 0, 1.0, -1.0)
            q = sign * tl.floor(tl.abs(ratio))
            z = xv - yv * q
        tl.store(out_ptr + row * n_x + col, z)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_x = x.numel()
        n_y = y.numel()
        out = torch.empty((n_y, n_x), device=x.device, dtype=x.dtype)
        is_int = 1 if x.is_floating_point() is False else 0
        grid = (n_y, n_x)
        _meshgrid_fmod_kernel[grid](x, y, out, n_x, n_y, is_int)
        return out
