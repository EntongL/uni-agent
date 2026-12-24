import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, n_x, n_y, out_dtype):
    # Output is (n_y, n_x): xx, yy = meshgrid(x, y) -> shape (len(y), len(x))
    # z[i, j] = fmod(x[j], y[i])
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row < n_y and col < n_x:
        xv = tl.load(x_ptr + col).to(tl.float32)
        yv = tl.load(y_ptr + row).to(tl.float32)
        # torch.fmod: x - y * trunc(x / y); trunc toward zero
        ratio = xv / yv
        sign = tl.where(ratio >= 0, 1.0, -1.0)
        q = sign * tl.floor(tl.abs(ratio))
        z = (xv - yv * q).to(out_dtype)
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
        grid = (n_y, n_x)
        _meshgrid_fmod_kernel[grid](x, y, out, n_x, n_y, out.dtype)
        return out
