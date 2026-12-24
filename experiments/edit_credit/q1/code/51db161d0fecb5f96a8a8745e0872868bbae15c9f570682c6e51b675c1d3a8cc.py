import torch
import triton
import triton.language as tl


@triton.jit
def _linspace_kernel(start, stop, n, out_ptr):
    # Pure-Triton linspace(start, stop, n): out[i] = start + i*(stop-start)/(n-1).
    # Reproduces torch.linspace (which builds the sequence from `start`), matching
    # the reference's torch.linspace(-1, 1, n) values to fp32 precision.
    pid = tl.program_id(0)
    i = pid.to(tl.float32)
    if n > 1:
        step = (stop - start) / (n - 1)
        v = start + i * step
    else:
        v = start
    tl.store(out_ptr + pid, v)


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, gx_ptr, gy_ptr, out_ptr, N, H, W):
    # Compute out[i] = x[i] * gx[i] * gy[i] where (gx, gy) come from
    # torch.meshgrid(linspace(-1,1,W), linspace(-1,1,H)) indexing the [H, W]
    # spatial dims of x (x is [.., H, W], contiguous). gx varies along W, gy
    # along H, so this is exactly the reference's `x * grid_x * grid_y`.
    i = tl.program_id(0)
    v = tl.load(x_ptr + i)
    r = i % (H * W)
    h = (r // W).to(tl.float32)
    w = (r % W).to(tl.float32)
    gx = tl.load(gx_ptr + w)
    gy = tl.load(gy_ptr + h)
    tl.store(out_ptr + i, v * gx * gy)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = tuple(int(s) for s in grid_shape)

    def forward(self, x):
        H, W = self.grid_shape
        out = torch.empty_like(x)
        n = x.numel()
        gx = torch.empty((W,), device=x.device, dtype=x.dtype)
        gy = torch.empty((H,), device=x.device, dtype=x.dtype)
        if W > 0:
            _linspace_kernel[(W,)](-1.0, 1.0, W, gx)
        if H > 0:
            _linspace_kernel[(H,)](-1.0, 1.0, H, gy)
        _meshgrid_linspace_kernel[(n,)](x, gx, gy, out, n, H, W)
        return out
