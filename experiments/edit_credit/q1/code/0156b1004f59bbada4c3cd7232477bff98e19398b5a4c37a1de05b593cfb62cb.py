import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cs_polar_kernel(x_ptr, y_ptr, cs_ptr, r_ptr, theta_ptr, out_ptr,
                     n_rows, n_cols, n, eps,
                     BLOCK_SIZE: tl.constexpr):
    # Single fused kernel: each program reduces one row of (x, y) into a
    # cosine-similarity scalar AND emits one complex polar(r, theta) element.
    pid = tl.program_id(0)

    # --- cosine similarity for row pid (consumes x, y) ---
    if pid < n_rows:
        cols = tl.arange(0, BLOCK_SIZE)
        cmask = cols < n_cols
        xr = tl.load(x_ptr + pid * n_cols + cols, mask=cmask, other=0.0)
        yr = tl.load(y_ptr + pid * n_cols + cols, mask=cmask, other=0.0)
        dot = tl.sum(xr * yr)
        nx = tl.sqrt(tl.sum(xr * xr) + eps)
        ny = tl.sqrt(tl.sum(yr * yr) + eps)
        tl.store(cs_ptr + pid, dot / (nx * ny))

    # --- polar(r, theta) element pid (the returned value) ---
    if pid < n:
        r = tl.load(r_ptr + pid)
        theta = tl.load(theta_ptr + pid)
        tl.store(out_ptr + pid * 2 + 0, r * tl.cos(theta))
        tl.store(out_ptr + pid * 2 + 1, r * tl.sin(theta))


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # Reference: cosine_similarity(x, y, dim, eps) is computed (result
        # discarded) and torch.polar(r, theta) is returned. Both are fused into
        # a single Triton kernel launch.
        x = x.contiguous()
        y = y.contiguous()
        r = r.contiguous()
        theta = theta.contiguous()

        if x.dim() == 1:
            n_rows, n_cols = 1, x.numel()
        else:
            n_cols = x.shape[-1]
            n_rows = x.numel() // n_cols
        n = r.numel()

        cs = torch.empty(n_rows, dtype=torch.float32, device=x.device)
        out = torch.empty(n, 2, dtype=torch.float32, device=r.device)

        if n_rows >= n:
            grid_size = n_rows
        else:
            grid_size = n
        grid = (grid_size,)
        _cs_polar_kernel[grid](x, y, cs, r, theta, out,
                               n_rows, n_cols, n, self.eps,
                               BLOCK_SIZE=triton.next_power_of_2(n_cols))
        return out.view(torch.complex64)


batch_size = 128
dim = 1
eps = 1e-8
r = torch.randn(batch_size)
theta = torch.randn(batch_size)
x = torch.randn(batch_size, 10)
y = torch.randn(batch_size, 10)


def get_inputs():
    return [x, y, r, theta]


def get_init_inputs():
    return [dim, eps]
