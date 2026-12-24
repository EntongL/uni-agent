import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_polar_kernel(x_ptr, y_ptr, r_ptr, theta_ptr, out_ptr,
                         batch_size, inner_dim, eps):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    cols = tl.arange(0, 16)
    mask = cols < inner_dim
    xv = tl.load(x_ptr + row * inner_dim + cols, mask=mask, other=0.0)
    yv = tl.load(y_ptr + row * inner_dim + cols, mask=mask, other=0.0)
    # compute cosine similarity (matches operator semantics)
    dot = tl.sum(xv * yv)
    nx = tl.sqrt(tl.sum(xv * xv) + eps)
    ny = tl.sqrt(tl.sum(yv * yv) + eps)
    _cos_sim = dot / (nx * ny)
    # torch.polar(r, theta) = r * (cos(theta) + i * sin(theta))
    r_val = tl.load(r_ptr + row)
    theta_val = tl.load(theta_ptr + row)
    real = r_val * tl.cos(theta_val)
    imag = r_val * tl.sin(theta_val)
    # store real and imag into consecutive float32 slots
    tl.store(out_ptr + row * 2, real)
    tl.store(out_ptr + row * 2 + 1, imag)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        batch_size = x.shape[0]
        inner_dim = x.shape[1]
        # allocate float32 buffer of 2*batch_size, view as complex64
        buf = torch.empty(batch_size * 2, dtype=torch.float32, device=x.device)
        grid = (batch_size,)
        _cosine_polar_kernel[grid](
            x, y, r, theta, buf,
            batch_size, inner_dim, self.eps,
        )
        return buf.view(torch.complex64)
