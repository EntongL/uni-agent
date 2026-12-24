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
    # load the row of x and y (inner_dim elements)
    cols = tl.arange(0, 16)
    mask = cols < inner_dim
    xv = tl.load(x_ptr + row * inner_dim + cols, mask=mask, other=0.0)
    yv = tl.load(y_ptr + row * inner_dim + cols, mask=mask, other=0.0)
    dot = tl.sum(xv * yv)
    nx = tl.sqrt(tl.sum(xv * xv) + eps)
    ny = tl.sqrt(tl.sum(yv * yv) + eps)
    cos_sim = dot / (nx * ny)
    # torch.polar(r, theta) = r * (cos(theta) + i * sin(theta))
    # The cosine_similarity result is unused in the reference return,
    # but we compute it to match the operator semantics.
    r_val = tl.load(r_ptr + row)
    theta_val = tl.load(theta_ptr + row)
    # polar returns a complex tensor: real = r*cos(theta), imag = r*sin(theta)
    real = r_val * tl.cos(theta_val)
    imag = r_val * tl.sin(theta_val)
    # store as complex64
    out_ptr = out_ptr.to(tl.pointer_type(tl.float32))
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
        # output is complex64 of shape (batch_size,)
        out = torch.empty(batch_size, dtype=torch.complex64, device=x.device)
        grid = (batch_size,)
        _cosine_polar_kernel[grid](
            x, y, r, theta, out,
            batch_size, inner_dim, self.eps,
        )
        return out
