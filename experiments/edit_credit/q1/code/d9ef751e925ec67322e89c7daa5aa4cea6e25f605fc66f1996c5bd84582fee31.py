import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_polar_kernel(x_ptr, y_ptr, r_ptr, theta_ptr, out_ptr,
                         batch, dim, eps,
                         BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row < batch:
        cols = tl.arange(0, BLOCK_DIM)
        mask = cols < dim
        xv = tl.load(x_ptr + row * dim + cols, mask=mask, other=0.0)
        yv = tl.load(y_ptr + row * dim + cols, mask=mask, other=0.0)
        dot = tl.sum(xv * yv)
        nx = tl.sqrt(tl.sum(xv * xv))
        ny = tl.sqrt(tl.sum(yv * yv))
        denom = nx * ny + eps
        cos_sim = dot / denom
        # result is complex: real = r*cos(theta), imag = r*sin(theta)
        # but reference returns torch.polar(r, theta) which ignores x
        # Actually reference: x = cosine_similarity(...); x = polar(r,theta); return x
        # So the returned value is just polar(r, theta), independent of cosine_similarity
        rv = tl.load(r_ptr + row)
        thv = tl.load(theta_ptr + row)
        real = rv * tl.cos(thv)
        imag = rv * tl.sin(thv)
        # Store as complex64
        out_ptr = out_ptr.to(tl.pointer_type(tl.float32))
        # complex64 is two float32: real, imag
        tl.store(out_ptr + row * 2, real)
        tl.store(out_ptr + row * 2 + 1, imag)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        batch = x.shape[0]
        out = torch.empty(batch, dtype=torch.complex64, device=x.device)
        BLOCK_DIM = 16
        _cosine_polar_kernel[(batch,)](
            x, y, r, theta, out, batch, self.dim, self.eps,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
