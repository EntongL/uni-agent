import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x_ptr, y_ptr, out_ptr,
                              M, D,
                              BLOCK_D: tl.constexpr,
                              eps):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    xp = x_ptr + row * D + offs
    yp = y_ptr + row * D + offs
    a = tl.load(xp, mask=mask, other=0.0)
    b = tl.load(yp, mask=mask, other=0.0)
    a2 = tl.sum(a * a, axis=0)
    b2 = tl.sum(b * b, axis=0)
    ab = tl.sum(a * b, axis=0)
    denom = tl.sqrt(a2) * tl.sqrt(b2) + eps
    sim = ab / denom
    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        batch_size = x.shape[0]
        D = x.shape[self.dim]
        x_flat = x.reshape(batch_size, D).contiguous()
        y_flat = y.reshape(batch_size, D).contiguous()

        out = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _cosine_similarity_kernel[(batch_size,)](
            x_flat, y_flat, out,
            batch_size, D,
            BLOCK_D=BLOCK_D, eps=self.eps,
        )
        return out
