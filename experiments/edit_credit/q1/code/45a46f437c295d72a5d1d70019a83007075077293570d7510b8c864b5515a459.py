import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
               M, C, L, eps,
               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * C * L
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (C * L)
    x = tl.load(base + offs, mask=mask)
    xf = x.to(tl.float32)
    x_mean = tl.sum(xf) / (C * L)
    d = xf - x_mean
    var = tl.sum(d * d) / (C * L)
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = d * rstd
    w = tl.load(w_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    res = xn * w.to(tl.float32) + b.to(tl.float32)
    tl.store(out_ptr + pid * C * L + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_features, num_channels=num_features, eps=eps, affine=affine)

    def forward(self, x):
        B, C, H, W = x.shape
        M = B * H * W
        L = H * W
        out = torch.empty_like(x)
        BL = max(16, triton.next_power_of_2(L))
        _gn_kernel[(M,)](
            x, self.group_norm.weight, self.group_norm.bias, out,
            M, C, L, self.group_norm.eps,
            BLOCK_SIZE=BL,
        )
        return out
