import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   C, H, W, eps,
                   BLOCK_SIZE: tl.constexpr):
    # one program per (n, c) channel
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = (n * C + c) * H * W
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (H * W)

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x) / (H * W)
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / (H * W)
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)

    y = xc * rstd * w + b
    y = y.to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)

        if self.affine:
            w = self.weight.contiguous()
            b = self.bias.contiguous()
        else:
            w = x
            b = x

        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (N, C)
        _gn_fwd_kernel[grid](x, w, b, out, C, H, W, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
