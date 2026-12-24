import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   C, HW, eps,
                   NUM_NCHW: tl.constexpr,
                   TILE: tl.constexpr):
    # fixed grid of 256 programs; each loops over a stride of (n, c) channel pairs
    p = tl.program_id(0)
    npg = tl.num_programs(0)
    rHW = 1.0 / HW
    idx0 = tl.arange(0, TILE)
    mask = idx0 < HW

    for idx in range(p, NUM_NCHW, npg):
        n = idx // C
        c = idx % C
        base = (n * C + c) * HW

        xv = tl.load(x_ptr + base + idx0, mask=mask, other=0.0).to(tl.float32)
        s = tl.sum(xv)
        mean = s * rHW
        xc = tl.where(mask, xv - mean, 0.0)
        var = tl.sum(xc * xc) * rHW
        rstd = 1.0 / tl.sqrt(var + eps)

        w = tl.load(w_ptr + c).to(tl.float32)
        b = tl.load(b_ptr + c).to(tl.float32)

        y = xc * rstd * w + b
        tl.store(out_ptr + base + idx0, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        NUM_NCHW = N * C
        TILE = triton.next_power_of_2(HW)
        grid = (256,)
        _gn_fwd_kernel[grid](x, w, b, out, C, HW, self.eps,
                             NUM_NCHW=NUM_NCHW, TILE=TILE)
        return out
