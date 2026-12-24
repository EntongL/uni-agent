import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(x_ptr, w_ptr, out_ptr,
                       HW,
                       BLOCK_HW: tl.constexpr):
    # one program per (n, c) row; row is HW contiguous spatial elements
    row_id = tl.program_id(0)
    base = x_ptr + row_id * HW
    obase = out_ptr + row_id * HW

    w = tl.load(w_ptr + 0)

    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW

    xv = tl.load(base + offs, mask=mask, other=0.0)
    pv = tl.where(xv > 0, xv, w * xv)

    ss = tl.sum(pv * pv, axis=0)
    rnorm = 1.0 / tl.sqrt(ss + 1e-12)

    tl.store(obase + offs, pv * rnorm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W

        w_eff = self.weight.reshape(-1)
        out = torch.empty_like(x)

        BLOCK_HW = 4096
        grid = (N * C,)
        _prelu_norm_kernel[grid](x, w_eff, out, HW, BLOCK_HW=BLOCK_HW)
        return out
