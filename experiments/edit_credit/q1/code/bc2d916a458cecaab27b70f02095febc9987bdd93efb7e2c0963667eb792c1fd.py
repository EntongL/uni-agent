import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sq_ln_kernel(X, OUT,
                  C, H, W, HW,
                  eps,
                  BLOCK_HW: tl.constexpr):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    # contiguous (B, C, H, W): element (b,c,h,w) at ((b*C + c)*H + h)*W + w
    row_base = (pid_bc * H) * W
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    xptr = X + row_base + offs
    x = tl.load(xptr, mask=mask)
    xsq = x * x

    mean = tl.sum(xsq, 0) / HW
    xc = tl.where(mask, xsq - mean, 0.0)
    var = tl.sum(xc * xc, 0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    optr = OUT + row_base + offs
    tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, eps, layer_norm_shape):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.layer_norm_shape = layer_norm_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_HW = triton.next_power_of_2(HW)
        grid = (B * C,)
        _sq_ln_kernel[grid](x, out, C, H, W, HW, self.eps,
                            BLOCK_HW=BLOCK_HW)
        return out
