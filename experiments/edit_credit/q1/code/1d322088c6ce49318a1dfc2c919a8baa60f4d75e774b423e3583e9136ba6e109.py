import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(X, Y, B, C, H, W, OH, OW, scale, BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    # pid_m indexes flattened B*C planes
    ob = pid_m // C  # output batch
    oc = pid_m % C   # output channel
    # pid_n indexes flattened OUTPUT spatial pixels (OH*OW)
    oH = pid_n // OW  # output height
    oW = pid_n % OW   # output width

    ih = oH // scale
    iw = oW // scale

    # input contiguous index: ((b * C + c) * H + h) * W + w
    x_off = ((ob * C + oc) * H + ih) * W + iw
    # output contiguous index: ((b * C + c) * OH + oh) * OW + ow
    y_off = ((ob * C + oc) * OH + oH) * OW + oW

    val = tl.load(X + x_off)
    tl.store(Y + y_off, -val)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.scale_factor
        OH = H * s
        OW = W * s
        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (OH * OW, B * C)
        _upsample_neg_kernel[grid](x, y, B, C, H, W, OH, OW, s, BLOCK_SIZE=1)
        return y
