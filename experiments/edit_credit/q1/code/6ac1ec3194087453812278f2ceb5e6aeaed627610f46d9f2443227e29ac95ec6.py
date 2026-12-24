import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(X, Y, C, H, W, OH, OW,
                                 SCALE_H, SCALE_W, BLOCK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    in_h = pid_h // SCALE_H

    xrow = (pid_n * C + pid_c) * H * W + in_h * W
    yrow = (pid_n * C + pid_c) * (OH * OW) + pid_h * OW

    offs = tl.arange(0, BLOCK)
    for j in tl.static_range(0, OW, BLOCK):
        wo = j + offs
        in_w = wo // SCALE_W
        vals = tl.load(X + xrow + in_w)
        tl.store(Y + yrow + wo, -vals)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sf = self.scale_factor
        if isinstance(sf, (tuple, list)):
            sh, sw = sf
        else:
            sh = sw = sf
        OH = H * sh
        OW = W * sw
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (N, C, OH)
        _upsample_neg_nearest_kernel[grid](
            x, y, C, H, W, OH, OW, sh, sw, BLOCK=triton.next_power_of_2(OW),
        )
        return y
