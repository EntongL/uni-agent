import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, OUT,
                      SB, SH, SW,
                      OB, OH, OW,
                      B, H, W,
                      BLOCK_SIZE: tl.constexpr):
    # x: input view shape (B, H, W) strides (SB, SH, SW)
    # out: output view shape (B, H, W) strides (OB, OH, OW)
    # out[i] = hardswish(x[i])  = (x / 6) * relu(x + 3, max=6)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = B * H * W
    for i in tl.range(0, total, BLOCK_SIZE):
        j = offs + i
        m = j < total
        jc = tl.where(m, j, 0)

        w = jc % W
        r = jc // W
        h = r % H
        b = r // H

        x = tl.load(X + b * SB + h * SH + w * SW, mask=m, other=0.0)
        y = (x / 6.0) * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
        tl.store(OUT + b * OB + h * OH + w * OW, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        SB, SH, SW = x.stride()
        OB, OH, OW = out.stride()

        total = B * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_kernel[grid](x, out, SB, SH, SW, OB, OH, OW,
                                B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
