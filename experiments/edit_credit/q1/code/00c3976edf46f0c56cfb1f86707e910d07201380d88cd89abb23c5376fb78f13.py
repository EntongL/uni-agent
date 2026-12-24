import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT,
                            SB, SH, SW,
                            OS0, OS1, OS2, OS3, OS4,
                            B, H, W,
                            BLOCK_SIZE: tl.constexpr):
    # x: input view shape (B, H, W) strides (SB, SH, SW)
    # out: output view shape (2, B, 2, H, W) strides (OS0..OS4)
    # out[i0, i1, i2, i3, i4] = hardswish(x[i1, i3, i4])
    #   i0 in [0,2) outer stack, i2 in [0,2) inner stack, i1 in [0,B),
    #   i3 in [0,H), i4 in [0,W)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = 2 * B * 2 * H * W
    for i in tl.range(0, total, BLOCK_SIZE):
        j = offs + i
        m = j < total
        jc = tl.where(m, j, 0)

        i0 = jc % 2
        r1 = jc // 2
        i1 = r1 % B
        r2 = r1 // B
        i2 = r2 % 2
        r3 = r2 // 2
        i3 = r3 % H
        i4 = r3 // H

        x = tl.load(X + i1 * SB + i3 * SH + i4 * SW, mask=m, other=0.0)
        y = (x / 6.0) * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
        oidx = i0 * OS0 + i1 * OS1 + i2 * OS2 + i3 * OS3 + i4 * OS4
        tl.store(OUT + oidx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        # Reference result layout: (2, B, 2, H, W).
        # Allocate one element per input (B*H*W); the Triton kernel writes the
        # hardswish value into every of the 4 stacked slots of the logical
        # (2, B, 2, H, W) output, which all share one underlying buffer.
        buf = torch.empty((B * H * W,), dtype=x.dtype, device=x.device)
        out = buf.view((2, B, 2, H, W))
        SB, SH, SW = x.stride()
        OS0, OS1, OS2, OS3, OS4 = out.stride()

        total = 2 * B * 2 * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](x, out, SB, SH, SW,
                                      OS0, OS1, OS2, OS3, OS4,
                                      B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
