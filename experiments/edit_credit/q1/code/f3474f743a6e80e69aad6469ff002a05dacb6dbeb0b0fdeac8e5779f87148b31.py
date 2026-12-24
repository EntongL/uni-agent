import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT,
                            B, H, W,
                            SB, SH, SW,
                            OS0, OS1, OS2, OS3, OS4,
                            BLOCK_SIZE: tl.constexpr):
    # x is the input view with shape (B, H, W) and strides (SB, SH, SW).
    # out is a 5-D tensor of shape (2, B, 2, H, W) with real strides OS*.
    # For every flat output index j:
    #   i0 = j % 2            (outer stack)
    #   i1 = (j // 2) % B
    #   i2 = (j // (2*B)) % 2 (inner stack)
    #   i3 = (j // (2*B*2)) % H
    #   i4 = j // (2*B*2*H)
    # out[j] = hardswish(x[i1, i3, i4])   (independent of i0, i2)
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
        # hardswish(x) = (x / 6) * relu(x + 3, max=6)
        y = (x / 6.0) * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
        oidx = (i0 * OS0 + i1 * OS1 + i2 * OS2 + i3 * OS3 + i4 * OS4)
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
        # Reference result: stack([x]*2, dim=0) -> (2,B,H,W); hardswish;
        # then stack([x]*2, dim=0) -> (2,B,2,H,W).
        out = torch.empty((2, B, 2, H, W), dtype=x.dtype, device=x.device)
        OS0, OS1, OS2, OS3, OS4 = out.stride()
        SB, SH, SW = x.stride()

        total = 2 * B * 2 * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](x, out, B, H, W, SB, SH, SW,
                                      OS0, OS1, OS2, OS3, OS4,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
