import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT,
                            B, H, W, C,
                            input_dim: tl.constexpr,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    C2 = C * input_dim
    total = input_dim * B * H * W * C2

    for i in tl.range(0, total, BLOCK_SIZE):
        idx = offs + i
        m = idx < total
        idxc = tl.where(m, idx, 0)

        # unpack output linear index: [S1, b, h, w, C, s2]
        s2 = idxc % C2
        rem = idxc // C2
        c = rem % C
        rem = rem // C
        w = rem % W
        rem = rem // W
        h = rem % H
        rem = rem // H
        b = rem % B
        S1 = rem // B

        xidx = ((b * H + h) * W + w) * C + c
        x = tl.load(X + xidx, mask=m, other=0.0)
        y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
        tl.store(OUT + idxc, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        input_dim = self.input_dim
        out = torch.empty((input_dim, B, H, W, input_dim, C), dtype=x.dtype, device=x.device)
        total = input_dim * B * H * W * input_dim * C
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](x, out, B, H, W, C,
                                      input_dim=input_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
