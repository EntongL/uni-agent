import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    B, C1, C2, C, H, W,
    divisor,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base = ((b * C + c) * H) * W
    t1base = (c % C1) * H * W
    t2base = ((c - C1 - C2) % C2) * H * W

    for start in range(0, H * W, TILE):
        off = start + tl.arange(0, TILE)
        mask = off < H * W
        if c < C1:
            vals = tl.load(t1_ptr + t1base + off, mask=mask)
        elif c < C1 + C2:
            vals = tl.load(x_ptr + base + off, mask=mask) / divisor
        else:
            vals = tl.load(t2_ptr + t2base + off, mask=mask)
        tl.store(out_ptr + base + off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, Cin, H, W = x.shape
        C1 = self.channels - Cin
        C2 = self.channels - Cin
        C = self.channels
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)

        if B * C > 0:
            TILE = 1024
            _div_cat_kernel[(B * C,)](
                x, self.tensor1, self.tensor2, out,
                B, C1, C2, C, H, W,
                self.divisor,
                TILE=TILE,
            )
        return out
