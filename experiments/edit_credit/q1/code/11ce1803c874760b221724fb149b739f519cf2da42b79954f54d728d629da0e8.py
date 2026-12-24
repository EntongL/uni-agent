import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    C0,
    C1,
    C2,
    SP,
    divisor,
    NROWS,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)

    b = row // C2
    c = row % C2

    # Broadcast scalar channel values (condition is uniform, so no block mask needed)
    t1val = tl.load(t1_ptr + (c - C0))
    t2val = tl.load(t2_ptr + (c - C1))

    xrow = x_ptr + (b * C0 + c) * SP
    orow = out_ptr + (b * C2 + c) * SP

    for s in tl.range(0, SP, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        mask = offs < SP
        val = tl.load(xrow + offs, mask=mask) / divisor
        val = tl.where(c < C1, t1val, val)
        val = tl.where(c < C1, val, t2val)
        tl.store(orow + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C0, H, W = x.shape
        n1 = self.tensor1.shape[0]
        n2 = self.tensor2.shape[0]
        C1 = C0 + n1
        C2 = C1 + n2
        SP = H * W

        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        NROWS = B * C2

        _div_cat_kernel[(NROWS,)](
            x, self.tensor1, self.tensor2, out,
            C0, C1, C2, SP, self.divisor, NROWS,
            BLOCK=BLOCK,
        )
        return out
