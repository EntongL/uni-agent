import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(X, OUT, SF, HW,
                    C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)          # over (b, hw-block)
    b = pid // (HW // BLOCK_HW)
    hw_block = pid % (HW // BLOCK_HW)

    hw0 = hw_block * BLOCK_HW
    hw = hw0 + tl.arange(0, BLOCK_HW)
    c = tl.arange(0, C)             # full channel axis (small)

    # base row offsets for x[b, c, hw]
    base = b * C * HW + hw[None, :]
    # gather max over channels
    x0 = tl.load(X + base + c[:, None])
    x_max = tl.max(x0, axis=0)      # shape (BLOCK_HW,)

    # out[b, c, hw] = x * SF * x_max
    for cc in tl.static_range(C):
        xv = tl.load(X + base + cc * HW)
        tl.store(OUT + base + cc * HW, xv * SF * x_max)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        sf = float(self.scaling_factor)

        out = torch.empty_like(x)
        BLOCK_HW = 128
        grid = (B * (HW // BLOCK_HW),)
        _max_mul_kernel[grid](x, out, sf, HW, C=C, BLOCK_HW=BLOCK_HW)
        return out
