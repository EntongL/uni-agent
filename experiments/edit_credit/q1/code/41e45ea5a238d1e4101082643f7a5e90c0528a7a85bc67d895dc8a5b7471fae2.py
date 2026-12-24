import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor,
    N, C, H, W,
    c1, c2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * H * W)
    rem = pid % (C * H * W)
    c = rem // (H * W)
    rem2 = rem % (H * W)
    h = rem2 // W
    w = rem2 % W

    if c < c1:
        val = tl.load(x_ptr + (b * N + c) * H * W + h * W + w)
        val = val / divisor
    elif c < c2:
        val = tl.load(t1_ptr + (c - c1))
    else:
        val = tl.load(t2_ptr + (c - c2))

    tl.store(out_ptr + (b * C + c) * H * W + h * W + w, val)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        N, C0, H, W = x.shape
        c1 = C0
        c2 = self.channels - C0
        out = torch.empty((N, self.channels, H, W), dtype=x.dtype, device=x.device)
        grid = (N * self.channels * H * W,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            self.divisor,
            N, self.channels, H, W,
            c1, c2,
            BLOCK=1,
        )
        return out
