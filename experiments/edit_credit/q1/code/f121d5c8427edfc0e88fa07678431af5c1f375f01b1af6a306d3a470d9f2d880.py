import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_kernel(
    X, OUT,
    divisor,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    off = pid_n * (C * HW) + pid_c * HW + tl.arange(0, BLOCK)
    x = tl.load(X + off, mask=tl.arange(0, BLOCK) < HW, other=0.0)
    tl.store(OUT + off, x / divisor, mask=tl.arange(0, BLOCK) < HW)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor
        self.C1 = tensor2_shape[0]
        self.C2 = channels - 2 * tensor1_shape[0]

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, C, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (N, C)
        _div_kernel[grid](
            x, out,
            self.divisor,
            N, C, HW,
            BLOCK=BLOCK,
        )
        return out
