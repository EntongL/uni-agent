import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(
    X,
    ALPHA,
    Y,
    C,
    HW,
    BLOCK: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)
    base = (pid_c * HW) + (pid_hw * BLOCK)
    offs = base + tl.arange(0, BLOCK)
    mask = offs < (pid_c * HW) + HW
    x = tl.load(X + offs, mask=mask)
    t = tl.tanh(x)
    a = tl.load(ALPHA + pid_c)
    y = F.prelu(t, a)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        alpha = self.prelu.weight
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK = 256
        grid = (C, triton.cdiv(HW, BLOCK))
        _tanh_prelu_kernel[grid](x, alpha, out, C, HW, BLOCK=BLOCK)
        return out
