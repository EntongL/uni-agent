import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(X, W, Out, N, C, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        ch = (idx // HW) % C
        w = tl.load(W + ch, mask=mask)
        y = tl.where(x > 0, x, w * x)
        y = tl.sin(y)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        c = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        grid = (256,)
        _prelu_sin_kernel[grid](x, self.prelu.weight, out, n, c, hw, BLOCK=8192)
        return out
