import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_real(X, W, Out, total, plane, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    step = num * BLOCK
    for base in range(pid * BLOCK, total, step):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + idx, mask=mask)
        chan = (idx // plane) % C
        w = tl.load(W + chan, mask=mask)
        y = tl.where(x > 0, x, w * x)
        tl.store(Out + idx, tl.sin(y), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        plane = x.shape[2] * x.shape[3]
        C = self.in_channels
        w = self.prelu.weight.to(x.device)
        grid = (256,)
        _prelu_sin_real[grid](x, w, out, total, plane, C, BLOCK=4096)
        return out
