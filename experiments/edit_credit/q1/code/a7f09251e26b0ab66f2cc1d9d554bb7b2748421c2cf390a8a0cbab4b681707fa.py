import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, Out, HW, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    base = (b * C + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    w = tl.load(W + c)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(X + base + idx, mask=mask)
        e = tl.exp(-2.0 * x)
        xt = (1.0 - e) / (1.0 + e)
        out = tl.where(xt >= 0.0, xt, xt * w)
        tl.store(Out + base + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.p = num_parameters
        self.w = nn.Parameter(torch.ones(num_parameters, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, Wd = x.shape
        HW = H * Wd
        out = torch.empty((B, C, H, Wd), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        _tanh_prelu_kernel[(B * C,)](x, self.w, out, HW, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
