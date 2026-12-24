import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, N, power_factor, erf_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.cdiv(N, BLOCK)
    for i in range(pid, total, nprog):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(X + off, mask=mask)
        y = tl.exp(power_factor * tl.log(x))
        y = tl.erf(y * erf_scale)
        tl.store(Out + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        _pow_erf_kernel[(256,)](x, out, n, self.power_factor, self.erf_scale, BLOCK=BLOCK)
        return out
