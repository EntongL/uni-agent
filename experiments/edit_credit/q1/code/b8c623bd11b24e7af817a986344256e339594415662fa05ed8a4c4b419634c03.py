import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = (e^x - e^-x) / (e^x + e^-x); guard large |x| to +/-1.
    big = x > 18.0
    tiny = x < -18.0
    ex = tl.exp(x)
    emx = tl.exp(-x)
    t = (ex - emx) / (ex + emx)
    t = tl.where(big, 1.0, t)
    t = tl.where(tiny, -1.0, t)
    return t


@triton.jit
def _mish(t):
    # mish(t) = t * tanh(ln(1 + exp(t)))
    # ln(1+exp(t)) == t + ln(1 + exp(-t)) exactly; both sides <= ~12 in this range,
    # so exp(-t) and exp(t) stay bounded (t > 12 clamps to tanh=1).
    big = t > 12.0
    negexp = tl.exp(-t)
    inner = t + tl.log(1.0 + negexp)
    inner = tl.where(big, 1.0, inner)
    return t * _tanh(inner)


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, N, S, BLOCK_S: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    base = x_ptr + pid_n * S
    offs = 2 * (pid_s * BLOCK_S + tl.arange(0, BLOCK_S))
    mask = offs < S
    a = tl.load(base + offs, mask=mask, other=0.0)
    b = tl.load(base + offs + 1, mask=mask, other=0.0)
    res = (_mish(a) + _mish(b)) * 0.5
    ooffs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    tl.store(out_ptr + pid_n * (S // 2) + ooffs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, S = x.shape
        out = torch.empty((N, S // 2), dtype=x.dtype, device=x.device)
        BLOCK_S = 128
        grid = (N, triton.cdiv(S // 2, BLOCK_S))
        _mish_avgpool1d_kernel[grid](x, out, N, S, BLOCK_S=BLOCK_S)
        return out
