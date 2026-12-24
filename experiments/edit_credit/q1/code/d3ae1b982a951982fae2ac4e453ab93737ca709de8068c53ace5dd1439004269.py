import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one output column across all rows
    out_col = pid  # 0..N/2-1
    in_lo = out_col * 2
    in_hi = out_col * 2 + 1
    offs_m = tl.arange(0, M)
    # load x[:, in_lo] and x[:, in_hi]
    v0 = tl.load(x_ptr + offs_m * N + in_lo)
    v1 = tl.load(x_ptr + offs_m * N + in_hi)
    # mish(x) = x * tanh(softplus(x)); softplus(x) = max(x,0) + log(1+exp(-|x|))
    # tanh(y) = (exp(2y)-1)/(exp(2y)+1), clamp 2y to avoid overflow
    y0 = tl.maximum(v0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(v0)))
    y1 = tl.maximum(v1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(v1)))
    e0 = tl.exp(tl.minimum(2.0 * y0, 30.0))
    e1 = tl.exp(tl.minimum(2.0 * y1, 30.0))
    th0 = (e0 - 1.0) / (e0 + 1.0)
    th1 = (e1 - 1.0) / (e1 + 1.0)
    mish0 = v0 * th0
    mish1 = v1 * th1
    avg = (mish0 + mish1) * 0.5
    tl.store(out_ptr + offs_m * (N // 2) + out_col, avg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)
        _mish_avgpool1d_kernel[(N // 2,)](x, out, M, N, BLOCK_N=1)
        return out
