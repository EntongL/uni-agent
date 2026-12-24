import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # x is [M, N] (last two dims). softplus elementwise, then amax over N (last dim).
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + m * N + offs, mask=mask, other=float('-inf'))
    sp = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + m, tl.max(sp, axis=0))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        mid = shape[-2]
        outer = x.numel() // (mid * last)
        x2 = x.reshape(outer, mid, last)
        out = torch.empty(outer, mid, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(last)
        _softplus_amax_kernel[(outer * mid,)](x2, out, mid, last, BLOCK=BLOCK)
        return out.reshape(shape[:-1]).tolist()
