import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # x is [M, N] (last two dims flattened); softplus over last dim, amax over M
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(x_ptr + offs * N + n, mask=mask, other=float('-inf'))
    sp = tl.log(1.0 + tl.exp(x))
    result = tl.max(sp, axis=0)
    tl.store(out_ptr + n, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        mid = shape[-2]
        outer = x.numel() // (mid * last)
        x2 = x.reshape(outer, mid * last)
        out = torch.empty(outer, last, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(mid)
        _softplus_amax_kernel[(last,)](x2, out, mid, last, BLOCK=BLOCK)
        return out.reshape(shape[:-2] + (last,))
