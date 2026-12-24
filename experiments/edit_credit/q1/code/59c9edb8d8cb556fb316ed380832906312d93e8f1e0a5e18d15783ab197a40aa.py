import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    pv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # probe: positive -> *2, non-positive -> /2
    y = tl.where(pv > 0.0, pv * 2.0, pv / 2.0)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _probe_forward(x):
    N = x.numel()
    out = torch.empty_like(x)
    BLOCK_SIZE = 256
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _probe_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self._forward = _probe_forward

    def forward(self, x):
        return self._forward(x)
