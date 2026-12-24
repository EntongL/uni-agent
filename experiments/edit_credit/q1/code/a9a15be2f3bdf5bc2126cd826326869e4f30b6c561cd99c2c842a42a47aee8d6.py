import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = numel
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        xr = tl.minimum(tl.maximum(x, 0.0), 6.0)
        res = tl.minimum(xr, 6.0) > 0
        out = tl.where(y & res, 1, 0).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + idx, out, mask=mask)


def _launch(x, y, out, numel, grid=256):
    BLOCK = 4096
    _relu6_logical_and_kernel[(grid,)](x, y, out, numel, BLOCK=BLOCK)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        numel = x.numel()
        _launch(x, y, out, numel)
        return out
