import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK)
    for off in range(pid, total, num_progs):
        idx = off * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        xv = tl.minimum(tl.maximum(xv, 0.0), 6.0)
        yv = tl.load(y_ptr + idx, mask=mask, other=0).to(tl.float32)
        result = (xv != 0.0) & (yv != 0.0)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (32,)
        _relu6_logical_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
