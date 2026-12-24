import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.full([BLOCK], 1.0, dtype=tl.float32)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=1.0)
        acc = acc * vals
    result = tl.max(acc, axis=0)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(1, dtype=torch.float32, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        _prod_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out[0]
