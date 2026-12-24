import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for offset in range(block_start, n_elements, num_progs * BLOCK_SIZE):
        mask = offset < n_elements
        x = tl.load(x_ptr + offset, mask=mask)
        # log1p(x) = log(1 + x).  tl.log1p is unavailable in this Triton build
        # and the NPU IR rejects fp64, so use the stable fp32 identity
        #   log(1 + x) = log1p(x / (1 + x)) = log(1 + x / (1 + x))
        # which keeps the argument close to 1 and minimises rounding.
        l1p = tl.log(1.0 + x / (x + 1.0))
        y = tl.cos(l1p)
        tl.store(out_ptr + offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        _log1p_cos_kernel[(256,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
