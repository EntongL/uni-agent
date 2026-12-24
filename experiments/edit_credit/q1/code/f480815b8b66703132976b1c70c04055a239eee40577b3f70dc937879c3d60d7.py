import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(x_ptr, alpha_ptr, out_ptr,
                      C, HW,
                      BLOCK_HW: tl.constexpr):
    # Each program owns one (n, c) column.  The PReLU column for channel c
    # starts at x_ptr + n*(C*HW) + c*HW and is contiguous for length HW.
    # We compute PReLU(x) elementwise (max(0,x) + alpha[c]*min(0,x)) and take
    # the running max over the column, storing a single scalar per (n, c).
    pc = tl.program_id(0)
    n = pc // C
    c = pc - n * C
    base = x_ptr + (n * C + c) * HW
    a = tl.load(alpha_ptr + c)
    rmax = float("-inf")
    for start in range(0, HW, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        xv = tl.load(base + offs, mask=mask, other=float("-inf"))
        pos = tl.maximum(xv, 0.0)
        neg = tl.minimum(xv, 0.0)
        y = pos + a * neg
        y = tl.where(mask, y, float("-inf"))
        rmax = tl.maximum(rmax, tl.max(y))
    tl.store(out_ptr + pc, rmax)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        C = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        alpha = self.prelu.weight
        out = torch.empty((N, C), dtype=x.dtype, device=x.device)
        BLOCK_HW = 256
        # pc indexes (n, c); one program per column reduces the HW slice.
        _prelu_max_kernel[(N * C,)](x, alpha, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
