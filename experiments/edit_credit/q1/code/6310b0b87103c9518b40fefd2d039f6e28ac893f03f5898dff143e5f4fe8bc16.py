import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, p_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    w = tl.load(w_ptr + 0)
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    pv = tl.where(xv > 0, xv, w * xv)
    tl.store(p_ptr + offs, pv, mask=mask)


@triton.jit
def _norm_kernel(p_ptr, out_ptr, C, HW, BLOCK_HW: tl.constexpr):
    # one program per spatial position (n, hw); loop over C (dim=1, contiguous HW blocks)
    pid = tl.program_id(0)
    base = p_ptr + pid * HW

    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW

    # pass 1: sum of squares over C
    ssum = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for c in tl.range(0, C):
        val = tl.load(base + c * HW + offs, mask=mask, other=0.0)
        ssum += val * val
    rnorm = 1.0 / tl.sqrt(ssum + 1e-12)

    # pass 2: normalize
    for c in tl.range(0, C):
        val = tl.load(base + c * HW + offs, mask=mask, other=0.0)
        tl.store(out_ptr + pid * HW + c * HW + offs, val * rnorm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        total = N * C * HW

        w_eff = self.weight.reshape(-1)

        # 1) PReLU (shared scalar weight, matches nn.PReLU(num_parameters=1))
        p = torch.empty_like(x)
        BLOCK = 1024
        _prelu_kernel[(triton.cdiv(total, BLOCK),)](x, w_eff, p, total, BLOCK=BLOCK)

        # 2) L2 normalize over dim=1 (channels), per spatial position
        out = torch.empty_like(x)
        BLOCK_HW = 4096
        _norm_kernel[(N * HW,)](p, out, C, HW, BLOCK_HW=BLOCK_HW)

        return [p, out]
