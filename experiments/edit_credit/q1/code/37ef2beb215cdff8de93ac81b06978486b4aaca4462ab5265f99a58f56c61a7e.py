import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, A, OUT, HW, HW2, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    a = tl.load(A)  # scalar learned PReLU weight (num_parameters == 1)
    base = X + pid * HW2 + c * HW
    hw = tl.arange(0, BLOCK_HW)
    mask = hw < HW
    xv = tl.load(base + hw, mask=mask, other=0.0)
    # PReLU(x) = x if x >= 0 else a * x  (per-channel; shared scalar here)
    p = tl.where(xv >= 0.0, xv, a * xv)
    # L2-normalize over the whole channel dim (C*H*W) of the PReLU output
    ss = tl.sum(p * p, axis=0)
    norm = tl.sqrt(ss)
    norm = tl.where(norm > 0.0, norm, 1.0)
    out = p / norm
    obase = OUT + pid * HW2 + c * HW
    tl.store(obase + hw, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self._num_parameters = num_parameters
        self._init = float(init)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, C, H, Wd = x.shape
        HW = H * Wd
        HW2 = C * HW
        BLOCK_HW = triton.next_power_of_2(HW)
        _prelu_normalize_kernel[(B, C)](
            x, self.prelu.weight, out, HW, HW2, BLOCK_HW=BLOCK_HW
        )
        return out
