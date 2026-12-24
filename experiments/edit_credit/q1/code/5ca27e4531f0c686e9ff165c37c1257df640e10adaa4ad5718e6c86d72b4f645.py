import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, W, OUT,
                            HW, HW2,
                            NUM_P: tl.constexpr,
                            BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)

    # scalar PReLU weight when NUM_P==1 (broadcast over channels), else per-channel
    wv = tl.load(W + tl.where(NUM_P == 1, 0, c))
    base = X + pid * HW2 + c * HW

    hw = tl.arange(0, BLOCK_HW)
    mask = hw < HW

    xv = tl.load(base + hw, mask=mask, other=0.0)
    p = tl.where(xv > 0.0, xv, xv * wv)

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

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        pw = self.prelu.weight.detach().reshape(-1).to(device=dev, dtype=x.dtype).contiguous()
        np_ = pw.numel()
        if np_ == 1:
            pass
        elif np_ != x.shape[1]:
            pw = torch.full((1,), 1.0, device=dev, dtype=x.dtype)
            np_ = 1
        out = torch.empty_like(x)
        B, C, H, Wd = x.shape
        HW = H * Wd
        HW2 = C * HW
        BLOCK_HW = triton.next_power_of_2(HW)
        _prelu_normalize_kernel[(B, C)](x, pw, out, HW, HW2,
                                        NUM_P=np_, BLOCK_HW=BLOCK_HW)
        return out
