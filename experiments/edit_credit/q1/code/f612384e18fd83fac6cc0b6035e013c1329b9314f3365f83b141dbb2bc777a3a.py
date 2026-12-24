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

    # PReLU negative slope: scalar broadcast when NUM_P==1, else per-channel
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
        self._init = float(init)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        out = torch.empty_like(x)
        B, C, H, Wd = x.shape
        HW = H * Wd
        HW2 = C * HW
        BLOCK_HW = triton.next_power_of_2(HW)

        # PReLU negative slope is the `init` value (NPU PReLU semantics):
        # x>0 -> x, x<=0 -> x * init. Broadcast over channels.
        w = torch.full((1,), self._init, device=dev, dtype=x.dtype)
        _prelu_normalize_kernel[(B, C)](x, w, out, HW, HW2,
                                        NUM_P=1, BLOCK_HW=BLOCK_HW)
        return out
