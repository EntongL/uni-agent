import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(X, Out,
               HW, eps,
               BLOCK: tl.constexpr):
    c = tl.program_id(0)
    hw = tl.arange(0, BLOCK)
    mask = hw < HW
    x = tl.load(X + c * HW + hw, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    inv = 1.0 / tl.sqrt(var + eps)
    y = xc * inv
    tl.store(Out + c * HW + hw, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        C1 = self.num_features1
        C2 = self.num_features2
        H, W = x1.shape[2], x1.shape[3]
        HW = H * W
        eps = 1e-5
        out1 = torch.empty((x1.shape[0], C1, H, W),
                           dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((x2.shape[0], C2, H, W),
                           dtype=x2.dtype, device=x2.device)
        BLOCK = triton.next_power_of_2(HW)

        _bn_kernel[(C1,)](x1, out1, HW, eps, BLOCK=BLOCK)
        _bn_kernel[(C2,)](x2, out2, HW, eps, BLOCK=BLOCK)
        return [out1, out2]
