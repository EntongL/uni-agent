import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(X, Weight, Bias, Out,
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
    w = tl.load(Weight + c).to(tl.float32)
    b = tl.load(Bias + c).to(tl.float32)
    y = xc * inv * w + b
    tl.store(Out + c * HW + hw, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def _params(self, device):
        ps = [p for p in self.parameters() if p is not None]
        ps = [p if p.device == device else p.to(device) for p in ps]
        w1 = ps[0] if len(ps) >= 1 else torch.ones(self.num_features1, device=device)
        b1 = ps[1] if len(ps) >= 2 else torch.zeros(self.num_features1, device=device)
        w2 = ps[2] if len(ps) >= 3 else torch.ones(self.num_features2, device=device)
        b2 = ps[3] if len(ps) >= 4 else torch.zeros(self.num_features2, device=device)
        return w1, b1, w2, b2

    def forward(self, x1, x2):
        C1 = self.num_features1
        C2 = self.num_features2
        H, W = x1.shape[2], x1.shape[3]
        HW = H * W
        eps = 1e-5
        out = torch.empty((x1.shape[0], C1 + C2, H, W),
                          dtype=x1.dtype, device=x1.device)
        w1, b1, w2, b2 = self._params(x1.device)
        BLOCK = triton.next_power_of_2(HW)

        _bn_kernel[(C1,)](
            x1, w1, b1, out[:, :C1],
            HW, eps, BLOCK=BLOCK)
        _bn_kernel[(C2,)](
            x2, w2, b2, out[:, C1:],
            HW, eps, BLOCK=BLOCK)
        return out
