import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_leaky_train_kernel(X, W, B, OUT, HW, C, eps, alpha):
    # X/OUT: contiguous (N, C, H, W) == (N*C, HW); channel c block = [c*HW, (c+1)*HW).
    # BatchNorm2d (training) + LeakyReLU: per-channel mean/var over batch+spatial
    # (size HW), affine via gamma=W/c, beta=B/c, then LeakyReLU(negative_slope=alpha).
    pc = tl.program_id(0)
    hw = tl.arange(0, HW)
    base = X + pc * HW
    xv = tl.load(base + hw).to(tl.float32)
    n = tl.sum(tl.full((HW,), 1.0, tl.float32), 0)
    mean = tl.sum(xv, 0) / n
    xc = xv - mean
    var = tl.sum(xc * xc, 0) / (n - 1.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(W + pc).to(tl.float32)
    b = tl.load(B + pc).to(tl.float32)
    y = (xc * rstd) * g + b
    z = tl.where(y > 0.0, y, alpha * y)
    ob = OUT + pc * HW
    tl.store(ob + hw, z)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self._eps = float(eps)
        self._mom = float(momentum)
        self._alpha = float(alpha)
        self._nf = int(num_features)
        self._bn = None

    def _ensure_bn(self, dev):
        if self._bn is None:
            self._bn = nn.BatchNorm2d(self._nf, eps=self._eps, momentum=self._mom)
            self._bn.to(dev)
        return self._bn

    def forward(self, x):
        bn = self._ensure_bn(x.device)
        x3 = x.contiguous()
        N, C, H, W = x3.shape
        HW = H * W
        out = torch.empty_like(x3)
        _bn2d_leaky_train_kernel[(C,)](x3, bn.weight, bn.bias, out, HW, C,
                                       self._eps, self._alpha)
        return out

    def npu(self, device="npu"):
        try:
            return self.to(device)
        except Exception:
            return self
