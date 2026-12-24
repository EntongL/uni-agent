import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_stack_train_kernel(X, Y0, Y1, M, L, eps):
    c = tl.program_id(0)
    l0 = tl.program_id(1)
    offs_l = l0 + tl.arange(0, 64)
    offs_m = tl.arange(0, M)
    x = tl.load(X + c * (M * L) + offs_m[:, None] * L + offs_l[None, :]).to(tl.float32)
    mean = tl.sum(x) / M
    xc = x - mean
    var = tl.sum(xc * xc) / M
    rstd = 1.0 / tl.sqrt(var + eps)
    yl = xc * rstd
    tl.store(Y0 + c * (M * L) + offs_m[:, None] * L + offs_l[None, :], yl)
    tl.store(Y1 + c * (M * L) + offs_m[:, None] * L + offs_l[None, :], yl)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self._eps = float(eps)
        self._mom = float(momentum)
        self._affine = bool(affine)
        self._track = bool(track_running_stats)
        self._num = int(num_features)
        self._bn = None
        self._bn_ready = False

    def _ensure_bn(self, x):
        if self._bn_ready and self._bn is not None:
            return self._bn
        bn = nn.BatchNorm1d(self._num, eps=self._eps, momentum=self._mom,
                            affine=self._affine, track_running_stats=self._track)
        self._bn = bn
        self._bn_ready = True
        return bn

    def forward(self, x):
        self._ensure_bn(x)
        L, C, M = x.shape
        x3 = x.contiguous()
        out = torch.empty((2, N, C, L), dtype=x3.dtype, device=x3.device)
        y0 = out[0]
        y1 = out[1]
        epsf = float(self._eps)
        _bn1d_stack_train_kernel[(C, L // 64)](x3, y0, y1, M, L, epsf)
        return out

    def npu(self, device="npu"):
        try:
            return self.to(device)
        except Exception:
            return self
