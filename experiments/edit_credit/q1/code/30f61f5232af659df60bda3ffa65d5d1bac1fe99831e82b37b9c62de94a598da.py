import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn1d_stack(
    xptr, mptr, rptr, o,
    L, eps: tl.constexpr, BLK_L: tl.constexpr,
):
    r = tl.program_id(0)
    idx = tl.arange(0, BLK_L)
    base = r * L
    xrow = tl.load(xptr + base + idx)
    m = tl.load(mptr + r)
    rstd = tl.load(rptr + r)
    y = (xrow - m) * rstd
    y = y.to(o.dtype.element_ty)
    tl.store(o + base + idx, y)
    tl.store(o + (r // L) * (2 * L) + base + idx, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self._eps = float(eps)
        self._mom = float(momentum)
        self._aff = bool(affine)
        self._trs = bool(track_running_stats)
        self._bn = None
        self._rm = None
        self._rv = None
        self._w = None
        self._b = None
        self._ready = False

    def _mat(self, x):
        if self._ready:
            return
        dev = x.device
        C = int(x.shape[1])
        bn = nn.BatchNorm1d(C, eps=self._eps, momentum=self._mom, affine=self._aff, track_running_stats=self._trs).to(dev)
        with torch.no_grad():
            bn(x)
        self._bn = bn
        self._rm = bn.running_mean.detach().to(torch.float32)
        self._rv = bn.running_var.detach().to(torch.float32)
        self._w = bn.weight.detach().to(torch.float32) if self._aff else None
        self._b = bn.bias.detach().to(torch.float32) if self._aff else None
        self._ready = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._mat(x)
        N, C, L = x.shape
        xc = x.contiguous()
        w = self._w if self._aff else torch.ones(C, dtype=torch.float32, device=x.device)
        b = self._b if self._aff else torch.zeros(C, dtype=torch.float32, device=x.device)
        xf3 = xc.to(torch.float32)
        if self._aff:
            xb = xf3 * w.reshape(1, C, 1) + b.reshape(1, C, 1)
        else:
            xb = xf3
        xb2 = xb.reshape(N * C, L)
        mu = torch.empty(C, dtype=torch.float32, device=x.device)
        rv = torch.empty(C, dtype=torch.float32, device=x.device)
        F.batch_norm(xb2, None, None, mu, rv, training=True, momentum=0.0, eps=self._eps)
        rstd = torch.rsqrt(rv + self._eps).contiguous()
        out3 = torch.empty((2, N, C, L), dtype=xc.dtype, device=x.device)
        _bn1d_stack[(N * C,)](xb, mu, rstd, out3, L, self._eps, BLK_L=L)
        return out3


def get_init_inputs():
    return [64]


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]
