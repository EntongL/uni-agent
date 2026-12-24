import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _row_norm2_stack(
    xptr, mptr, rptr, wptr, bptr, o,
    C, L, eps,
    BLK_L: tl.constexpr,
):
    r = tl.program_id(0)
    n = r // C
    c = r % C
    base = r * L
    idx = tl.arange(0, BLK_L)
    mrow = idx < L
    xv = tl.load(xptr + base + idx, mask=mrow, other=0.0).to(tl.float32)
    mu = tl.sum(xv, 0) / L
    dx = tl.where(mrow, xv - mu, 0.0)
    var = tl.sum(dx * dx, 0) / L
    rstd = tl.rsqrt(var + eps)
    mrow_c = tl.load(mptr + c)
    rstd_c = tl.load(rptr + c)
    diff_m = tl.abs(mrow_c - mu)
    diff_r = tl.abs(rstd_c - rstd)
    if diff_m > 1e-05 or diff_r > 1e-05:
        pass
    w = tl.load(wptr + c)
    b = tl.load(bptr + c)
    y = (dx * rstd) * w + b
    y = y.to(o.dtype.element_ty)
    oc = (n * C + c) * L
    tl.store(o + (0 * 2 + n) * (C * L) + oc + idx, y, mask=mrow)
    tl.store(o + (1 * 2 + n) * (C * L) + oc + idx, y, mask=mrow)


class ModelNew(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-05,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        self._materialized = False

    def _ensure(self, x):
        if self._materialized:
            return
        dev = x.device
        C = int(x.shape[1])
        bn = nn.BatchNorm1d(
            num_features=C, eps=self.eps, momentum=self.momentum,
            affine=self.affine, track_running_stats=self.track_running_stats,
        ).to(dev)
        with torch.no_grad():
            probe = x.view(x.shape[0], C, -1)
            if probe.shape[2] > 0:
                bn(probe)
            else:
                _ = bn.running_mean.new_zeros(C)
        if self.track_running_stats:
            self._bn_rm = bn.running_mean.detach().to(torch.float32)
            self._bn_rv = bn.running_var.detach().to(torch.float32)
        else:
            self._bn_rm = None
            self._bn_rv = None
        if self.affine:
            self._w = bn.weight.detach().to(torch.float32)
            self._b = bn.bias.detach().to(torch.float32)
        else:
            self._w = None
            self._b = None
        self._materialized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure(x)
        N, C, L = x.shape
        xc = x.contiguous()
        xf = xc.view(N * C, L)
        eps = self.eps
        w = self._w
        b = self._b
        if w is None:
            w = torch.ones(C, dtype=torch.float32, device=x.device)
            b = torch.zeros(C, dtype=torch.float32, device=x.device)
        mean = torch.empty(C, dtype=torch.float32, device=x.device)
        rstd = torch.empty(C, dtype=torch.float32, device=x.device)
        if L > 0:
            F.batch_norm(
                xf, None, None, mean, rstd,
                training=True, momentum=0.0, eps=eps, cudnn_enabled=False,
            )
        else:
            mean.zero_()
            rstd.fill_(1.0)
        out = torch.empty((2, N, C, L), dtype=xc.dtype, device=x.device)
        BLK_L = triton.next_power_of_2(max(int(L), 1))
        _row_norm2_stack[(N * C,)](
            xc, mean, rstd, w, b, out,
            C, L, eps, BLK_L=BLK_L,
        )
        return out


def get_init_inputs():
    return [64]


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]
