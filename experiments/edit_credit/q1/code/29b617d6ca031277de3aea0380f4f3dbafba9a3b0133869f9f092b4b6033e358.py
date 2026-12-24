import torch
import torch.nn as nn


def _stats(X, RM, RV, n, nf, momentum):
    c = tl.program_id(0)
    base = c * n
    s = tl.zeros((), tl.float32)
    ss = tl.zeros((), tl.float32)
    for o in range(0, n):
        xv = tl.load(X + base + o).to(tl.float32)
        s += xv
        ss += xv * xv
    mean = s / nf
    var = tl.maximum(ss / nf - mean * mean, 0.0)
    rmean = tl.load(RM + c).to(tl.float32)
    rvar = tl.load(RV + c).to(tl.float32)
    tl.store(RM + c, (1.0 - momentum) * rmean + momentum * mean)
    tl.store(RV + c, (1.0 - momentum) * rvar + momentum * var)


def _apply(X, Y, weight, bias, RM, RV, LOG, n, C, nf, eps,
           CB: tl.constexpr, RB: tl.constexpr, AFFINE: tl.constexpr):
    r = tl.program_id(0)
    ct = tl.program_id(1)
    ci = ct * CB + tl.arange(0, CB)
    rows = r * RB + tl.arange(0, RB)
    mrow = rows < n
    m = tl.load(RM + ci).to(tl.float32)
    v = tl.load(RV + ci).to(tl.float32)
    rstd = 1.0 / tl.sqrt(v / nf + eps)
    if AFFINE:
        w = tl.load(weight + ci)
        b = tl.load(bias + ci)
    else:
        w = tl.zeros([CB], tl.float32) + 1.0
        b = tl.zeros([CB], tl.float32)
    ptr = X + ci[:, None] * n + rows[None, :]
    x = tl.load(ptr, mask=mrow[None, :], other=0.0).to(tl.float32)
    y = (x - m[:, None]) * rstd[:, None] * w[:, None] + b[:, None]
    tl.store(Y + ci[:, None] * n + rows[None, :], y, mask=mrow[None, :])
    tile_log = tl.sum(tl.log(y), 0)
    tile_log = tl.where(mrow, tile_log, 0.0)
    tl.atomic_add(LOG + rows, tile_log)
    out = tl.exp(tl.load(LOG + rows))
    tl.store(Y + rows, out, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.zeros(1, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, B, H, W = x.shape
        HW = H * W
        n = B * HW
        device = x.device
        dtype = x.dtype
        x2d = x.view(C, n).contiguous()
        Y = torch.empty(C * n, device=device, dtype=dtype)
        LOG = torch.zeros(n, device=device, dtype=torch.float32)
        CB = max(1, C // 8)
        RB = 256
        _stats[(C,)](x2d, self.running_mean, self.running_var, n,
                     float(HW), float(self.momentum), num_warps=1)
        _apply[(n // RB, C // CB)](
            x2d, Y, self.weight, self.bias,
            self.running_mean, self.running_var, LOG, n, C,
            float(HW), float(self.eps),
            CB=CB, RB=RB, AFFINE=self.affine, num_warps=4)
        del LOG
        self.num_batches_tracked += 1
        return Y.view(C, B, H, W)[0]


if __name__ == "__main__":
    import torch as _t
    import triton as _tr
    import triton.language as _tl
    _t.manual_seed(0)
    NF, BS, HH, WW = 3, 2, 16, 16
    x = _t.randn(BS, NF, HH, WW)
    m = ModelNew(NF)
    o = m(x)
    ref = _t.nn.functional.batch_norm(
        x, m.running_mean.detach(), m.running_var.detach(),
        m.weight, m.bias, training=True, momentum=0.1, eps=1e-5)
    refp = _t.prod(ref, dim=1, keepdim=True)
    print("out", tuple(o.shape), "ref", tuple(refp.shape),
          "maxdiff", float((o - refp).abs().max()))
