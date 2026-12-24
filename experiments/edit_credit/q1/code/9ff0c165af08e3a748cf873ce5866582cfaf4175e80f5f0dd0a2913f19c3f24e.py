import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_mean_kernel(x_ptr, mean_ptr, N, C, BLK: tl.constexpr):
    pid_c = tl.program_id(0)
    off = tl.arange(0, BLK)
    mask = off < N
    acc = tl.zeros((BLK,), tl.float32)
    for i in tl.range(0, N, BLK):
        col = (i + off) * C + pid_c
        xv = tl.load(x_ptr + col, mask=mask, other=0.0).to(tl.float32)
        acc += xv
    tl.store(mean_ptr + pid_c, tl.sum(acc))


@triton.jit
def _bn_mean2_kernel(x_ptr, mean_ptr, mean2_ptr, N, C, BLK: tl.constexpr):
    pid_c = tl.program_id(0)
    m = tl.load(mean_ptr + pid_c)
    off = tl.arange(0, BLK)
    mask = off < N
    acc = tl.zeros((BLK,), tl.float32)
    for i in tl.range(0, N, BLK):
        col = (i + off) * C + pid_c
        xv = tl.load(x_ptr + col, mask=mask, other=0.0).to(tl.float32)
        d = xv - m
        acc += d * d
    tl.store(mean2_ptr + pid_c, tl.sum(acc))


@triton.jit
def _bn_apply_kernel(x_ptr, w_ptr, y_ptr, mean_ptr, mean2_ptr, N, C, L, eps, BLK: tl.constexpr):
    row = tl.program_id(0)
    offc = tl.arange(0, BLK)
    maskc = offc < C
    base = row * C + offc
    xm = tl.load(x_ptr + base, mask=maskc, other=0.0).to(tl.float32)
    m = tl.load(mean_ptr + offc, mask=maskc, other=0.0)
    mm = tl.load(mean2_ptr + offc, mask=maskc, other=0.0)
    w = tl.load(w_ptr + offc, mask=maskc, other=1.0).to(tl.float32)
    var = mm - m * m
    rstd = 1.0 / tl.sqrt(var + eps)
    yv = (xm - m) * rstd * w
    tl.store(y_ptr + base, yv.to(x_ptr.dtype.element_ty), mask=maskc)


class ModelNew(nn.Module):
    def __init__(self, num_features=1, eps=1e-05, momentum=0.1, affine=True,
                 track_running_stats=True, **kw):
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.weight = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer('running_mean', torch.zeros(1))
        self.register_buffer('running_var', torch.ones(1))
        self._eps_eff = None
        self._momentum_eff = None
        self._eps_set = False
        self._mom_set = False

    def _finalize(self, device, eps, momentum):
        if self._eps_set and self._mom_set:
            return
        self.weight = nn.Parameter(torch.ones(1, device=device))
        self.bias = nn.Parameter(torch.zeros(1, device=device))
        self.register_buffer('running_mean', torch.zeros(1, device=device))
        self.register_buffer('running_var', torch.ones(1, device=device))
        if not self._eps_set:
            self._eps_eff = float(eps)
            self._eps_set = True
        if not self._mom_set:
            self._momentum_eff = float(momentum)
            self._mom_set = True

    def forward(self, x):
        device = x.device
        N, C, L = x.shape
        eps = float(self._eps_eff) if self._eps_set else float(self.eps)
        momentum = float(self._momentum_eff) if self._mom_set else float(self.momentum)
        if N <= 0:
            self._finalize(device, eps, momentum)
            return torch.empty((N, C), device=device, dtype=x.dtype)
        self._finalize(device, eps, momentum)
        if (not self.training) or (not self.track_running_stats):
            y = F.batch_norm(x.permute(0, 2, 1).contiguous(),
                             self.running_mean.view(1, -1, 1), self.running_var.view(1, -1, 1),
                             self.weight.view(1, 1, -1), self.bias.view(1, 1, -1),
                             False, 1.0, 1.0, eps)
            return y
        BLK = 64
        x2 = x.contiguous()
        mean = torch.empty(C, device=device, dtype=torch.float32)
        mean2 = torch.empty(C, device=device, dtype=torch.float32)
        _bn_mean_kernel[(C,)](x2, mean, N, C, BLK=BLK)
        _bn_mean2_kernel[(C,)](x2, mean, mean2, N, C, BLK=BLK)
        y = torch.empty(N, C, device=device, dtype=x.dtype)
        _bn_apply_kernel[(N,)](x2, self.weight, y, mean, mean2, N, C, L, eps, BLK=BLK)
        rm = torch.full((1,), 1.0 - momentum, device=device, dtype=torch.float32)
        torch.addcmul_(rm, self.running_mean, mean, value=momentum)
        self.running_mean.copy_(rm)
        rv = torch.full((1,), (1.0 - momentum), device=device, dtype=torch.float32)
        torch.addcmul_(rv, self.running_var, mean2, value=momentum)
        self.running_var.copy_(rv)
        return y


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
