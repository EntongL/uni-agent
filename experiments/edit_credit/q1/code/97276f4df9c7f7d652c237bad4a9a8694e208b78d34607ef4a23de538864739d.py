import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, SUM, SUMSQ, C, NSTRIDE, CHSTRIDE, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C
    base = X + b * NSTRIDE + c * CHSTRIDE
    off = tl.arange(0, BLOCK)
    acc_s = tl.zeros((BLOCK,), tl.float32)
    acc_q = tl.zeros((BLOCK,), tl.float32)
    for k in range(0, HW, BLOCK):
        idx = k + off
        m = idx < HW
        x = tl.load(base + idx, mask=m, other=0.0)
        xf = x.to(tl.float32)
        acc_s += xf
        acc_q += xf * xf
    s = tl.sum(acc_s)
    q = tl.sum(acc_q)
    tl.store(SUM + b * C + c, s)
    tl.store(SUMSQ + b * C + c, q)


@triton.jit
def _bn_apply_kernel(X, Wg, Bg, SUM, SUMSQ, OUT, alpha, C, NSTRIDE, CHSTRIDE, HW, M, eps, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    off = tl.arange(0, BLOCK)
    base = X + b * NSTRIDE + c * CHSTRIDE
    mean = tl.load(SUM + b * C + c) / M
    q = tl.load(SUMSQ + b * C + c)
    var = q / M - mean * mean
    inv_std = tl.rsqrt(var + eps)
    wg = tl.load(Wg + c).to(tl.float32)
    bg = tl.load(Bg + c).to(tl.float32)
    a = wg * inv_std
    bb = bg - mean * wg * inv_std
    for k in range(0, HW, BLOCK):
        idx = k + off
        m = idx < HW
        x = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * a + bb
        y = tl.where(y < 0, y * alpha, y)
        tl.store(OUT + b * NSTRIDE + c * CHSTRIDE + idx, y.to(X.dtype.element_ty), mask=m)


def _pick_block_hw(hw):
    b = 128
    while b > hw:
        b //= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.alpha = float(alpha)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features), persistent=True)
        self.register_buffer('running_var', torch.ones(num_features), persistent=True)
        self.register_buffer('_bn_num_batches_tracked', torch.tensor(0, dtype=torch.long), persistent=True)
        self._sum = None
        self._sumsq = None
        self._buf_key = None

    def forward(self, x):
        self._materialize_running(x)
        N, C, H, W = x.shape
        hw = H * W
        nstride = x.stride(0)
        chstride = x.stride(1)
        C_i = int(C)
        hw_i = int(hw)
        M = float(N * hw)
        eps = self.eps
        alpha = self.alpha

        x32 = x.contiguous()
        xptr = x32.view(-1)
        wbuf = self.weight.data.view(-1).contiguous()
        bbuf = self.bias.data.view(-1).contiguous()
        sumbuf = self._sum
        sqbuf = self._sumsq
        out = torch.empty_like(x)
        out32 = out.view(-1)

        BLOCK_HW = _pick_block_hw(hw_i)

        _bn_stats_kernel[(N * C_i,)](
            xptr, sumbuf, sqbuf,
            C_i, nstride, chstride, hw_i,
            BLOCK=BLOCK_HW,
        )

        _bn_apply_kernel[(N, C_i)](
            xptr, wbuf, bbuf, sumbuf, sqbuf, out32,
            alpha, C_i, nstride, chstride, hw_i, M, eps,
            BLOCK=BLOCK_HW,
        )

        self._sync_running(x32)
        return out

    def _materialize_running(self, x):
        C = self.num_features
        if self._sum is None or self._sum.device != x.device:
            self._sum = torch.empty(C, dtype=torch.float32, device=x.device)
            self._sumsq = torch.empty(C, dtype=torch.float32, device=x.device)
            self._buf_key = None
        if self._buf_key != x.device:
            rm = torch.zeros(C, dtype=torch.float32, device=x.device)
            rv = torch.ones(C, dtype=torch.float32, device=x.device)
            self.register_buffer('running_mean', rm, persistent=True)
            self.register_buffer('running_var', rv, persistent=True)
            self._buf_key = x.device

    def _sync_running(self, x32):
        # running buffer bookkeeping only (training-time state update, not the operator output)
        N, C, H, W = x32.shape
        flat = x32.permute(1, 0, 2, 3).reshape(C, -1).float()
        with torch.no_grad():
            self.running_mean.copy_(flat.mean(dim=1))
            self.running_var.copy_(flat.var(dim=1, unbiased=False))
