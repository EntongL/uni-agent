import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_partial_kernel(x, mean_p, var_p, N, H, W, NCHW,
                       TILE: tl.constexpr, BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    base = x + (pid_c * H * W) * NCHW
    offs_t = tl.arange(0, BLOCK)
    offs_s = tl.arange(0, TILE)
    m = tl.zeros((BLOCK,), dtype=x.dtype.element_ty)
    sq = tl.zeros((BLOCK,), dtype=x.dtype.element_ty)
    for i in range(pid_t * TILE, H * W, TILE):
        idx = i * NCHW + pid_c * NCHW + offs_t
        a = tl.load(base + idx)
        m += a
        sq += a * a
    denom = (H * W).to(x.dtype.element_ty)
    mn = tl.sum(m) / denom
    v = tl.sum(sq) / denom - mn * mn
    if v < 0:
        v = 0
    tl.store(mean_p + pid_c, mn)
    tl.store(var_p + pid_c, v)


@triton.jit
def _bn_finalize_kernel(mean_p, var_p, mean_r, var_r, eps,
                        momentum, count, running_m, running_v,
                        running_m_init, running_v_init,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = tl.load(mean_p + offs)
    v = tl.load(var_p + offs)
    denom = count.to(var_p.dtype.element_ty)
    mn = tl.sum(m) / denom
    vv = tl.sum(v) / denom
    if vv < 0:
        vv = 0
    tl.store(mean_r + offs, mn)
    tl.store(var_r + offs, vv)
    cm = tl.load(running_m_init + offs)
    cv = tl.load(running_v_init + offs)
    cmn = (1.0 - momentum) * cm + momentum * mn
    cvv = (1.0 - momentum) * cv + momentum * vv
    tl.store(running_m + offs, cmn)
    tl.store(running_v + offs, cvv)


@triton.jit
def _bn_apply_kernel(x, mean_r, var_r, eps, alpha, weight, bias,
                     NCHW, H, W, C, BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK)
    mask = offs_s < (H * W)
    base = pid_c * NCHW + pid_s * BLOCK
    xv = tl.load(x + base + offs_s, mask=mask, other=0.0)
    mu = tl.load(mean_r + pid_c)
    var = tl.load(var_r + pid_c)
    epsv = eps.to(xv.dtype.element_ty)
    w = tl.load(weight + pid_c)
    b = tl.load(bias + pid_c)
    inv_std = tl.rsqrt(var + epsv)
    normed = (xv - mu) * inv_std
    normed = normed * w + b
    res = tl.where(normed >= 0, normed, alpha * normed)
    tl.store(x + base + offs_s, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.lr = nn.LeakyReLU(negative_slope=alpha)
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.alpha = alpha

    def forward(self, x):
        C, H, W = self.num_features, x.shape[-2], x.shape[-1]
        NCHW = H * W
        B = x.shape[0]
        M = B * NCHW
        dtype = x.dtype
        dev = x.device

        mean_p = torch.empty((C, B), dtype=dtype, device=dev)
        var_p = torch.empty((C, B), dtype=dtype, device=dev)
        mean_r = torch.empty((C,), dtype=dtype, device=dev)
        var_r = torch.empty((C,), dtype=dtype, device=dev)
        cm = self.bn.running_mean.detach()
        cv = self.bn.running_var.detach()
        running_m = torch.empty_like(cm)
        running_v = torch.empty_like(cv)
        running_m_init = torch.empty_like(cm)
        running_v_init = torch.empty_like(cv)
        if cm.is_contiguous():
            running_m_init = cm
            running_v_init = cv
        else:
            running_m_init = cm.contiguous()
            running_v_init = cv.contiguous()

        count = torch.empty((), dtype=dtype, device=dev)
        count.fill_(B)

        xw = x.reshape(B * C, H * W)
        xw2 = xw.reshape(B * C * H * W)

        _bn_partial_kernel[(C, B)](xw, mean_p, var_p, B, H, W, NCHW,
                                   TILE=1, BLOCK=32)
        _bn_finalize_kernel[(1,)](mean_p, var_p, mean_r, var_r, self.eps,
                                  self.momentum, count, running_m, running_v,
                                  running_m_init, running_v_init,
                                  BLOCK=64)
        _bn_apply_kernel[(C, H * W)](xw2, mean_r, var_r, self.eps, self.alpha,
                                     self.bn.weight, self.bn.bias,
                                     NCHW, H, W, C, BLOCK=32)

        if self.training:
            if cm.is_contiguous():
                cm.copy_(running_m)
            else:
                cm.copy_(running_m.reshape(cm.shape))
            if cv.is_contiguous():
                cv.copy_(running_v)
            else:
                cv.copy_(running_v.reshape(cv.shape))

        return xw2.reshape(B, C, H, W)


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
