import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_partial(x, mean_p, var_p, N, HW, NCHW,
                TILE: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    offs_s = tl.arange(0, TILE)
    base = x + ((b * N + c) * HW).to(tl.int64)
    m = tl.zeros((BLOCK,), dtype=x.dtype.element_ty)
    sq = tl.zeros((BLOCK,), dtype=x.dtype.element_ty)
    for i in range(0, HW, TILE):
        idx = i * NCHW + offs
        xv = tl.load(base + idx)
        m += xv
        sq += xv * xv
    denom = (HW).to(x.dtype.element_ty)
    mn = tl.sum(m) / denom
    v = tl.sum(sq) / denom - mn * mn
    tl.store(mean_p + (b * N + c), mn)
    tl.store(var_p + (b * N + c), v)


@triton.jit
def _bn_finalize(mean_p, var_p, mean_r, var_r, B, N,
                 TILE: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    offs_s = tl.arange(0, TILE)
    offs = tl.arange(0, BLOCK)
    m_acc = tl.zeros((BLOCK,), dtype=mean_p.dtype.element_ty)
    v_acc = tl.zeros((BLOCK,), dtype=mean_p.dtype.element_ty)
    for i in range(0, B, TILE):
        xv = tl.load(mean_p + (i * N + c) * BLOCK + offs)
        m_acc += xv
        xv2 = tl.load(var_p + (i * N + c) * BLOCK + offs)
        v_acc += xv2
    denom = (B).to(mean_p.dtype.element_ty)
    mn = tl.sum(m_acc) / denom
    vv = tl.sum(v_acc) / denom
    tl.store(mean_r + c, mn)
    tl.store(var_r + c, vv)


@triton.jit
def _bn_apply_kernel(x, mean_r, var_r, eps_s, alpha, weight, bias,
                     N, HW, NCHW,
                     TILE: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    offs_s = tl.arange(0, TILE)
    eps = tl.load(eps_s)
    mu = tl.load(mean_r + c)
    var = tl.load(var_r + c)
    w = tl.load(weight + c)
    bb = tl.load(bias + c)
    inv_std = tl.rsqrt(var + eps)
    base = x + ((b * N + c) * HW).to(tl.int64)
    for i in range(0, HW, TILE):
        idx = i * NCHW + offs
        xv = tl.load(base + idx)
        normed = (xv - mu) * inv_std
        normed = normed * w + bb
        res = tl.where(normed >= 0, normed, alpha * normed)
        tl.store(base + idx, res)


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
        HW = H * W
        N = x.shape[0]
        NCHW = HW * N
        dtype = x.dtype
        dev = x.device
        training = self.training

        mean_p = torch.empty((N * C,), dtype=dtype, device=dev)
        var_p = torch.empty((N * C,), dtype=dtype, device=dev)
        mean_r = torch.empty((C,), dtype=dtype, device=dev)
        var_r = torch.empty((C,), dtype=dtype, device=dev)
        eps_s = torch.tensor([self.eps], dtype=dtype, device=dev)

        x2 = x.reshape(N * C, HW)
        x3 = x2.reshape(N * C * HW)

        _bn_partial[(C, N)](x3, mean_p, var_p, N, HW, NCHW,
                            TILE=1, BLOCK=32)
        _bn_finalize[(C,)](mean_p, var_p, mean_r, var_r, N, C,
                           TILE=1, BLOCK=32)
        _bn_apply_kernel[(C, N)](x3, mean_r, var_r, eps_s, self.alpha,
                                 self.bn.weight, self.bn.bias,
                                 N, HW, NCHW, TILE=1, BLOCK=32)

        if training:
            mp = mean_p.reshape(N, C)
            vp = var_p.reshape(N, C)
            m1 = torch.mean(mp, dim=0)
            v1 = torch.mean(vp, dim=0)
            m0 = self.bn.running_mean.detach()
            v0 = self.bn.running_var.detach()
            mom = self.bn.momentum
            self.bn.running_mean.copy_(m0 * (1.0 - mom) + m1 * mom)
            self.bn.running_var.copy_(v0 * (1.0 - mom) + v1 * mom)

        return x3.reshape(N, C, H, W)


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
