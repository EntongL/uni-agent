import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_partial_kernel(x, mean_p, var_p, H, W, NCHW,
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
    tl.store(mean_p + pid_c, mn)
    tl.store(var_p + pid_c, v)


@triton.jit
def _bn_finalize_kernel(mean_p, var_p, mean_r, var_r, B,
                        BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = tl.load(mean_p + offs)
    v = tl.load(var_p + offs)
    denom = B.to(var_p.dtype.element_ty)
    mn = tl.sum(m) / denom
    vv = tl.sum(v) / denom
    tl.store(mean_r + offs, mn)
    tl.store(var_r + offs, vv)


@triton.jit
def _bn_apply_kernel(x, mean_r, var_r, eps_s, alpha, weight, bias,
                     NCHW, H, W, C, BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK)
    mask = offs_s < (H * W)
    base = pid_c * NCHW + pid_s * BLOCK
    xv = tl.load(x + base + offs_s, mask=mask, other=0.0)
    mu = tl.load(mean_r + pid_c)
    var = tl.load(var_r + pid_c)
    eps = tl.load(eps_s)
    w = tl.load(weight + pid_c)
    b = tl.load(bias + pid_c)
    inv_std = tl.rsqrt(var + eps)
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
        dtype = x.dtype
        dev = x.device
        training = self.training

        mean_p = torch.empty((C, B), dtype=dtype, device=dev)
        var_p = torch.empty((C, B), dtype=dtype, device=dev)
        mean_r = torch.empty((C,), dtype=dtype, device=dev)
        var_r = torch.empty((C,), dtype=dtype, device=dev)

        eps_s = torch.tensor([self.eps], dtype=dtype, device=dev)

        if training:
            cm = self.bn.running_mean.detach()
            cv = self.bn.running_var.detach()

        xw = x.reshape(B * C, H * W)
        xw2 = xw.reshape(B * C * H * W)

        _bn_partial_kernel[(C, B)](xw, mean_p, var_p, H, W, NCHW,
                                   TILE=1, BLOCK=32)
        _bn_finalize_kernel[(1,)](mean_p, var_p, mean_r, var_r, B,
                                  BLOCK=64)
        _bn_apply_kernel[(C, H * W)](xw2, mean_r, var_r, eps_s, self.alpha,
                                     self.bn.weight, self.bn.bias,
                                     NCHW, H, W, C, BLOCK=32)

        if training:
            m1 = torch.mean(mean_p, dim=1)
            v1 = torch.mean(var_p, dim=1)
            m0 = self.bn.running_mean.detach()
            v0 = self.bn.running_var.detach()
            mom = self.bn.momentum
            new_m = m0 * (1.0 - mom) + m1 * mom
            new_v = v0 * (1.0 - mom) + v1 * mom
            self.bn.running_mean.copy_(new_m)
            self.bn.running_var.copy_(new_v)

        return xw2.reshape(B, C, H, W)


num_features = 64
height, width = 32, 32


def get_inputs():
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [num_features]
