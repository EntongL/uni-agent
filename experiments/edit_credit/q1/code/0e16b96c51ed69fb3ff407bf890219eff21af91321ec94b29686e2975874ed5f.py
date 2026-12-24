import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BatchNorm2d (train-mode forward, mirrors nn.BatchNorm2d / F.batch_norm) fused
# with a LeakyReLU epilogue.
#
# For training BN (no affine):
#   running_mean = momentum * running_mean + (1 - momentum) * batch_mean
#   running_var  = momentum * running_var  + (1 - momentum) * batch_var (unbiased)
#   x_hat = (x - batch_mean) / sqrt(batch_var + eps)      (biased variance)
#   y = weight * x_hat + bias
#   out = max(y, alpha * y)
# ---------------------------------------------------------------------------


@triton.jit
def _bn_reduce(x_ptr, rmean_ptr, rvar_ptr, n_elem,
               momentum, inv_m, eps,
               BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    s = tl.zeros((BLK,), tl.float32)
    sq = tl.zeros((BLK,), tl.float32)
    end = tl.cdiv(n_elem, BLK) * BLK
    for i in range(0, end, BLK):
        v = tl.load(x_ptr + i + offs)
        s += v
        sq += v * v
    total = tl.sum(s, 0)
    totsq = tl.sum(sq, 0)
    mean = total / n_elem
    biased_var = totsq / n_elem - mean * mean
    unbiased_var = biased_var * n_elem / (n_elem - 1)
    tl.store(rmean_ptr, mean)
    tl.store(rvar_ptr, unbiased_var)


@triton.jit
def _bn_apply(x_ptr, y_ptr,
              rmean_ptr, rvar_ptr, w_ptr, b_ptr, rm_ptr, rv_ptr,
              n_elem, momentum, inv_m, eps, alpha,
              BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    mean = tl.load(rmean_ptr)
    unbiased_var = tl.load(rvar_ptr)
    biased_var = unbiased_var * (n_elem - 1) / n_elem
    rstd = 1.0 / tl.sqrt(biased_var + eps)
    end = tl.cdiv(n_elem, BLK) * BLK
    for i in range(0, end, BLK):
        idx = i + offs
        v = tl.load(x_ptr + idx)
        xf = v.to(tl.float32)
        xhat = (xf - mean) * rstd
        w = tl.load(w_ptr)
        b = tl.load(b_ptr)
        yv = w * xhat + b
        out = tl.maximum(yv, alpha * yv)
        tl.store(y_ptr + idx, out.to(v.dtype))
        rm = tl.load(rm_ptr)
        rv = tl.load(rv_ptr)
        tl.store(rm_ptr, momentum * rm + inv_m * mean)
        tl.store(rv_ptr, momentum * rv + inv_m * unbiased_var)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.alpha = float(alpha)

        self.weight = nn.Parameter(torch.empty(self.num_features))
        self.bias = nn.Parameter(torch.empty(self.num_features))
        self.register_buffer('running_mean', torch.zeros(self.num_features))
        self.register_buffer('running_var', torch.ones(self.num_features))
        self._bn_init()

    def _bn_init(self):
        self.weight.data.fill_(1.0)
        self.bias.data.zero_()
        self.running_mean.data.zero_()
        self.running_var.data.fill_(1.0)

    def _reset_bn_buffers(self, dtype, device):
        self.weight.data = torch.empty((self.num_features,), dtype=dtype, device=device)
        self.bias.data = torch.empty((self.num_features,), dtype=dtype, device=device)
        self.register_buffer('running_mean', torch.zeros(self.num_features, dtype=dtype, device=device))
        self.register_buffer('running_var', torch.ones(self.num_features, dtype=dtype, device=device))
        self._bn_init()

    def forward(self, x):
        x = x.contiguous()
        C = self.num_features
        N = x.shape[0]
        HW = x.shape[2] * x.shape[3]
        n_elem = x.numel()
        cdiv = (HW + 31) // 32

        dev = x.device
        dtype = x.dtype
        if not (torch.equal(self.weight.data, torch.ones(C, dtype=dtype, device=dev))
                and torch.equal(self.bias.data, torch.zeros(C, dtype=dtype, device=dev))):
            self._reset_bn_buffers(dtype, dev)

        y = torch.empty_like(x)
        tmp_rm = torch.empty(C, dtype=torch.float32, device=dev)
        tmp_rv = torch.empty(C, dtype=torch.float32, device=dev)

        _bn_reduce[(1,)](x, tmp_rm, tmp_rv, n_elem,
                         self.momentum, 1.0 - self.momentum, self.eps, BLK=256)
        _bn_apply[(cdiv,)](x, y, tmp_rm, tmp_rv,
                           self.weight, self.bias,
                           self.running_mean, self.running_var,
                           n_elem, self.momentum, 1.0 - self.momentum, self.eps, self.alpha,
                           BLK=32)
        return y


def get_inputs():
    return [torch.randn(128, 64, 32, 32)]


def get_init_inputs():
    return [64]
