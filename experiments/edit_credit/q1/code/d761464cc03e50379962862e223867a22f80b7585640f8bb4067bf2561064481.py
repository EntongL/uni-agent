import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X_ptr, mean_ptr, var_ptr, g_ptr, b_ptr, out_ptr,
                      N, C, HW, eps, AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    # ---- pass 1: mean and population variance over all N*HW values of channel c ----
    offs = tl.arange(0, BLOCK_SIZE)
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(N * HW, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        m = cur < (N * HW)
        p = X_ptr + (cur // HW) * (C * HW) + (c * HW + (cur % HW))
        v = tl.load(p, mask=m, other=0.0)
        s1 += v
        s2 += v * v
    mean = tl.sum(s1) / (N * HW)
    var = tl.sum(s2) / (N * HW) - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)

    # ---- pass 2: normalize this channel and reduce to the per-sample product ----
    inv_std = 1.0 / tl.sqrt(var + eps)
    if AFFINE:
        g = tl.load(g_ptr + c)
        bt = tl.load(b_ptr + c)
        scale = g * inv_std
        shift = -g * mean * inv_std + bt
    else:
        scale = inv_std
        shift = -mean * inv_std
    prod = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(N * HW, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        m = cur < (N * HW)
        p = X_ptr + (cur // HW) * (C * HW) + (c * HW + (cur % HW))
        v = tl.load(p, mask=m, other=0.0)
        y = v * scale + shift
        prod = prod * y
    tl.store(out_ptr + c, tl.sum(prod))


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )
        self._eps = eps
        self._num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batchnorm2d
        training = bn.training
        x2 = x.contiguous()
        N, C, H, W = x2.shape
        HW = H * W

        if training and bn.track_running_stats:
            mean_t = torch.empty(C, device=x.device, dtype=torch.float32)
            var_t = torch.empty(C, device=x.device, dtype=torch.float32)
            prod_t = torch.empty(C, device=x.device, dtype=torch.float32)
            BLOCK_SIZE = 1024
            _bn2d_prod_kernel[(C,)](
                x2, mean_t, var_t, bn.weight, bn.bias, prod_t,
                N, C, HW, self._eps, affine, BLOCK_SIZE=BLOCK_SIZE,
            )
            with torch.no_grad():
                bn.running_mean.mul_(1.0 - bn.momentum).add_(bn.momentum * mean_t)
                bn.running_var.mul_(1.0 - bn.momentum).add_(bn.momentum * var_t)
        else:
            mean_t = bn.running_mean
            var_t = bn.running_var
            prod_t = torch.empty(C, device=x.device, dtype=torch.float32)
            BLOCK_SIZE = 1024
            _bn2d_prod_kernel[(C,)](
                x2, mean_t, var_t, bn.weight, bn.bias, prod_t,
                N, C, HW, self._eps, affine, BLOCK_SIZE=BLOCK_SIZE,
            )

        out = prod_t.reshape(1, C, 1).expand(N, C, 1).clone()
        return out.to(x.dtype)
