import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(x_ptr, mean_ptr, invstd_ptr, HW, n_c,
                      BLK_HW: tl.constexpr, NPROG: tl.constexpr):
    c = tl.program_id(0)
    base = x_ptr + c * HW
    offs = tl.arange(0, BLK_HW)
    acc = tl.zeros((BLK_HW,), dtype=tl.float32)
    acc2 = tl.zeros((BLK_HW,), dtype=tl.float32)
    for start in range(0, HW, BLK_HW):
        mask = (start + offs) < HW
        v = tl.load(base + start + offs, mask=mask, other=0.0).to(tl.float32)
        acc += v
        acc2 += v * v
    s = tl.sum(acc, axis=0)
    ss = tl.sum(acc2, axis=0)
    n = HW
    mu = s / n
    var = ss / n - mu * mu
    invstd = 1.0 / tl.sqrt(var + 1e-5)
    tl.store(mean_ptr + c, mu)
    tl.store(invstd_ptr + c, invstd)


@triton.jit
def _bn_xor_kernel(x_ptr, other_ptr, w_ptr, b_ptr, mean_ptr, invstd_ptr,
                   out_ptr, HW, n_c,
                   BLK_HW: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    offs = tl.arange(0, BLK_HW)
    for start in range(0, HW, BLK_HW):
        mask = (start + offs) < HW
        idx = start + offs
        c = idx // HW
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=mask, other=0.0).to(tl.float32)
        mu = tl.load(mean_ptr + c, mask=mask, other=0.0)
        invstd = tl.load(invstd_ptr + c, mask=mask, other=0.0)
        y = (x - mu) * invstd
        y = w * y + b
        yi = y.to(tl.int32)
        o = tl.load(other_ptr + base + idx, mask=mask, other=0).to(tl.int32)
        r = (yi ^ o).to(tl.float32)
        tl.store(out_ptr + base + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.hw = other_shape[2] * other_shape[3]

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        device = x.device
        x4 = x.contiguous().view(N * C, HW)
        other4 = self.other.contiguous().view(N * C, HW)

        mean = torch.empty(C, device=device, dtype=torch.float32)
        invstd = torch.empty(C, device=device, dtype=torch.float32)
        out = torch.empty_like(x4, dtype=torch.float32)

        BLK_HW = 1024
        grid_red = (C,)
        _bn_reduce_kernel[grid_red](x4, mean, invstd, HW, C,
                                    BLK_HW=BLK_HW, NPROG=C)

        NPROG = min(N * C, 256)
        grid = (NPROG,)
        _bn_xor_kernel[grid](x4, other4,
                             self.batch_norm.weight, self.batch_norm.bias,
                             mean, invstd, out, HW, C,
                             BLK_HW=BLK_HW, NPROG=NPROG)

        self.batch_norm.running_mean.copy_(mean)
        self.batch_norm.running_var.copy_((1.0 / invstd) ** 2 - 1e-5)
        self.batch_norm.num_batches_tracked.add_(1)

        return out.view(N, C, H, W)
