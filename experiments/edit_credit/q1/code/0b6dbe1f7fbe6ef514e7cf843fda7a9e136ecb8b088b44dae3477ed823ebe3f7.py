import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(x_ptr, mean_ptr, var_ptr,
                      M, C, L,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * C * L
    offs = tl.arange(0, BLOCK_SIZE)
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    sq = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    nchunk = (C * L + BLOCK_SIZE - 1) // BLOCK_SIZE
    for _ in tl.static_range(nchunk):
        m = offs < (C * L - _ * BLOCK_SIZE)
        x = tl.load(base + _ * BLOCK_SIZE + offs, mask=m).to(tl.float32)
        s += x
        sq += x * x
    total = C * L
    mean = tl.sum(s) / total
    var = tl.sum(sq) / total - mean * mean
    tl.store(mean_ptr + pid, mean)
    tl.store(var_ptr + pid, var)


@triton.jit
def _gn_apply_kernel(x_ptr, mean_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                     M, C, L, eps,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    mean = tl.load(mean_ptr + pid)
    var = tl.load(var_ptr + pid)
    rstd = 1.0 / tl.sqrt(var + eps)
    base = x_ptr + pid * C * L
    offs = tl.arange(0, BLOCK_SIZE)
    nchunk = (C * L + BLOCK_SIZE - 1) // BLOCK_SIZE
    for _ in tl.static_range(nchunk):
        m = offs < (C * L - _ * BLOCK_SIZE)
        xo = _ * BLOCK_SIZE + offs
        x = tl.load(base + xo, mask=m).to(tl.float32)
        w = tl.load(w_ptr + xo, mask=m).to(tl.float32)
        b = tl.load(b_ptr + xo, mask=m).to(tl.float32)
        xn = (x - mean) * rstd
        res = xn * w + b
        tl.store(out_ptr + pid * C * L + xo, res.to(out_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_features, num_channels=num_features, eps=eps, affine=affine)

    def forward(self, x):
        B, C, H, W = x.shape
        M = B * H * W
        L = H * W
        out = torch.empty_like(x)
        mean = torch.empty(M, dtype=torch.float32, device=x.device)
        var = torch.empty(M, dtype=torch.float32, device=x.device)
        BL = 1024
        _gn_reduce_kernel[(M,)](x, mean, var, M, C, L, BLOCK_SIZE=BL)
        _gn_apply_kernel[(M,)](x, mean, var, self.group_norm.weight, self.group_norm.bias, out,
                               M, C, L, self.group_norm.eps, BLOCK_SIZE=BL)
        return out
