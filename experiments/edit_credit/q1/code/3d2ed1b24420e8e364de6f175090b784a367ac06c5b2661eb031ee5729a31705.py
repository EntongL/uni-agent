import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rollbn_kernel(
    x,
    y,
    mean_buf,
    var_buf,
    running_mean,
    running_var,
    weight,
    bias,
    B,
    C,
    H,
    W,
    D,
    s,
    M,
    eps,
    BLOCK_M: tl.constexpr,
):
    c = tl.program_id(0)
    pid_m = tl.program_id(1)

    # per-(c,m) 5-D source coords (pre-roll).  y[b',c,h',w',d'] = x[b,h,w,d]
    b = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % B
    rem = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) // B
    h = rem % H
    rem = rem // H
    w = rem % W
    rem = rem // W
    d = rem % D

    # source index into x[b,h,w,d,c]  (x contiguous [B,C,H,W,D])
    src_off = ((((b * C + c) * H + h) * W + w) * D + d)

    # roll by +s on dims (0,1,2): dest coord = (src + s) % size
    b_mask = (b + s) % B
    h_mask = (h + s) % H
    w_mask = (w + s) % W
    d_mask = (d + s) % D
    y_off = ((((b_mask * C + c) * H + h_mask) * W + w_mask) * D + d_mask)

    xv = tl.load(x + src_off)
    tl.atomic_add(mean_buf + c, xv)
    tl.atomic_add(var_buf + c, xv * xv)

    # training-mode batch statistics (eps=1e-5, biased var)
    mn = mean_buf[c] / M
    v = var_buf[c] / M - mn * mn
    std = tl.sqrt(v + eps)
    wgt = tl.load(weight + c)
    bst = tl.load(bias + c)
    out = wgt * ((xv - mn) / std) + bst
    tl.store(y + y_off, out)


@triton.jit
def _zero_acc_kernel(ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(ptr + offs, tl.zeros((N,), tl.float32))


def _zero_acc(buf):
    C = buf.shape[0]
    N = 1
    while N < C:
        N *= 2
    _zero_acc_kernel[(1,)](buf, N=N)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        device = x.device
        dtype = x.dtype
        x = x.contiguous()
        B, C, H, W, D = x.shape
        s = self.roll_amount % B
        eps = self.batchnorm.eps
        M = float(H * W * D)
        BN = self.batchnorm

        mean_buf = torch.empty(C, device=device, dtype=dtype)
        var_buf = torch.empty(C, device=device, dtype=dtype)
        _zero_acc(mean_buf)
        _zero_acc(var_buf)

        y = torch.empty_like(x)

        BM = 1024
        total = B * H * W * D
        NPROG = total // BM + (1 if total % BM else 0)
        grid = (C, NPROG)
        _rollbn_kernel[grid](
            x, y, mean_buf, var_buf,
            BN.running_mean, BN.running_var, BN.weight, BN.bias,
            B, C, H, W, D, s, M, eps,
            BLOCK_M=BM,
        )
        return y
