import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- kernel A: atomic_add per-channel sum(x) and sum(x^2) over H,W,D ----
@triton.jit
def _stats_kernel(
    x,
    sum_buf,
    sumsq_buf,
    B,
    C,
    H,
    W,
    D,
    BLOCK_M: tl.constexpr,
):
    c = tl.program_id(0)
    pid_m = tl.program_id(1)

    # source coords (pre-roll) over the flattened (B,H,W,D) grid
    b = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % B
    rem = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) // B
    h = rem % H
    rem = rem // H
    w = rem % W
    rem = rem // W
    d = rem % D

    src_off = ((((b * C + c) * H + h) * W + w) * D + d)
    xv = tl.load(x + src_off)
    tl.atomic_add(sum_buf + c, xv)
    tl.atomic_add(sumsq_buf + c, xv * xv)


# ---- kernel B: per-(c,m) gather (roll) + normalize + store ----
@triton.jit
def _apply_kernel(
    x,
    y,
    weight,
    bias,
    B,
    C,
    H,
    W,
    D,
    s,
    mean_c,
    std_c,
    BLOCK_M: tl.constexpr,
):
    c = tl.program_id(0)
    pid_m = tl.program_id(1)

    b = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % B
    rem = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) // B
    h = rem % H
    rem = rem // H
    w = rem % W
    rem = rem // W
    d = rem % D

    src_off = ((((b * C + c) * H + h) * W + w) * D + d)

    b_mask = (b + s) % B
    h_mask = (h + s) % H
    w_mask = (w + s) % W
    d_mask = (d + s) % D
    y_off = ((((b_mask * C + c) * H + h_mask) * W + w_mask) * D + d_mask)

    xv = tl.load(x + src_off)
    wgt = tl.load(weight + c)
    bst = tl.load(bias + c)
    out = wgt * ((xv - mean_c) / std_c) + bst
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

        sum_buf = torch.empty(C, device=device, dtype=dtype)
        sumsq_buf = torch.empty(C, device=device, dtype=dtype)
        _zero_acc(sum_buf)
        _zero_acc(sumsq_buf)

        y = torch.empty_like(x)

        BM = 1024
        total = B * H * W * D
        NPROG = total // BM + (1 if total % BM else 0)
        grid = (C, NPROG)
        _stats_kernel[grid](
            x, sum_buf, sumsq_buf,
            B, C, H, W, D,
            BLOCK_M=BM,
        )
        # host reads buffers after the stream-ordered kernel; compute scalar stats
        mean_c = sum_buf / M
        std_c = torch.sqrt(sumsq_buf / M - mean_c * mean_c + eps)

        _apply_kernel[grid](
            x, y, BN.weight, BN.bias,
            B, C, H, W, D, s,
            mean_c, std_c,
            BLOCK_M=BM,
        )
        return y
