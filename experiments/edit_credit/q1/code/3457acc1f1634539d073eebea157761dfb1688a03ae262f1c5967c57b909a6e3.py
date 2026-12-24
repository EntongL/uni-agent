import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr,
    sum_ptr,
    sumsq_ptr,
    B, H, W,
    C,
    BLOCK: tl.constexpr,
):
    # One program per channel. Accumulate sum and sum-of-squares over the
    # whole batch + spatial extent (BatchNorm2d train-mode statistics).
    c = tl.program_id(0)
    base = x_ptr + c * H * W
    n = B * H * W
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    offs = tl.arange(0, BLOCK)
    for start in range(0, n, BLOCK):
        idx = start + offs
        mask = idx < n
        v = tl.load(base + idx, mask=mask, other=0.0)
        acc += v
        acc2 += v * v
    tl.store(sum_ptr + c, tl.sum(acc))
    tl.store(sumsq_ptr + c, tl.sum(acc2))


@triton.jit
def _bn_avgpool_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    sum_ptr,
    sumsq_ptr,
    running_mean_ptr,
    running_var_ptr,
    out_ptr,
    B, C, H, W,
    K, S,
    OH, OW,
    eps,
    momentum,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    ohv = tl.arange(0, BLOCK_H)
    owv = tl.arange(0, BLOCK_W)

    for idx in range(pid, B * C * OH * OW, nprog):
        b = idx // (C * OH * OW)
        rem = idx % (C * OH * OW)
        c = rem // (OH * OW)
        rem2 = rem % (OH * OW)
        oh = rem2 // OW
        ow = rem2 % OW

        # BatchNorm2d train-mode statistics (batch + spatial, unbiased var).
        n = B * H * W
        s = tl.load(sum_ptr + c)
        ss = tl.load(sumsq_ptr + c)
        mean = s / n
        var = (ss - s * s / n) / (n - 1)
        inv_std = 1.0 / tl.sqrt(var + eps)
        w = tl.load(weight_ptr + c)
        bpar = tl.load(bias_ptr + c)

        # Update running stats in place (matches nn.BatchNorm2d train mode).
        new_rm = (1.0 - momentum) * tl.load(running_mean_ptr + c) + momentum * mean
        new_rv = (1.0 - momentum) * tl.load(running_var_ptr + c) + momentum * var
        tl.store(running_mean_ptr + c, new_rm)
        tl.store(running_var_ptr + c, new_rv)

        # BatchNorm2d: y = (x - mean) * inv_std * weight + bias
        y = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
        for kh in tl.range(K):
            for kw in tl.range(K):
                ih = oh * S + kh + ohv
                iw = ow * S + kw + owv
                mask = (ih < H) & (iw < W)
                ptr = x_ptr + ((b * C + c) * H + ih) * W + iw
                xv = tl.load(ptr, mask=mask, other=0.0)
                yv = (xv - mean) * inv_std * w + bpar
                y += tl.where(mask, yv, 0.0)

        # AvgPool2d: average over the K x K window.
        y = y / (K * K)

        # Store output tile.
        optr = out_ptr + ((b * C + c) * OH + oh) * OW + ow
        optr = optr + tl.arange(0, BLOCK_H)[:, None] * OW + tl.arange(0, BLOCK_W)[None, :]
        tl.store(optr, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(in_channels)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        self.num_units = num_units
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        OH = (H - K) // S + 1
        OW = (W - K) // S + 1

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        bn = self.batch_norm
        eps = bn.eps
        momentum = bn.momentum
        weight = bn.weight
        bias = bn.bias
        running_mean = bn.running_mean
        running_var = bn.running_var

        # Pass 1: per-channel batch statistics.
        sum_buf = torch.empty((C,), device=x.device, dtype=x.dtype)
        sumsq_buf = torch.empty((C,), device=x.device, dtype=x.dtype)
        _bn_stats_kernel[(C,)](
            x, sum_buf, sumsq_buf,
            B, H, W, C,
            BLOCK=1024,
        )

        # Pass 2: fused BatchNorm2d + AvgPool2d.
        BLOCK_H = max(1, triton.next_power_of_2(H))
        BLOCK_W = max(1, triton.next_power_of_2(W))
        _bn_avgpool_kernel[(256,)](
            x, weight, bias, sum_buf, sumsq_buf,
            running_mean, running_var, out,
            B, C, H, W, K, S, OH, OW,
            eps, momentum,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
