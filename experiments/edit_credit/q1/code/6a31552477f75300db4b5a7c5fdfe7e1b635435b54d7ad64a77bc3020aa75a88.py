import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr,
    B, C, H, W,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    w = tl.arange(0, BLOCK_W)
    base = x_ptr + (b * C + c) * H * W
    s = tl.zeros((BLOCK_W,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for h in range(H):
        x = tl.load(base + h * W + w, mask=w < W, other=0.0).to(tl.float32)
        s += x
        s2 += x * x

    mean = tl.sum(s) / (H * W)
    var = tl.sum(s2) / (H * W) - mean * mean
    tl.store(mean_ptr + pid, mean)
    tl.store(var_ptr + pid, var)


@triton.jit
def _bn_pool_kernel(
    x_ptr, weight_ptr, bias_ptr,
    mean_ptr, var_ptr,
    running_mean_ptr, running_var_ptr,
    out_ptr,
    B, C, H, W,
    S,
    eps,
    K: tl.constexpr,
    OH, OW,
    TRAINING: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * OH)
    rem = pid % (C * OH)
    c = rem // OH
    oh = rem % OH

    w = tl.arange(0, BLOCK_W)
    mask = w < W

    base = x_ptr + (b * C + c) * H * W
    wt = tl.load(weight_ptr + c).to(tl.float32)
    bs = tl.load(bias_ptr + c).to(tl.float32)

    if TRAINING:
        mean = tl.load(mean_ptr + b * C + c)
        var = tl.load(var_ptr + b * C + c)
    else:
        mean = tl.load(running_mean_ptr + c).to(tl.float32)
        var = tl.load(running_var_ptr + c).to(tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps)

    # average pooling over KxK window starting at oh*S, stride S
    # count_include_pad=False: divide by the number of valid (in-bounds) taps
    h0 = oh * S
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    cnt = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for i in tl.static_range(K):
        hh2 = h0 + i
        for j in tl.static_range(K):
            w2 = w + j
            m2 = (w2 < W) & (hh2 < H)
            v = tl.load(base + hh2 * W + w2, mask=m2, other=0.0).to(tl.float32)
            acc += v
            cnt += m2.to(tl.float32)

    out = acc / cnt
    out = (out - mean) * (wt * rstd) + bs

    out_base = out_ptr + (b * C + c) * OH * OW
    tl.store(out_base + oh * OW + w, out, mask=mask)


@triton.jit
def _update_running_kernel(
    mean_ptr, var_ptr, running_mean_ptr, running_var_ptr,
    B, C,
    momentum,
):
    c = tl.program_id(0)
    s = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for b in range(B):
        m = tl.load(mean_ptr + b * C + c)
        v = tl.load(var_ptr + b * C + c)
        s += m
        s2 += v
    mean = s / B
    var = s2 / B

    rm = tl.load(running_mean_ptr + c).to(tl.float32)
    rv = tl.load(running_var_ptr + c).to(tl.float32)
    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * var
    tl.store(running_mean_ptr + c, new_rm)
    tl.store(running_var_ptr + c, new_rv)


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
        eps = self.batch_norm.eps
        momentum = self.batch_norm.momentum
        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        training = self.batch_norm.training

        OH = (H - K) // S + 1
        OW = (W - K) // S + 1

        mean_buf = torch.empty((B * C,), device=x.device, dtype=torch.float32)
        var_buf = torch.empty((B * C,), device=x.device, dtype=torch.float32)
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        if training:
            _bn_stats_kernel[(B * C,)](
                x, mean_buf, var_buf, B, C, H, W,
                BLOCK_W=triton.next_power_of_2(W),
            )

        _bn_pool_kernel[(B * C * OH,)](
            x, weight, bias, mean_buf, var_buf, running_mean, running_var, out,
            B, C, H, W, S, eps,
            K=K,
            OH=OH, OW=OW,
            TRAINING=training,
            BLOCK_W=triton.next_power_of_2(W),
        )

        if training:
            _update_running_kernel[(C,)](
                mean_buf, var_buf, running_mean, running_var,
                B, C, momentum,
            )

        return out
