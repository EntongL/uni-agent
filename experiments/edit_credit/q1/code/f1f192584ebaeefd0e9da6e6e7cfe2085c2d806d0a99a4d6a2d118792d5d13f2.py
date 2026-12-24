import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_channel_stats_kernel(
    x_ptr, mean_ptr, var_ptr, N, C, H, W, BLOCK: tl.constexpr
):
    # One program per channel. Grid = (C,)
    c = tl.program_id(0)
    # Channel data is at x[c * H * W * N ... ] in NCHW layout
    # Actually NCHW: x[n, c, h, w] is at offset n*C*H*W + c*H*W + h*W + w
    # For a fixed channel c, elements are at offsets: n*C*H*W + c*H*W + hw
    # for n in [0, N), hw in [0, H*W)
    HW = H * W
    channel_size = N * HW  # 128 * 1024 = 131072

    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)

    # Iterate over all elements of this channel
    # Element index within channel: i in [0, N*HW)
    # Global offset: (i // HW) * C * HW + c * HW + (i % HW)
    n_blocks = tl.cdiv(channel_size, BLOCK)
    for i in range(0, n_blocks):
        local_off = i * BLOCK + tl.arange(0, BLOCK)
        mask = local_off < channel_size
        n_idx = local_off // HW
        hw_idx = local_off % HW
        global_off = n_idx * C * HW + c * HW + hw_idx
        v = tl.load(x_ptr + global_off, mask=mask, other=0.0)
        acc_sum += tl.sum(v)
        acc_sq += tl.sum(v * v)

    mean = acc_sum / channel_size
    var = acc_sq / channel_size - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn2d_normalize_xor_kernel(
    x_ptr, other_ptr, out_ptr, weight_ptr, bias_ptr,
    mean_ptr, var_ptr,
    N, C, H, W, eps, BLOCK: tl.constexpr
):
    HW = H * W
    total = N * C * HW

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n = tl.cdiv(total, BLOCK)
    step = n // num_progs
    if step == 0:
        step = 1
    start = pid * step
    end = start + step
    if pid == num_progs - 1:
        end = n
    for i in range(start, end):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < total
        # Decompose global offset to get channel
        # offset = n_idx * C * HW + c * HW + hw_idx
        c = (off // HW) % C
        v = tl.load(x_ptr + off, mask=mask, other=0.0)
        mean_c = tl.load(mean_ptr + c, mask=mask, other=0.0)
        var_c = tl.load(var_ptr + c, mask=mask, other=1.0)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        rstd = 1.0 / tl.sqrt(var_c + eps)
        y = (v - mean_c) * rstd * w + b
        yi = y.to(tl.int32)
        o = tl.load(other_ptr + off, mask=mask, other=0)
        oi = o.to(tl.int32)
        result = (yi ^ oi).to(tl.float32)
        tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        N, C, H, W = x.shape
        numel = x.numel()

        out = torch.empty_like(x)
        mean_buf = torch.empty(C, dtype=torch.float32, device=x.device)
        var_buf = torch.empty(C, dtype=torch.float32, device=x.device)

        # Stats kernel: one program per channel
        _bn2d_channel_stats_kernel[(C,)](
            x, mean_buf, var_buf, N, C, H, W,
            BLOCK=4096, num_warps=8
        )

        # Normalize + XOR kernel: 256 programs
        _bn2d_normalize_xor_kernel[(256,)](
            x, self.other, out,
            self.batch_norm.weight, self.batch_norm.bias,
            mean_buf, var_buf,
            N, C, H, W, self.batch_norm.eps,
            BLOCK=4096, num_warps=8
        )

        return out
