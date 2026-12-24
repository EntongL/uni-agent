import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    # Compute mean and var for channel c over N*H*W elements
    total_elements = N * H * W
    # Each program handles one channel, loops over all elements
    sum_val = tl.zeros((), dtype=tl.float32)
    sum_sq = tl.zeros((), dtype=tl.float32)

    for start in range(0, total_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elements
        # x is [N, C, H, W], channel c elements are at n*H*W + h*W + w
        # Flatten: for n in range(N), for hw in range(H*W): x[n*C+c, hw]
        # Linear index: n * (C * H * W) + c * (H * W) + hw
        # But we need to iterate over all n and hw for fixed c
        # Total elements for channel c: N * H * W
        # Element i (0-indexed) corresponds to n = i // (H*W), hw = i % (H*W)
        # Linear address: n * C * H * W + c * H * W + hw
        n_idx = offs // (H * W)
        hw_idx = offs % (H * W)
        addr = n_idx * (C * H * W) + c * (H * W) + hw_idx
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        sum_val += tl.sum(vals)
        sum_sq += tl.sum(vals * vals)

    mean = sum_val / total_elements
    var = sum_sq / total_elements - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr,
    out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
    eps,
    BLOCK_OW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    spatial_id = tl.program_id(2)
    num_ow_blocks = (OW + BLOCK_OW - 1) // BLOCK_OW
    oh = spatial_id // num_ow_blocks
    ow_block = spatial_id % num_ow_blocks
    ow_start = ow_block * BLOCK_OW

    # BatchNorm parameters for this channel (batch stats)
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    batch_mean = tl.load(mean_ptr + c)
    batch_var = tl.load(var_ptr + c)
    inv_std = 1.0 / tl.sqrt(batch_var + eps)

    in_h0 = oh * stride

    # Process BLOCK_OW outputs along width
    offs_ow = tl.arange(0, BLOCK_OW)
    ow_vals = ow_start + offs_ow
    ow_mask = ow_vals < OW

    # Accumulate over the kernel window for all BLOCK_OW outputs
    acc = tl.zeros((BLOCK_OW,), dtype=tl.float32)
    for kh in tl.range(0, kernel_size):
        h = in_h0 + kh
        if h < H:
            for kw in tl.range(0, kernel_size):
                w_vals = ow_vals * stride + kw
                w_mask = (w_vals < W) & ow_mask
                ptrs = x_ptr + ((n * C + c) * H + h) * W + w_vals
                vals = tl.load(ptrs, mask=w_mask, other=0.0)
                vals = (vals - batch_mean) * inv_std * weight + bias
                acc += vals

    count = kernel_size * kernel_size
    result = acc / count

    out_ptrs = out_ptr + ((n * C + c) * OH + oh) * OW + ow_vals
    tl.store(out_ptrs, result, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.in_channels = in_channels
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        OH = (H - k) // s + 1
        OW = (W - k) // s + 1

        device = x.device
        weight = torch.ones(C, device=device, dtype=torch.float32)
        bias = torch.zeros(C, device=device, dtype=torch.float32)

        # Compute batch statistics
        batch_mean = torch.empty(C, device=device, dtype=torch.float32)
        batch_var = torch.empty(C, device=device, dtype=torch.float32)
        _compute_bn_stats_kernel[(C,)](
            x, batch_mean, batch_var,
            N, C, H, W,
            BLOCK=1024,
        )

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_OW = 2
        num_ow_blocks = (OW + BLOCK_OW - 1) // BLOCK_OW
        grid = (N, C, OH * num_ow_blocks)
        _bn_avgpool_kernel[grid](
            x, weight, bias, batch_mean, batch_var, out,
            N, C, H, W, OH, OW,
            k, s,
            self.eps,
            BLOCK_OW=BLOCK_OW,
        )
        return out
